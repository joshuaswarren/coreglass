"""Ed25519-signed kernel-profile attestation (`coreglass xray --attest`).

The signed body is a fixed field order plus IEEE-754 binary64 little-endian
stats. -0.0 is canonicalized to +0.0 before packing, so the float64 digest
does not depend on a sign bit that compares equal. Names are length-prefixed
UTF-8. The signature covers that body; `float64_sha256` is the digest of the
float block alone.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

from .ed25519 import public_key, sign, verify

SCHEMA = "coreglass/kernel-attest/v1"
_DOMAIN = b"coreglass/kernel-attest-body/v1\0"
_FLOAT_DOMAIN = b"coreglass/kernel-attest-f64/v1\0"
_FIELDS = (
    "occupancy",
    "spill_bytes",
    "spill_loads",
    "spill_stores",
    "vgprs",
    "sgprs",
    "scratch_bytes",
    "waves",
)


class AttestError(ValueError):
    pass


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AttestError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise AttestError(f"{name} must be finite and >= 0")
    if number == 0.0:
        return 0.0
    return number


def _occupancy(raw: dict) -> float:
    if "occupancy" in raw and not isinstance(raw["occupancy"], dict):
        fraction = _finite(raw["occupancy"], "occupancy")
        if fraction > 1.0:
            raise AttestError("occupancy must be a fraction in [0, 1]; use occupancy_pct for percent")
        return fraction
    for key in ("occupancy_pct", "theoretical_occupancy_pct"):
        if key in raw:
            pct = _finite(raw[key], key)
            if pct > 100.0:
                raise AttestError(f"{key} must be in [0, 100]")
            return pct / 100.0
    nested = raw.get("occupancy")
    if isinstance(nested, dict):
        return _occupancy(nested)
    raise AttestError("occupancy is missing")


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AttestError(f"{name} must be a non-empty string")
    return value.strip()


def _one(raw: dict, isa: str) -> dict:
    if not isinstance(raw, dict):
        raise AttestError("kernel profile must be an object")
    name = raw.get("kernel") or raw.get("name") or raw.get("short_name")
    spill_bytes = raw.get("spill_bytes", raw.get("local_mem_bytes", raw.get("scratch_bytes", 0)))
    return {
        "kernel": _text(name, "kernel"),
        "isa": _text(raw.get("isa") or isa, "isa"),
        "occupancy": _occupancy(raw),
        "spill_bytes": _finite(spill_bytes, "spill_bytes"),
        "spill_loads": _finite(raw.get("spill_loads", 0), "spill_loads"),
        "spill_stores": _finite(raw.get("spill_stores", 0), "spill_stores"),
        "vgprs": _finite(raw.get("vgprs", raw.get("registers", 0)), "vgprs"),
        "sgprs": _finite(raw.get("sgprs", 0), "sgprs"),
        "scratch_bytes": _finite(raw.get("scratch_bytes", 0), "scratch_bytes"),
        "waves": _finite(raw.get("waves", raw.get("max_waves", 0)), "waves"),
    }


def kernels_from_document(doc: dict, only: str | None = None) -> list[dict]:
    if not isinstance(doc, dict):
        raise AttestError("profile must be a JSON object")
    isa = doc.get("isa") or doc.get("arch") or doc.get("chip") or ""
    rows = doc.get("kernels")
    if isinstance(rows, list):
        found = [_one({**row, "isa": row.get("isa") or isa} if isinstance(row, dict) else row, str(isa)) for row in rows]
    elif "kernel" in doc or "name" in doc:
        found = [_one(doc, str(isa))]
    else:
        raise AttestError("profile has no kernel name or kernels list")
    if only is not None:
        found = [row for row in found if row["kernel"] == only]
        if not found:
            raise AttestError(f"kernel {only!r} not in the profile")
    return found


def _prefixed(text: str) -> bytes:
    if not isinstance(text, str):  # in an attestation that was edited; a profile has its names checked before
        raise AttestError("kernel or isa name must be a string")
    blob = text.encode("utf-8")
    if len(blob) > 0xFFFF:
        raise AttestError("kernel or isa name is longer than 65535 bytes")
    return len(blob).to_bytes(2, "little") + blob


def canonical_body(rows: list[dict]) -> tuple[bytes, bytes]:
    floats = bytearray()
    body = bytearray(_DOMAIN)
    body += len(rows).to_bytes(4, "little")
    for row in rows:
        body += _prefixed(row["kernel"])
        body += _prefixed(row["isa"])
        for field in _FIELDS:
            try:
                packed = struct.pack("<d", row[field])
            except struct.error as exc:
                raise AttestError(f"{field} is not a packable float64") from exc
            floats += packed
            body += packed
    return bytes(body), bytes(floats)


def load_seed(path: Path) -> bytes:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("{"):
        doc = json.loads(text)
        text = str(doc.get("seed_hex", "")).strip()
    hex_text = "".join(text.split())
    try:
        seed = bytes.fromhex(hex_text)
    except ValueError as exc:
        raise AttestError("attest key must be 32-byte hex or JSON seed_hex") from exc
    if len(seed) != 32:
        raise AttestError("attest key must be 32 bytes")
    return seed


def attest(doc: dict, seed: bytes, only: str | None = None) -> dict:
    rows = kernels_from_document(doc, only)
    body, floats = canonical_body(rows)
    pub = public_key(seed)
    signature = sign(seed, body)
    return {
        "schema": SCHEMA,
        "kernels": rows,
        "float64_sha256": hashlib.sha256(_FLOAT_DOMAIN + floats).hexdigest(),
        "content_sha256": hashlib.sha256(body).hexdigest(),
        "public_key": pub.hex(),
        "signature": signature.hex(),
    }


def check(doc: dict) -> bool:
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return False
    try:
        rows = doc["kernels"]
        body, floats = canonical_body(rows)
        pub = bytes.fromhex(doc["public_key"])
        signature = bytes.fromhex(doc["signature"])
    except (KeyError, TypeError, ValueError, AttestError, struct.error):
        return False
    expected_float = hashlib.sha256(_FLOAT_DOMAIN + floats).hexdigest()
    expected_body = hashlib.sha256(body).hexdigest()
    if doc.get("float64_sha256") != expected_float or doc.get("content_sha256") != expected_body:
        return False
    return verify(pub, body, signature)


def attest_text(doc: dict) -> str:
    names = ", ".join(row["kernel"] for row in doc["kernels"])
    return (
        f"{doc['schema']}: {len(doc['kernels'])} kernel(s) ({names})\n"
        f"float64 {doc['float64_sha256']}\n"
        f"content {doc['content_sha256']}\n"
        f"public  {doc['public_key']}\n"
        f"sig     {doc['signature']}"
    )


def load_profile(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AttestError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(doc, dict):
        raise AttestError(f"{path}: profile must be a JSON object")
    return doc
