"""Header-only GGUF health checks (Workbook #176 / @Dlife2026).

Three offline checks before a bench or serve:

1. **qat-metadata** — ``general.file_type`` / ``general.name`` vs the tensor-type
   histogram; Q4_K grid shape sanity; naive QAT→Q4_K re-quant traps (stale labels).
2. **rmsnorm-canary** — Muse-Glimmer-1.5 ``bf16(w+1)`` vs ``fp32(w+1)`` sandwich-norm
   path reproduces a forward-KL above the documented ~0.0037 nats catch (fixture).
3. **nvfp4-embed-scale** — NVFP4/MXFP4 ``token_embd`` must ship a global-scale
   companion tensor or metadata entry.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from . import gate
from .model_stats import GGML_TYPES

SCHEMA = "coreglass/gguf-inspect/v1"
MUSE_KL_FLOOR = 0.0035  # Muse-Glimmer-1.5 documented bf16(w+1) catch (~0.0037 nats)
MUSE_KL_CEILING = 0.0050
_CANARY_FIXTURE = Path(__file__).with_name("fixtures") / "muse_glimmer_rmsnorm_canary.json"

# llama.h LLAMA_FTYPE_* -> (label, ggml types llama-quant.cpp gives the weight matrices). F32 is always
# allowed. None: the label is real, but the mix is the exporter's choice.
_FTYPES = {
    0: ("ALL_F32", {0}), 1: ("MOSTLY_F16", {1, 30}), 2: ("MOSTLY_Q4_0", {2, 3, 14}),
    3: ("MOSTLY_Q4_1", {3, 14}), 7: ("MOSTLY_Q8_0", {8}), 8: ("MOSTLY_Q5_0", {6, 7, 14}),
    9: ("MOSTLY_Q5_1", {7, 14}), 10: ("MOSTLY_Q2_K", {10, 11, 12, 13, 14}),
    11: ("MOSTLY_Q3_K_S", {11, 13, 14}), 12: ("MOSTLY_Q3_K_M", {11, 12, 13, 14}),
    13: ("MOSTLY_Q3_K_L", {11, 12, 13, 14}), 14: ("MOSTLY_Q4_K_S", {12, 13, 14}),
    15: ("MOSTLY_Q4_K_M", {12, 13, 14}), 16: ("MOSTLY_Q5_K_S", {13, 14}),
    17: ("MOSTLY_Q5_K_M", {13, 14}), 18: ("MOSTLY_Q6_K", {14}),
    19: ("MOSTLY_IQ2_XXS", {10, 12, 13, 16}), 20: ("MOSTLY_IQ2_XS", {10, 12, 13, 17}),
    21: ("MOSTLY_Q2_K_S", {10, 12, 13, 14}), 22: ("MOSTLY_IQ3_XS", {12, 13, 14, 18, 21}),
    23: ("MOSTLY_IQ3_XXS", {11, 12, 13, 18, 21, 22}), 24: ("MOSTLY_IQ1_S", {10, 12, 13, 16, 19}),
    25: ("MOSTLY_IQ4_NL", {13, 14, 20}), 26: ("MOSTLY_IQ3_S", {12, 13, 14, 21}),
    27: ("MOSTLY_IQ3_M", {12, 13, 14, 21}), 28: ("MOSTLY_IQ2_S", {12, 13, 21, 22}),
    29: ("MOSTLY_IQ2_M", {12, 13, 21, 22}), 30: ("MOSTLY_IQ4_XS", {13, 14, 23}),
    31: ("MOSTLY_IQ1_M", {10, 12, 13, 16, 29}), 32: ("MOSTLY_BF16", {1, 30}),
    36: ("MOSTLY_TQ1_0", {12, 14, 34}), 37: ("MOSTLY_TQ2_0", {12, 14, 35}),
    38: ("MOSTLY_MXFP4_MOE", {8, 39}), 39: ("MOSTLY_NVFP4", None), 40: ("MOSTLY_Q1_0", None),
    41: ("MOSTLY_Q2_0", None), 42: ("MOSTLY_F8_E4M3", None), 143: ("MOSTLY_PTQ1_0", None),
}

_NVFP4_TYPES = {39, 40}
_EMBED_NAMES = ("token_embd.weight",)
_SCALE_HINTS = ("global_scale", "scale", "nvfp4", "mxfp4")


class InspectError(Exception):
    pass


_GGUF_SCALAR = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
                5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1), 10: ("<Q", 8), 11: ("<q", 8),
                12: ("<d", 8)}
_MAX_METADATA_ARRAY = 1 << 20


def _read_exact(fh, n, path, size):
    if n < 0 or n > size - fh.tell():
        raise InspectError(f"{path.name}: declared field length {n} past end of file")
    data = fh.read(n)
    if len(data) != n:
        raise InspectError(f"{path.name}: truncated GGUF header")
    return data


def _string_io(fh, path, size):
    (n,) = struct.unpack("<Q", _read_exact(fh, 8, path, size))
    return _read_exact(fh, n, path, size).decode("utf-8", "replace")


def _gguf_value_io(fh, path, kind, size):
    if kind == 8:
        return _string_io(fh, path, size)
    if kind == 9:
        elem, count = struct.unpack("<IQ", _read_exact(fh, 12, path, size))
        if count > _MAX_METADATA_ARRAY:
            raise InspectError(f"GGUF metadata array over {_MAX_METADATA_ARRAY} elements")
        return [_gguf_value_io(fh, path, elem, size) for _ in range(count)]
    spec = _GGUF_SCALAR.get(kind)
    if spec is None:
        raise InspectError(f"unknown GGUF metadata type {kind}")
    raw = _read_exact(fh, spec[1], path, size)
    (v,) = struct.unpack(spec[0], raw)
    return v == 1 if kind == 7 else v


def gguf_header(path):
    """Parse GGUF metadata + tensor-info by streaming (no fixed read cap)."""
    path = Path(path)
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            if _read_exact(fh, 4, path, size) != b"GGUF":
                raise InspectError(f"{path.name}: not a GGUF file")
            version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20, path, size))
            if version not in (2, 3):
                raise InspectError(f"{path.name}: unsupported GGUF version {version}")
            metadata = {}
            for _ in range(n_kv):
                key = _string_io(fh, path, size)
                (kind,) = struct.unpack("<I", _read_exact(fh, 4, path, size))
                metadata[key] = _gguf_value_io(fh, path, kind, size)
            tensors = []
            for _ in range(n_tensors):
                name = _string_io(fh, path, size)
                (n_dims,) = struct.unpack("<I", _read_exact(fh, 4, path, size))
                dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims, path, size)))
                (type_id,) = struct.unpack("<I", _read_exact(fh, 4, path, size))
                _read_exact(fh, 8, path, size)  # tensor data offset; payload never read
                tensors.append({"name": name, "dims": dims, "type": type_id})
    except (struct.error, RecursionError) as exc:
        raise InspectError(f"{path.name}: malformed GGUF header") from exc
    return {"version": version, "metadata": metadata, "tensors": tensors}


def _bf16_bits(x):
    bits = struct.unpack(">I", struct.pack(">f", float(x)))[0]
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


def _bf16_to_f32(b16):
    return struct.unpack(">f", struct.pack(">I", b16 << 16))[0]


def _muse_norm_weight_one(w):
    return _bf16_to_f32(_bf16_bits(w + 1.0))


def _fp32_norm_weight_one(w):
    return w + 1.0


def _rmsnorm_row(x, weight, eps):
    var = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + eps)
    return [v * inv * w for v, w in zip(x, weight)]


def _logits_from_hidden(y, proj):
    return [sum(a * b for a, b in zip(row, y)) for row in proj]


def rmsnorm_canary_muse():
    """Synthetic Muse-Glimmer-1.5 sandwich-norm KL (no GGUF read)."""
    if not _CANARY_FIXTURE.is_file():
        raise InspectError(f"missing fixture {_CANARY_FIXTURE}")
    spec = json.loads(_CANARY_FIXTURE.read_text(encoding="utf-8"))
    top_k = spec.get("top_k", 20)
    if "reference_logits" in spec and "candidate_logits" in spec:
        ref, cand = spec["reference_logits"], spec["candidate_logits"]
    else:
        x, w, proj = spec["x"], spec["w"], spec["proj"]
        eps = spec.get("eps", 1e-6)
        y_fp32 = _rmsnorm_row(x, [_fp32_norm_weight_one(v) for v in w], eps)
        y_bf16 = _rmsnorm_row(x, [_muse_norm_weight_one(v) for v in w], eps)
        ref = _logits_from_hidden(y_fp32, proj)
        cand = _logits_from_hidden(y_bf16, proj)
    kl = max(gate._forward_kl(cand, ref, top_k), gate._forward_kl(ref, cand, top_k))
    ok = MUSE_KL_FLOOR <= kl <= MUSE_KL_CEILING
    return {"rule": "rmsnorm-canary", "kl_nats": kl, "floor": MUSE_KL_FLOOR,
            "ceiling": MUSE_KL_CEILING, "ok": ok,
            "detail": f"Muse-Glimmer bf16(w+1) vs fp32(w+1) forward-KL {kl:.4g} nats "
                      f"(catch band {MUSE_KL_FLOOR}–{MUSE_KL_CEILING})"}


def _qat_metadata(header):
    findings = []
    md = header["metadata"]
    tensors = header["tensors"]
    ftype = md.get("general.file_type")
    name = str(md.get("general.name") or "")
    arch = str(md.get("general.architecture") or "")
    labels = {}
    q4k = 0
    total = len(tensors)
    for t in tensors:
        spec = GGML_TYPES.get(t["type"])
        lab = spec[0] if spec else f"ggml:{t['type']}"
        labels[lab] = labels.get(lab, 0) + 1
        if t["type"] == 12:
            q4k += 1
            dims = t["dims"]
            if len(dims) in (2, 3) and dims[0] % 256:
                findings.append({"rule": "qat-grid",
                                 "tensor": t["name"],
                                 "detail": f"Q4_K block axis ne0={dims[0]} not divisible by 256"})
            elif len(dims) not in (2, 3):  # 3 is a stack of experts (ffn_*_exps)
                findings.append({"rule": "qat-grid", "tensor": t["name"],
                                 "detail": f"Q4_K tensor rank {len(dims)}, expected 2 or 3"})
    if isinstance(ftype, int):
        label, allowed = _FTYPES.get(ftype, (None, None))
        if label is None:
            findings.append({"rule": "metadata-mismatch", "detail": f"unknown general.file_type {ftype}"})
        elif allowed is not None:
            weights = [t for t in tensors if len(t["dims"]) > 1]  # every file_type leaves vectors in F32
            off = sum(1 for t in weights if t["type"] not in allowed | {0})
            if weights and off / len(weights) > 0.15:
                findings.append({"rule": "metadata-mismatch",
                                 "detail": f"general.file_type {ftype} ({label}) but "
                                           f"{off}/{len(weights)} tensors use other ggml types"})
    low_name = name.lower()
    dominant = max(labels, key=lambda k: labels[k]) if labels else ""
    if (("bf16" in low_name or "f16" in low_name or "fp32" in low_name)
            and dominant and not dominant.startswith("F") and q4k > total // 2):
        findings.append({"rule": "metadata-mismatch",
                         "detail": f"stale general.name {name!r} vs mostly {dominant} weights"})
    if (("q4_k" in low_name or "q4k" in low_name)
            and isinstance(ftype, int) and ftype in (0, 1) and q4k > total // 2):
        findings.append({"rule": "metadata-mismatch",
                         "detail": f"name claims K-quant but general.file_type is {ftype}"})
    body_q4k = q4k and q4k >= max(1, total // 3)
    qatish = any(k in low_name for k in ("qat", "int4", "glimmer", "muse"))
    qatish = qatish or "muse" in arch.lower() or "glimmer" in arch.lower()
    if (body_q4k and qatish
            and not md.get("general.quantization_version")
            and not md.get("quantize.imatrix.file")):
        findings.append({"rule": "qat-requant-trap",
                         "detail": f"QAT/muse-style name/arch with {q4k}/{total} Q4_K tensors and no "
                                   "quantization_version/imatrix metadata (naive QAT→Q4_K re-quant)"})
    return findings


def _nvfp4_embed_scale(header):
    findings = []
    md = header["metadata"]
    names = {t["name"] for t in header["tensors"]}
    for t in header["tensors"]:
        if t["name"] not in _EMBED_NAMES and not t["name"].endswith("token_embd.weight"):
            continue
        if t["type"] not in _NVFP4_TYPES:
            continue
        has_scale = any(
            n != t["name"] and "token_embd" in n and any(h in n.lower() for h in _SCALE_HINTS)
            for n in names
        )
        has_scale = has_scale or any(
            "token_embd" in k.lower() and "scale" in k.lower()
            for k in md
        )
        if not has_scale:
            findings.append({"rule": "nvfp4-embed-scale", "tensor": t["name"],
                             "detail": "NVFP4/MXFP4 token_embd without global-scale tensor/metadata"})
    return findings


def inspect(path=None):
    """Run all checks. ``path`` optional GGUF for header rules; canary always runs."""
    findings = []
    canary = rmsnorm_canary_muse()
    if not canary["ok"]:
        findings.append({**canary, "tensor": None})
    header_bits = None
    if path is not None:
        header = gguf_header(path)
        header_bits = {"file": str(path), "tensors": len(header["tensors"]),
                       "metadata_keys": len(header["metadata"])}
        number, count = (header["metadata"].get(f"split.{k}") for k in ("no", "count"))
        if type(number) is int and type(count) is int and count > 1:
            header_bits["part"] = [number + 1, count]
        findings.extend(_qat_metadata(header))
        findings.extend(_nvfp4_embed_scale(header))
    return {"schema": SCHEMA, "file": str(path) if path else None, "header": header_bits,
            "rmsnorm_canary": canary, "findings": findings,
            "ok": not findings}
