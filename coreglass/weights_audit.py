"""Zero-GPU weight provenance + control-boundary audit (`coreglass xray --audit-weights`).

Clean-room implementation: standard library only, no third-party code.

Two independent checks over a HuggingFace-style model directory:

1. Provenance. SHA-256 every weight artifact (``*.safetensors`` shards,
   ``*.bin`` / ``*.ckpt`` / ``*.pt`` / ``*.pth`` / ``*.gguf`` blobs and the
   safetensors index JSON). Git-LFS pointer files are honored honestly: a
   pointer records its expected ``oid sha256`` and is flagged as a pointer —
   its payload hash can never "pass" as the real weights. The manifest can be
   emitted (``coreglass/weights-manifest/v1``) or diffed against a baseline
   directory or a previously saved manifest.

2. Control boundary. The input embedding (W_E) and output unembedding (W_U)
   matrices are the model's boundary with the token space — the classic place
   a poisoned, mis-merged or corrupted row hides. Per-row L2 norms of each
   matrix, and per-row cosines between W_E and W_U sibling rows (when both
   exist with the same shape), are scored against the matrix-wide
   distribution with a median/MAD robust z-score. Rows at |z| >= threshold
   (default 6) are reported by vocab row index (== token id). An additional
   absolute-cosine flag catches sibling rows that are suspiciously aligned
   (|cos| >= 0.5) even when the whole distribution is degenerate.

Safetensors are parsed directly: an 8-byte little-endian JSON header length,
a JSON tensor index {name: {dtype, shape, data_offsets}}, then raw data.
Supported dtypes: F16, BF16, F32, F64. Anything else refuses honestly.
Rows are streamed in multi-MiB blocks, so the audit works on multi-GB
shards without loading the matrix — no GPU and no large allocation needed.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from operator import mul
from pathlib import Path

MANIFEST_SCHEMA = "coreglass/weights-manifest/v1"
AUDIT_SCHEMA = "coreglass/weights-audit/v1"

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".gguf")
LFS_PREFIX = b"version https://git-lfs"

# W_E (input embedding) and W_U (unembedding / output head) tensor-name
# suffixes across HF safetensors layouts (llama, gpt2, qwen, mistral, mpt).
EMBED_SUFFIXES = (
    "embed_tokens.weight", "wte.weight", "tok_embeddings.weight",
    "word_embeddings.weight", "embed_in.weight", "shared.weight",
    "embedding.weight",
)
UNEMBED_SUFFIXES = (
    "lm_head.weight", "embed_out.weight", "unembedding.weight",
    "output.weight",
)

_DTYPES = {
    # dtype -> (struct code, bytes per element, needs expansion to float?)
    "F64": ("d", 8),
    "F32": ("f", 4),
    "F16": ("e", 2),
    "BF16": ("H", 2),  # unpacked as u16, then shifted into fp32
    "F8_E4M3": None,
    "F8_E5M2": None,
    "I64": ("q", 8),
    "U64": ("Q", 8),
    "I32": ("i", 4),
    "U32": ("I", 4),
    "I16": ("h", 2),
    "U16": ("H", 2),
    "I8": ("b", 1),
    "U8": ("B", 1),
    "BOOL": ("?", 1),
}


class AuditError(Exception):
    """An honest refusal: the audit cannot answer for this input."""


# ---------------------------------------------------------------------------
# Provenance: SHA-256 digests, git-LFS pointers, manifests, diffs
# ---------------------------------------------------------------------------

def sha256_of(path):
    """SHA-256 of a file's bytes, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lfs_oid(path):
    """Expected sha256 when ``path`` is a git-LFS pointer file, else None."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(512)
    except OSError:
        return None
    if not head.startswith(LFS_PREFIX):
        return None
    for line in head.splitlines():
        if line.startswith(b"oid sha256:"):
            try:
                return line.split(b":", 1)[1].decode("ascii").strip()
            except (IndexError, UnicodeDecodeError):
                return None
    return None


def scan_weights(root):
    """Weight artifacts under ``root``: {relpath, bytes, sha256, lfs}.

    A git-LFS pointer file contributes ``lfs_oid`` (the payload's expected
    digest) and gets no sha256 of its own — the pointer is a stub, not weights.
    """
    root = Path(root)
    entries = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.suffix.lower() not in WEIGHT_SUFFIXES and \
                path.name != "model.safetensors.index.json":
            continue
        rel = str(path.relative_to(root))
        size = path.stat().st_size
        oid = lfs_oid(path)
        entry = {"path": rel, "bytes": size}
        if oid is not None:
            entry["lfs_oid"] = oid
            entry["sha256"] = None
        else:
            entry["sha256"] = sha256_of(path)
        entries.append(entry)
    return entries


def manifest(root):
    """`coreglass/weights-manifest/v1` for the weight files under ``root``."""
    entries = scan_weights(root)
    return {"schema": MANIFEST_SCHEMA, "root": str(Path(root)),
            "files": entries,
            "total_bytes": sum(e["bytes"] for e in entries)}


def _digest_of(entry):
    """The digest a manifest entry proves: LFS oid for pointers, sha256 else."""
    return entry.get("sha256") or entry.get("lfs_oid")


def provenance_diff(root, baseline):
    """Diff ``root``'s weight artifacts against a baseline.

    ``baseline`` may be a directory (its live manifest is computed) or a saved
    ``coreglass/weights-manifest/v1`` JSON file. Each path lands in
    identical / changed / added / removed / lfs-pointer.
    """
    baseline = Path(baseline)
    if baseline.is_dir():
        base_entries = scan_weights(baseline)
    else:
        try:
            doc = json.loads(baseline.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditError(f"baseline manifest unreadable: {baseline}: {exc}") from exc
        if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
            raise AuditError(f"baseline is not a {MANIFEST_SCHEMA} manifest: {baseline}")
        base_entries = doc.get("files") or []
    cur = {e["path"]: e for e in scan_weights(root)}
    old = {e["path"]: e for e in base_entries if isinstance(e, dict) and e.get("path")}
    rows = []
    for path in sorted(set(cur) | set(old)):
        now, was = cur.get(path), old.get(path)
        if now is None:
            rows.append({"path": path, "status": "removed",
                         "baseline_bytes": was.get("bytes")})
            continue
        row = {"path": path, "bytes": now["bytes"]}
        if now.get("lfs_oid"):
            row["status"] = "lfs-pointer"
            row["lfs_oid"] = now["lfs_oid"]
        elif was is None:
            row["status"] = "added"
            row["sha256"] = now["sha256"]
        elif _digest_of(was) != now["sha256"]:
            row["status"] = "changed"
            row["sha256"] = now["sha256"]
            row["baseline_sha256"] = _digest_of(was)
        else:
            row["status"] = "identical"
            row["sha256"] = now["sha256"]
        rows.append(row)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return rows, counts


# ---------------------------------------------------------------------------
# Safetensors: header index + row streaming
# ---------------------------------------------------------------------------

def safetensors_index(path):
    """Tensor index of one safetensors file: {name: {dtype, shape, offsets}}.

    Returns (index, header_bytes, data_start) — data_start is the file offset
    of byte 0 of the data region.
    """
    path = Path(path)
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise AuditError(f"{path.name}: too short for a safetensors header")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen <= 0 or hlen > path.stat().st_size:
            raise AuditError(f"{path.name}: bad safetensors header length {hlen}")
        try:
            header = json.loads(fh.read(hlen))
        except json.JSONDecodeError as exc:
            raise AuditError(f"{path.name}: unparseable safetensors header: {exc}") from exc
    index = {}
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in _DTYPES or not isinstance(shape, list) or \
                not (isinstance(offsets, list) and len(offsets) == 2):
            continue
        index[name] = {"dtype": dtype, "shape": shape, "offsets": offsets}
    return index, hlen, 8 + hlen


def _row_values(fh, data_start, meta, row_index):
    """Decode row ``row_index`` of a 2-D tensor to a tuple of floats."""
    dtype = meta["dtype"]
    spec = _DTYPES.get(dtype)
    if spec is None:
        raise AuditError(f"unsupported safetensors dtype {dtype!r}")
    code, size = spec
    hidden = meta["shape"][1]
    begin, _ = meta["offsets"]
    fh.seek(data_start + begin + row_index * hidden * size)
    buf = fh.read(hidden * size)
    if len(buf) != hidden * size:
        raise AuditError(f"short read at row {row_index}")
    if dtype == "BF16":
        # bf16 is the top half of fp32: rebuild the fp32 row byte-wise.
        fbuf = bytearray(hidden * 4)
        fbuf[2::4] = buf[0::2]
        fbuf[3::4] = buf[1::2]
        return struct.unpack(f"<{hidden}f", fbuf)
    return struct.unpack(f"<{hidden}{code}", buf)


_ROW_BLOCK = 1 << 22  # bytes of tensor payload read per stream step


def _bf16_view(raw, hidden):
    """float32 view of one bf16 row (bf16 is the top half of fp32)."""
    fbuf = bytearray(hidden * 4)
    fbuf[2::4] = raw[0::2]
    fbuf[3::4] = raw[1::2]
    return memoryview(fbuf).cast("f")


def _bf16_values(raw, hidden):
    """Portable bf16 expansion for big-endian hosts, where the memoryview
    fast path would read the little-endian bytes in the wrong order."""
    words = struct.unpack(f"<{hidden}H", raw)
    return tuple(struct.unpack("<f", struct.pack("<I", w << 16))[0]
                 for w in words)


def _row_stream(fh, data_start, meta):
    """Yield every row of a 2-D tensor as a sequence of floats.

    Reads the tensor region in ``_ROW_BLOCK`` chunks instead of one
    seek+read per row. On little-endian hosts F32/F64 rows are zero-copy
    memoryview slices of the block (and bf16 rows a zero-copy view of the
    byte-expanded row); other dtypes fall back to per-row struct.unpack.
    """
    dtype = meta["dtype"]
    spec = _DTYPES.get(dtype)
    if spec is None:
        raise AuditError(f"unsupported safetensors dtype {dtype!r}")
    code, size = spec
    vocab, hidden = meta["shape"]
    row_bytes = hidden * size
    if row_bytes == 0:
        for _ in range(vocab):
            yield ()
        return
    begin = data_start + meta["offsets"][0]
    native = sys.byteorder == "little" and dtype in ("F32", "F64")
    bf16 = dtype == "BF16"
    per = max(1, _ROW_BLOCK // row_bytes)
    fmt = f"<{hidden}{code}"
    for base in range(0, vocab, per):
        n = min(per, vocab - base)
        fh.seek(begin + base * row_bytes)
        buf = fh.read(n * row_bytes)
        if len(buf) != n * row_bytes:
            raise AuditError(
                f"short read at row {base + len(buf) // row_bytes}")
        if native:
            flat = memoryview(buf).cast(code)
            for i in range(n):
                yield flat[i * hidden:(i + 1) * hidden]
        else:
            for i in range(n):
                raw = buf[i * row_bytes:(i + 1) * row_bytes]
                if bf16:
                    yield (_bf16_view(raw, hidden)
                           if sys.byteorder == "little"
                           else _bf16_values(raw, hidden))
                else:
                    yield struct.unpack(fmt, raw)


def _find_tensors(root):
    """Locate W_E / W_U tensors across a directory's safetensors shards."""
    root = Path(root)
    embed, unembed = None, None
    files = sorted(root.glob("*.safetensors"))
    if not files:
        # a nested HF snapshot layout (blobs live under snapshots/<rev>/)
        files = sorted(p for p in root.rglob("*.safetensors") if p.is_file())
    for path in files:
        try:
            index, _hlen, data_start = safetensors_index(path)
        except AuditError:
            continue
        for name, meta in index.items():
            if len(meta["shape"]) != 2:
                continue
            low = name.lower()
            if embed is None and any(low.endswith(s) for s in EMBED_SUFFIXES):
                embed = (path, name, meta, data_start)
            elif unembed is None and any(low.endswith(s) for s in UNEMBED_SUFFIXES):
                unembed = (path, name, meta, data_start)
    return embed, unembed


def _row_stats(path, name, meta, data_start):
    """Per-row L2 norms of a 2-D tensor, streamed."""
    spec = _DTYPES[meta["dtype"]]
    if spec is None:
        raise AuditError(f"{name}: unsupported dtype {meta['dtype']}")
    zeros = (0.0,) * meta["shape"][1]
    with open(path, "rb") as fh:
        return [math.dist(row, zeros)
                for row in _row_stream(fh, data_start, meta)]


def _row_cosines(a, b, norms_a=None, norms_b=None):
    """cos(a_i, b_i) for equal-shaped row tensors (paths, names, metas, starts).

    ``norms_a``/``norms_b`` are the matching ``_row_stats`` results when the
    caller already computed them; otherwise each row's norm is computed here.
    """
    (pa, na, ma, sa), (pb, nb, mb, sb) = a, b
    zeros = (0.0,) * ma["shape"][1]
    out = []
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        rows_a = _row_stream(fa, sa, ma)
        rows_b = _row_stream(fb, sb, mb)
        for i, (ra, rb) in enumerate(zip(rows_a, rows_b)):
            dot = sum(map(mul, tuple(ra), tuple(rb)))
            na_ = norms_a[i] if norms_a is not None else math.dist(ra, zeros)
            nb_ = norms_b[i] if norms_b is not None else math.dist(rb, zeros)
            out.append(dot / (na_ * nb_) if na_ > 0 and nb_ > 0 else None)
    return out


def _median(values):
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        return None
    mid = n // 2
    return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2.0


def _robust_outliers(values, z_min):
    """Rows whose median/MAD robust z-score reaches ``z_min``.

    Returns (median, mad, [{index, value, z}]). MAD==0 yields z=inf for any
    deviation — a degenerate matrix reports every deviant row.
    """
    finite = [(i, v) for i, v in enumerate(values) if v is not None and math.isfinite(v)]
    med = _median([v for _, v in finite])
    if med is None:
        return None, None, []
    mad = _median([abs(v - med) for _, v in finite])
    rows = []
    for i, v in finite:
        if mad and mad > 0:
            z = 0.6745 * (v - med) / mad
        else:
            z = 0.0 if v == med else math.copysign(math.inf, v - med)
        if abs(z) >= z_min:
            rows.append({"index": i, "value": v, "z": z})
    rows.sort(key=lambda r: -abs(r["z"]))
    return med, mad, rows


def boundary_audit(root, z_min=6.0, cos_abs=0.5, cos_z=6.0):
    """The W_E/W_U sibling audit: row-norm outliers + sibling-cosine outliers."""
    embed, unembed = _find_tensors(root)
    out = {"embedding": None, "unembedding": None, "flagged": []}
    matrices = {}
    for label, found in (("embedding", embed), ("unembedding", unembed)):
        if not found:
            out[label] = {"present": False}
            continue
        path, name, meta, data_start = found
        entry = {"present": True, "tensor": name, "file": str(Path(path).name),
                 "dtype": meta["dtype"], "shape": meta["shape"]}
        norms = _row_stats(path, name, meta, data_start)
        med, mad, rows = _robust_outliers(norms, z_min)
        entry.update({"row_norm_median": med, "row_norm_mad": mad,
                      "norm_outliers": rows})
        out[label] = entry
        matrices[label] = (path, name, meta, data_start, norms)
        for r in rows:
            out["flagged"].append({"matrix": label, "kind": "row-norm", **r})
    if embed and unembed:
        (pa, na, ma, sa), (pb, nb, mb, sb) = embed, unembed
        if ma["shape"] == mb["shape"]:
            cosines = _row_cosines((pa, na, ma, sa), (pb, nb, mb, sb),
                                   matrices["embedding"][4],
                                   matrices["unembedding"][4])
            vals = [c for c in cosines if c is not None]
            med, mad, rows = _robust_outliers(cosines, cos_z)
            out["sibling_cosine"] = {"median": med, "mad": mad,
                                     "abs_flag": cos_abs,
                                     "outliers": rows,
                                     "abs_flagged": [{"index": i, "value": c}
                                                     for i, c in enumerate(cosines)
                                                     if c is not None and abs(c) >= cos_abs]}
            for r in rows:
                out["flagged"].append({"matrix": "sibling", "kind": "cosine", **r})
            for r in out["sibling_cosine"]["abs_flagged"]:
                out["flagged"].append({"matrix": "sibling", "kind": "cosine-abs", "z": None, **r})
        else:
            out["sibling_cosine"] = {"skipped": f"shape mismatch {ma['shape']} vs {mb['shape']}"}
    elif unembed is None and embed:
        out["sibling_cosine"] = {"skipped": "no unembedding tensor (tied or absent)"}
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def audit(root, baseline=None, z_min=6.0, cos_abs=0.5, cos_z=6.0):
    """Full `coreglass/weights-audit/v1` report for a model directory."""
    root = Path(root)
    if not root.is_dir():
        raise AuditError(f"no such model directory: {root}")
    weights = manifest(root)
    report = {"schema": AUDIT_SCHEMA, "root": str(root),
              "weights": {"files": weights["files"], "total_bytes": weights["total_bytes"]},
              "boundary": boundary_audit(root, z_min=z_min, cos_abs=cos_abs, cos_z=cos_z)}
    if baseline is not None:
        rows, counts = provenance_diff(root, baseline)
        report["provenance"] = {"baseline": str(baseline), "files": rows,
                                "counts": counts}
    return report


def audit_text(report):
    """Concise text summary of a weights-audit report."""
    lines = [f"weights audit: {report['root']}"]
    w = report["weights"]
    n_ptr = sum(1 for f in w["files"] if f.get("lfs_oid"))
    lines.append(f"  {len(w['files'])} weight file(s), {w['total_bytes']} bytes"
                 + (f" — {n_ptr} git-LFS pointer(s), payload absent" if n_ptr else ""))
    if "provenance" in report:
        c = report["provenance"]["counts"]
        lines.append("  provenance vs baseline: " +
                     ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
        for row in report["provenance"]["files"]:
            if row["status"] != "identical":
                lines.append(f"    {row['status']}: {row['path']}")
    b = report["boundary"]
    for label in ("embedding", "unembedding"):
        e = b.get(label) or {}
        if not e.get("present"):
            lines.append(f"  {label}: absent")
            continue
        lines.append(f"  {label}: {e['tensor']} {e['shape']} {e['dtype']} "
                     f"({e['file']}); {len(e['norm_outliers'])} row-norm outlier(s)")
    sc = b.get("sibling_cosine") or {}
    if "median" in sc and sc["median"] is None:
        lines.append("  sibling cosine: not measured, no row has a norm above zero in both matrices")
    elif "median" in sc:
        lines.append(f"  sibling cosine: median {sc['median']:.4f}, "
                     f"{len(sc['outliers'])} z-outlier(s), "
                     f"{len(sc['abs_flagged'])} |cos|>={sc['abs_flag']} row(s)")
    elif "skipped" in sc:
        lines.append(f"  sibling cosine: skipped — {sc['skipped']}")
    if b["flagged"]:
        lines.append(f"  FLAGGED rows: {len(b['flagged'])}")
        for r in b["flagged"][:25]:
            z = f"{r['z']:+.1f}" if r.get("z") is not None and math.isfinite(r["z"]) else "inf"
            lines.append(f"    {r['matrix']} {r['kind']} row {r['index']}: "
                         f"value {r['value']:.6g} (z {z})")
    return "\n".join(lines)
