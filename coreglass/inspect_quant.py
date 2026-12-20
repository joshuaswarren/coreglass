"""Header-only quant inspector (`coreglass inspect-quant`).

Reads only a checkpoint's header — GGUF tensor infos or safetensors index
plus ``config.json`` — and flags quant layouts that cost quality or speed,
in well under a second. Three rules (Workbook #171c):

- ``crushed-bookend`` — the token embedding or LM head matrix below
  ``Q8_0`` (8 effective bits). Bookends are the most quality-sensitive
  tensors; running them at 2–6 bits while the body sits at 4–8 is a
  classic silent-quality regression.
- ``iq4xs-attention`` — any attention projection at ``IQ4_XS``. That type
  crashes the M6 Vulkan path; flagging it before a bench saves a session.
- ``bf16-lm-head`` — an ``F32``/``F16``/``BF16`` LM head on a checkpoint
  whose body is majority sub-8-bit. The head is streamed over the full
  vocab every decode token; keeping it wide while the body is quantized
  pays double the per-token traffic for nothing.

A tensor whose type cannot be priced lands in ``unmodeled`` instead of
being silently skipped.
"""

from __future__ import annotations

from pathlib import Path

from . import model_stats, weights_audit

SCHEMA = "coreglass/inspect-quant/v1"

BOOKEND_BITS = 8.0  # < Q8_0 effective bits is a crushed bookend
_QUANT_SHARE_FLOOR = 0.5  # bf16-lm-head fires only when the body is majority sub-8-bit
_WIDE_LM_DTYPES = frozenset({"F32", "F16", "BF16"})

# name suffixes that mark the two bookend tensors, per format
_EMBED_SUFFIXES = ("token_embd.weight",) + weights_audit.EMBED_SUFFIXES
_UNEMBED_SUFFIXES = ("output.weight",) + weights_audit.UNEMBED_SUFFIXES

# attention projections (GGUF blk.N.attn_* and HF self_attn.* / attn.*)
_ATTN_SUFFIXES = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "attn_qkv.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight",
    "o_proj.weight", "qkv_proj.weight", "query_key_value.weight",
)

_ST_BITS = {"F64": 64.0, "F32": 32.0, "F16": 16.0, "BF16": 16.0,
            "I64": 64.0, "U64": 64.0, "I32": 32.0, "U32": 32.0,
            "I16": 16.0, "U16": 16.0, "I8": 8.0, "U8": 8.0,
            "F8_E4M3": 8.0, "F8_E5M2": 8.0, "BOOL": 1.0}


def _bits(ggml_id):
    spec = model_stats.GGML_TYPES.get(ggml_id)
    return None if spec is None else spec[2] * 8.0 / spec[1]


def _tag(name):
    lname = name.lower()
    if any(lname.endswith(s) for s in _EMBED_SUFFIXES):
        return "embed"
    # attn_output.weight must land on attention, not on the output.weight bookend
    if any(lname.endswith(s) for s in _ATTN_SUFFIXES):
        return "attn"
    if any(lname.endswith(s) for s in _UNEMBED_SUFFIXES):
        return "unembed"
    return None


def _tensors(path):
    """Yield (name, type_label, effective_bits) per tensor, header-only."""
    path = Path(path)
    if path.suffix.lower() == ".gguf" or path.is_file():
        for t in model_stats.gguf_header(path)["tensors"]:
            spec = model_stats.GGML_TYPES.get(t["type"])
            yield t["name"], (spec[0] if spec else f"ggml:{t['type']}"), _bits(t["type"])
        return
    root = path if path.is_dir() else path.parent
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise model_stats.StatsError(f"{root}: no .safetensors shards or GGUF file to inspect")
    for shard in shards:
        index, *_ = weights_audit.safetensors_index(shard)
        for name, meta in index.items():
            yield name, meta["dtype"], _ST_BITS.get(meta["dtype"])


def inspect(path):
    """`coreglass/inspect-quant/v1` for one checkpoint."""
    path = Path(path)
    findings, unmodeled = [], []
    quant = total = 0
    unembed_wide = None
    for name, label, bits in _tensors(path):
        total += 1
        if bits is None:
            unmodeled.append(f"{name}: type {label} has no effective-bits entry")
            continue
        if bits < BOOKEND_BITS:
            quant += 1
        tag = _tag(name)
        if tag == "embed" and bits < BOOKEND_BITS:
            findings.append({"tensor": name, "rule": "crushed-bookend",
                             "detail": f"token embedding at {label} ({bits:.3g} bits < Q8_0)"})
        elif tag == "unembed":
            if bits < BOOKEND_BITS:
                findings.append({"tensor": name, "rule": "crushed-bookend",
                                 "detail": f"LM head at {label} ({bits:.3g} bits < Q8_0)"})
            elif label in _WIDE_LM_DTYPES:
                unembed_wide = (name, label, bits)
        if tag == "attn" and label == "IQ4_XS":
            findings.append({"tensor": name, "rule": "iq4xs-attention",
                             "detail": "IQ4_XS attention tensor crashes the M6 Vulkan path"})
    if unembed_wide is not None and quant / max(total, 1) >= _QUANT_SHARE_FLOOR:
        name, label, bits = unembed_wide
        findings.append({"tensor": name, "rule": "bf16-lm-head",
                         "detail": f"{label} LM head ({bits:.0f} bits) on a {quant / total:.0%} "
                                   "quantized checkpoint: full-vocab row streams double bytes per token"})
    return {"schema": SCHEMA, "file": str(path), "tensor_count": total,
            "quantized_share": quant / max(total, 1),
            "findings": findings, "unmodeled": unmodeled,
            "ok": not findings}
