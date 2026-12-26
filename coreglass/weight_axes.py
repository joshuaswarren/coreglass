"""3-axis weight accounting + superblock quality lint (Workbook #209).

``coreglass xray --weight-axes PATH`` partitions a checkpoint's weight
bytes into three axes and reports each axis's share:

- ``trunk`` — the main transformer stack;
- ``mtp`` — multi-token-prediction / speculative head tensors
  (``mtp.*``, ``nextn*``, ``draft*``, ``eagle*``, ``medusa*``);
- ``engram_aux`` — Engram and auxiliary memory modules (``engram*``,
  ``*.aux.*``).

A soup/merge that accidentally keeps — or silently drops — an MTP or
Engram arm shows up immediately in the axis shares instead of in a
perplexity diff days later.

``coreglass xray --superblock-lint FILE.gguf`` is a data-level quality
lint over the two superblock quant types (``IQ3_XXS`` 98 B/256 and
``IQ4_XS`` 136 B/256 — layouts match ggml ``block_iq3_xxs`` /
``block_iq4_xs``, both ``ggml_half d`` first). Per superblock the f16
super-scale ``d`` must be finite, non-negative and non-zero (a zero or
degenerate ``d`` collapses every weight in the 256-element block); for
``IQ4_XS`` the per-32 sub-block scales (``scales_h`` + ``scales_l``, the
ggml ``ls`` 6-bit values whose effective multiplier is ``ls - 32``) must
not all decode to the zero multiplier ``ls == 32`` while ``d`` is
non-zero, which silently flattens the block to a constant.

Schemas ``coreglass/weight-axes/v1`` and ``coreglass/superblock-lint/v1``.
The axes report is informational (``ok`` is true unless a tensor cannot be
priced); the lint exits 1 on findings.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

from . import float_audit, model_stats

AXES_SCHEMA = "coreglass/weight-axes/v1"
LINT_SCHEMA = "coreglass/superblock-lint/v1"

_MTP_TOKENS = frozenset(
    {"mtp", "nextn", "draft", "drafter", "eagle", "medusa"})
_ENGRAM_TOKENS = frozenset({"engram", "aux"})
_TOKEN_SPLIT = re.compile(r"[._/\-]")


def _axis(name):
    toks = {t for t in _TOKEN_SPLIT.split(name.lower()) if t}
    if toks & _MTP_TOKENS:
        return "mtp"
    if toks & _ENGRAM_TOKENS or "engram" in name.lower():
        return "engram_aux"
    return "trunk"


def _header_tensors(header):
    """(name, type_label, bytes) for each tensor of a parsed GGUF header, priced from ggml specs."""
    for t in header["tensors"]:
        elems = math.prod(t["dims"]) if t["dims"] else 1
        spec = model_stats.GGML_TYPES.get(t["type"])
        if spec is None:
            yield t["name"], f"ggml:{t['type']}", None
            continue
        yield t["name"], spec[0], math.ceil(elems / spec[1]) * spec[2]


def _gguf_tensors(path):
    """(name, type_label, bytes) for each tensor of a GGUF file."""
    yield from _header_tensors(model_stats.gguf_parts(path))


def _st_tensors(path):
    """(name, type_label, bytes) for each safetensors tensor."""
    p = Path(path)
    shards = sorted(p.glob("*.safetensors")) if p.is_dir() else [p]
    for shard in shards:
        _, meta = float_audit.safetensors_header(shard)
        for name, t in meta.items():
            begin, end = t["data_offsets"]
            yield name, t["dtype"], end - begin


def axes(path):
    """`coreglass/weight-axes/v1` — trunk vs MTP vs Engram/aux bytes."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"no such file or directory: {p}")
    if p.is_dir() or p.suffix.lower() == ".safetensors":
        gen = _st_tensors(p)
    else:
        gen = _gguf_tensors(p)
    acc = {a: {"bytes": 0, "tensors": 0, "names": []}
           for a in ("trunk", "mtp", "engram_aux")}
    unpriced, total = [], 0
    for name, label, nbytes in gen:
        ax = _axis(name)
        total += 1
        if nbytes is None:
            unpriced.append(f"{name}: type {label} cannot be priced")
        else:
            acc[ax]["bytes"] += nbytes
        acc[ax]["tensors"] += 1
        if len(acc[ax]["names"]) < 8:
            acc[ax]["names"].append(name)
    total_bytes = sum(a["bytes"] for a in acc.values())
    for a in acc.values():
        a["share"] = a["bytes"] / total_bytes if total_bytes else 0.0
    return {"schema": AXES_SCHEMA, "file": str(path), "tensor_count": total,
            "total_bytes": total_bytes, "axes": acc,
            "unpriced": unpriced, "findings": [], "ok": not unpriced}


# ------------------------------------------------------------------ superblock lint

_QK = 256
_IQ3_XXS = 18   # ggml id: (block elems, block bytes) = (256, 98)
_IQ4_XS = 23    # (256, 136)
_LINT_TYPES = {_IQ3_XXS: "IQ3_XXS", _IQ4_XS: "IQ4_XS"}
_MAX_LISTED = 8
_CHUNK_BLOCKS = 32768
# In IQ4_XS every per-32 sub-block has ls == 32 (zero multiplier) iff
# scales_h == 0xAAAA (little-endian b"\xaa\xaa") and scales_l == b"\x00\x00\x00\x00".
_IQ4_ZERO_SUB = b"\xaa\xaa\x00\x00\x00\x00"
# Classify IEEE-754 binary16 high byte:
#   0 = guaranteed positive finite (0x01..0x7B)
#   1 = hi == 0x00 (+0.0 iff lo == 0, else positive subnormal)
#   2 = nonfinite (exp == 31: 0x7C..0x7F, 0xFC..0xFF)
#   3 = guaranteed negative finite (0x81..0xFB)
#   4 = hi == 0x80 (-0.0 iff lo == 0, else negative subnormal)
_HI_CLASS = bytes(
    2 if (b & 0x7C) == 0x7C else
    1 if b == 0x00 else
    4 if b == 0x80 else
    3 if b >= 0x81 else
    0
    for b in range(256)
)
_LINT_DETAILS = {
    "zero_d": "f16 super-scale is zero: the 256-element block decodes to all-zero weights",
    "negative_d": "negative f16 super-scale",
    "nonfinite_d": "f16 super-scale is inf/nan",
    "zero_sub_scales": "every per-32 sub-block scale decodes to the zero multiplier "
                       "(ls==32) under a non-zero super-scale",
}


def _f16(b, off):
    return struct.unpack_from("<e", b, off)[0]


def _collect_cls_indices(cls, target, base_block, need):
    out = []
    pos = 0
    while len(out) < need:
        idx = cls.find(target, pos)
        if idx == -1:
            break
        out.append(base_block + idx)
        pos = idx + 1
    return out


def _scan_superblock_chunk(chunk, stride, is_iq4_xs, base_block, counts, listed):
    hi = chunk[1::stride]
    cls = hi.translate(_HI_CLASS)
    nb = len(cls)

    if cls.count(0) != nb:
        n_nf = cls.count(2)
        if n_nf:
            counts["nonfinite_d"] += n_nf
            need = _MAX_LISTED - len(listed["nonfinite_d"])
            if need > 0:
                listed["nonfinite_d"].extend(_collect_cls_indices(cls, 2, base_block, need))

        n_00 = cls.count(1)
        n_80 = cls.count(4)
        n_neg_hi = cls.count(3)

        if not n_00 and not n_80:
            if n_neg_hi:
                counts["negative_d"] += n_neg_hi
                need = _MAX_LISTED - len(listed["negative_d"])
                if need > 0:
                    listed["negative_d"].extend(_collect_cls_indices(cls, 3, base_block, need))
        else:
            lo = chunk[0::stride]
            zero_cands = []
            neg_sub_cands = []
            need_zero = _MAX_LISTED - len(listed["zero_d"])
            need_neg = _MAX_LISTED - len(listed["negative_d"])

            if n_00 + n_80 == nb and lo.count(0) == nb:
                counts["zero_d"] += nb
                if need_zero > 0:
                    zero_cands.extend(range(base_block, base_block + min(nb, need_zero)))
            else:
                if n_00:
                    if lo.count(0) == nb:
                        counts["zero_d"] += n_00
                        if need_zero > 0:
                            zero_cands.extend(_collect_cls_indices(cls, 1, base_block, need_zero))
                    else:
                        pos = cls.find(1)
                        while pos != -1:
                            if lo[pos] == 0:
                                counts["zero_d"] += 1
                                if len(zero_cands) < need_zero:
                                    zero_cands.append(base_block + pos)
                            pos = cls.find(1, pos + 1)
                if n_80:
                    neg_zero_cands = []
                    pos = cls.find(4)
                    while pos != -1:
                        if lo[pos] == 0:
                            counts["zero_d"] += 1
                            if len(neg_zero_cands) < need_zero:
                                neg_zero_cands.append(base_block + pos)
                        else:
                            counts["negative_d"] += 1
                            if len(neg_sub_cands) < need_neg:
                                neg_sub_cands.append(base_block + pos)
                        pos = cls.find(4, pos + 1)
                    zero_cands.extend(neg_zero_cands)

            if need_zero > 0 and zero_cands:
                zero_cands.sort()
                listed["zero_d"].extend(zero_cands[:need_zero])

            if n_neg_hi or neg_sub_cands:
                counts["negative_d"] += n_neg_hi
                if need_neg > 0:
                    cands = _collect_cls_indices(cls, 3, base_block, need_neg) if n_neg_hi else []
                    if neg_sub_cands:
                        cands.extend(neg_sub_cands)
                        cands.sort()
                    listed["negative_d"].extend(cands[:need_neg])

    if is_iq4_xs:
        sh0 = chunk[2::stride]
        pos = sh0.find(0xAA)
        while pos != -1:
            base = pos * stride
            if chunk[base + 2:base + 8] == _IQ4_ZERO_SUB:
                if chunk[base] != 0 or (chunk[base + 1] & 0x7F) != 0:
                    counts["zero_sub_scales"] += 1
                    if len(listed["zero_sub_scales"]) < _MAX_LISTED:
                        listed["zero_sub_scales"].append(base_block + pos)
            pos = sh0.find(0xAA, pos + 1)


def superblock_lint(path):
    """`coreglass/superblock-lint/v1` over a GGUF's IQ3_XXS/IQ4_XS data."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".gguf":
        raise ValueError(f"--superblock-lint needs a GGUF file: {p}")
    first_header = model_stats.gguf_header(p)
    files = model_stats.gguf_files(p, first_header["metadata"])
    parts = [(file, first_header if file == p else model_stats.gguf_header(file)) for file in files]
    findings, tensors = [], []
    for file, header in parts:
        data_start = header["data_start"]
        lintable = [t for t in header["tensors"] if t["type"] in _LINT_TYPES]
        if not lintable:
            continue
        with file.open("rb") as fh:
            for t in lintable:
                tid = t["type"]
                blk = _LINT_TYPES[tid]
                spec = model_stats.GGML_TYPES[tid]
                stride = spec[2]
                is_iq4_xs = tid == _IQ4_XS
                elems = math.prod(t["dims"]) if t["dims"] else 1
                nblocks = elems // spec[1]
                nbytes = nblocks * stride
                fh.seek(data_start + t["offset"])
                counts = {"zero_d": 0, "negative_d": 0, "nonfinite_d": 0,
                          "zero_sub_scales": 0}
                listed = {"zero_d": [], "negative_d": [], "nonfinite_d": [],
                          "zero_sub_scales": []}
                read_bytes = 0
                base_block = 0
                while base_block < nblocks:
                    take = min(_CHUNK_BLOCKS, nblocks - base_block)
                    want = take * stride
                    chunk = fh.read(want)
                    read_bytes += len(chunk)
                    if len(chunk) != want:
                        raise ValueError(f"{t['name']}: short read "
                                         f"({read_bytes} of {nbytes} B)")
                    _scan_superblock_chunk(chunk, stride, is_iq4_xs, base_block, counts, listed)
                    base_block += take
                entry = {"name": t["name"], "type": blk, "blocks": nblocks}
                entry["counts"] = {k: v for k, v in counts.items() if v}
                entry["listed_blocks"] = {k: v for k, v in listed.items() if v}
                tensors.append(entry)
                for kind in ("zero_d", "negative_d", "nonfinite_d", "zero_sub_scales"):
                    count = counts[kind]
                    if not count:
                        continue
                    findings.append({"kind": f"superblock-{kind.replace('_', '-')}",
                                     "tensor": t["name"], "type": blk,
                                     "blocks": count,
                                     "block_indices": listed[kind],
                                     "detail": _LINT_DETAILS[kind]})
    return {"schema": LINT_SCHEMA, "file": str(path),
            "linted_tensors": len(tensors), "tensors": tensors,
            "ok": not findings, "findings": findings}


def axes_text(report):
    lines = [f"weight axes: {report['file']} — "
             f"{report['tensor_count']} tensors, "
             f"{report['total_bytes']} B"]
    for name in ("trunk", "mtp", "engram_aux"):
        a = report["axes"][name]
        lines.append(f"  {name}: {a['bytes']} B "
                     f"({a['share']:.1%}), {a['tensors']} tensors")
        for n in a["names"][:4]:
            lines.append(f"    e.g. {n}")
    if report["unpriced"]:
        lines.append(f"  unpriced: {len(report['unpriced'])}")
    return "\n".join(lines)


def lint_text(report):
    lines = [f"superblock lint: {report['file']} — "
             f"{report['linted_tensors']} IQ3_XXS/IQ4_XS tensors"]
    for t in report["tensors"]:
        if t["counts"]:
            lines.append(f"  {t['name']} [{t['type']}]: "
                         f"{t['counts']} of {t['blocks']} blocks")
    if report["findings"]:
        lines.append(f"  FINDINGS: {len(report['findings'])}")
        for f in report["findings"][:15]:
            lines.append(f"    {f['tensor']}: {f['kind']} "
                         f"x{f['blocks']} — {f['detail']}")
    else:
        lines.append("  no findings")
    return "\n".join(lines)
