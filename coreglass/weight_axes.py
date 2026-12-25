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


def _f16(b, off):
    return struct.unpack_from("<e", b, off)[0]


def superblock_lint(path):
    """`coreglass/superblock-lint/v1` over a GGUF's IQ3_XXS/IQ4_XS data."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".gguf":
        raise ValueError(f"--superblock-lint needs a GGUF file: {p}")
    parts = [(file, model_stats.gguf_header(file)) for file in model_stats.gguf_files(p, model_stats.gguf_header(p)["metadata"])]
    findings, tensors = [], []
    for file, data_start, t in [(file, header["data_start"], t) for file, header in parts for t in header["tensors"]]:
        with file.open("rb") as fh:
            blk = _LINT_TYPES.get(t["type"])
            if blk is None:
                continue
            spec = model_stats.GGML_TYPES[t["type"]]
            elems = math.prod(t["dims"]) if t["dims"] else 1
            nblocks = elems // spec[1]
            nbytes = nblocks * spec[2]
            fh.seek(data_start + t["offset"])
            buf = fh.read(nbytes)
            if len(buf) != nbytes:
                raise ValueError(f"{t['name']}: short read "
                                 f"({len(buf)} of {nbytes} B)")
            bad = {"zero_d": [], "negative_d": [], "nonfinite_d": [],
                   "zero_sub_scales": []}
            for i in range(nblocks):
                base = i * spec[2]
                d = _f16(buf, base)
                if not math.isfinite(d):
                    bad["nonfinite_d"].append(i)
                elif d == 0:
                    bad["zero_d"].append(i)
                elif d < 0:
                    bad["negative_d"].append(i)
                if t["type"] == _IQ4_XS and d != 0:
                    (scales_h,) = struct.unpack_from("<H", buf, base + 2)
                    scales_l = buf[base + 4:base + 8]
                    # ggml iq4_xs: 8 sub-blocks, per-sub 6-bit scale
                    # ls_j = (scales_l[j/2] >> 4*(j%2)) & 0xF
                    #        | (((scales_h >> 2*j) & 3) << 4) — scales_h
                    # is 8x2 bits, one pair per sub-block; the effective
                    # multiplier is (ls - 32), so a zeroed sub-block is
                    # ls == 32, not zero bits.
                    ls = [((scales_l[j >> 1] >> (4 * (j & 1))) & 0xF)
                          | (((scales_h >> (2 * j)) & 3) << 4)
                          for j in range(8)]
                    if all(v == 32 for v in ls):
                        bad["zero_sub_scales"].append(i)
            entry = {"name": t["name"], "type": blk, "blocks": nblocks}
            listed = {k: v[:_MAX_LISTED] for k, v in bad.items() if v}
            entry["counts"] = {k: len(v) for k, v in bad.items() if v}
            entry["listed_blocks"] = listed
            tensors.append(entry)
            for kind, blocks in bad.items():
                if not blocks:
                    continue
                findings.append({"kind": f"superblock-{kind.replace('_', '-')}",
                                 "tensor": t["name"], "type": blk,
                                 "blocks": len(blocks),
                                 "block_indices": blocks[:_MAX_LISTED],
                                 "detail": {
                                     "zero_d": "f16 super-scale is zero: "
                                               "the 256-element block "
                                               "decodes to all-zero weights",
                                     "negative_d": "negative f16 super-scale",
                                     "nonfinite_d": "f16 super-scale is "
                                                    "inf/nan",
                                     "zero_sub_scales": "every per-32 "
                                                        "sub-block scale "
                                                        "decodes to the "
                                                        "zero multiplier "
                                                        "(ls==32) under a "
                                                        "non-zero super-scale",
                                 }[kind]})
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
