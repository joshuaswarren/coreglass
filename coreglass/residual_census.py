"""Residual-write census (`coreglass xray --residual-census`, Workbook #210).

Counts, per transformer layer, the tensors that *write* the residual
stream — attention output projections, MLP/MoE down projections and
auxiliary (MTP/Engram) writers — plus the embedding writer and the LM head
reader. A pruned, merged or surgically edited checkpoint that lost a
residual writer (a `down_proj` deleted, a whole layer's `o_proj` renamed)
shows up as a `missing-*-writer` or `layer-gap` finding instead of a
mystery quality regression.

Writer classes (2-D output projections only):

- ``attn`` — `o_proj` / `out_proj` / `attn_output` / `.wo.weight` /
  `attn.wo` (also GDN `out_proj`);
- ``mlp`` — `down_proj` / `ffn_down` / `w2` / `fc2` outside the experts;
- ``moe`` — the same under `experts.` / `_exps` / shared-expert names;
- ``aux`` — `mtp` / `engram` writers.
- ``embed`` — the residual stream's initial writer;
  ``head`` — the final reader (counted, not a writer).

Layer index comes from the common segments `blk.N.`, `layers.N.`,
`layer.N.`, `blocks.N.` and `h.N.`. Schema ``coreglass/residual-census/v1``;
exit 1 on findings.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import weight_axes

AUDIT_SCHEMA = "coreglass/residual-census/v1"

_LAYER_RE = re.compile(r"(?:blk|layers?|blocks?|h)\.(\d+)\.")
_EXPERT_HINTS = ("experts.", "_exps", "shared_expert", "expert_")

_ATTN_SUFFIXES = ("o_proj", "out_proj", "attn_output", "attn.wo",
                  "self_attn.wo", ".wo.weight", "attention.wo")
_MLP_SUFFIXES = ("down_proj", "ffn_down", "w2.weight", ".w2", "fc2",
                 "mlp.down", "feed_forward.w2")
_EMBED_SEGS = ("token_embd", "embed_tokens", "wte", "word_embeddings")
_HEAD_SEGS = ("lm_head", "unembed")
_AUX_HINTS = ("mtp", "engram", "nextn", "drafter", "eagle", "medusa")


def _layer_of(name):
    m = _LAYER_RE.search(name.lower())
    return int(m.group(1)) if m else None


def _writer_class(name):
    lname = name.lower()
    segs = lname.split(".")
    if any(h in lname for h in _AUX_HINTS):
        return "aux"
    # segment-aware: "attn_output.weight" must not match the head's
    # "output.weight" segment pair
    if any(s in _HEAD_SEGS for s in segs) or \
            segs[-2:] == ["output", "weight"]:
        return "head"
    if any(s in _EMBED_SEGS for s in segs) or \
            lname.endswith("embed.weight"):
        return "embed"
    expert = any(h in lname for h in _EXPERT_HINTS)
    if any(lname.endswith(s) or s in lname for s in _MLP_SUFFIXES):
        return "moe" if expert else "mlp"
    if any(s in lname for s in _ATTN_SUFFIXES):
        return "attn"
    return None


def census(path):
    """`coreglass/residual-census/v1` for a GGUF or safetensors model."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"no such file or directory: {p}")
    if p.is_dir() or p.suffix.lower() == ".safetensors":
        gen = weight_axes._st_tensors(p)
    else:
        gen = weight_axes._gguf_tensors(p)
    layers, extras = {}, {"embed": 0, "head": 0, "no_layer": 0}
    for name, _label, _nbytes in gen:
        idx = _layer_of(name)
        cls = _writer_class(name)
        if idx is None:
            key = cls if cls in ("embed", "head", "aux") else "no_layer"
            extras[key] = extras.get(key, 0) + 1
            continue
        row = layers.setdefault(idx, {"attn": 0, "mlp": 0, "moe": 0,
                                      "aux": 0, "embed": 0, "head": 0,
                                      "other": 0})
        row[cls or "other"] += 1
    findings = []
    if layers:
        lo, hi = min(layers), max(layers)
        # scan from 0: a dropped leading layer is a gap too
        missing_idx = [i for i in range(hi + 1) if i not in layers]
        if missing_idx:
            findings.append({"kind": "layer-gap",
                             "missing": missing_idx[:16],
                             "detail": "layer indices absent in "
                                       f"0..{hi} (first present {lo})"})
        for i in sorted(layers):
            row = layers[i]
            if row["attn"] == 0:
                findings.append({"kind": "missing-attn-writer",
                                 "layer": i,
                                 "detail": "no attention output "
                                           "projection tensor"})
            if row["mlp"] == 0 and row["moe"] == 0:
                findings.append({"kind": "missing-mlp-writer",
                                 "layer": i,
                                 "detail": "no MLP/MoE down-projection "
                                           "tensor"})
    totals = {"attn": 0, "mlp": 0, "moe": 0, "aux": 0, "embed": 0,
              "head": 0, "other": 0}
    for row in layers.values():
        for k in totals:
            totals[k] += row[k]
    return {"schema": AUDIT_SCHEMA, "file": str(path),
            "layer_count": len(layers),
            "layers": {str(i): layers[i] for i in sorted(layers)},
            "writer_totals": totals, "extras": extras,
            "ok": not findings, "findings": findings}


def census_text(report):
    lines = [f"residual census: {report['file']} — "
             f"{report['layer_count']} layers"]
    t = report["writer_totals"]
    lines.append(f"  writers: attn={t['attn']} mlp={t['mlp']} "
                 f"moe={t['moe']} aux={t['aux']}")
    e = report["extras"]
    lines.append(f"  embed={e.get('embed', 0)} head={e.get('head', 0)} "
                 f"unlayered={e.get('no_layer', 0)}")
    for i, row in report["layers"].items():
        lines.append(f"  layer {i}: attn={row['attn']} mlp={row['mlp']} "
                     f"moe={row['moe']} aux={row['aux']}")
    if report["findings"]:
        lines.append(f"  FINDINGS: {len(report['findings'])}")
        for f in report["findings"][:15]:
            lines.append(f"    {f['kind']}: "
                         f"layer {f.get('layer', f.get('missing'))} — "
                         f"{f['detail']}")
    else:
        lines.append("  no findings")
    return "\n".join(lines)
