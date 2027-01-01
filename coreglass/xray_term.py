"""Terminal view of an xray report: aligned tables sized to the window. `xray.markdown` stays the full record."""

import textwrap

from . import xray

BLOCKS = " ▁▂▃▄▅▆▇█"
BAR = 12


def _clean(v):
    """Receipt text is untrusted: a kernel name must not carry escape codes into the terminal."""
    return "".join(c if c.isprintable() else "?" for c in str(v))


def _clip(text, n):
    """Cut the middle: kernel names and paths differ at the end."""
    tail = (n - 1) // 2
    return text if len(text) <= n else text[:n - 1 - tail] + "…" + text[len(text) - tail:]


def _num(v, unit=""):
    if v is None:
        return "–"
    return (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}") + unit


def _table(title, head, rows, top, width):
    """Aligned columns. The last one takes what is left of the width and clips; `top` caps the rows, and says so."""
    if not rows:
        return []
    cells = [[_clean(c) for c in row] for row in [head, *rows[:top]]]
    widths = [min(max(len(row[i]) for row in cells), width // 3) for i in range(len(head) - 1)]
    out = [title]
    for row in cells:
        line = "  ".join(_clip(c, w).ljust(w) for c, w in zip(row, widths))
        out.append(_clip(f"  {line}  {row[-1]}".rstrip(), width))
    if len(rows) > top:
        out.append(f"  +{len(rows) - top} more")
    return [*out, ""]


def _notes(title, notes, top, width):
    if not notes:
        return []
    out = [title]
    for note in notes[:top]:
        out += textwrap.wrap(_clean(note), width, initial_indent="  - ", subsequent_indent="    ")
    if len(notes) > top:
        out.append(f"  +{len(notes) - top} more")
    return [*out, ""]


def _waterfall(rows, top, width):
    """One block per receipt and track: each kernel's row shows how full every slice of the window was."""
    if not rows:
        missing = ("not captured: these receipts carry totals without start times. A metal-xray timeline, an "
                   "MLX_OMARCHY_GPU_PROFILE stream or a Chrome trace has them.")
        return _notes("KERNEL TIMELINE", [missing], 1, width)
    merge = 1 if width >= 80 else 2  # a narrow window shows half the slices
    name_w = width - xray.WATERFALL_BINS // merge - 21
    tracks, out = {}, []
    for r in rows:
        tracks.setdefault((r["src"], r["track"]), []).append(r)
    for (src, track), kernels in tracks.items():
        out.append(_clip(f"KERNEL TIMELINE  {_clean(track)}, {_num(kernels[0]['window_ms'], ' ms')} window, "
                         f"{_clean(src)}", width))
        for r in kernels[:top]:
            fill = [sum(r["bins"][i:i + merge]) / merge for i in range(0, len(r["bins"]), merge)]
            bar = "".join(BLOCKS[max(1, round(b * 8))] if b > 0 else " " for b in fill)
            out.append(f"  {_clip(_clean(r['name']), name_w).ljust(name_w)} |{bar}| {_num(r['busy_ms'], ' ms')}")
        if len(kernels) > top:
            out.append(f"  +{len(kernels) - top} more")
        out.append("")
    return out


def _bottlenecks(report, top, width):
    rows, layers = [], []
    for a in sorted(report["attribution"], key=lambda a: -(-1 if a.get("share") is None else a["share"])):
        if a.get("tool_kind") == "coreglass:apple-layers":
            # a dispatch has no share of a track: its comparison is the note, which the table cannot hold
            layers.append(f"{a['label']}: {_num(a['value'], ' us')}; {a['note']}")
            continue
        share = a.get("share")
        rows.append(("" if share is None else ("█" * round(share * BAR)).ljust(BAR, "·"),
                     "–" if share is None else f"{share * 100:.1f}%",
                     xray._fmt(a["value"], a["unit"]), a["component"], a["label"]))
    lines = _notes("APPLE SILICON DISPATCHES BY LAYER", layers, top, width)
    return lines + _table("BOTTLENECKS (share of each track)", ("share", "", "value", "where", "what"), rows, top, width)


def _headroom(report, top, width):
    rows = [(f"{h['factor']}x" if h.get("factor") else "–", xray._fmt(h["value"], h["unit"]),
             xray._fmt(h["ceiling"], h["unit"]) if h.get("ceiling") else "no ceiling", h["prov"], h["label"])
            for h in sorted(report["headroom"], key=lambda h: -(h.get("factor") or 0))]
    return _table("HEADROOM", ("factor", "achieved", "ceiling", "prov", "what"), rows, top, width)


def _per_dollar(report, top, width):
    tco = report.get("tco") or {}
    refs = tco.get("refs") or []
    rows = [(_num(r["tok_s"]), r["device"], _num(r["tokens_per_dollar"]),
             *(_num((r["vs"].get(ref) or {}).get("effective_cluster_cost_multiplier"), "x") for ref in refs), r["label"])
            for r in tco.get("rows") or []]
    return _table("PER DOLLAR (modeled)", ("tok/s", "device", "tokens/$", *(f"vs {r}" for r in refs), "what"),
                  rows, top, width)


def render(report, top=10, width=100):
    width = max(width, 60)
    lines = [_clip("coreglass x-ray: " + (_clean(", ".join(report["tools"])) or "no receipt recognized"), width)]
    lines += [_clip(f"device: {_clean(d)}", width) for d in report.get("devices", [])] + [""]
    lines += _bottlenecks(report, top, width)
    if report["timeline"]:
        lines += _waterfall(report.get("waterfall"), top, width)
    lines += _table("TRACKS", ("busy", "busy ms", "wall ms", "p99 us", "spans", "track"),
                    [(_num(t["busy_pct"], "%"), _num(t["busy_ms"]), _num(t["wall_ms"]), _num(t["p99_us"]),
                      _num(t["spans"]), t["track"] + (f" · {t['label']}" if t.get("label") else ""))
                     for t in report["timeline"]], top, width)
    lines += _headroom(report, top, width)
    bg = report.get("bounds_gate")
    if isinstance(bg, dict) and bg.get("anomalies"):
        lines += _table("PHYSICAL-BOUNDS GATE", ("kind", "ratio", "what"),
                        [(a["kind"], f"{a['ratio']:.4g}x" if isinstance(a.get("ratio"), (int, float)) else "–",
                          a["label"]) for a in bg["anomalies"]], top, width)
    lines += _per_dollar(report, top, width)
    lines += _table("COMPILE", ("target", "value", "what"),
                    [(c["target"], xray._compile_value(c), c["label"]) for c in report["compile"]], top, width)
    lines += _notes("CAVEATS", report["flags"], top, width)
    lines += _notes("SKIPPED", [f"{s['src']}: {s['error']}" for s in report["skipped"]], top, width)
    lines.append("Notes and sources for every row: add -o report.md")
    return "\n".join(lines) + "\n"
