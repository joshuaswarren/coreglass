"""Renders an xray report as markdown, or as the `coreglass/v1` bundle that `coreglass build` reads."""

import re

from coreglass import tco
from coreglass.xray_common import _g

BUNDLE_SCHEMA = "coreglass/v1"


def _fmt(v, unit):
    if v is None:
        return "–"
    if isinstance(v, float):
        v = round(v, 3)
    return f"{v} {unit}".strip()


def _compile_value(row):
    value, unit = row["value"], row["unit"]
    if row.get("tool") == "litertlm":
        if unit in ("%", "x"):
            return f"{value:.4g}{unit}"
        if unit == "bytes":
            for power, suffix in ((30, "GiB"), (20, "MiB"), (10, "KiB")):
                if value >= 1 << power:
                    return f"{value / (1 << power):.4g} {suffix}"
    return _fmt(value, unit)


def _cell(v):
    return str(v).replace("|", "\\|") if v is not None else ""


def markdown(report, title="xray"):
    lines = [f"# Coreglass x-ray: {title}", ""]
    if report["tools"]:
        lines.append("Tools: " + ", ".join(report["tools"]))
        lines.append("")
    if report["flags"]:
        lines.append("## Compiler pressure / caveats")
        lines += [f"- {f}" for f in report["flags"]]
        lines.append("")
    bg = report.get("bounds_gate")
    if isinstance(bg, dict) and bg.get("anomalies"):
        lines.append("## Physical-bounds anomaly gate")
        lines.append("| kind | ratio | label | detail | src |")
        lines.append("|---|---|---|---|---|")
        for a in bg["anomalies"]:
            ratio = f"{a['ratio']:.4g}x" if isinstance(a.get("ratio"), (int, float)) else "–"
            lines.append(f"| {_cell(a['kind'])} | {ratio} | {_cell(a['label'])} | "
                         f"{_cell(a['detail'])} | `{a['src']}` |")
        lines.append("")
    if report["headroom"]:
        lines.append("## Roofline headroom (largest factor first)")
        lines.append("| factor | achieved | ceiling | headroom | label | prov | src |")
        lines.append("|---|---|---|---|---|---|---|")
        rows = [h for h in report["headroom"] if h.get("factor")]
        for h in sorted(rows, key=lambda h: -(h["factor"] or 0)):
            lines.append(f"| {h['factor']}x | {_fmt(h['value'], h['unit'])} | "
                         f"{_fmt(h['ceiling'], h['unit'])} | {h.get('headroom_pct', '–')}% | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        noceil = [h for h in report["headroom"] if not h.get("ceiling")]
        for h in noceil:
            lines.append(f"| – | {_fmt(h['value'], h['unit'])} | no ceiling | – | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        # ceiling exists but value is 0 (or non-finite factor): show the ceiling honestly
        zerof = [h for h in report["headroom"]
                 if h.get("ceiling") and not h.get("factor")]
        for h in zerof:
            lines.append(f"| – | {_fmt(h['value'], h['unit'])} | "
                         f"{_fmt(h['ceiling'], h['unit'])} | {h.get('headroom_pct', '–')}% | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        lines.append("")
    if report["attribution"]:
        lines.append("## Bottleneck attribution")
        lines.append("| share | value | component | label | note | src |")
        lines.append("|---|---|---|---|---|---|")
        for a in sorted(report["attribution"],
                        key=lambda a: -(a.get("share") if a.get("share") is not None else -1)):
            share = f"{_g(a['share'] * 100, '.1f')}%" if a.get("share") is not None else "–"
            note = _cell(a.get("note"))
            lines.append(f"| {share} | {_fmt(a['value'], a['unit'])} | {_cell(a['component'])} | "
                         f"{_cell(a['label'])} | {note} | `{a['src']}` |")
        lines.append("")
    tco_block = report.get("tco")
    if isinstance(tco_block, dict) and tco_block.get("rows"):
        refs = list(tco_block.get("refs") or [])
        lines.append("## Throughput per dollar (modeled)")
        lines.append("tok/s is measured; $/hr, tokens/$ and the multipliers are modeled against "
                     + ", ".join(refs) + " at the same tok/s, so a multiplier is a cost-per-hour ratio.")
        lines.append("| tok/s | device | $/hr | tokens/$ | " + " | ".join(f"vs {r}" for r in refs)
                     + " | label | src |")
        lines.append("|" + "---|" * (6 + len(refs)))
        for r in tco_block["rows"]:
            vs = r.get("vs") or {}
            mults = []
            for ref in refs:
                m = (vs.get(ref) or {}).get("effective_cluster_cost_multiplier")
                mults.append(f"x{_g(m)}" if isinstance(m, (int, float)) and not isinstance(m, bool) else "–")
            tpd = r.get("tokens_per_dollar")
            tpd_s = _g(tpd, ",.0f") if isinstance(tpd, (int, float)) and not isinstance(tpd, bool) else "–"
            lines.append(f"| {_fmt(r.get('tok_s'), 'tok/s')} | {_cell(r.get('device'))} | "
                         f"${r.get('cost_per_hour_usd')}/hr | {tpd_s} | " + " | ".join(mults) +
                         f" | {_cell(r.get('label'))} | `{r.get('src')}` |")
        lines.append("")
        if note := tco.price_note(r.get("device") for r in tco_block["rows"]):
            lines += [note, ""]
    if report["timeline"]:
        show = lambda v, unit="": "–" if v is None else _g(v) + unit
        lines.append("## Timeline")
        lines.append("| track | spans | busy | wall | busy share | median | p99 | tool | src |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for t in report["timeline"]:
            track = t["track"] + (f" · {_cell(t['label'])}" if t.get("label") else "")
            lines.append(f"| {_cell(track)} | {t['spans']} | {show(t['busy_ms'], ' ms')} | "
                         f"{show(t['wall_ms'], ' ms')} | {show(t['busy_pct'], '%')} | {show(t['median_us'], ' us')} | "
                         f"{show(t['p99_us'], ' us')} | {t['tool']} | `{t['src']}` |")
        lines.append("")
    if report["compile"]:
        lines.append("## Compile statistics")
        lines.append("| target | value | label | note | tool | src |")
        lines.append("|---|---|---|---|---|---|")
        for c in report["compile"]:
            lines.append(f"| {c['target']} | {_compile_value(c)} | {_cell(c['label'])} | "
                         f"{_cell(c.get('note'))} | {c['tool']} | `{c['src']}` |")
        lines.append("")
    if report["skipped"]:
        lines.append("## Skipped")
        lines += [f"- `{s['src']}`: {s['error']}" for s in report["skipped"]]
        lines.append("")
    lines.append("prov: measured = parsed counter; modeled = derived by a stated rule. "
                 "No stand-in values: a missing ceiling renders as 'no ceiling'.")
    return "\n".join(lines) + "\n"


def to_bundle(report):
    """Emit a coreglass/v1 bundle so `coreglass build` can render xray headroom
    as findings. Attribution rows without a ceiling stay report-only."""
    metrics = []
    for i, h in enumerate(report["headroom"]):
        if not h.get("ceiling"):
            continue
        metrics.append({"id": f"xray.{i}.{re.sub(r'[^a-z0-9]+', '.', h['label'].lower()).strip('.')}",
                        "component": h.get("component", "gpu"), "label": h["label"],
                        "value": h["value"], "ceiling": h["ceiling"], "unit": h["unit"],
                        "prov": h["prov"], "src": h["src"]})
    return {"schema": BUNDLE_SCHEMA,
            "title": "x-ray receipts",
            "host": {},
            "metrics": metrics,
            "sources": sorted(set(report["sources"])),
            "not_captured": ["per-kernel attribution detail (see `coreglass xray` markdown)"]}
