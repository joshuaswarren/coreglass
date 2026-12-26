"""Per-rank compute/collective/host-stall timeline for multi-GPU and cluster traces.

`physical-bounds` judges one collective's observed duration against its byte floor; this
reads the per-rank trace behind it. Each rank lists its ordered spans — compute, collective,
host_stall, explicit idle — and every shared collective is decomposed across the member
ranks: when each rank arrived, how much of the window is rank arrival stagger, how much the
link's byte floor demands, and what is left to launch latency, protocol cost, and stalls
inside the collective window. That is the trace-vs-physical-bound split #342 asks for, at
rank resolution.

`analyze` returns the report (`--emit` feeds `coreglass xray`), `describe` prints it, and
`render_svg` draws the timeline: one row per rank, spans colored by class, and the arrival
spread of every shared collective banded across all rows so the straggler is visible.
"""

import html
import json
from pathlib import Path

from .physical_bounds import _compare, _count, _finite, _number

SCHEMA = "coreglass/rank-trace/v1"
REPORT_SCHEMA = "coreglass/rank-timeline-report/v1"
KINDS = ("compute", "collective", "host_stall", "idle")
_FILL = {"compute": "#3b82f6", "collective": "#a855f7", "host_stall": "#ef4444", "idle": "#6b7280"}


def _spans(rank_row, at):
    spans = rank_row.get("spans")
    if not isinstance(spans, list):
        raise ValueError(f"{at}.spans: expected an array")
    out, prev_end = [], 0.0
    for i, span in enumerate(spans):
        loc = f"{at}.spans[{i}]"
        if not isinstance(span, dict):
            raise ValueError(f"{loc}: expected an object")
        kind = span.get("kind")
        if kind not in KINDS:
            raise ValueError(f"{loc}.kind: expected one of {', '.join(KINDS)}")
        start = _number(span, "start_us", loc, zero=True)
        end = _number(span, "end_us", loc, zero=True)
        if not end > start:
            raise ValueError(f"{loc}: expected start_us before end_us")
        if _compare(start, prev_end) < 0:
            raise ValueError(f"{loc}: spans must be ordered and may not overlap")
        prev_end = end
        row = {"kind": kind, "start_us": start, "end_us": end}
        if kind == "collective":
            name = span.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{loc}.name: a collective span names the collective it joins")
            row["name"] = name
            if ("payload_bytes" in span) == ("wire_bytes_per_rank" in span):
                raise ValueError(f"{loc}: give exactly one of payload_bytes (ring all-reduce) or wire_bytes_per_rank")
            key = "payload_bytes" if "payload_bytes" in span else "wire_bytes_per_rank"
            row[key] = _count(span, key, loc)
        out.append(row)
    return out


def _parse(doc):
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} object")
    link = _number(doc, "link_bytes_per_s", "doc")
    label = doc.get("cluster", doc.get("title"))
    if label is not None and not isinstance(label, str):
        raise ValueError("cluster: expected a string label")
    ranks_in = doc.get("ranks")
    if not isinstance(ranks_in, list) or not ranks_in:
        raise ValueError("ranks: expected a nonempty array of traced ranks")
    seen, ranks = set(), []
    for i, entry in enumerate(ranks_in):
        at = f"ranks[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{at}: expected an object")
        rank = _count(entry, "rank", at, 0)
        if rank in seen:
            raise ValueError(f"{at}.rank: rank {rank} is traced twice")
        seen.add(rank)
        ranks.append({"rank": rank, "spans": _spans(entry, at)})
    if not any(row["spans"] for row in ranks):
        raise ValueError("ranks: no spans traced")
    return link, (label if isinstance(label, str) else ""), ranks


def _collectives(ranks, link):
    members = {}
    for row in ranks:
        for span in row["spans"]:
            if span["kind"] == "collective":
                members.setdefault(span["name"], []).append((row["rank"], span))
    out = []
    for name in sorted(members):
        legs = members[name]
        key = "payload_bytes" if "payload_bytes" in legs[0][1] else "wire_bytes_per_rank"
        seen = set()
        for rank, span in legs:
            if rank in seen or key not in span or span[key] != legs[0][1][key]:
                raise ValueError(f"collective {name!r}: every member must be a distinct rank carrying the same "
                                 f"{key}")
            seen.add(rank)
        n = len(legs)
        size = legs[0][1][key]
        traffic = size * (2 * (n - 1) / n) if key == "payload_bytes" else size
        traffic = _finite(traffic, f"collective {name!r} modeled per-rank transmit bytes", zero=n == 1)
        floor = _finite(traffic / link * 1e6, f"collective {name!r} byte floor (us)", zero=n == 1)
        arrivals = {rank: span["start_us"] for rank, span in legs}
        first, last = min(arrivals.values()), max(arrivals.values())
        spread = last - first
        end = max(span["end_us"] for _, span in legs)
        window = end - first
        residual = window - spread - floor
        straggler = max(arrivals, key=arrivals.get)
        if _compare(window, floor) < 0:
            status = "below-bound"
            note = "The traced window is faster than the byte floor; check bytes, bandwidth, and timestamp scope."
        elif spread >= floor and spread >= residual:
            status = "stagger-dominated"
            note = (f"Rank {straggler}'s late arrival alone covers at least the wire floor; the collective is "
                    f"rank-stagger bound, not link bound.")
        elif floor >= spread and floor >= residual:
            status = "wire-dominated"
            note = "The byte floor is the largest piece of the window; the link is the likely bound."
        else:
            status = "unattributed"
            note = ("Neither stagger nor the wire floor covers the window; check launch latency, protocol cost, "
                    "and host stalls inside the collective spans.")
        out.append({"name": name, "members": sorted(arrivals), key: size,
                    "traffic_model": "ring-all-reduce" if key == "payload_bytes" else "explicit-wire-bytes",
                    "tx_bytes_per_rank": traffic, "byte_floor_us": floor,
                    "arrivals_us": {str(rank): t for rank, t in sorted(arrivals.items())},
                    "first_arrival_us": first, "last_arrival_us": last, "arrival_spread_us": spread,
                    "window_us": window, "stagger_us": spread, "unattributed_us": residual,
                    "straggler_rank": straggler if spread > 0 else None, "status": status, "note": note})
    return out


def collective_bound_inputs(doc):
    """Project the shared trace windows into physical-bounds inputs."""
    link, _, ranks = _parse(doc)
    rows = []
    for item in _collectives(ranks, link):
        n = len(item["members"])
        if n < 2:
            continue
        key = "payload_bytes" if "payload_bytes" in item else "wire_bytes_per_rank"
        rows.append({"name": item["name"], "ranks": n, key: item[key], "link_bytes_per_s": link,
                     "observed_us": item["window_us"], "rank_arrival_spread_us": item["arrival_spread_us"]})
    return rows


def analyze(doc):
    """Decompose a per-rank trace into per-rank totals and per-collective windows."""
    link, label, ranks = _parse(doc)
    for row in ranks:
        totals = {kind: 0.0 for kind in KINDS}
        first, last, prev_end = None, 0.0, None
        for span in row["spans"]:
            totals[span["kind"]] += span["end_us"] - span["start_us"]
            if first is None:
                first = span["start_us"]
            if prev_end is not None:
                totals["idle"] += span["start_us"] - prev_end
            prev_end = span["end_us"]
            last = span["end_us"]
        row["totals_us"] = totals
        row["first_us"] = first if first is not None else 0.0
        row["last_us"] = last
    t0 = min((row["first_us"] for row in ranks if row["spans"]), default=0.0)
    t1 = max((row["last_us"] for row in ranks), default=0.0)
    collectives = _collectives(ranks, link)
    flagged = [c for c in collectives if c["status"] in ("below-bound", "stagger-dominated", "unattributed")]
    findings = [f"{c['name']}: {c['status']}" for c in flagged]
    return {"schema": REPORT_SCHEMA, "prov": "measured", "cluster": label or None,
            "link_bytes_per_s": link, "trace_span_us": [t0, t1],
            "ranks": [{"rank": row["rank"], "totals_us": row["totals_us"], "first_us": row["first_us"],
                       "last_us": row["last_us"], "spans": row["spans"]} for row in ranks],
            "collectives": collectives, "findings": findings, "ok": not findings}


def inspect(path):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")))


def describe(report):
    title = f"Rank timeline{': ' + report['cluster'] if report['cluster'] else ''} — "
    title += "no findings" if report["ok"] else f"{len(report['findings'])} finding(s)"
    lines = [title]
    for row in report["ranks"]:
        t = row["totals_us"]
        lines.append(f"rank {row['rank']}: compute {t['compute']:.6g} us, collective {t['collective']:.6g} us, "
                     f"host stall {t['host_stall']:.6g} us, idle {t['idle']:.6g} us "
                     f"over [{row['first_us']:.6g}, {row['last_us']:.6g}] us")
    for c in report["collectives"]:
        lines.append(f"{c['name']} ({len(c['members'])} ranks): window {c['window_us']:.6g} us = "
                     f"stagger {c['stagger_us']:.6g} + wire floor {c['byte_floor_us']:.6g} + "
                     f"unattributed {c['unattributed_us']:.6g} us [{c['status']}]. {c['note']}")
        if c["straggler_rank"] is not None:
            lines.append(f"  Last arrival: rank {c['straggler_rank']} at {c['last_arrival_us']:.6g} us "
                         f"(spread {c['arrival_spread_us']:.6g} us)")
    return "\n".join(lines)


def render_svg(report):
    """One row per rank, spans colored by class; shared collectives band their arrival spread."""
    t0, t1 = report["trace_span_us"]
    span = t1 - t0
    width, label_w, top, row_h, gap, bottom = 1200, 96, 40, 18, 6, 44
    plot_w = width - label_w - 20
    plot_h = len(report["ranks"]) * (row_h + gap) - gap
    height = top + plot_h + bottom
    x = lambda t: label_w + (t - t0) / span * plot_w  # noqa: E731
    esc = html.escape
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'font-family="ui-monospace,monospace" font-size="11">',
             f'<rect width="{width}" height="{height}" fill="#0b1020"/>',
             f'<text x="{label_w}" y="16" fill="#e5e7eb">'
             f'{esc(report["cluster"] or "rank timeline")} — {span:.6g} us across '
             f'{len(report["ranks"])} rank(s)</text>']
    for c in report["collectives"]:
        if c["arrival_spread_us"] > 0:
            bx, bw = x(c["first_arrival_us"]), x(c["last_arrival_us"]) - x(c["first_arrival_us"])
            parts.append(f'<rect x="{bx:.3f}" y="{top - 6}" width="{bw:.3f}" height="{plot_h + 8}" '
                         f'fill="#f59e0b" opacity="0.18"><title>{esc(c["name"])} arrival spread '
                         f'{c["arrival_spread_us"]:.6g} us</title></rect>')
            parts.append(f'<line x1="{x(c["last_arrival_us"]):.3f}" y1="{top - 6}" '
                         f'x2="{x(c["last_arrival_us"]):.3f}" y2="{top + plot_h + 2}" '
                         f'stroke="#f59e0b" stroke-dasharray="3,3"/>')
    for i, row in enumerate(report["ranks"]):
        y = top + i * (row_h + gap)
        parts.append(f'<text x="8" y="{y + 13}" fill="#cbd5e1">rank {row["rank"]}</text>'
                     f'<rect x="{label_w}" y="{y}" width="{plot_w}" height="{row_h}" '
                     f'fill="#111827" stroke="#1f2937" stroke-width="0.5"/>')
        for s in row["spans"]:
            sx, sw = x(s["start_us"]), max(1.0, x(s["end_us"]) - x(s["start_us"]))
            label = f'{s["kind"]}{" " + s["name"] if s["kind"] == "collective" else ""} ' \
                    f'[{s["start_us"]:.6g}, {s["end_us"]:.6g}] us'
            parts.append(f'<rect x="{sx:.3f}" y="{y + 1}" width="{sw:.3f}" height="{row_h - 2}" '
                         f'fill="{_FILL[s["kind"]]}" rx="2"><title>{esc(label)}</title></rect>')
    for i in range(5):
        t = t0 + span * i / 4
        parts.append(f'<text x="{x(t):.3f}" y="{top - 8}" fill="#64748b" '
                     f'text-anchor="middle">{t:.6g} us</text>')
    lx = label_w
    for kind in KINDS:
        parts.append(f'<rect x="{lx}" y="{height - 24}" width="10" height="10" fill="{_FILL[kind]}"/>'
                     f'<text x="{lx + 14}" y="{height - 15}" fill="#cbd5e1">{kind.replace("_", " ")}</text>')
        lx += 14 + 9 * len(kind) + 28
    parts.append(f'<rect x="{lx}" y="{height - 24}" width="10" height="10" fill="#f59e0b" opacity="0.35"/>'
                 f'<text x="{lx + 14}" y="{height - 15}" fill="#cbd5e1">arrival spread</text>')
    return "".join(parts) + "</svg>"
