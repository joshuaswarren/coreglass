"""Before/after comparison of two xray reports (`coreglass/xray-diff/v1`), its CI gates and markdown."""

import math
from collections import Counter

from coreglass import kernel_counters, metal_counters, tco
from coreglass.xray_build import _tok_s_rate
from coreglass.xray_common import _finite, _fnum, _g
from coreglass.xray_metal import (
    CODE_SIZE_CLIFF_FLOOR_BYTES, CODE_SIZE_CLIFF_RATIO, CODE_SIZE_LABEL, PSO_THREADS_LABEL, SPILL_LABEL, TG_LABELS,
    _metal_alarm, _metal_byte_count, _metal_shape_row, _tg_residency_tier,
)
from coreglass.xray_render import _cell, _fmt

DIFF_SCHEMA = "coreglass/xray-diff/v1"

# Time-ish units where an increase is a regression; rate units where an
# increase is an improvement. Anything else gets the neutral "changed".
_TIME_DIFF_UNITS = {"ns", "us", "ms", "s", "gpu-ms", "cpu-ms",
                    "ms/call", "us/call", "ns/call", "ms/token", "us/token"}


def _is_time_unit(unit):
    u = str(unit or "").lower()
    return u in _TIME_DIFF_UNITS or u.endswith("-ms") or u.startswith(("ms/", "us/", "ns/", "s/"))


def _is_rate_unit(unit):
    u = str(unit or "").lower()
    return u.endswith("/s") or u in {"tok/s", "gb/s", "mb/s", "gflops", "tops"}


def _diff_direction(unit, delta, monotonic=False, counter=None):
    # Phase durations measure latency, unlike hardware utilization or event counts.
    phase_time = counter in ("ttft_ms", "prefill_ms") or (
        isinstance(counter, str) and counter.startswith("vk_") and counter.endswith("_ms"))
    if monotonic or (counter is not None and not phase_time):
        # A since-boot counter only grows, so "up" is not a regression; the
        # delta is informational (see _att monotonic). A metal counter row is
        # diagnostic too: metal_counters.compare decides better/worse, so an
        # L1 bandwidth drop is a workload change, not a rate regression, and
        # never trips --ci-gate.
        return "changed"
    if _is_time_unit(unit):
        return "regression" if delta > 0 else "improvement"
    if _is_rate_unit(unit):
        return "improvement" if delta > 0 else "regression"
    return "changed"


def _range_direction(before, after, direction):
    """`direction` of two rows, unless one is a range that explains the change: its low end also moves when a receipt
    tells more or less about the shape. Ranges of one relative width know the same, so their low ends compare."""
    if "at_most" not in before and "at_most" not in after:
        return direction
    (b, b_hi), (a, a_hi) = ((r["value"], r.get("at_most", r["value"])) for r in (before, after))
    alike = abs(b_hi * a - a_hi * b) <= 0.002 * abs(b * a)
    return direction if alike or a > b_hi or a_hi < b else "changed"


def _diff_key(row, label=None):
    # The unit is part of the key: a row can show registers in one run and spills in the
    # next, and the difference of the two is not a number of anything.
    kernel = row.get("kernel") if _metal_shape_row(row) else None
    return (str(row.get("component")), str(label or row.get("label")),
            str(row.get("tool_kind") or row.get("tool")), str(row.get("unit")),
            kernel if isinstance(kernel, str) and kernel.strip() else None)


def _diff_groups(before, after):
    """The rows of both reports by match key. `pair_as` names a row without the numbers in its label. It counts when each
    side has it once: two files can hold a shader of one name, and their sum is no shader."""
    sides = [report.get("attribution", []) for report in (before, after)]
    once = [Counter(_diff_key(r, r["pair_as"]) for r in rows if r.get("pair_as")) for rows in sides]
    groups = {}, {}
    for rows, group in zip(sides, groups, strict=True):
        for r in rows:
            key = _diff_key(r, r.get("pair_as"))
            group.setdefault(key if once[0][key] == once[1][key] == 1 else _diff_key(r), []).append(r)
    return groups


def _diff_row(row, prefix):
    return {"component": row.get("component"), "label": row.get("label"),
            "tool": row.get("tool"), "tool_name": row.get("tool_name"),
            "tool_kind": row.get("tool_kind"),
            "unit": row.get("unit"),
            **({"kernel": row["kernel"]} if row.get("kernel") else {}),
            prefix: row.get("value"), "share": row.get("share"),
            "src": row.get("src"), "prov": row.get("prov"), "note": row.get("note"),
            "monotonic": row.get("monotonic")}


def _diff_fold(rows):
    """One row per match key: repeated (component, label, tool) rows sum their
    values and shares so the ranked delta agrees with the per-unit totals."""
    if len(rows) == 1:
        return rows[0]
    row = dict(rows[0])
    vals = [r.get("value") for r in rows]
    row["value"] = sum(vals) if all(isinstance(v, (int, float)) for v in vals) else None
    if any("at_most" in r for r in rows):
        row["at_most"] = sum(r.get("at_most", r.get("value")) or 0 for r in rows)
    shares = [r.get("share") for r in rows]
    row["share"] = sum(shares) if all(isinstance(s, (int, float)) for s in shares) else None
    note = row.get("note")
    row["note"] = (note + "; " if note else "") + f"{len(rows)} same-key rows summed"
    return row


def _diff_tco(bmap, amap, devices, tco_kw, top):
    """Matched tok/s rows with tokens per dollar on both sides, or None when neither
    side names a device. Always priced afresh, so both sides share one set of
    assumptions even when a saved report was written with others."""
    named = [tco.device_for_profile(d) for d in devices or ()]
    if None in named:
        raise ValueError(f"unknown TCO device or hardware profile {devices[named.index(None)]!r}; "
                         f"known devices: {', '.join(tco.device_names())}")

    def device(row, side):
        return named[side] if named else tco.device_for_profile((row.get("tco") or {}).get("device"))

    rows, unpriced, seen = [], 0, bool(named)
    for key, b_rows in bmap.items():
        a_rows = amap.get(key) or []
        if not a_rows or not any(r.get("unit") == "tok/s" for r in b_rows + a_rows):
            continue
        b, a = b_rows[0], a_rows[0]
        b_dev, a_dev = device(b, 0), device(a, 1)
        seen = seen or bool(b_dev or a_dev)
        b_rate, a_rate = _tok_s_rate(b), _tok_s_rate(a)
        # repeated rows would have to be summed or picked from: neither is a measured rate
        if len(b_rows) > 1 or len(a_rows) > 1 or None in (b_dev, a_dev, b_rate, a_rate):
            unpriced += 1
            continue
        rows.append({"label": a.get("label"), "component": a.get("component"),
                     "tool_kind": a.get("tool_kind") or a.get("tool"),
                     **tco.compare(b_rate, b_dev, a_rate, a_dev, **tco_kw)})
    if not seen:
        return None
    rows.sort(key=lambda r: (-abs(math.log(r["multiplier"])) if r["multiplier"] > 0 else -math.inf,
                             str(r["label"])))
    assumptions = tco.tco_receipt([s for r in rows for s in (r["before"], r["after"])], refs=(),
                                  **tco_kw)["assumptions"]
    assumptions["multiplier"] = "tokens_per_dollar(after) / tokens_per_dollar(before), both rates measured"
    return {"prov": "modeled", "assumptions": assumptions, "matched": len(rows), "unpriced": unpriced,
            "rows": rows[:top]}


def _diff_tco_markdown(block):
    if not block:
        return []
    lines = ["", "## Throughput per dollar (modeled)", ""]
    if block["rows"]:
        a = block["assumptions"]
        lines += [(f"tok/s is measured on both sides; $ is modeled ({a['amortization_hours']} h write-off, "
                   f"${_g(a['usd_per_kwh'])}/kWh)."), "",
                  "| label | device | tok/s | change | tokens/$ | change | multiplier | reading |",
                  "|---|---|---|---|---|---|---|---|"]
    for r in block["rows"]:
        b, a = r["before"], r["after"]
        device = b["device"] if b["device"] == a["device"] else f"{b['device']} -> {a['device']}"
        lines.append(f"| {_cell(r['label'])} | {device} | {b['tok_s']:g} -> {a['tok_s']:g} | {r['tok_s_pct']:+g}% | "
                     f"{b['tokens_per_dollar']:,.0f} -> {a['tokens_per_dollar']:,.0f} | "
                     f"{r['tokens_per_dollar_pct']:+g}% | x{r['multiplier']:g} | {r['reading']} |")
    if note := tco.price_note(s["device"] for r in block["rows"] for s in (r["before"], r["after"])):
        lines += ["", note]
    if block["matched"] > len(block["rows"]):
        lines += ["", f"{block['matched'] - len(block['rows'])} more rows not shown (--top)."]
    if block["unpriced"]:
        lines += ["", (f"{block['unpriced']} matched tok/s rows are not priced: a side has no known device, "
                       "no positive rate, or repeats the row. Name the devices with --device BEFORE --device AFTER.")]
    elif not block["rows"]:
        lines.append("No tok/s row appears on both sides, so there is nothing to price.")
    return lines


def _diff_alarms(before_groups, after_groups):
    """Metal compile-shape alarms over individual observations, before --top.

    Rows are grouped by kernel name, but two captures of the same metric
    for one kernel still cannot be paired from the name alone. Keep their
    aggregate delta descriptive and report the missing comparison.
    """
    alarms, flags = [], []
    for key in dict.fromkeys((*before_groups, *after_groups)):
        before_rows, after_rows = before_groups.get(key, ()), after_groups.get(key, ())
        row = (after_rows or before_rows)[0]
        if not _metal_shape_row(row):
            continue
        label, kernel = row["label"], key[-1]
        if kernel is None:
            flags.append(f"Metal compile shape not checked: {label} — missing kernel name "
                         "(re-ingest receipts if using an older saved report)")
        elif len(before_rows) > 1 or len(after_rows) > 1:
            flags.append(f"Metal compile shape not checked: {label} [{kernel}] — "
                         f"ambiguous captures ({len(before_rows)} before, {len(after_rows)} after)")
        if kernel is None or len(after_rows) != 1 or len(before_rows) > 1:
            continue
        a = after_rows[0]
        b = before_rows[0] if before_rows else None
        av, bv = a.get("value"), (b or {}).get("value")
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
        if label == SPILL_LABEL:
            av, bv = _metal_byte_count(av), _metal_byte_count(bv)
            if av is None or av == 0:
                continue
            if bv is None:
                alarms.append(_metal_alarm("register_spill", a, None,
                                           "register spills reported; baseline not captured",
                                           direction="new"))
            elif av > bv:
                note = ("register spills grew" if bv else "register spills appeared (baseline measured zero)")
                alarms.append(_metal_alarm("register_spill", a, b, note))
        elif label == PSO_THREADS_LABEL and b is not None and num(av) and num(bv) and av < bv:
            alarms.append(_metal_alarm("register_spill", a, b,
                                       "PSO maxThreadsPerThreadgroup dropped — "
                                       "metal-xray's register-spill occupancy cliff: "
                                       "trim live accumulators or control unrolling"))
        elif label in TG_LABELS and b is not None:
            bt, at = _tg_residency_tier(bv), _tg_residency_tier(av)
            if bt is not None and at is not None and at < bt:
                alarms.append(_metal_alarm("tg_residency_cliff", a, b,
                                           f"threadgroup SRAM growth drops Apple7/8 "
                                           f"residency {bt} -> {at} TGs/core (and "
                                           "consumes unified SRAM on Apple9/10)"))
        elif label == CODE_SIZE_LABEL and b is not None and _finite(av) and _finite(bv) \
                and bv > 0 and av - bv >= CODE_SIZE_CLIFF_FLOOR_BYTES \
                and av >= CODE_SIZE_CLIFF_RATIO * bv:
            alarms.append(_metal_alarm("code_size_cliff", a, b,
                                       f"code size grew {bv:g} -> {av:g} B "
                                       f"(x{av / bv:.1f}) — a compile-shape cliff; "
                                       "check what inlined or unrolled"))
    return alarms, flags


def diff(before, after, top=10, devices=None, tco_kw=None):
    """Before/after view of two xray reports (`coreglass/xray-diff/v1`): matched
    attribution rows ranked by absolute value delta with a direction tag
    (regression for time going up, improvement for rates going up), rows only
    in `after` as `new`, rows only in `before` as `removed`, and per-unit value
    totals. Rows whose value did not move count under `unchanged` and stay out
    of the ranked list; `top` bounds each emitted list.

    Per-kernel compiler counters (registers, spills, occupancy) are compared kernel by
    kernel in `kernel_counters`; `counter_gate` judges them, `diff_gate` does not.

    `devices` is the (before, after) pair of TCO devices or hardware profiles;
    without it each side's own device metadata is used. A priced diff gains a
    `tco` block. It never feeds the CI gate, which judges measured values only."""
    top = 10 if top is None else max(int(top), 1)

    def _num(v):
        return v if isinstance(v, (int, float)) else None

    bmap, amap = _diff_groups(before, after)
    tco_block = _diff_tco(bmap, amap, devices, tco_kw or {}, top)
    alarms, flags = _diff_alarms(bmap, amap)
    alarm_by_key = {_diff_key(al): al for al in alarms}
    bmap = {k: _diff_fold(v) for k, v in bmap.items()}
    amap = {k: _diff_fold(v) for k, v in amap.items()}

    deltas, new_rows, removed, unchanged = [], [], [], 0
    for key, b in bmap.items():
        a = amap.get(key)
        if a is None:
            removed.append(_diff_row(b, "before"))
            continue
        bv, av = _num(b.get("value")), _num(a.get("value"))
        if bv is None or av is None or av - bv == 0:
            unchanged += 1
            continue
        row = {"component": a.get("component"), "label": a.get("label"),
               "tool": a.get("tool"), "tool_name": a.get("tool_name") or b.get("tool_name"),
               "tool_kind": a.get("tool_kind") or b.get("tool_kind"),
               "unit": a.get("unit") or b.get("unit"),
               "before": bv, "after": av, "delta": round(av - bv, 6),
               "delta_pct": round(100.0 * (av - bv) / bv, 2) if bv else None,
               "direction": _range_direction(b, a, _diff_direction(a.get("unit") or b.get("unit"), av - bv,
                                                                  bool(a.get("monotonic")),
                                                                  a.get("counter") or b.get("counter"))),
               "src_before": b.get("src"), "src_after": a.get("src"),
               "prov": a.get("prov") or b.get("prov"), "note": a.get("note") or b.get("note")}
        if a.get("kernel"):
            row["kernel"] = a["kernel"]
        if (al := alarm_by_key.get(key)) and al["direction"] == "regression":
            row["alarm"] = al["alarm"]
            row["direction"] = "regression"
            row["note"] = (row.get("note") + " — " if row.get("note") else "") + al["note"]
        if a.get("counter") or b.get("counter"):
            row["counter"] = a.get("counter") or b.get("counter")
        bs, a_s = _num(b.get("share")), _num(a.get("share"))
        if bs is not None and a_s is not None:
            row["share_before"], row["share_after"] = bs, a_s
            row["share_delta"] = round(a_s - bs, 6)
        deltas.append(row)
    for key, a in amap.items():
        if key not in bmap:
            row = _diff_row(a, "after")
            if al := alarm_by_key.get(key):
                row["alarm"] = al["alarm"]
            new_rows.append(row)
    # Matched Metal cliff alarms are tagged before sorting so the gate sees
    # them even outside --top. A new spill advisory never trips the gate.
    deltas.sort(key=lambda r: (-abs(r["delta"]), str(r.get("label")), r.get("kernel") or ""))

    totals = {}
    # GPU counters (rows with a `counter` key) are percentages of different units: a sum means nothing
    b_rows, a_rows = ([r for r in side.get("attribution", []) if not r.get("counter")] for side in (before, after))
    for unit in sorted({r.get("unit") for r in [*b_rows, *a_rows] if not _is_rate_unit(r.get("unit"))}, key=str):  # nor of rates
        bt = sum(_num(r.get("value")) or 0 for r in b_rows if r.get("unit") == unit)
        at = sum(_num(r.get("value")) or 0 for r in a_rows if r.get("unit") == unit)
        totals[str(unit)] = {"before": round(bt, 6), "after": round(at, 6),
                             "delta": round(at - bt, 6)}

    # The gate verdict is computed over the FULL row sets, before --top
    # truncates the emitted lists: a regression must trip the gate even when
    # it does not rank into the top N printed rows.
    worst = _gate_worst(deltas)
    counters = metal_counters.compare(before, after)
    compiled = kernel_counters.compare(before, after, top)
    return {"schema": DIFF_SCHEMA,
            "before": {"tools": before.get("tools", []), "sources": before.get("sources", []),
                       "skipped": before.get("skipped", [])},
            "after": {"tools": after.get("tools", []), "sources": after.get("sources", []),
                      "skipped": after.get("skipped", [])},
            "counts": {"matched": len([k for k in bmap if k in amap]),
                       "changed": len(deltas), "unchanged": unchanged,
                       "new": len(new_rows), "removed": len(removed)},
            "gate_worst": None if worst is None else
            {"pct_over_before": worst[0],
             "row": {k: v for k, v in worst[1].items() if k != "rank"}},
            "deltas": [{"rank": i + 1, **d} for i, d in enumerate(deltas[:top])],
            "new": [{"rank": i + 1, **r} for i, r in enumerate(new_rows[:top])],
            "removed": [{"rank": i + 1, **r} for i, r in enumerate(removed[:top])],
            **({"alarms": alarms} if alarms else {}),
            **({"flags": flags} if flags else {}),
            "value_totals": totals,
            **({"metal_counters": counters} if counters else {}),
            **({"kernel_counters": compiled} if compiled else {}),
            **({"tco": tco_block} if tco_block else {})}


def _gate_worst(deltas):
    """The worst regression over ALL matched deltas (untruncated by --top), as
    (percent_over_before, row) or None when nothing trips.

    A `regression` delta (time up, or rate down) counts by the adverse move as
    a percent of its baseline; 0 -> nonzero is infinite. `changed` and
    `improvement` rows, non-numeric values, and `new`/`removed` rows never
    trip the gate: a new or removed row has no matched baseline to measure a
    percent against, and kernel renames would read as infinite regressions
    (new/removed pairs are listed in the diff for review instead)."""
    candidates = []
    for r in deltas:
        if r.get("direction") != "regression":
            continue
        b, a = _fnum(r.get("before")), _fnum(r.get("after"))
        if b is None or a is None:
            continue
        pct = float("inf") if b == 0 else 100.0 * abs(a - b) / abs(b)
        candidates.append((pct, r))
    return max(candidates, key=lambda c: c[0], default=None)


def diff_gate(d):
    """The worst regression in a --diff report, as (percent_over_before, row).

    Evaluated over every row of the diff (`_gate_worst`), independent of the
    `--top` bound that truncates the emitted lists. None means pass."""
    g = d.get("gate_worst")
    return None if g is None else (g["pct_over_before"], g["row"])


def counter_gate(d):
    """(counters compared at all, the worst `worse` counter as (how far, row) or None) of a diff, over
    the per-kernel compiler counters and the measured Metal ones. See `kernel_counters.worse_by`."""
    compiled, measured = d.get("kernel_counters") or {}, d.get("metal_counters") or []
    rows = [compiled["gate_worst"]] if compiled.get("gate_worst") else []
    rows += [{"kernel": s["scope"] or s["tool_kind"], **r} for s in measured for r in s["rows"]
             if r["change"] == "worse"]
    worst = max(rows, key=kernel_counters.worse_by, default=None)
    return (bool(compiled.get("compared") or measured),
            None if worst is None else (kernel_counters.worse_by(worst), worst))


def counter_gate_failure(d, threshold):
    """Why a diff fails the counter gate at `threshold` percent, or None when it passes. The CLI,
    the app and the exported image all say it with this sentence."""
    compared, worst = counter_gate(d)
    if not compared:
        if (d.get("kernel_counters") or {}).get("cross_backend"):
            return "cross-backend estimates are not like-for-like counters, so the gate checked nothing"
        if (d.get("kernel_counters") or {}).get("no_shared_counters"):
            return "matched kernels have no shared numeric counters, so the gate checked nothing"
        return ("no kernel has counters on both sides, so the gate checked nothing "
                "(a report saved by an older coreglass has none: pass the original receipt)")
    if worst and worst[0] > threshold:
        how, row = worst
        far = ("up from zero" if how == math.inf
               else f"worse by {_g(how, '.1f')}{' points' if row['unit'] == '%' else '%'}")
        return (f"'{row['kernel']}' {row['label'].lower()} {_g(row['before'])} -> "
                f"{_g(row['after'])} {row['unit']}, {far} (threshold {_g(threshold)})")
    return None


def diff_label(row):
    label = row.get("label") or ""
    return f"{label} [{row['kernel']}]" if row.get("kernel") else label


def diff_markdown(d, title="xray diff"):
    """The before/after diff as a markdown table: ranked value deltas with
    their direction tag, then the new and removed rows and the per-unit totals."""
    lines = [f"# {title}", ""]
    tools_b = ", ".join(d["before"].get("tools") or []) or "?"
    tools_a = ", ".join(d["after"].get("tools") or []) or "?"
    lines.append(f"before: {tools_b}  |  after: {tools_a}")
    lines += metal_counters.compare_markdown(d.get("metal_counters") or [])
    lines += kernel_counters.compare_markdown(d.get("kernel_counters"))
    lines += _diff_tco_markdown(d.get("tco"))
    if d.get("flags"):
        lines += ["", "## Comparison caveats", "", *(f"- {flag}" for flag in d["flags"])]
    lines.append("")
    lines.append("| delta | direction | unit | component | label | before | after | share delta |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in d.get("deltas", []):
        share = r.get("share_delta")
        lines.append("| {delta} | {direction} | {unit} | {component} | {label} | {before} | {after} | {share} |"
                     .format(delta=_fmt(r.get("delta"), r.get("unit")), direction=r.get("direction", ""),
                             unit=r.get("unit") or "", component=r.get("component") or "",
                             label=_cell(diff_label(r)), before=r.get("before"), after=r.get("after"),
                             share=f"{share:+.4f}" if isinstance(share, (int, float)) else "–"))
    if not d.get("deltas"):
        lines.append("| – | – | – | – | no matched rows moved | – | – | – |")
    if d.get("alarms"):
        lines += ["", "## Alarms", "", "| alarm | label | before | after | unit | note |", "|---|---|---|---|---|---|"]
        for al in d["alarms"]:
            lines.append("| {alarm} | {label} | {before} | {after} | {unit} | {note} |".format(
                alarm=al.get("alarm"), label=_cell(diff_label(al)),
                before=al.get("before"), after=al.get("after"),
                unit=al.get("unit") or "", note=_cell(al.get("note"))))
    for key, heading in (("new", "New in after"), ("removed", "Removed from after")):
        rows = d.get(key) or []
        if not rows:
            continue
        lines += ["", f"## {heading}", "", "| label | unit | value |", "|---|---|---|"]
        for r in rows:
            lines.append("| {label} | {unit} | {value} |".format(
                label=_cell(diff_label(r)), unit=r.get("unit") or "", value=r.get("after", r.get("before"))))
    if d.get("value_totals"):
        lines += ["", "## Value totals", "", "| unit | before | after | delta |", "|---|---|---|---|"]
        for unit, t in sorted(d["value_totals"].items()):
            lines.append(f"| {unit} | {t['before']} | {t['after']} | {t['delta']} |")
    c = d.get("counts") or {}
    lines += ["", f"counts: {c.get('matched', 0)} matched, {c.get('changed', 0)} changed, "
                  f"{c.get('unchanged', 0)} unchanged, {c.get('new', 0)} new, {c.get('removed', 0)} removed"]
    return "\n".join(lines) + "\n"
