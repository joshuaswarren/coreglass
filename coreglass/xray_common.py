"""Shared record, interval and timing helpers for the `coreglass xray` receipt analyzers.

Moved out of ``xray.py`` so every vendor module builds rows the same way; ``coreglass.xray``
re-exports these names, so existing callers and tests keep working."""

import bisect
import json
import math


def _src(path):
    return str(path)

def _finite(v):
    """A number we can judge: real, not bool, finite, and inside the float range.
    A JSON whole number past the float range would raise OverflowError inside
    math.isfinite (and again at the first division), so it is refused here."""
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        return False

def _fnum(v):
    """v as a finite float, else None. float() of a 400-digit count returns inf, float() of an int
    one past the float range raises OverflowError: neither is a measurement, so both read as missing."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None

def _us_to_ms(us):
    """None stays None: `parse` lists such a row under evidence.unknowns, where a 0.0 would read as measured."""
    return round(us / 1e3, 3) if _finite(us) else None

def _att(component, label, value, unit, src, prov="measured", share=None, note=None,
         monotonic=None, at_most=None):
    row = {"component": component, "label": label, "value": value, "unit": unit,
           "prov": prov, "src": src}
    if monotonic:
        # A since-boot counter only ever grows: its diff delta is informational
        # (delta shown, never direction regression) and it never trips --ci-gate.
        # The delta itself stays meaningful - jobs/s over the capture interval is
        # the useful number once the wall time between captures is known.
        row["monotonic"] = True
    if at_most is not None:
        row["at_most"] = at_most  # the value is the low end of a range
    if share is not None:
        row["share"] = share
    if note:
        row["note"] = note
    return row

def _counter(component, key, label, value, unit, src, *, scope=None, prov="measured", note=None):
    row = _att(component, f"{scope}: {label}" if scope else label, value, unit, src, prov=prov, note=note)
    row["counter"] = key
    if scope:
        row["scope"] = scope
    return row

def _head(label, value, ceiling, unit, src, prov="measured", note=None):
    row = {"label": label, "value": value, "ceiling": ceiling, "unit": unit,
           "prov": prov, "src": src}
    if _finite(ceiling) and ceiling and _finite(value):
        row["headroom_pct"] = round(100.0 * (ceiling - value) / ceiling, 1)
        row["factor"] = round(ceiling / value, 3) if value else None
    if note:
        row["note"] = note
    return row

def _dicts(value):
    """The dict entries of a receipt's list field; a null field or a stray non-dict entry never sinks the receipt."""
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


_ROW_SECTIONS = ("attribution", "headroom", "timeline", "compile", "kernels", "waterfall")
# Report-level inferences are derived from rows, so an inference-only record
# still has nothing a gate can inspect; it is not a diagnostic exemption.
_EVIDENCE_SECTIONS = ("observations", "unknowns", "limitations")


def _record_has_content(rec):
    """Rows, flags or evidence a reader can act on; bare metadata alone is not content."""
    evidence = rec.get("evidence") or {}
    return (any(rec.get(key) for key in _ROW_SECTIONS)
            or any(rec.get("flags") or ())
            or any(evidence.get(key) for key in _EVIDENCE_SECTIONS))


def _diagnose_empty(rec, what, values, *, section="unknowns"):
    """Explain an intentionally empty record; returns True when the diagnosis was added.

    An analyzer can legitimately find nothing measurable in a recognized receipt. That empty result is not silent
    only when it says why. Rows or an existing diagnostic need no boilerplate.
    """
    if _record_has_content(rec):
        return False
    rows = rec.setdefault("evidence", {}).setdefault(section, [])
    row = {"what": what, "values": list(values)}
    if row not in rows:
        rows.append(row)
    return True


def _positive(v):
    """A measured rate, size or duration only counts as a finite number above zero."""
    return v if _finite(v) and v > 0 else None

def _share01(v):
    """A share only counts as a finite number in [0, 1]; a producer bug must not skew rankings."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 else None

def _g(v, spec="g"):
    """A whole number past the float range cannot take a float spec (int.__format__
    converts through float and raises OverflowError): print its digits instead."""
    try:
        return format(v, spec)
    except OverflowError:
        return str(v)

def _comp(target, label, value, unit, src, note=None, prov="measured"):
    row = {"target": target, "label": label, "value": value, "unit": unit, "prov": prov, "src": src}
    if note:
        row["note"] = note
    return row

# ---------------------------------------------------------------------------
# Timeline traces: every producer decodes to spans (track, name, start_ns, dur_ns); one aggregator makes the rows
# ---------------------------------------------------------------------------

_DEVICE = (("gpu", "gpu"), ("ane", "ane"), ("neural", "ane"), ("ssd", "ssd"), ("nvme", "ssd"), ("mem", "mem"),
           ("cpu", "cpu"))

def _component(track):
    low = track.lower()
    return next((comp for key, comp in _DEVICE if key in low), "host")

def _quantile(ordered, q):
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]

def _merged(intervals):
    """Sorted, disjoint [start, end] pairs covering the same time: overlapping spans count once."""
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out

def _outside(start, end, covered):
    """The parts of [start, end) in ns that the sorted, disjoint `covered` pairs leave free."""
    out = []
    for i in range(max(bisect.bisect_left(covered, [start]) - 1, 0), len(covered)):
        a, b = covered[i]
        if a >= end:
            break
        if a - start >= 1:  # less than 1 ns is float noise from a trace in microseconds
            out.append((start, a))
        start = max(start, b)
    if end - start >= 1:
        out.append((start, end))
    return out

def _gpu_waits(name):
    """metal-xray events on the GPU lane that mean the GPU is waiting."""
    return name == "gpu.idle" or name.startswith("gpu.wait")

def _split_passes(spans):
    """metal-xray's `gpu.pass` encloses the dispatches on its track: keep only the pass time outside them."""
    if not any(name == "gpu.pass" and _finite(start) and _finite(dur) and dur > 0
               for track, name, start, dur in spans):
        return spans  # no pass spans at all: nothing to split, keep the same rows
    passes, ran = set(), {}
    for track, name, start, dur in spans:
        if name == "gpu.pass":
            if _finite(start) and _finite(dur) and dur > 0:
                passes.add(track)
        elif _finite(dur) and dur > 0 and not _gpu_waits(name):
            ran.setdefault(track, []).append((start, start + dur))
    ran = {track: _merged(ran[track]) for track in passes if track in ran}
    out = []
    for track, name, start, dur in spans:
        free = _outside(start, start + dur, ran.get(track, [])) \
            if name == "gpu.pass" and _finite(start) and _finite(dur) and dur > 0 else None
        if free is None or free == [(start, start + dur)]:
            out.append((track, name, start, dur))
        else:
            out.extend((track, "gpu.pass outside dispatches", a, b - a) for a, b in free)
    return out

def _union(intervals):
    """Time covered by at least one interval."""
    return sum(b - a for a, b in _merged(intervals))

def _phase_counter_rows(phase, window, intervals, src):
    """Clip same-clock intervals to a marker window. Overlapping calls cover wall time only once."""
    lo, hi = window
    groups = {}
    for component, key, label, start, end in intervals:
        if (hi is not None and start >= hi) or end < lo:
            continue
        a, b = max(start, lo), min(end, hi) if hi is not None else end
        if a < b or (start == end and a == start):  # preserve an explicit zero, not a boundary touch
            groups.setdefault((component, key, label), []).append((a, b))
    rows = []
    for (component, key, label), spans in groups.items():
        rows.append(_counter(component, key, label, _union(spans) / 1e6, "ms", src, scope=phase,
                             note=f"Union of {len(spans)} clipped intervals; categories can overlap"))
        if key == "vk_wait_ms":
            rows.append(_counter(component, "vk_wait_count", "wait calls", len(spans), "calls", src, scope=phase))
            rows.append(_counter(component, "vk_wait_max_ms", "longest wait in window",
                                 max(b - a for a, b in spans) / 1e6, "ms", src, scope=phase))
    return rows

def _track_row(track, src, durs_ns, busy_ns, wall_ns, label=None):
    durs = sorted(durs_ns)
    pct = 100.0 * busy_ns / wall_ns if wall_ns and _finite(busy_ns) and _finite(wall_ns) else None
    med = _quantile(durs, 0.5) if durs else None
    p99 = _quantile(durs, 0.99) if durs else None
    return {"track": track, "label": label, "spans": len(durs),
            "busy_ms": round(busy_ns / 1e6, 6) if _finite(busy_ns) else None,
            "wall_ms": round(wall_ns / 1e6, 6) if wall_ns and _finite(wall_ns) else None,
            "busy_pct": round(pct, 1) if _finite(pct) else None,
            "median_us": round(med / 1e3, 2) if _finite(med) else None,
            "p99_us": round(p99 / 1e3, 2) if _finite(p99) else None,
            "prov": "measured", "src": src}

WATERFALL_BINS = 40

def _waterfall_rows(src, tracks):
    """When each track's top names ran: the covered fraction of every bin of the receipt's one shared window."""
    lo, hi = min(t["lo"] for t in tracks.values()), max(t["hi"] for t in tracks.values())
    step, rows = ((hi - lo) / WATERFALL_BINS if _finite(hi - lo) else 0), []
    for track, t in tracks.items():
        kernels = []
        for name, (ns, count) in t["top_names"]:
            if ns <= 0:
                continue
            covered, bins = _merged(t["name_iv"][name]), [0.0] * WATERFALL_BINS
            for start, end in covered:
                a, b = ((start - lo) / step if step and _finite(start - lo) else 0,
                        (end - lo) / step if step and _finite(end - lo) else 0)
                ia, ib = int(a), min(WATERFALL_BINS, math.ceil(b))
                if ia >= ib:
                    continue
                for i in range(ia + 1, ib - 1):
                    bins[i] += 1.0  # a bin strictly inside the span is fully covered
                bins[ia] += min(b, ia + 1) - a
                if ib - 1 > ia:
                    bins[ib - 1] += min(b, ib) - (ib - 1)
            busy_c = sum(b - a for a, b in covered)
            kernels.append({"track": track, "name": name,
                            "start_ms": round((covered[0][0] - lo) / 1e6, 6) if _finite(covered[0][0] - lo) else None,
                            "window_ms": round((hi - lo) / 1e6, 6) if _finite(hi - lo) else None,
                            "busy_ms": round(busy_c / 1e6, 6) if _finite(busy_c) else None, "spans": count,
                            "bins": [round(min(1.0, b), 3) for b in bins],  # float sums can pass 1.0 by an ulp
                            "prov": "measured", "src": src})
        rows += sorted(kernels, key=lambda r: r["start_ms"])
    return rows

def _spans_record(tool, kind, src, spans, top=12):
    """One timeline row per track, each track's top names as attribution (share of that track's span time), and
    the busy share of the trace window as headroom for device tracks. Busy is the time covered by spans, so two
    overlapping spans count once and the share never passes 100%; a producer that sums durations reads the same
    when its spans do not overlap. GPU waits keep their rows but are not busy time."""
    spans = _split_passes(spans)
    out = {"tool": tool, "kind": kind, "attribution": [], "headroom": [], "flags": [], "meta": {}, "timeline": []}
    tracks = {}
    for track, name, start, dur in spans:
        if not _finite(start):
            continue
        dur = max(dur, 0) if _finite(dur) else 0
        t = tracks.setdefault(track, {"durs": [], "iv": [], "names": {}, "name_iv": {},
                                      "lo": start, "hi": start + dur})
        t["durs"].append(dur)
        if dur > 0:
            t["name_iv"].setdefault(name, []).append((start, start + dur))
            if not _gpu_waits(name):
                t["iv"].append((start, start + dur))
        total = t["names"].setdefault(name, [0, 0])
        total[0] += dur
        total[1] += 1
        t["lo"], t["hi"] = min(t["lo"], start), max(t["hi"], start + dur)
    for t in tracks.values():
        t["top_names"] = sorted(t["names"].items(), key=lambda kv: -kv[1][0])[:top]
    if not tracks:
        out["flags"].append("the trace holds no timed spans")
    elif rows := _waterfall_rows(src, tracks):
        out["waterfall"] = rows
    for track, t in tracks.items():
        busy, wall, total = _union(t["iv"]), t["hi"] - t["lo"], sum(t["durs"])
        out["timeline"].append(_track_row(track, src, t["durs"], busy, wall))
        comp = _component(track)
        for name, (ns, count) in t["top_names"]:
            if ns and _finite(ns):
                out["attribution"].append(_att(comp, name, round(ns / 1e6, 6), "ms", src,
                                               share=round(ns / total, 4) if _finite(total) else None,
                                               note=f"{count} spans, avg {ns / count / 1e3:.1f} us"))
        if comp in ("gpu", "ane") and wall and busy and _finite(wall) and _finite(busy):
            out["headroom"].append(_head(f"{track} busy in the trace window", round(100.0 * busy / wall, 1), 100.0,
                                         "%", src, prov="modeled",
                                         note="time covered by spans / first start to last end"))
    return out

def _jsonl(text):
    """(records, unreadable line count) of a JSON-lines file; `#` lines are comments."""
    records, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            bad += 1  # a process killed while it wrote leaves a torn line
            continue
        if isinstance(rec, dict):
            records.append(rec)
    return records, bad

def _at_least(lo, hi, unit):
    """The value, the high end and the start of the note of a rate row: a rate from buffer sizes is a range."""
    lo, hi = (float(f"{x:.4g}") for x in (lo, hi))
    return lo, hi, "exact for these buffer sizes" if lo == hi else f"at least; at most {hi:g} {unit}"

def _plural(count, noun, many=None):
    return f"{count} {noun if count == 1 else many or noun + 's'}"

def _latency(label, ms):
    """The summary ane-run prints, from per-call exec times in ms (same quantile indices as tools/ane-run.c)."""
    lat, n = sorted(ms), len(ms)
    return {"label": label, "calls": n, "samples": n, "min": lat[0], "median": lat[n // 2],
            "p99": lat[n * 99 // 100], "max": lat[-1], "mean": sum(lat) / n}

# Numeric but never bool: isinstance(True, int) is True in Python, and a
# True/False counter is nonsense, not a 1/0 rate.
def _num(v):
    return bool(isinstance(v, (int, float)) and not isinstance(v, bool))
