"""Shared normalized-record and timeline helpers for xray analyzers."""

import json


def _src(path):
    return str(path)


def _att(component, label, value, unit, src, prov="measured", share=None, note=None,
         monotonic=None):
    row = {"component": component, "label": label, "value": value, "unit": unit,
           "prov": prov, "src": src}
    if monotonic:
        # A since-boot counter only ever grows: its diff delta is informational
        # (delta shown, never direction regression) and it never trips --ci-gate.
        # The delta itself stays meaningful - jobs/s over the capture interval is
        # the useful number once the wall time between captures is known.
        row["monotonic"] = True
    if share is not None:
        row["share"] = share
    if note:
        row["note"] = note
    return row


def _head(label, value, ceiling, unit, src, prov="measured", note=None):
    row = {"label": label, "value": value, "ceiling": ceiling, "unit": unit,
           "prov": prov, "src": src}
    if ceiling:
        row["headroom_pct"] = round(100.0 * (ceiling - value) / ceiling, 1)
        row["factor"] = round(ceiling / value, 3) if value else None
    if note:
        row["note"] = note
    return row


def _dicts(value):
    """The dict entries of a receipt's list field; a null field or a stray non-dict entry never sinks the receipt."""
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _share01(v):
    """A share only counts as a finite number in [0, 1]; a producer bug must not skew rankings."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 else None


def _comp(target, label, value, unit, src, note=None):
    row = {"target": target, "label": label, "value": value, "unit": unit, "prov": "measured", "src": src}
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


def _union(intervals):
    """Time covered by at least one interval: overlapping spans count once."""
    busy, end = 0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            busy, end = busy + b - a, b
        elif b > end:
            busy, end = busy + b - end, b
    return busy


def _track_row(track, src, durs_ns, busy_ns, wall_ns, label=None):
    durs = sorted(durs_ns)
    return {"track": track, "label": label, "spans": len(durs), "busy_ms": round(busy_ns / 1e6, 6),
            "wall_ms": round(wall_ns / 1e6, 6) if wall_ns else None,
            "busy_pct": round(100.0 * busy_ns / wall_ns, 1) if wall_ns else None,
            "median_us": round(_quantile(durs, 0.5) / 1e3, 2) if durs else None,
            "p99_us": round(_quantile(durs, 0.99) / 1e3, 2) if durs else None,
            "prov": "measured", "src": src}


def _spans_record(tool, kind, src, spans, top=12):
    """One timeline row per track, each track's top names as attribution (share of that track's span time), and
    the busy share of the trace window as headroom for device tracks. Busy is the time covered by spans, so two
    overlapping spans count once and the share never passes 100%; a producer that sums durations reads the same
    when its spans do not overlap."""
    out = {"tool": tool, "kind": kind, "attribution": [], "headroom": [], "flags": [], "meta": {}, "timeline": []}
    tracks = {}
    for track, name, start, dur in spans:
        dur = max(dur, 0)
        t = tracks.setdefault(track, {"durs": [], "iv": [], "names": {}, "lo": start, "hi": start + dur})
        t["durs"].append(dur)
        if dur > 0:
            t["iv"].append((start, start + dur))
        total = t["names"].setdefault(name, [0, 0])
        total[0] += dur
        total[1] += 1
        t["lo"], t["hi"] = min(t["lo"], start), max(t["hi"], start + dur)
    if not tracks:
        out["flags"].append("the trace holds no timed spans")
    for track, t in tracks.items():
        busy, wall, total = _union(t["iv"]), t["hi"] - t["lo"], sum(t["durs"])
        out["timeline"].append(_track_row(track, src, t["durs"], busy, wall))
        comp = _component(track)
        for name, (ns, count) in sorted(t["names"].items(), key=lambda kv: -kv[1][0])[:top]:
            if ns:
                out["attribution"].append(_att(comp, name, round(ns / 1e6, 6), "ms", src, share=round(ns / total, 4),
                                               note=f"{count} spans, avg {ns / count / 1e3:.1f} us"))
        if comp in ("gpu", "ane") and wall and busy:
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
