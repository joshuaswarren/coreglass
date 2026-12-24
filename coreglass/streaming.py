"""Streaming session counters: minute-bucket RTF p50/p95 and VRAM drift. Stdlib only.

Real-time factor (RTF) is production time divided by content time. A bucket that emits
N tokens has N-1 inter-token gaps, so its production time is the span of those gaps and
its content time at a real-time rate of R tok/s is N/R. That reduces to
`rtf = gap * R`, the mean inter-token gap in real-time token intervals: rtf <= 1 keeps
up with real time, rtf > 1 falls behind. The p50/p95 come from the same nearest-rank
quantile as `xray._quantile`, so every coreglass report ranks the same way.
"""

import math

RTF_SCHEMA = "coreglass/streaming/v1"
BUCKET_S = 60.0
# A step receipt is a file that anyone can write. One whose stamps span a year at a
# microsecond bucket would ask for 3e13 rows, so the bucket count is capped and the
# receipt is refused with a reason instead of filling the machine's memory.
MAX_BUCKETS = 100_000


def _quantile(ordered, q):
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _series(values, label):
    """A JSON array. A number, a string or an object where a series belongs is a reason, not a crash:
    iterating a number raises TypeError, which the callers do not catch."""
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{label} must be a list, got {type(values).__name__}")
    return values


def buckets(stamps, bucket_s=BUCKET_S, t0=None):
    """Split token emit stamps (unix s, one per streamed token) into wall-clock buckets.
    Bucket 0 starts at `t0` (default: the first token); each bucket covers
    [start, start + bucket_s). Every returned bucket holds at least one token: buckets
    are emitted only while stamps remain, so a leading `t0` gap shows up as
    `tokens: 0` rows and nothing trails the last token. `span_s` is the in-bucket
    production window (first to last token; 0.0 below two tokens)."""
    bucket_s = _finite(bucket_s, "bucket_s")
    if bucket_s <= 0:
        raise ValueError("bucket_s must be positive")
    vals = sorted(_finite(s, "stamp") for s in _series(stamps, "stamps"))
    if not vals:
        return []
    start = _finite(t0, "t0") if t0 is not None else vals[0]
    if vals[-1] - start > MAX_BUCKETS * bucket_s:
        raise ValueError(f"the stamps span {vals[-1] - start:g} s, more than {MAX_BUCKETS} buckets of {bucket_s:g} s")
    rows, i = [], 0
    while i < len(vals):
        if len(rows) >= MAX_BUCKETS:
            raise ValueError(f"more than {MAX_BUCKETS} buckets of {bucket_s:g} s")
        end = start + bucket_s
        j = i
        while j < len(vals) and vals[j] < end:
            j += 1
        rows.append({"bucket": len(rows), "start_unix": start, "end_unix": end,
                     "tokens": j - i, "span_s": vals[j - 1] - vals[i] if j - i > 1 else 0.0})
        i = j
        start = end
    return rows


def rtf_summary(stamps, realtime_tok_s, bucket_s=BUCKET_S, t0=None):
    """p50/p95 minute-bucket RTF plus the whole-stream RTF (`coreglass/streaming/v1`).
    Buckets with fewer than two tokens carry no rate and stay out of the percentiles."""
    realtime_tok_s = _finite(realtime_tok_s, "realtime_tok_s")
    if realtime_tok_s <= 0:
        raise ValueError("realtime_tok_s must be positive")
    vals = sorted(_finite(s, "stamp") for s in _series(stamps, "stamps"))
    rows = buckets(vals, bucket_s, t0)
    scored = []
    for row in rows:
        row["rtf"] = (round(row["span_s"] * realtime_tok_s / (row["tokens"] - 1), 4)
                      if row["tokens"] > 1 else None)
        if row["rtf"] is not None:
            scored.append(row["rtf"])
    scored.sort()
    overall = (round((vals[-1] - vals[0]) * realtime_tok_s / (len(vals) - 1), 4)
               if len(vals) > 1 else None)
    return {"schema": RTF_SCHEMA, "prov": "measured", "realtime_tok_s": realtime_tok_s,
            "bucket_s": bucket_s, "tokens": len(vals), "buckets": len(rows),
            "empty_buckets": sum(1 for r in rows if r["tokens"] == 0),
            "scored_buckets": len(scored),
            "span_s": round(vals[-1] - vals[0], 4) if len(vals) > 1 else 0.0,
            "rtf_overall": overall, "rtf_p50": _quantile(scored, 0.5) if scored else None,
            "rtf_p95": _quantile(scored, 0.95) if scored else None, "bucket_rows": rows}


def vram_drift(samples):
    """Engine-memory drift counters for a `[[unix_s, mem_gb], ...]` series
    (llmstep.py emits `mem_gb` in this shape). Drift is measured against the first
    sample: up is growth (KV cache, fragmentation), down is release. Fewer than two
    samples cannot establish a baseline, so the counters stay None."""
    pts = []
    for sample in _series(samples, "samples"):
        if not isinstance(sample, (list, tuple)) or len(sample) != 2:
            raise ValueError(f"each sample must be [unix_s, value], got {sample!r}")
        pts.append((_finite(sample[0], "sample time"), _finite(sample[1], "sample value")))
    pts.sort()
    if len(pts) < 2:
        return None
    vals = [v for _, v in pts]
    base = vals[0]

    def round4(v):
        return round(v, 4)

    return {"prov": "measured", "samples": len(pts), "window_s": round(pts[-1][0] - pts[0][0], 4),
            "baseline_gb": round4(base), "final_gb": round4(vals[-1]),
            "peak_gb": round4(max(vals)), "trough_gb": round4(min(vals)),
            "drift_end_gb": round4(vals[-1] - base), "drift_max_up_gb": round4(max(vals) - base),
            "drift_max_down_gb": round4(min(vals) - base)}
