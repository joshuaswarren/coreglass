"""Compare profiler claims with byte floors, device roofs, padding, and repeat jitter."""

import json
import math
import statistics
from pathlib import Path

SCHEMA = "coreglass/physical-bounds/v1"
REPORT_SCHEMA = "coreglass/physical-bounds-report/v1"
TRACE_GAP = 5.0
MIN_SWIZZLE_EFFICIENCY = 0.8
GPU_STABLE_CV_PCT = 0.7
WALL_JITTER_CV_PCT = 5.0
_REL_TOL = 1e-12  # Compare rounded ratios at their boundaries, not their display strings.


def _finite(value, at, *, zero=False):
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number) and (number > 0 or zero and number == 0):
                return number
    raise ValueError(f"{at}: expected a finite {'nonnegative' if zero else 'positive'} number")


def _count(row, key, at, minimum=1):
    value = row.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{at}.{key}: expected an integer >= {minimum}")
    # Counts are kept as integers, but ratios built from them must be representable.
    _finite(value, f"{at}.{key}", zero=minimum == 0)
    return value


def _number(row, key, at, *, zero=False):
    return _finite(row.get(key), f"{at}.{key}", zero=zero)


def _compare(a, b):
    if math.isclose(a, b, rel_tol=_REL_TOL):
        return 0
    return -1 if a < b else 1


def _collective(row, at):
    ranks = _count(row, "ranks", at, 2)
    observed = _number(row, "observed_us", at)
    link_rate = _number(row, "link_bytes_per_s", at)
    if ("payload_bytes" in row) == ("wire_bytes_per_rank" in row):
        raise ValueError(f"{at}: give exactly one of payload_bytes (ring all-reduce) or wire_bytes_per_rank")
    if "payload_bytes" in row:
        key, model = "payload_bytes", "ring-all-reduce"
        size = _count(row, key, at)
        traffic = size * (2 * (ranks - 1) / ranks)
    else:
        key, model = "wire_bytes_per_rank", "explicit-wire-bytes"
        size = traffic = _count(row, key, at)
    traffic = _finite(traffic, f"{at} modeled per-rank transmit bytes")
    floor = _finite(traffic / link_rate * 1e6, f"{at} byte floor (us)")
    ratio = _finite(observed / floor, f"{at} trace / byte floor")

    delays = {}
    for delay in ("rank_arrival_spread_us", "host_stall_us"):
        if delay in row:
            delays[delay] = _number(row, delay, at, zero=True)
            if delays[delay] > observed:
                raise ValueError(f"{at}.{delay}: exceeds observed_us; use the same trace window")
    if _compare(ratio, 1) < 0:
        status = "below-bound"
        note = "Trace is faster than the byte floor; check bytes, bandwidth, and timestamp scope."
    elif _compare(ratio, TRACE_GAP) >= 0:
        status = "check-attribution"
        note = ("Collective duration alone does not prove a link bottleneck; check rank stagger, host stalls, "
                "launch/protocol latency, and link utilization before blaming communication.")
    else:
        status, note = "within-threshold", "No large gap to the byte floor; this is not a link-utilization test."
    return {"ranks": ranks, key: size, "traffic_model": model, "link_bytes_per_s": link_rate,
            "tx_bytes_per_rank": traffic, "byte_floor_us": floor, "observed_us": observed,
            "trace_over_floor": ratio, **delays, "status": status, "note": note}


def _roofline(row, at):
    flops = _count(row, "flops", at, 0)
    hbm_bytes = _count(row, "hbm_bytes", at)
    peak = _number(row, "peak_flops_per_s", at)
    rate = _number(row, "hbm_bytes_per_s", at)
    intensity = _finite(flops / hbm_bytes, f"{at} arithmetic intensity", zero=flops == 0)
    ridge = _finite(peak / rate, f"{at} roofline ridge")
    regime = {-1: "hbm-bound", 0: "at-ridge", 1: "compute-bound"}[_compare(intensity, ridge)]
    return {"flops": flops, "hbm_bytes": hbm_bytes, "peak_flops_per_s": peak, "hbm_bytes_per_s": rate,
            "intensity_flops_per_byte": intensity, "ridge_flops_per_byte": ridge, "regime": regime}


def _swizzle(row, at, minimum):
    global_k = _count(row, "global_k", at)
    tp = _count(row, "tp", at)
    block_k = _count(row, "block_k", at)
    local_k, remainder = divmod(global_k, tp)
    if remainder:
        raise ValueError(f"{at}.global_k: must be divisible by tp for equal K sharding")
    padded_k = ((local_k + block_k - 1) // block_k) * block_k
    _finite(padded_k, f"{at} padded local K")
    tp1_padded_k = ((global_k + block_k - 1) // block_k) * block_k
    efficiency = _finite(local_k / padded_k, f"{at} swizzle efficiency")
    amplification = _finite(padded_k / local_k, f"{at} swizzle padding factor")
    return {"global_k": global_k, "tp": tp, "block_k": block_k, "local_k": local_k,
            "padded_local_k": padded_k, "efficiency": efficiency, "padding_factor": amplification,
            "tp1_efficiency": global_k / tp1_padded_k,
            "status": "excess-padding" if _compare(efficiency, minimum) < 0 else "within-threshold"}


def _sample_cv_pct(values):
    # Normalize first: units and absolute scale should not affect relative jitter.
    scale = max(values)
    relative = [v / scale for v in values]
    return 100 * statistics.stdev(relative) / statistics.fmean(relative)


def _repeat_jitter(row, at):
    repeats = row.get("repeats")
    if not isinstance(repeats, list) or len(repeats) < 3:
        raise ValueError(f"{at}.repeats: expected at least three paired repeats of the same workload")
    paired = []
    for i, repeat in enumerate(repeats):
        loc = f"{at}.repeats[{i}]"
        if not isinstance(repeat, dict):
            raise ValueError(f"{loc}: expected an object")
        sample = {key: _number(repeat, key, loc) for key in ("gpu_compute_us", "wall_rps")}
        if "host_stall_us" in repeat:
            sample["host_stall_us"] = _number(repeat, "host_stall_us", loc, zero=True)
        paired.append(sample)
    gpu_cv = _sample_cv_pct([s["gpu_compute_us"] for s in paired])
    wall_cv = _sample_cv_pct([s["wall_rps"] for s in paired])
    gpu_stable = _compare(gpu_cv, GPU_STABLE_CV_PCT) <= 0
    wall_noisy = _compare(wall_cv, WALL_JITTER_CV_PCT) >= 0
    status = {
        (True, True): "wall-only-jitter",
        (True, False): "repeatable",
        (False, True): "both-vary",
        (False, False): "gpu-varies",
    }[gpu_stable, wall_noisy]
    note = {
        "wall-only-jitter": ("GPU compute repeats within the stability limit despite wall RPS jitter. "
                             "Inspect host stalls and dispatch gaps; the split alone does not identify the cause."),
        "repeatable": "Neither series crosses its jitter limit.",
        "both-vary": "Both series vary; the wall RPS jitter cannot be isolated to outside GPU compute.",
        "gpu-varies": "GPU compute exceeds its repeatability limit even though wall RPS is below its jitter limit.",
    }[status]
    stalls = [s["host_stall_us"] for s in paired if "host_stall_us" in s]
    return {"repeats": paired, "gpu_compute_cv_pct": gpu_cv, "wall_rps_cv_pct": wall_cv,
            "host_stall_samples": len(stalls), "host_stall_min_us": min(stalls) if stalls else None,
            "host_stall_max_us": max(stalls) if stalls else None, "status": status, "note": note}


def _rows(doc, key, analyze_row):
    entries = doc.get(key, [])
    if not isinstance(entries, list):
        raise ValueError(f"{key}: expected an array")
    rows = []
    for i, entry in enumerate(entries):
        at = f"{key}[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{at}: expected an object")
        name = entry.get("name", at)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{at}.name: expected a nonempty label")
        rows.append({"name": name, **analyze_row(entry, at)})
    return rows


def analyze(doc):
    """Evaluate any nonempty combination of the four sets of checks."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} object")
    minimum = _finite(doc.get("min_swizzle_efficiency", MIN_SWIZZLE_EFFICIENCY), "min_swizzle_efficiency")
    if minimum > 1:
        raise ValueError("min_swizzle_efficiency: must be <= 1")
    collectives = _rows(doc, "collectives", _collective)
    rooflines = _rows(doc, "rooflines", _roofline)
    swizzles = _rows(doc, "swizzles", lambda row, at: _swizzle(row, at, minimum))
    repeat_jitter = _rows(doc, "repeat_jitter", _repeat_jitter)
    if not any((collectives, rooflines, swizzles, repeat_jitter)):
        raise ValueError("expected at least one row in collectives, rooflines, swizzles, or repeat_jitter")
    flagged = [r for r in (*collectives, *swizzles) if r["status"] != "within-threshold"]
    flagged.extend(r for r in repeat_jitter if r["status"] == "wall-only-jitter")
    findings = [f"{r['name']}: {r['status']}" for r in flagged]
    return {"schema": REPORT_SCHEMA, "prov": "modeled", "ok": not findings, "trace_gap_threshold": TRACE_GAP,
            "min_swizzle_efficiency": minimum, "collectives": collectives, "rooflines": rooflines, "swizzles": swizzles,
            "gpu_stable_cv_pct": GPU_STABLE_CV_PCT, "wall_jitter_cv_pct": WALL_JITTER_CV_PCT,
            "repeat_jitter": repeat_jitter, "findings": findings}


def inspect(path):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")))


def describe(report):
    title = "Physical bounds: " + ("no findings" if report["ok"] else f"{len(report['findings'])} finding(s)")
    lines = [title]
    for r in report["collectives"]:
        lines.append(f"{r['name']}: {r['observed_us']:.6g} us observed vs {r['byte_floor_us']:.6g} us byte floor "
                     f"({r['trace_over_floor']:.6g}x, {r['traffic_model']}) [{r['status']}]. {r['note']}")
        for key, label in (("rank_arrival_spread_us", "rank arrival spread"), ("host_stall_us", "host stall")):
            if key in r:
                lines.append(f"  Trace evidence: {label} {r[key]:.6g} us (may overlap other delays)")
    for r in report["rooflines"]:
        lines.append(f"{r['name']}: {r['regime']}, {r['intensity_flops_per_byte']:.6g} FLOP/B "
                     f"vs {r['ridge_flops_per_byte']:.6g} FLOP/B device ridge")
    for r in report["swizzles"]:
        lines.append(f"{r['name']}: TP={r['tp']} local K={r['local_k']} -> {r['padded_local_k']} with BLOCK_K={r['block_k']}; "
                     f"{r['efficiency']:.2%} efficient (TP=1: {r['tp1_efficiency']:.2%}, minimum: "
                     f"{report['min_swizzle_efficiency']:.2%}) [{r['status']}]")
    for r in report["repeat_jitter"]:
        lines.append(f"{r['name']}: GPU compute CV {r['gpu_compute_cv_pct']:.3g}% (stable <= "
                     f"{report['gpu_stable_cv_pct']:g}%) vs wall RPS CV {r['wall_rps_cv_pct']:.3g}% (jitter >= "
                     f"{report['wall_jitter_cv_pct']:g}%) across {len(r['repeats'])} paired repeats "
                     f"[{r['status']}]. {r['note']}")
        if r["host_stall_samples"]:
            lines.append(f"  Host stall measured in {r['host_stall_samples']} of {len(r['repeats'])} repeats: "
                         f"{r['host_stall_min_us']:.6g} to {r['host_stall_max_us']:.6g} us")
    return "\n".join(lines)
