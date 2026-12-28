"""Compare profiler claims with byte floors, device roofs, padding, and repeat jitter.

Also provides the automatic Trace-vs-Physical-Bound anomaly gate (`gate_report`)
that evaluates `coreglass/xray-report/v2` reports across physical-bounds,
rank-timeline, mem-cliff, roofline, kernel-roofline, DRAM-floor launch rates, and
cross-receipt model-roofline vs measured decode comparisons (Workbook #388).
"""

import json
import math
import statistics
from pathlib import Path

SCHEMA = "coreglass/physical-bounds/v1"
REPORT_SCHEMA = "coreglass/physical-bounds-report/v1"
BOUNDS_GATE_SCHEMA = "coreglass/bounds-gate/v1"
TRACE_GAP = 5.0
MIN_SWIZZLE_EFFICIENCY = 0.8
GPU_STABLE_CV_PCT = 0.7
WALL_JITTER_CV_PCT = 5.0
_REL_TOL = 1e-12  # Compare rounded ratios at their boundaries, not their display strings.
_BOUNDS_HEADROOM_TOOLS = frozenset({"coreglass:roofline", "coreglass:kernel-roofline", "coreglass:physical-bounds"})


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


def _collective(row, at, gap=TRACE_GAP):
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
    elif _compare(ratio, gap) >= 0:
        status = "check-attribution"
        note = ("Collective duration alone does not prove a link bottleneck; check rank stagger, host stalls, "
                "launch/protocol latency, and link utilization before blaming communication.")
    else:
        status, note = "within-threshold", "No large gap to the byte floor; this is not a link-utilization test."
    return {"ranks": ranks, key: size, "traffic_model": model, "link_bytes_per_s": link_rate,
            "tx_bytes_per_rank": traffic, "byte_floor_us": floor, "observed_us": observed,
            "trace_over_floor": ratio, **delays, "status": status, "note": note}


def _roofline(row, at, gap=TRACE_GAP):
    flops = _count(row, "flops", at, 0)
    hbm_bytes = _count(row, "hbm_bytes", at)
    peak = _number(row, "peak_flops_per_s", at)
    rate = _number(row, "hbm_bytes_per_s", at)
    intensity = _finite(flops / hbm_bytes, f"{at} arithmetic intensity", zero=flops == 0)
    ridge = _finite(peak / rate, f"{at} roofline ridge")
    regime = {-1: "hbm-bound", 0: "at-ridge", 1: "compute-bound"}[_compare(intensity, ridge)]
    out = {"flops": flops, "hbm_bytes": hbm_bytes, "peak_flops_per_s": peak, "hbm_bytes_per_s": rate,
           "intensity_flops_per_byte": intensity, "ridge_flops_per_byte": ridge, "regime": regime}
    if "observed_us" in row:
        observed = _number(row, "observed_us", at)
        compute_floor = _finite(flops / peak * 1e6, f"{at} compute floor (us)", zero=flops == 0)
        hbm_floor = _finite(hbm_bytes / rate * 1e6, f"{at} HBM floor (us)")
        floor = max(compute_floor, hbm_floor)
        ratio = _finite(observed / floor, f"{at} trace / roofline floor")
        achieved_pct = _finite(100.0 * floor / observed, f"{at} roofline utilization (%)")
        if _compare(ratio, 1) < 0:
            status = "below-bound"
            note = "Observed kernel time beats the physical roofline floor; check FLOP/byte counts, device roof, and timestamp scope."
        elif _compare(ratio, gap) >= 0:
            status = "check-attribution"
            note = ("Observed kernel time is far above the physical roofline floor; check host stalls, launch gaps, "
                    "occupancy, and compiler refusals before blaming HBM or compute.")
        else:
            status = "within-threshold"
            note = "Observed kernel time is within threshold of the physical roofline floor."
        out.update({"observed_us": observed, "compute_floor_us": compute_floor, "hbm_floor_us": hbm_floor,
                    "physical_floor_us": floor, "trace_over_floor": ratio, "achieved_pct": achieved_pct,
                    "status": status, "note": note})
    return out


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


def _prefix_kv(row, at):
    agents = _count(row, "agents", at)
    group = _count(row, "agents_per_read", at)
    size = _count(row, "prefix_kv_bytes", at)
    rate = _number(row, "dram_bytes_per_s", at)
    elapsed = _number(row, "observed_us", at)
    reads = (agents + group - 1) // group
    shared = _finite(size * reads / rate * 1e6, f"{at} grouped floor")
    separate = _finite(size * agents / rate * 1e6, f"{at} per-slot floor")
    out = {"agents": agents, "agents_per_read": group, "prefix_kv_bytes": size,
           "dram_bytes_per_s": rate, "observed_us": elapsed, "group_reads": reads,
           "group_floor_us": shared, "slot_floor_us": separate,
           "group_floor_pct": _finite(shared / elapsed * 100, f"{at} grouped floor percent")}
    if _compare(shared, elapsed) > 0:
        out["warning"] = "faster than grouped DRAM reads; check cache reuse and timing scope"
    return out


def _macos_memory(row, at):
    out = {key: _count(row, key, at) for key in ("phys_footprint_bytes", "ru_maxrss_bytes") if key in row}
    if not out:
        raise ValueError(f"{at}: need phys_footprint_bytes or ru_maxrss_bytes")
    if "phys_footprint_bytes" not in out:
        out["warning"] = "peak RSS cannot establish the live physical footprint"
    elif "ru_maxrss_bytes" not in out:
        out["warning"] = "a footprint sample cannot establish peak RSS"
    for key in ("first_load_ms", "specialization_ms"):
        if key in row:
            out[key] = _number(row, key, at, zero=True)
    return out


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
    """Evaluate a nonempty physical profile."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} object")
    gap = _finite(doc.get("trace_gap_threshold", TRACE_GAP), "trace_gap_threshold")
    if _compare(gap, 1) <= 0:
        raise ValueError("trace_gap_threshold: must be > 1")
    minimum = _finite(doc.get("min_swizzle_efficiency", MIN_SWIZZLE_EFFICIENCY), "min_swizzle_efficiency")
    if minimum > 1:
        raise ValueError("min_swizzle_efficiency: must be <= 1")
    collectives = _rows(doc, "collectives", lambda row, at: _collective(row, at, gap))
    rooflines = _rows(doc, "rooflines", lambda row, at: _roofline(row, at, gap))
    swizzles = _rows(doc, "swizzles", lambda row, at: _swizzle(row, at, minimum))
    repeat_jitter = _rows(doc, "repeat_jitter", _repeat_jitter)
    prefix = _rows(doc, "prefix_kv", _prefix_kv)
    memory = _rows(doc, "macos_memory", _macos_memory)
    if not any((collectives, rooflines, swizzles, repeat_jitter, prefix, memory)):
        raise ValueError("expected at least one row in collectives, rooflines, swizzles, repeat_jitter, prefix_kv or macos_memory")
    flagged = [r for r in (*collectives, *swizzles) if r["status"] != "within-threshold"]
    flagged.extend(r for r in rooflines if "status" in r and r["status"] != "within-threshold")
    flagged.extend(r for r in repeat_jitter if r["status"] == "wall-only-jitter")
    findings = [f"{r['name']}: {r['status']}" for r in flagged]
    findings.extend(f"{r['name']}: {r['warning']}" for rows in (prefix, memory) for r in rows if "warning" in r)
    return {"schema": REPORT_SCHEMA, "prov": "modeled", "ok": not findings, "trace_gap_threshold": gap,
            "min_swizzle_efficiency": minimum, "collectives": collectives, "rooflines": rooflines, "swizzles": swizzles,
            "gpu_stable_cv_pct": GPU_STABLE_CV_PCT, "wall_jitter_cv_pct": WALL_JITTER_CV_PCT,
            "repeat_jitter": repeat_jitter, "prefix_kv": prefix, "macos_memory": memory, "findings": findings}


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
        line = (f"{r['name']}: {r['regime']}, {r['intensity_flops_per_byte']:.6g} FLOP/B "
                f"vs {r['ridge_flops_per_byte']:.6g} FLOP/B device ridge")
        if "observed_us" in r:
            line += (f"; {r['observed_us']:.6g} us observed vs {r['physical_floor_us']:.6g} us floor "
                     f"({r['trace_over_floor']:.6g}x, {r['achieved_pct']:.3g}% roof) [{r['status']}]. {r['note']}")
        lines.append(line)
    for r in report.get("prefix_kv", []):
        lines.append(f"{r['name']}: {r['group_reads']} prefix reads for {r['agents']} agents, "
                     f"{r['group_floor_us']:.6g} us grouped vs {r['slot_floor_us']:.6g} us per-slot floor; "
                     f"{r['group_floor_pct']:.4g}% of DRAM roof at {r['observed_us']:.6g} us observed")
    for r in report.get("macos_memory", []):
        lines.append(f"{r['name']}: " + ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("name", "warning")))
    for key in ("prefix_kv", "macos_memory"):
        lines.extend(f"{r['name']}: {r['warning']}" for r in report.get(key, []) if "warning" in r)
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


def _pos_float(value):
    if type(value) in (int, float):
        try:
            num = float(value)
        except OverflowError:
            return None
        if math.isfinite(num) and num > 0:
            return num
    return None


def _identity_text(value):
    if not isinstance(value, str) or not value.strip():
        return None
    return " ".join(value.split())


def _identity_context(value):
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return int(number) if number.is_integer() else number


def _workload_identity(row):
    if not isinstance(row, dict):
        row = {}
    return {
        "model": _identity_text(row.get("model")),
        "context": _identity_context(row.get("context")),
        "device": _identity_text(row.get("device")),
    }


def _same_workload(floor_row, measured_row):
    floor = _workload_identity(floor_row)
    measured = _workload_identity(measured_row)
    return all(floor[key] is not None and floor[key] == measured[key] for key in ("model", "context", "device"))


def is_measured_decode_row(row):
    """A measured decode-throughput attribution row that can join a model roofline."""
    return (row.get("unit") == "tok/s" and row.get("prov") == "measured"
            and "decode" in str(row.get("label") or "").lower() and _pos_float(row.get("value")) is not None)


def _is_physical_headroom(row):
    tool_kind = row.get("tool_kind") or row.get("tool") or ""
    if tool_kind in _BOUNDS_HEADROOM_TOOLS:
        return True
    # A GB/s headroom row may compare effective throughput with a benchmark
    # calibration (e.g. EXL3), not with a limit on physical DRAM traffic.
    return row.get("unit") == "launches/s" and "DRAM floor" in str(row.get("label") or "")


def gate_report(report, *, gap_threshold=TRACE_GAP):
    """Automatic Trace-vs-Physical-Bound anomaly gate for an xray report.

    Evaluates physical-bound receipts (physical-bounds, rank-timeline, mem-cliff,
    roofline, kernel-roofline), DRAM-floor launch headroom rows, and
    cross-receipt model-roofline vs measured decode throughput joins.
    """
    gap = _finite(gap_threshold, "gap_threshold")
    if _compare(gap, 1) <= 0:
        raise ValueError("gap_threshold: must be > 1")
    anomalies = []
    seen = set()
    checks = 0
    workloads = report.get("workloads") if isinstance(report.get("workloads"), dict) else {}

    def record(kind, label, src, detail, *, ratio=None, threshold=None):
        key = (kind, label, src)
        if key in seen:
            return
        seen.add(key)
        entry = {"kind": kind, "severity": "error", "label": label, "src": src, "detail": detail}
        if ratio is not None:
            entry["ratio"] = round(ratio, 4)
        if threshold is not None:
            entry["threshold"] = threshold
        anomalies.append(entry)

    decode_floors = []
    measured_decode = []
    for row in report.get("attribution") or ():
        if not isinstance(row, dict):
            continue
        tk = row.get("tool_kind") or row.get("tool") or ""
        label = str(row.get("label") or "")
        unit = row.get("unit")
        src = str(row.get("src") or "")
        note = str(row.get("note") or "")
        val = _pos_float(row.get("value"))

        if tk == "coreglass:physical-bounds":
            if unit == "x" and label.endswith(" trace / byte floor") and val is not None:
                checks += 1
                if _compare(val, 1) < 0:
                    record("below-bound", label, src,
                           f"Observed collective span is {val:.4g}x the byte floor (< 1x); check bytes, bandwidth, and timestamp scope.",
                           ratio=val, threshold=1.0)
                elif _compare(val, gap) >= 0:
                    record("trace-exceeds-bound", label, src,
                           f"Observed collective span is {val:.4g}x the byte floor (>= {gap:g}x); check rank stagger, host stalls, and protocol latency before blaming the link.",
                           ratio=val, threshold=gap)
            elif unit == "x" and label.endswith(" K padding"):
                # Advisory only: padding is not a physical bound, so it must not satisfy fail-closed gating.
                if "excess-padding" in note:
                    record("excess-padding", label, src, note, ratio=val)
            elif unit == "%" and label.endswith(" wall RPS CV"):
                # Advisory only: jitter explains a gap but establishes no floor or ceiling itself.
                if "GPU compute repeats within the stability limit" in note:
                    record("wall-only-jitter", label, src, note)
        elif tk == "coreglass:rank-timeline":
            if unit == "x" and label.endswith(" window / byte floor") and val is not None:
                checks += 1
                if _compare(val, 1) < 0:
                    record("below-bound", label, src,
                           f"Collective window is {val:.4g}x the byte floor (< 1x); check trace scope and byte counts.",
                           ratio=val, threshold=1.0)
                elif _compare(val, gap) >= 0:
                    record("trace-exceeds-bound", label, src,
                           f"Collective window is {val:.4g}x the byte floor (>= {gap:g}x); {note}.",
                           ratio=val, threshold=gap)
            elif unit == "us" and label.endswith(" arrival spread"):
                # The companion window/byte-floor row is the evaluated bound; this row only carries its diagnosis.
                for kind in ("below-bound", "stagger-dominated", "unattributed"):
                    if note.startswith(f"{kind};"):
                        record(kind, label, src, note)
                        break
        elif tk == "coreglass:mem-cliff":
            if unit == "x" and label.endswith(" DRAM saturation") and val is not None:
                checks += 1
                if _compare(val, 1) > 0 or note.startswith("above-roof;"):
                    record("above-roof", label, src,
                           f"Achieved DRAM bandwidth is {val:.4g}x the peak roof (> 1x); check counter scope or calibration.",
                           ratio=val, threshold=1.0)
        elif tk == "coreglass:model-roofline" and label == "decode latency floor" and unit == "ms" and val is not None:
            decode_floors.append((src, val, note, workloads.get(src) or {}))
        elif is_measured_decode_row(row):
            measured_decode.append((src, label, val, workloads.get(src) or {}))

    for row in report.get("headroom") or ():
        if not isinstance(row, dict) or not _is_physical_headroom(row):
            continue
        ceiling = _pos_float(row.get("ceiling"))
        value = _pos_float(row.get("value"))
        if ceiling is None or value is None:
            continue
        checks += 1
        ratio = ceiling / value
        label = str(row.get("label") or "")
        src = str(row.get("src") or "")
        unit = str(row.get("unit") or "")
        if _compare(ratio, 1) < 0:
            kind = "above-roof" if unit == "GB/s" else "below-bound"
            record(kind, label, src,
                   f"Observed {value:.4g} {unit} exceeds physical ceiling {ceiling:.4g} {unit} ({ratio:.4g}x floor); check counts, calibration, and timestamp scope.",
                   ratio=ratio, threshold=1.0)
        elif _compare(ratio, gap) >= 0:
            record("trace-exceeds-bound", label, src,
                   f"Observed {value:.4g} {unit} is {ratio:.4g}x slower than physical ceiling {ceiling:.4g} {unit} (>= {gap:g}x); inspect host stalls, launch gaps, and compiler refusals before blaming hardware bandwidth or compute.",
                   ratio=ratio, threshold=gap)

    for floor_src, floor_ms, _, floor_workload in decode_floors:
        ceiling_tok_s = 1000.0 / floor_ms
        for meas_src, meas_label, tok_s, measured_workload in measured_decode:
            if not _same_workload(floor_workload, measured_workload):
                continue
            checks += 1
            ratio = ceiling_tok_s / tok_s
            joined_label = f"{meas_label} vs {floor_src} decode floor"
            if _compare(ratio, 1) < 0:
                record("below-bound", joined_label, meas_src,
                       f"Measured decode {tok_s:.4g} tok/s exceeds modeled physical ceiling {ceiling_tok_s:.4g} tok/s ({ratio:.4g}x floor); check quantization, profile calibration, and token accounting.",
                       ratio=ratio, threshold=1.0)
            elif _compare(ratio, gap) >= 0:
                record("trace-exceeds-bound", joined_label, meas_src,
                       f"Measured decode {tok_s:.4g} tok/s is {ratio:.4g}x slower than modeled physical ceiling {ceiling_tok_s:.4g} tok/s (>= {gap:g}x); inspect host stalls, launch gaps, and compiler refusals before blaming memory bandwidth.",
                       ratio=ratio, threshold=gap)

    return {
        "schema": BOUNDS_GATE_SCHEMA,
        "prov": "modeled",
        "ok": not anomalies,
        "gap_threshold": gap,
        "checks_evaluated": checks,
        "anomalies": anomalies,
    }


def bounds_gate_failure(gate):
    """Reason string when `--bounds-gate` fails (anomalies found or zero bounds checked), else None."""
    if not isinstance(gate, dict):
        return "bounds-gate: no gate report produced"
    if gate.get("checks_evaluated", 0) == 0:
        return "bounds-gate: no physical-bound checks could be evaluated from these receipts"
    anomalies = gate.get("anomalies") or []
    if not anomalies:
        return None
    head = anomalies[0]
    more = f" (+{len(anomalies) - 1} more)" if len(anomalies) > 1 else ""
    return f"bounds-gate: {head['kind']} on '{head['label']}' ({head['src']}): {head['detail']}{more}"
