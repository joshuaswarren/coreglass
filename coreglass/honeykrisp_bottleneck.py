"""Honeykrisp / Vulkan shader & pipeline-stat + Trace-vs-Physical-Bound bottleneck report.

Correlates measured Vulkan / Honeykrisp execution traces (``MLX_OMARCHY_GPU_PROFILE``
NDJSON, ``GGML_VK_PERF_LOGGER=1`` stderr, ``HK_FRAME_ANATOMY`` logs, ``vulkan-trace/1``,
``omarchy-mlx`` op-census) with shader/pipeline compiler statistics
(``AGX_MESA_DEBUG=shaderdb``, ``GGML_VK_PIPELINE_STATS``, Fossilize CSV,
``RADV_DEBUG=shaderstats``, ``INTEL_DEBUG=cs``) against a calibrated hardware physical
envelope (peak compute ``F``, peak memory bandwidth ``BW``, arithmetic-intensity ridge
``F / BW``, and GPU core count — e.g. ``m5-max``: 40 cores, 65 TFLOP/s BF16 NAX,
560 GB/s DRAM).

Every raw counter keeps ``prov: "measured"``; physical ceilings carry the calibration's
provenance (``replay``/``measured``); saturation percentages, headroom factors, occupancy
cliffs, and regime classifications carry ``prov: "modeled"``. An unmeasured axis stays
``"not-captured"`` — never filled with a guess.

Report schema: ``coreglass/vk-bottleneck/v1``. Exit 1 on findings.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from . import (
    exl3_kernels,
    ggml_timings,
    matmul_rate,
    model_stats,
    pipeline_stats,
    roofline,
    vulkan_stats,
    xray,
)

SCHEMA = "coreglass/vk-bottleneck/v1"

# Saturation / bottleneck thresholds — explicit, documented, never hidden.
BW_SATURATED_PCT = 75.0
BW_STARVED_PCT = 40.0
COMPUTE_SATURATED_PCT = 75.0
COMPUTE_STARVED_PCT = 35.0
GPU_BUSY_LOW_PCT = 60.0
GPU_BUSY_HEALTHY_PCT = 85.0
GRID_STARVED_PCT = 15.0
AGX_OCC_LOW_PCT = 50.0
AGX_OCC_REDUCED_PCT = 75.0
AGX3_CARRIER_WARN_PCT = 5.0

# Unambiguous GPU core counts for bundled Proofline hardware profiles.
# Marketing names with multiple core-count SKUs (e.g. M1 Max 24/32, M2 Max 30/38)
# are intentionally omitted unless explicitly supplied via --gpu-cores or receipt meta.
_PROFILE_CORES = {
    "m5-max": 40,
    "m1-ultra": 64,
    "rx9070": 56,
    "b60": 20,
    "gb10": 48,
    "rtx3090": 82,
}

# Hardware device/chip patterns -> bundled roofline profile stem.
_DEVICE_PROFILES = (
    (r"\bapple\s+m5\s+max\b|\bg17c\b|\bg18c\b", "m5-max"),
    (r"\bapple\s+m1\s+ultra\b", "m1-ultra"),
    (r"\brx\s+9070\b(?!\s+(?:xt|gre)\b)", "rx9070"),
    (r"\barc\s+pro\s+b60\b", "b60"),
    (r"\bgb10\b|\bdgx\s+spark\b", "gb10"),
    (r"\brtx\s+3090\b(?!\s+ti\b)", "rtx3090"),
)

# Apple silicon codename aliases so e.g. "Apple G17C" (HK_FRAME_ANATOMY) and
# "Apple M5 Max (G17C)" (MLX_OMARCHY_GPU_PROFILE) share one device identity,
# while truly different GPUs (M5 Max vs M2 Max) stay distinct.
_APPLE_FAMILY_ALIASES = (
    (r"\bapple\s+m5\s+max\b|\bg17c\b|\bg18c\b", "apple:m5-max"),
    (r"\bapple\s+m5\s+pro\b|\bg17s\b|\bg18s\b", "apple:m5-pro"),
    (r"\bapple\s+m5\s+ultra\b|\bg17d\b|\bg18d\b", "apple:m5-ultra"),
    (r"\bapple\s+m5\b|\bg17g\b|\bg18g\b", "apple:m5"),
    (r"\bapple\s+m4\s+max\b|\bg16c\b", "apple:m4-max"),
    (r"\bapple\s+m4\s+pro\b|\bg16s\b", "apple:m4-pro"),
    (r"\bapple\s+m4\b|\bg16g\b", "apple:m4"),
    (r"\bapple\s+m3\s+ultra\b|\bg15d\b", "apple:m3-ultra"),
    (r"\bapple\s+m3\s+max\b|\bg15c\b", "apple:m3-max"),
    (r"\bapple\s+m3\s+pro\b|\bg15s\b", "apple:m3-pro"),
    (r"\bapple\s+m3\b|\bg15g\b", "apple:m3"),
    (r"\bapple\s+m2\s+ultra\b|\bg14d\b", "apple:m2-ultra"),
    (r"\bapple\s+m2\s+max\b|\bg14c\b", "apple:m2-max"),
    (r"\bapple\s+m2\s+pro\b|\bg14s\b", "apple:m2-pro"),
    (r"\bapple\s+m2\b|\bg14g\b", "apple:m2"),
    (r"\bapple\s+m1\s+ultra\b|\bg13d\b", "apple:m1-ultra"),
    (r"\bapple\s+m1\s+max\b|\bg13c\b", "apple:m1-max"),
    (r"\bapple\s+m1\s+pro\b|\bg13s\b", "apple:m1-pro"),
    (r"\bapple\s+m1\b|\bg13g\b", "apple:m1"),
)

_COOPMAT_NAME = re.compile(r"coopmat|nax", re.IGNORECASE)
_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "info": 3}


def _plain(text):
    return re.sub(r"\s+", " ", re.sub(r"\((?:r|tm)\)", "", str(text or "").lower())).strip()


def _device_identity(device):
    """Canonical physical-GPU identity for mixed-device validation."""
    plain = _plain(device)
    for pattern, stem in _DEVICE_PROFILES:
        if re.search(pattern, plain):
            return f"profile:{stem}"
    for pattern, family in _APPLE_FAMILY_ALIASES:
        if re.search(pattern, plain):
            return family
    base = re.sub(r"\s*\([^)]*\)", "", plain).strip()
    return f"raw:{base or plain}"


def _round(value, digits=2):
    if value is None or not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _ratio(num, den):
    if num is None or den is None or den <= 0 or num <= 0:
        return None
    val = num / den
    return round(val, 3) if math.isfinite(val) else None


def _resolve_profile(gpu, devices, gpu_cores=None):
    """Resolve the hardware physical-bound calibration and core count.

    Returns ``(profile_dict_or_None, resolved_gpu_cores_or_None, source_note)``.
    """
    profile, stem, matched_by = None, None, None
    if gpu:
        profile = roofline.load_profile(gpu)
        slug = str(gpu).lower().replace("-", "").replace(" ", "")
        stem = next((p for p in roofline.profiles() if p.replace("-", "") == slug), None)
        matched_by = f"--gpu {gpu}"
    else:
        for dev in devices:
            plain = _plain(dev)
            for pattern, candidate in _DEVICE_PROFILES:
                if re.search(pattern, plain):
                    profile = roofline.load_profile(candidate)
                    stem = candidate
                    matched_by = f"auto-detected from device {dev!r}"
                    break
            if profile is not None:
                break

    cores = None
    cores_src = None
    if gpu_cores is not None:
        if type(gpu_cores) is not int or gpu_cores < 1:
            raise ValueError("gpu_cores must be a positive integer")
        cores, cores_src = gpu_cores, "--gpu-cores"
    elif stem in _PROFILE_CORES:
        cores, cores_src = _PROFILE_CORES[stem], f"profile:{stem}"
    elif profile is not None and isinstance(profile.get("gpu_cores"), int) and profile["gpu_cores"] > 0:
        cores, cores_src = profile["gpu_cores"], "profile"
    else:
        for dev in devices:
            if (found := exl3_kernels.cores(dev)) is not None:
                cores, cores_src = found, f"device:{dev}"
                break

    if profile is None:
        return None, cores, ("no calibrated physical roof loaded; pass --gpu m5-max (or another bundled "
                             f"profile: {', '.join(roofline.profiles())}, or a Proofline .json calibration)")

    peak_f = float(profile["F"])
    peak_bw = float(profile["BW"])
    block = {
        "name": profile.get("name") or profile.get("device_name") or str(gpu),
        "profile_key": stem,
        "vendor": profile.get("vendor"),
        "precision": profile.get("tensor_gemm_dtype"),
        "peak_tflops": round(peak_f / 1e12, 3),
        "peak_bw_gbs": round(peak_bw / 1e9, 2),
        "ridge_flops_per_byte": round(peak_f / peak_bw, 2),
        "gpu_cores": cores,
        "gpu_cores_source": cores_src,
        "prov": profile.get("prov", "replay"),
        "matched_by": matched_by,
        "calibration": profile.get("calibration"),
    }
    return block, cores, None


def _extract_gpu_profile(path, text):
    """Extract structured trace, rate, host-overhead, untimed, and dispatch data from an
    ``MLX_OMARCHY_GPU_PROFILE`` NDJSON capture."""
    records, bad = xray._jsonl(text)
    if not records or records[0].get("k") != "meta":
        return None
    meta = records[0]
    names = next((r.get("names") for r in records if r.get("k") == "kn"), None) or []
    period = xray._period(meta)
    spans, timed, ends = xray._mlx_gpu_spans(records, meta, names, period) if period else ([], [], {})
    rec = xray._mlx_gpu_profile(records, bad, path)
    end = next((r for r in reversed(records) if r.get("k") == "end"), {})
    tickless = [r for r in records if r.get("k") == "d" and not (xray._finite(r.get("t0")) and xray._finite(r.get("t1")))]
    dispatches = xray._mlx_dispatches(spans, timed, names, tickless)

    gpu_tl = next((t for t in rec.get("timeline", []) if t.get("track") == "gpu"), None)
    host_wall_ns = (end["t"] - meta["host_t0"]) if xray._finite(end.get("t")) and xray._finite(meta.get("host_t0")) else 0
    host_costs = {}
    for k, (field, label) in xray._MLX_HOST.items():
        ns = sum(r[field] for r in records if r.get("k") == k and xray._finite(r.get(field)))
        if ns > 0:
            host_costs[label] = round(ns / 1e6, 3)

    # Decode weight-read bandwidth (QmmVec + EXL3 GEMV)
    decode_rows_raw, decode_left = matmul_rate.decode(dispatches)
    exl3_rows_raw, _ = exl3_kernels.gemv(dispatches)
    decode_entries = []
    dec_lo_bytes = dec_hi_bytes = dec_ns = 0.0
    for r in decode_rows_raw:
        if r["ns"] > 0:
            lo_gbs = r["bytes"][0] / r["ns"]
            hi_gbs = r["bytes"][1] / r["ns"]
            dec_lo_bytes += r["bytes"][0]
            dec_hi_bytes += r["bytes"][1]
            dec_ns += r["ns"]
            decode_entries.append({
                "label": r["label"], "calls": r["calls"], "gpu_ms": round(r["ns"] / 1e6, 3),
                "achieved_gbs": round(lo_gbs, 2), "at_most_gbs": round(hi_gbs, 2),
                "prov": "modeled", "src": str(path),
            })
    for r in exl3_rows_raw:
        if r["ns"] > 0:
            lo_b = r["calls"][0] * r["bytes"][0]
            hi_b = r["calls"][1] * r["bytes"][1]
            dec_lo_bytes += lo_b
            dec_hi_bytes += hi_b
            dec_ns += r["ns"]
            decode_entries.append({
                "label": f"EXL3 {r['way']} {r['outputs']} out", "calls": r["calls"][0],
                "gpu_ms": round(r["ns"] / 1e6, 3),
                "achieved_gbs": round(lo_b / r["ns"], 2), "at_most_gbs": round(hi_b / r["ns"], 2),
                "prov": "modeled", "src": str(path),
            })

    # Prefill compute throughput (QmmPrefill)
    prefill_rows_raw, prefill_left = matmul_rate.prefill(dispatches)
    prefill_entries = []
    pf_lo_flop = pf_hi_flop = pf_ns = pf_coop_ns = 0.0
    for r in prefill_rows_raw:
        if r["ns"] > 0:
            lo_tf = (r["flop"][0] / r["ns"]) / 1e3
            hi_tf = (r["flop"][1] / r["ns"]) / 1e3
            pf_lo_flop += r["flop"][0]
            pf_hi_flop += r["flop"][1]
            pf_ns += r["ns"]
            pf_coop_ns += sum(ns for kname, ns in r["kernels"].items() if _COOPMAT_NAME.search(kname))
            prefill_entries.append({
                "label": r["label"], "calls": r["calls"], "gpu_ms": round(r["ns"] / 1e6, 3),
                "achieved_tflops": round(lo_tf, 3), "at_most_tflops": round(hi_tf, 3),
                "kernels": [k for k, _ in r["kernels"].most_common(3)],
                "prov": "modeled", "src": str(path),
            })

    # Untimed dispatches (Honeykrisp first-of-submission missing timestamps)
    untimed_rows = matmul_rate.untimed(dispatches)
    untimed_count = sum(r["calls"] for r in untimed_rows)
    untimed_first = sum(1 for d in dispatches if d.ns <= 0 and d.gap_ns is not None)
    untimed_gap_ms = round(sum(sum(r["gaps"]) for r in untimed_rows) / 1e6, 3)

    # Top GPU kernels by measured GPU time
    top_kernels = [
        {"kernel": a["label"], "gpu_ms": a["value"], "share_pct": round(100.0 * a["share"], 1),
         "note": a.get("note"), "src": str(path)}
        for a in rec.get("attribution", [])
        if a.get("component") == "gpu" and a.get("unit") == "ms" and a.get("share") is not None
    ]

    barriers = end.get("barriers")
    barriers_skipped = end.get("barriers_skipped")
    total_disp = end.get("dispatches") or len(dispatches)

    return {
        "kind": "gpu-profile",
        "src": str(path),
        "device": meta.get("device"),
        "gpu_busy_ms": gpu_tl["busy_ms"] if gpu_tl else None,
        "wall_ms": gpu_tl["wall_ms"] if gpu_tl else None,
        "gpu_busy_pct": gpu_tl["busy_pct"] if gpu_tl else None,
        "spans": gpu_tl["spans"] if gpu_tl else len(dispatches),
        "p99_us": gpu_tl["p99_us"] if gpu_tl else None,
        "host_wall_ms": round(host_wall_ns / 1e6, 3) if host_wall_ns > 0 else None,
        "host_costs_ms": host_costs,
        "dispatches_total": total_disp,
        "submissions": end.get("submissions"),
        "barriers": barriers,
        "barriers_skipped": barriers_skipped,
        "untimed": {"count": untimed_count, "first_of_submit": untimed_first, "gap_ms": untimed_gap_ms,
                    "top": [{"kernel": r["kernel"], "calls": r["calls"],
                             "gap_ms": round(sum(r["gaps"]) / 1e6, 3)} for r in untimed_rows[:5]]},
        "decode": {"entries": decode_entries, "ns": dec_ns, "lo_bytes": dec_lo_bytes, "hi_bytes": dec_hi_bytes,
                   "unbounded_ms": round(sum(decode_left.values()) / 1e6, 3)},
        "prefill": {"entries": prefill_entries, "ns": pf_ns, "lo_flop": pf_lo_flop, "hi_flop": pf_hi_flop,
                    "coopmat_ns": pf_coop_ns, "unbounded_ms": round(sum(prefill_left.values()) / 1e6, 3)},
        "dispatches_obj": dispatches,
        "top_kernels": top_kernels,
        "flags": rec.get("flags", []),
    }


def _extract_ggml_timings(path, text):
    """Extract structured matmul compute/decode rates & fixed dispatch cost from ``GGML_VK_PERF_LOGGER=1``."""
    found = ggml_timings.parse(text)
    if not found:
        return None
    ops = [op for op in ggml_timings.merged(found["reports"]) if op.us > 0]
    if not ops:
        return None
    total_us = sum(op.us for op in ops)
    total_calls = sum(op.calls for op in ops)
    cheap = min(ops, key=lambda op: op.us / op.calls)
    fixed_us = cheap.us / cheap.calls

    decode_entries, prefill_entries = [], []
    dec_bytes = dec_ns = pf_flop = pf_ns = 0.0
    for op in ops:
        shape = ggml_timings.matmul(op)
        if shape is None:
            continue
        desc = f"{shape.inputs}x{shape.outputs} {shape.type}"
        if shape.matrices > 1:
            desc += f" x{shape.matrices}exp"
        if shape.rows * shape.batch > 1:
            fl = ggml_timings.flop(shape) * op.calls
            pf_flop += fl
            pf_ns += op.us * 1e3
            prefill_entries.append({
                "label": f"{shape.rows} rows, {desc}", "calls": op.calls,
                "gpu_ms": round(op.us / 1e3, 3),
                "achieved_tflops": round(fl / (op.us * 1e3) / 1e3, 3),
                "at_most_tflops": round(fl / (op.us * 1e3) / 1e3, 3),
                "kernels": [ggml_timings.kind(op)],
                "prov": "measured", "src": str(path),
            })
        elif (size := ggml_timings.matrix_bytes(shape)) is not None:
            b = size * op.calls
            dec_bytes += b
            dec_ns += op.us * 1e3
            decode_entries.append({
                "label": desc, "calls": op.calls, "gpu_ms": round(op.us / 1e3, 3),
                "achieved_gbs": round(b / (op.us * 1e3), 2),
                "at_most_gbs": round(b / (op.us * 1e3), 2),
                "prov": "modeled", "src": str(path),
            })

    by_kind = {}
    for op in ops:
        k = ggml_timings.kind(op)
        prev = by_kind.get(k, [0, 0.0])
        by_kind[k] = [prev[0] + op.calls, prev[1] + op.us]
    top_kernels = [
        {"kernel": k, "gpu_ms": round(us / 1e3, 3), "share_pct": round(100.0 * us / total_us, 1),
         "note": f"{calls} dispatches, {us / calls:.1f} us/dispatch", "src": str(path)}
        for k, (calls, us) in sorted(by_kind.items(), key=lambda kv: -kv[1][1])[:12]
    ]

    return {
        "kind": "vulkan-timings",
        "src": str(path),
        "device": found["devices"][0] if len(found["devices"]) == 1 else None,
        "gpu_busy_ms": round(total_us / 1e3, 3),
        "wall_ms": None,
        "gpu_busy_pct": None,
        "spans": total_calls,
        "fixed_dispatch_us": round(fixed_us, 3),
        "fixed_dispatch_share_pct": round(100.0 * fixed_us * total_calls / total_us, 1) if total_us else None,
        "cheapest_op": cheap.name,
        "decode": {"entries": decode_entries, "ns": dec_ns, "lo_bytes": dec_bytes, "hi_bytes": dec_bytes,
                   "unbounded_ms": 0.0},
        "prefill": {"entries": prefill_entries, "ns": pf_ns, "lo_flop": pf_flop, "hi_flop": pf_flop,
                    "coopmat_ns": 0.0, "unbounded_ms": 0.0},
        "top_kernels": top_kernels,
        "flags": [],
    }


def _extract_hk_anatomy(path, text):
    """Extract Honeykrisp ``HK_FRAME_ANATOMY`` stream timing, NAX engagement, CPU submit cost,
    program shader stats, and compute workgroup grid sizes."""
    rec = xray._hk_anatomy(text, path)
    if rec is None:
        return None
    submits_cpu_ns = []
    compute_dur_us = nax_dur_us = 0.0
    progs = {}
    grid_dispatches = []
    for ln in text.splitlines():
        if ln.startswith("#"):
            continue
        if m := xray._HKFA_SUBMIT.match(ln):
            cpu = int(m[7])
            if cpu >= 0:
                submits_cpu_ns.append(cpu)
            continue
        if m := xray._HKFA_COMPUTE.match(ln):
            is_nax = m[10] == "1"
            us = {k: float(v) for k, v in xray._HKFA_US.findall(ln)}
            dur_us = us.get("dur_us") or 0.0
            compute_dur_us += dur_us
            if is_nax:
                nax_dur_us += dur_us
            found_progs = xray._HKFA_PROG.findall(ln)
            per_prog_ns = (dur_us * 1e3 / len(found_progs)) if (dur_us > 0 and found_progs) else 0.0
            for p in found_progs:
                kind, h, d, i, g, t, sp, sc, _ss, n_thr, w_grp, _x = p
                entry = progs.setdefault((kind, h), {
                    "name": f"{kind} program {h}", "isa": "agx", "source": str(path),
                    "fields": {"instrs": int(i), "gprs": int(g), "threads": int(t),
                               "spills": int(sp), "fills": 0,
                               **({"scratch": int(sc)} if sc != "" else {})},
                    "matrix": False,
                })
                entry["matrix"] = entry["matrix"] or is_nax
                if w_grp != "" and int(w_grp) > 0 and per_prog_ns > 0:
                    grid_dispatches.append((f"{kind} program {h}", int(w_grp), per_prog_ns))
            continue
        if m := xray._HKFA_RENDER.match(ln):
            for p in xray._HKFA_PROG.findall(ln):
                kind, h, _d, i, g, t, sp, sc, *_ = p
                progs.setdefault((kind, h), {
                    "name": f"{kind} program {h}", "isa": "agx", "source": str(path),
                    "fields": {"instrs": int(i), "gprs": int(g), "threads": int(t),
                               "spills": int(sp), "fills": 0,
                               **({"scratch": int(sc)} if sc != "" else {})},
                    "matrix": False,
                })

    gpu_tl = next((t for t in rec.get("timeline", []) if t.get("track") == "gpu"), None)
    meta = rec.get("meta") or {}
    chip = meta.get("chip")
    n_c = meta.get("compute_streams") or 0
    n_mat = meta.get("matrix_streams") or 0
    return {
        "kind": "frame-anatomy",
        "src": str(path),
        "device": f"Apple {chip}" if chip else None,
        "chip": chip,
        "ts_mode": meta.get("ts_mode"),
        "gpu_busy_ms": gpu_tl["busy_ms"] if gpu_tl else None,
        "wall_ms": gpu_tl["wall_ms"] if gpu_tl else None,
        "gpu_busy_pct": gpu_tl["busy_pct"] if gpu_tl else None,
        "spans": gpu_tl["spans"] if gpu_tl else meta.get("streams", 0),
        "compute_streams": n_c,
        "matrix_streams": n_mat,
        "nax_stream_share_pct": round(100.0 * n_mat / n_c, 1) if n_c else None,
        "nax_time_share_pct": round(100.0 * nax_dur_us / compute_dur_us, 1) if compute_dur_us > 0 else None,
        "cpu_submit_ms": round(sum(submits_cpu_ns) / 1e6, 3) if submits_cpu_ns else None,
        "submits": len(submits_cpu_ns),
        "shaders": list(progs.values()),
        "grid_dispatches": grid_dispatches,
        "flags": rec.get("flags", []),
    }


def _normalize_shader(name, isa, fields, src, *, matrix=None):
    """Normalize one shader/pipeline compiler record with occupancy & AGX3 stall ratios."""
    f = dict(fields)
    spills = (f.get("spills") or 0) + (f.get("fills") or 0) + (f.get("spilled_vgprs") or 0) + (f.get("spilled_sgprs") or 0)
    regs = f.get("vgprs") if isa == "amd" else f.get("grf") if isa == "intel" else f.get("gprs", f.get("registers"))
    instrs = f.get("instrs", f.get("instructions"))
    native = f.get("native")
    denom = native if (native and native > 0) else instrs
    carriers = f.get("carriers")
    carriers_pct = round(100.0 * carriers / denom, 2) if (carriers is not None and denom and denom > 0) else None
    alu = f.get("alu")
    alu_pct = round(100.0 * alu / instrs, 1) if (alu is not None and instrs and instrs > 0) else None

    row = {"isa": isa, "fields": f}
    if isa == "agx":
        occ = vulkan_stats.occupancy_agx(row)
    elif isa == "amd":
        amd_row = dict(f)
        if "subgroups_per_simd" in amd_row and "max_waves" not in amd_row:
            amd_row["max_waves"] = amd_row["subgroups_per_simd"]
        occ = vulkan_stats.occupancy_amd(amd_row)
    elif isa == "intel":
        occ = vulkan_stats.occupancy_xe(row)
    else:
        occ = None

    out = {
        "name": name,
        "isa": isa,
        "src": src,
        "registers": regs,
        "uniforms": f.get("uniforms"),
        "instructions": instrs,
        "code_bytes": f.get("code_size"),
        "spills": spills,
        "spill_known": ("spilled_vgprs" in f) if isa == "amd" else ("spills" in f),
        "scratch_bytes": f.get("scratch"),
        "threads": f.get("threads"),
        "occupancy": occ,
        "alu": alu,
        "alu_share_pct": alu_pct,
        "fscib": f.get("fscib"),
        "ic": f.get("ic"),
        "loops": f.get("loops"),
        "preamble_inst": f.get("preamble_inst"),
    }
    if matrix is not None:
        out["matrix"] = matrix
    agx3 = {k: f[k] for k in ("native", "native_ldimm", "carriers", "cf_drains", "loop_cf_drains",
                              "staging_copies", "loop_immediates", "loop_uniform_copies",
                              "texture_operations") if k in f}
    if carriers_pct is not None:
        agx3["carriers_pct"] = carriers_pct
    if agx3:
        out["agx3"] = agx3
    return out


def _collect_inputs(paths):
    """Parse all supplied files into traces, shader stats, devices, sources, caveats, and skipped."""
    traces, shaders, devices, sources, caveats, skipped = [], [], [], [], [], []
    seen_shaders = set()

    def add_shader(entry):
        key = (entry["name"], entry["isa"], entry["registers"], entry["instructions"],
               entry["spills"], entry["scratch_bytes"], entry["threads"],
               tuple(sorted((entry.get("agx3") or {}).items())))
        if key not in seen_shaders:
            seen_shaders.add(key)
            shaders.append(entry)

    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_file():
            raise ValueError(f"no such file: {p}")
        src = str(p)
        text = p.read_text(encoding="utf-8", errors="replace")
        claimed = False

        # 1. Pipeline statistics (GGML_VK_PIPELINE_STATS or Fossilize CSV) — can coexist with perf logger!
        if pstats := pipeline_stats.parse(text):
            claimed = True
            for r in pstats["rows"]:
                add_shader(_normalize_shader(r["stage"], r["isa"], r["fields"], src))
            caveats.extend(pstats["flags"])

        # 2. GGML_VK_PERF_LOGGER=1
        if gt := _extract_ggml_timings(src, text):
            claimed = True
            traces.append(gt)
            if gt["device"]:
                devices.append(gt["device"])

        # 3. MLX_OMARCHY_GPU_PROFILE NDJSON
        if not claimed and (gp := _extract_gpu_profile(src, text)):
            claimed = True
            traces.append(gp)
            if gp["device"]:
                devices.append(gp["device"])
            caveats.extend(gp["flags"])

        # 4. HK_FRAME_ANATOMY log
        if not claimed and (ha := _extract_hk_anatomy(src, text)):
            claimed = True
            traces.append(ha)
            if ha["device"]:
                devices.append(ha["device"])
            for sh in ha["shaders"]:
                add_shader(_normalize_shader(sh["name"], sh["isa"], sh["fields"], src, matrix=sh["matrix"]))
            if ha.get("ts_mode") == "all":
                caveats.append("HK_FRAME_ANATOMY ts=all forces host-prefix waits on cross-engine steps; "
                               "use HK_FRAME_ANATOMY_TS=edges or none for end-to-end timing")
            caveats.extend(ha["flags"])

        # 5. Mesa shaderdb / RADV shaderstats / Intel Xe CS SIMD
        if not claimed:
            sd_rows = xray.parse_shaderdb_text(text, src)
            if sd_rows:
                claimed = True
                for i, r in enumerate(sd_rows, 1):
                    name = r["stage"]
                    if not xray._SHADER_NAME.match(r["raw"]) and r["isa"] == "agx":
                        name = f"{name} #{i}"
                    add_shader(_normalize_shader(name, r["isa"], r["fields"], src))

        # 6. Fallback to generic xray.parse for vulkan-trace/1, op-census, vulkan-compile-stats/1
        if not claimed:
            try:
                rec = xray.parse(src)
            except ValueError as exc:
                skipped.append({"src": src, "error": str(exc)})
                continue
            if rec is not None and rec["kind"] in ("timeline", "op-census", "compile-stats"):
                claimed = True
                meta = rec.get("meta") or {}
                if dev := meta.get("device") or meta.get("chip"):
                    devices.append(str(dev))
                gpu_tl = next((t for t in rec.get("timeline", []) if t.get("track") == "gpu"), None)
                busy_head = next((h for h in rec.get("headroom", []) if "busy" in h.get("label", "").lower()), None)
                top_k = [
                    {"kernel": a["label"], "gpu_ms": a["value"],
                     "share_pct": round(100.0 * a["share"], 1) if a.get("share") is not None else None,
                     "note": a.get("note"), "src": src}
                    for a in rec.get("attribution", []) if a.get("component") == "gpu" and a["unit"] == "ms"
                ][:12]
                host_share = next((round(100.0 * a["share"], 1) for a in rec.get("attribution", [])
                                   if a.get("component") == "host" and a.get("share") is not None), None)
                traces.append({
                    "kind": rec["kind"], "src": src, "device": meta.get("device"),
                    "gpu_busy_ms": gpu_tl["busy_ms"] if gpu_tl else None,
                    "wall_ms": gpu_tl["wall_ms"] if gpu_tl else None,
                    "gpu_busy_pct": (gpu_tl["busy_pct"] if gpu_tl
                                     else busy_head["value"] if busy_head else None),
                    "spans": gpu_tl["spans"] if gpu_tl else None,
                    "host_share_pct": host_share,
                    "top_kernels": top_k,
                    "flags": rec.get("flags", []),
                })
                caveats.extend(rec.get("flags", []))

        if claimed:
            sources.append(src)
        else:
            skipped.append({"src": src, "error": "unrecognized Vulkan/Honeykrisp trace or shader statistics"})

    return {"traces": traces, "shaders": shaders, "devices": list(dict.fromkeys(devices)),
            "sources": sources, "caveats": list(dict.fromkeys(caveats)), "skipped": skipped}


def _axis_dram(traces, physical, top):
    """Axis 1: Trace decode / weight-read memory bandwidth vs physical DRAM ceiling."""
    entries = []
    lo_bytes = hi_bytes = ns = unbounded_ms = 0.0
    for tr in traces:
        dec = tr.get("decode")
        if not dec:
            continue
        entries.extend(dec["entries"])
        lo_bytes += dec["lo_bytes"]
        hi_bytes += dec["hi_bytes"]
        ns += dec["ns"]
        unbounded_ms += dec.get("unbounded_ms", 0.0)
    if ns <= 0 or not entries:
        return {"status": "not-captured", "prov": "modeled",
                "note": "no decode / one-row matmul weight-read spans in the supplied trace(s)"}
    achieved = round(lo_bytes / ns, 2)
    at_most = round(hi_bytes / ns, 2)
    peak = physical["peak_bw_gbs"] if physical else None
    sat = round(100.0 * achieved / peak, 1) if peak else None
    sat_hi = round(100.0 * at_most / peak, 1) if peak else None
    headroom = _ratio(peak, achieved) if peak else None

    if peak is None:
        status = "measured-no-roof"
    elif sat > 100.0:
        status = "above-roof"
    elif sat >= BW_SATURATED_PCT:
        status = "bandwidth-bound"
    elif sat >= BW_STARVED_PCT:
        status = "partial-bandwidth"
    else:
        status = "bandwidth-starved"

    ranked = sorted(entries, key=lambda e: -e["gpu_ms"])
    for e in ranked:
        if peak:
            e["saturation_pct"] = round(100.0 * e["achieved_gbs"] / peak, 1)
            e["headroom_factor"] = _ratio(peak, e["achieved_gbs"])
    return {
        "status": status, "prov": "modeled",
        "achieved_gbs": achieved, "at_most_gbs": at_most,
        "peak_bw_gbs": peak, "saturation_pct": sat, "saturation_at_most_pct": sat_hi,
        "headroom_factor": headroom, "gpu_ms": round(ns / 1e6, 3),
        "unbounded_ms": round(unbounded_ms, 3),
        "kernels": ranked[:top],
    }


def _axis_compute(traces, physical, top):
    """Axis 2: Trace prefill / multi-row compute throughput vs physical FLOP ceiling + NAX status."""
    entries = []
    lo_flop = hi_flop = ns = coop_ns = unbounded_ms = 0.0
    nax_stream_pct = nax_time_pct = None
    for tr in traces:
        pf = tr.get("prefill")
        if pf:
            entries.extend(pf["entries"])
            lo_flop += pf["lo_flop"]
            hi_flop += pf["hi_flop"]
            ns += pf["ns"]
            coop_ns += pf.get("coopmat_ns", 0.0)
            unbounded_ms += pf.get("unbounded_ms", 0.0)
        if tr.get("kind") == "frame-anatomy":
            if tr.get("nax_stream_share_pct") is not None:
                nax_stream_pct = tr["nax_stream_share_pct"]
            if tr.get("nax_time_share_pct") is not None:
                nax_time_pct = tr["nax_time_share_pct"]

    if ns <= 0 and nax_stream_pct is None:
        return {"status": "not-captured", "prov": "modeled",
                "note": "no multi-row prefill matmul or HK_FRAME_ANATOMY compute streams in the supplied trace(s)"}

    if ns <= 0:
        return {"status": "nax-telemetry-only", "prov": "measured",
                "nax_stream_share_pct": nax_stream_pct, "nax_time_share_pct": nax_time_pct,
                "peak_tflops": physical["peak_tflops"] if physical else None,
                "note": "HK_FRAME_ANATOMY reports NAX matrix stream share without matrix dimensions/FLOPs"}

    achieved = round((lo_flop / ns) / 1e3, 3)
    at_most = round((hi_flop / ns) / 1e3, 3)
    peak = physical["peak_tflops"] if physical else None
    sat = round(100.0 * achieved / peak, 1) if peak else None
    sat_hi = round(100.0 * at_most / peak, 1) if peak else None
    headroom = _ratio(peak, achieved) if peak else None
    coop_share = round(100.0 * coop_ns / ns, 1) if ns > 0 and coop_ns > 0 else (0.0 if ns > 0 else None)

    if peak is None:
        status = "measured-no-roof"
    elif sat > 100.0:
        status = "above-roof"
    elif sat >= COMPUTE_SATURATED_PCT:
        status = "compute-bound"
    elif sat >= COMPUTE_STARVED_PCT:
        status = "partial-compute"
    else:
        status = "compute-starved"

    ranked = sorted(entries, key=lambda e: -e["gpu_ms"])
    for e in ranked:
        if peak:
            e["saturation_pct"] = round(100.0 * e["achieved_tflops"] / peak, 1)
            e["headroom_factor"] = _ratio(peak, e["achieved_tflops"])
    return {
        "status": status, "prov": "modeled",
        "achieved_tflops": achieved, "at_most_tflops": at_most,
        "peak_tflops": peak, "saturation_pct": sat, "saturation_at_most_pct": sat_hi,
        "headroom_factor": headroom, "gpu_ms": round(ns / 1e6, 3),
        "unbounded_ms": round(unbounded_ms, 3),
        "coopmat_time_share_pct": coop_share,
        "nax_stream_share_pct": nax_stream_pct,
        "nax_time_share_pct": nax_time_pct,
        "shapes": ranked[:top],
    }


def _axis_activity(traces):
    """Axis 3: GPU busy share, host submit/begin/join cost, untimed-dispatch shadow, barriers."""
    busy_rows = [t for t in traces if t.get("gpu_busy_pct") is not None]
    fixed_rows = [t for t in traces if t.get("fixed_dispatch_us") is not None]
    if not busy_rows and not fixed_rows:
        return {"status": "not-captured", "prov": "modeled",
                "note": "no GPU timeline window or per-dispatch timing trace supplied"}

    out = {"prov": "modeled"}
    if busy_rows:
        # Prefer gpu-profile over frame-anatomy/census when multiple traces exist.
        primary = next((t for t in busy_rows if t["kind"] == "gpu-profile"), busy_rows[0])
        busy_pct = primary["gpu_busy_pct"]
        idle_pct = round(max(0.0, 100.0 - busy_pct), 1)
        out.update({
            "source_kind": primary["kind"],
            "gpu_busy_ms": primary.get("gpu_busy_ms"),
            "wall_ms": primary.get("wall_ms"),
            "gpu_busy_pct": busy_pct,
            "gpu_idle_pct": idle_pct,
            "headroom_factor": _ratio(100.0, busy_pct),
            "spans": primary.get("spans"),
            "submissions": primary.get("submissions"),
            "host_wall_ms": primary.get("host_wall_ms"),
            "host_costs_ms": primary.get("host_costs_ms") or {},
            "cpu_submit_ms": primary.get("cpu_submit_ms"),
        })
        if primary.get("host_costs_ms"):
            host_total = round(sum(primary["host_costs_ms"].values()), 3)
            out["host_total_ms"] = host_total
            if primary.get("host_wall_ms") and primary["host_wall_ms"] > 0:
                out["host_share_pct"] = round(100.0 * host_total / primary["host_wall_ms"], 1)
        elif primary.get("host_share_pct") is not None:
            out["host_share_pct"] = primary["host_share_pct"]
        if untimed := primary.get("untimed"):
            if untimed["count"]:
                out["untimed"] = untimed
        if primary.get("barriers") is not None and primary.get("dispatches_total"):
            out["barriers"] = primary["barriers"]
            out["barriers_skipped"] = primary.get("barriers_skipped")
            out["barriers_per_dispatch"] = round(primary["barriers"] / primary["dispatches_total"], 3)
        out["status"] = ("gpu-saturated" if busy_pct >= GPU_BUSY_HEALTHY_PCT
                         else "moderate-gaps" if busy_pct >= GPU_BUSY_LOW_PCT
                         else "host-or-gap-bound")
    else:
        ft = fixed_rows[0]
        out.update({
            "source_kind": ft["kind"],
            "gpu_busy_ms": ft["gpu_busy_ms"],
            "spans": ft["spans"],
            "fixed_dispatch_us": ft["fixed_dispatch_us"],
            "fixed_dispatch_share_pct": ft["fixed_dispatch_share_pct"],
            "cheapest_op": ft["cheapest_op"],
            "status": ("host-or-gap-bound" if (ft.get("fixed_dispatch_share_pct") or 0) >= 35.0
                       else "measured-timing-only"),
        })
    return out


def _axis_grid(traces, gpu_cores, top):
    """Axis 4: Workgroups per dispatch vs GPU core count (grid starvation)."""
    if not gpu_cores:
        return {"status": "not-captured", "prov": "modeled",
                "note": "GPU core count not known for this device; pass --gpu m5-max or --gpu-cores N"}
    total_ns = 0.0
    few = Counter()
    for tr in traces:
        if tr.get("dispatches_obj"):
            for d in tr["dispatches_obj"]:
                if d.ns <= 0:
                    continue
                total_ns += d.ns
                wg = math.prod(d.groups)
                if 0 < wg < gpu_cores:
                    few[(d.kernel, wg)] += d.ns
        elif tr.get("grid_dispatches"):
            for name, wg, ns in tr["grid_dispatches"]:
                total_ns += ns
                if 0 < wg < gpu_cores:
                    few[(name, wg)] += ns
    if total_ns <= 0:
        return {"status": "not-captured", "prov": "modeled",
                "gpu_cores": gpu_cores,
                "note": "no dispatch workgroup geometry in the supplied trace(s)"}
    starved_ns = sum(few.values())
    starved_pct = round(100.0 * starved_ns / total_ns, 1)
    top_starved = [
        {"kernel": k, "workgroups": wg, "gpu_cores": gpu_cores,
         "idle_core_pct": round(100.0 * (gpu_cores - wg) / gpu_cores, 1),
         "gpu_ms": round(ns / 1e6, 3), "share_pct": round(100.0 * ns / total_ns, 1)}
        for (k, wg), ns in few.most_common(top)
    ]
    return {
        "status": "grid-starved" if starved_pct >= GRID_STARVED_PCT else "well-filled",
        "prov": "modeled",
        "gpu_cores": gpu_cores,
        "starved_time_pct": starved_pct,
        "starved_gpu_ms": round(starved_ns / 1e6, 3),
        "total_gpu_ms": round(total_ns / 1e6, 3),
        "top_starved": top_starved,
    }


def _axis_shaders(shaders, top):
    """Axis 5: Honeykrisp AGX2/AGX3 & Vulkan shader/pipeline compiler pressure."""
    if not shaders:
        return {"status": "not-captured", "prov": "measured",
                "note": "no shaderdb, pipeline-stats, or HK_FRAME_ANATOMY shader records supplied"}

    spilling = [s for s in shaders if (s.get("spills") or 0) > 0]
    scratch_only = [s for s in shaders if (s.get("spills") or 0) == 0 and (s.get("scratch_bytes") or 0) > 0]
    with_occ = [s for s in shaders if s.get("occupancy")]
    low_occ = [s for s in with_occ if s["occupancy"]["pct"] < AGX_OCC_LOW_PCT]
    reduced_occ = [s for s in with_occ if s["occupancy"]["pct"] < AGX_OCC_REDUCED_PCT]
    cliffs = [s for s in with_occ if s["isa"] == "agx" and s["occupancy"].get("regs_to_cut_next")]
    cliffs.sort(key=lambda s: (s["occupancy"]["pct"], s["occupancy"]["regs_to_cut_next"], -(s["registers"] or 0)))

    loop_cf = [s for s in shaders if ((s.get("agx3") or {}).get("loop_cf_drains") or 0) > 0]
    high_carriers = [s for s in shaders if ((s.get("agx3") or {}).get("carriers_pct") or 0) >= AGX3_CARRIER_WARN_PCT]

    worst_occ = min(with_occ, key=lambda s: s["occupancy"]["pct"]) if with_occ else None
    max_regs_s = max((s for s in shaders if s.get("registers") is not None),
                     key=lambda s: s["registers"], default=None)
    max_scratch = max((s["scratch_bytes"] for s in shaders if s.get("scratch_bytes") is not None), default=None)
    total_spills = sum(s["spills"] for s in shaders if s.get("spill_known"))
    spill_known = sum(1 for s in shaders if s.get("spill_known"))

    agx3_totals = {}
    for key in ("carriers", "cf_drains", "loop_cf_drains", "staging_copies",
                "loop_immediates", "loop_uniform_copies", "texture_operations"):
        vals = [s["agx3"][key] for s in shaders if key in (s.get("agx3") or {})]
        if vals:
            agx3_totals[key] = sum(vals)

    if spilling:
        status = "spill-bound"
    elif scratch_only:
        status = "scratch-bound"
    elif loop_cf or high_carriers:
        status = "agx3-stall-bound"
    elif low_occ:
        status = "occupancy-limited"
    elif reduced_occ:
        status = "occupancy-reduced"
    else:
        status = "clean"

    ranked = sorted(
        shaders,
        key=lambda s: (
            -(s.get("spills") or 0),
            -(s.get("scratch_bytes") or 0),
            -((s.get("agx3") or {}).get("loop_cf_drains") or 0),
            (s["occupancy"]["pct"] if s.get("occupancy") else 101.0),
            -(s.get("registers") or 0),
            s["name"],
        ),
    )

    return {
        "status": status,
        "prov": "measured",
        "shader_count": len(shaders),
        "isas": sorted({s["isa"] for s in shaders}),
        "spilling_shaders": len(spilling),
        "scratch_only_shaders": len(scratch_only),
        "total_spill_ops": total_spills if spill_known else None,
        "max_scratch_bytes": max_scratch,
        "max_registers": max_regs_s["registers"] if max_regs_s else None,
        "max_registers_shader": max_regs_s["name"] if max_regs_s else None,
        "worst_occupancy_pct": worst_occ["occupancy"]["pct"] if worst_occ else None,
        "worst_occupancy_shader": worst_occ["name"] if worst_occ else None,
        "low_occupancy_shaders": len(low_occ),
        "reduced_occupancy_shaders": len(reduced_occ),
        "agx3_totals": agx3_totals or None,
        "occupancy_cliffs": [
            {"shader": s["name"], "gprs": s["registers"],
             "threads": s["occupancy"]["threads"], "occupancy_pct": s["occupancy"]["pct"],
             "next_threads": s["occupancy"]["next_threads"],
             "next_step_max_gprs": s["occupancy"]["next_step_max_gprs"],
             "regs_to_cut_next": s["occupancy"]["regs_to_cut_next"],
             "regs_to_cut_full": s["occupancy"].get("regs_to_cut_full")}
            for s in cliffs[:top]
        ],
        "top_shaders": ranked[:top],
    }


def _spill_lever(isa):
    if isa == "agx":
        return ("Eliminate register spills before micro-tuning: reduce accumulator tile live range or "
                "unroll factor so peak 16-bit GPRs stay <= 256 (or <= 160 for AGX3 640-thread tier).")
    if isa == "amd":
        return ("Eliminate VGPR/SGPR spills before micro-tuning: trim live accumulator/vector register "
                "ranges or lower unroll depth so register demand fits within the wave register budget.")
    if isa == "intel":
        return ("Eliminate GRF spills before micro-tuning: reduce register live ranges or lower SIMD "
                "width / unroll factor so registers stay within the Xe GRF budget.")
    return ("Eliminate register spills before micro-tuning: reduce accumulator tile live range or "
            "unroll factor to fit within the hardware register file.")


def _occupancy_lever(isa):
    if isa == "agx":
        return ("Trim live register pressure across the AGX occupancy step boundary (104/112/128/136/144/160/"
                "184/208/232/256 halves) when memory-latency-bound; note matrix/NAX kernels can run well at low "
                "occupancy if NAX utilization is high.")
    if isa == "amd":
        return ("Trim live VGPR/SGPR usage or LDS per workgroup to raise subgroups/SIMD occupancy "
                "when memory-latency-bound.")
    if isa == "intel":
        return ("Trim live GRF usage or SLM per workgroup (or adjust SIMD width) to lift Xe thread "
                "occupancy when memory-latency-bound.")
    return ("Trim live register or shared-memory usage per workgroup to increase concurrent "
            "wave/thread residency when memory-latency-bound.")


def _synthesize_bottlenecks(axes, physical, top_kernels, shaders=()):
    """Turn the 5 physical/compiler axes into ranked bottlenecks, findings, and tuning levers."""
    bottlenecks, findings = [], []
    dev_name = physical["name"] if physical else "target GPU"
    top_gpu_name = top_kernels[0]["kernel"] if top_kernels else None

    def add(axis, kind, severity, headroom, prov, detail, lever, *, is_finding=True):
        bottlenecks.append({
            "axis": axis, "kind": kind, "severity": severity,
            "headroom_factor": _round(headroom, 3), "prov": prov,
            "detail": detail, "lever": lever,
        })
        if is_finding:
            findings.append({"axis": axis, "kind": kind, "severity": severity, "detail": detail})

    # 1. Shader spills / scratch (use the full unfiltered shader list so top-N slicing never drops or undercounts)
    sh = axes["shader_compiler"]
    if sh["status"] != "not-captured":
        all_shaders = list(shaders) if shaders else list(sh.get("top_shaders") or [])
        spilling = [s for s in all_shaders if (s.get("spills") or 0) > 0]
        if spilling:
            top_sp = max(spilling, key=lambda s: (s.get("spills") or 0, s.get("scratch_bytes") or 0,
                                                  s.get("registers") or 0))
            add("shader_compiler", "shader-spill", "critical", None, "measured",
                (f"{len(spilling)} of {sh['shader_count']} shader(s) spill to memory/scratch "
                 f"(worst: {top_sp['name']} with {top_sp['spills']} spill/fill ops, "
                 f"{top_sp.get('scratch_bytes') or 0} B scratch/thread, {top_sp['registers']} regs)"),
                _spill_lever(top_sp.get("isa")))
        scratch_only = [s for s in all_shaders if (s.get("spills") or 0) == 0 and (s.get("scratch_bytes") or 0) > 0]
        if scratch_only:
            top_sc = max(scratch_only, key=lambda s: (s.get("scratch_bytes") or 0, s.get("registers") or 0))
            add("shader_compiler", "shader-scratch", "high", None, "measured",
                (f"{len(scratch_only)} of {sh['shader_count']} shader(s) allocate private scratch memory "
                 f"without register spills (worst: {top_sc['name']} with {top_sc['scratch_bytes']} B "
                 f"scratch/thread, {top_sc['registers']} regs)"),
                ("Promote small thread-private arrays to registers or threadgroup/shared memory "
                 "(or eliminate dynamic private-array indexing) to remove per-thread scratch traffic."))
        agx3 = sh.get("agx3_totals") or {}
        drainers = [s for s in all_shaders if ((s.get("agx3") or {}).get("loop_cf_drains") or 0) > 0]
        if drainers:
            worst_d = max(drainers, key=lambda s: s["agx3"]["loop_cf_drains"])
            total_drains = agx3.get("loop_cf_drains") or sum(s["agx3"]["loop_cf_drains"] for s in drainers)
            add("shader_compiler", "agx3-loop-cf-drain", "high", None, "measured",
                (f"{total_drains} AGX3 loop control-flow drain(s) across {len(drainers)} shader(s) "
                 f"(worst: {worst_d['name']} with {worst_d['agx3']['loop_cf_drains']} loop CF drains)"),
                ("Eliminate data-independent async drains inside inner loops (hoist uniform predicates, "
                 "unroll/software-pipeline async device/NAX loads across loop iterations)."))
        high_c = [s for s in all_shaders
                  if ((s.get("agx3") or {}).get("carriers_pct") or 0) >= AGX3_CARRIER_WARN_PCT]
        if high_c:
            wc = max(high_c, key=lambda s: s["agx3"]["carriers_pct"])
            add("shader_compiler", "agx3-wait-carriers", "medium", None, "measured",
                (f"{wc['name']}: {wc['agx3']['carriers']} AGX3 wait carriers "
                 f"({wc['agx3']['carriers_pct']}% of native instructions)"),
                ("Increase independent ALU/address work between async memory/NAX ops and their consumers "
                 "so Honeykrisp does not emit identity instructions solely to carry scoreboard waits."))
        if sh["low_occupancy_shaders"] or sh["reduced_occupancy_shaders"]:
            sev = "high" if sh["low_occupancy_shaders"] else "medium"
            worst_occ_s = min((s for s in all_shaders if s.get("occupancy")),
                              key=lambda s: s["occupancy"]["pct"], default=None)
            occ_isa = worst_occ_s["isa"] if worst_occ_s else None
            cliff = sh["occupancy_cliffs"][0] if (occ_isa == "agx" and sh["occupancy_cliffs"]) else None
            cliff_txt = (f"; cutting {cliff['regs_to_cut_next']} 16-bit GPRs on {cliff['shader']} "
                         f"(to <= {cliff['next_step_max_gprs']}) unlocks {cliff['next_threads']}/1024 threads"
                         if cliff else "")
            add("shader_compiler", "shader-occupancy", sev, _ratio(100.0, sh["worst_occupancy_pct"]), "modeled",
                (f"worst shader occupancy {sh['worst_occupancy_pct']}% on {sh['worst_occupancy_shader']} "
                 f"({sh['low_occupancy_shaders']} below 50%, {sh['reduced_occupancy_shaders']} below 75%)"
                 f"{cliff_txt}"),
                _occupancy_lever(occ_isa),
                is_finding=bool(sh["low_occupancy_shaders"]))

    # 2. GPU Activity / Host / Submit / Untimed Gap Wall
    act = axes["gpu_activity"]
    if act["status"] == "host-or-gap-bound":
        if act.get("gpu_busy_pct") is not None:
            shadow = (act.get("untimed") or {}).get("gap_ms") or 0.0
            host_ms = act.get("host_total_ms") or act.get("cpu_submit_ms") or 0.0
            extra = []
            if host_ms:
                extra.append(f"measured host submit/begin/join {host_ms} ms")
            if shadow:
                extra.append(f"untimed first-dispatch shadow {shadow} ms ({act['untimed']['count']} dispatches)")
            if act.get("barriers_per_dispatch") is not None:
                extra.append(f"{act['barriers_per_dispatch']} barriers/dispatch")
            add("gpu_activity", "host-or-gap-bound", "high", act.get("headroom_factor"), "modeled",
                (f"GPU busy {act['gpu_busy_pct']}% in the trace window ({act['gpu_idle_pct']}% idle/gap, "
                 f"{act['headroom_factor']}x window headroom" + ("; " + ", ".join(extra) if extra else "") + ")"),
                ("Batch more dispatches per Vulkan submission, fuse adjacent elementwise/norm kernels to cut "
                 "barriers/dispatch, and keep host sync off the per-token hot path."))
        elif act.get("fixed_dispatch_share_pct") is not None:
            add("gpu_activity", "dispatch-overhead-bound", "high", None, "modeled",
                (f"fixed per-dispatch cost floor <= {act['fixed_dispatch_us']} us accounts for up to "
                 f"{act['fixed_dispatch_share_pct']}% of total GPU time (cheapest op: {act['cheapest_op']})"),
                ("Fuse small ops (norm + residual + activation, QKV projections) to slash dispatch count."))

    # 3. Grid Parallelism vs GPU Core Count
    grid = axes["grid_parallelism"]
    if grid["status"] == "grid-starved":
        top_s = grid["top_starved"][0]
        add("grid_parallelism", "grid-starvation", "high", None, "modeled",
            (f"{grid['starved_time_pct']}% of GPU time ({grid['starved_gpu_ms']} ms) runs fewer than "
             f"{grid['gpu_cores']} workgroups (top: {top_s['kernel']} with {top_s['workgroups']} workgroups, "
             f"leaving {top_s['idle_core_pct']}% of cores idle)"),
            (f"Add K-split / split-KV / multi-workgroup tiling on {top_s['kernel']} so dispatch grids "
             f"launch at least {grid['gpu_cores']} workgroups (ideally >= 2x cores) on {dev_name}."))

    # 4. DRAM Bandwidth vs Physical Roof
    dram = axes["dram_bandwidth"]
    if dram["status"] == "above-roof":
        add("dram_bandwidth", "above-physical-roof", "high", dram["headroom_factor"], "modeled",
            (f"decode read rate {dram['achieved_gbs']} GB/s exceeds {dev_name} {dram['peak_bw_gbs']} GB/s "
             f"physical roof ({dram['saturation_pct']}%)"),
            ("Check whether the benchmark working set aliases inside L2/SLC cache or whether GPU timestamp "
             "period_ns is miscalibrated."))
    elif dram["status"] == "bandwidth-starved":
        worst_k = min(dram["kernels"], key=lambda k: k["achieved_gbs"]) if dram["kernels"] else None
        extra = (f" (slowest hot decode kernel: {worst_k['label']} at {worst_k['achieved_gbs']} GB/s, "
                 f"{worst_k.get('saturation_pct')}% of roof)" if worst_k else "")
        add("dram_bandwidth", "sub-roof-bandwidth", "high", dram["headroom_factor"], "modeled",
            (f"decode weight reads average {dram['achieved_gbs']}..{dram['at_most_gbs']} GB/s — only "
             f"{dram['saturation_pct']}% of {dev_name} {dram['peak_bw_gbs']} GB/s DRAM ceiling "
             f"({dram['headroom_factor']}x headroom){extra}"),
            (f"Decode is NOT DRAM-roof saturated: attack dispatch gaps, grid starvation, vector load width, "
             f"and AGX occupancy/spills on {top_gpu_name or 'the hottest QmmVec kernel'}."))
    elif dram["status"] == "bandwidth-bound":
        add("dram_bandwidth", "dram-bandwidth-roof", "info", dram["headroom_factor"], "modeled",
            (f"decode weight reads reach {dram['achieved_gbs']}..{dram['at_most_gbs']} GB/s "
             f"({dram['saturation_pct']}% of {dev_name} {dram['peak_bw_gbs']} GB/s DRAM roof)"),
            ("Near the physical DRAM roof: only reducing bytes moved (kernel fusion, lower bits/weight, "
             "quantized KV cache, speculative drafting) can lift tok/s further."),
            is_finding=False)
    elif dram["status"] == "partial-bandwidth":
        add("dram_bandwidth", "partial-bandwidth", "medium", dram["headroom_factor"], "modeled",
            (f"decode weight reads achieve {dram['achieved_gbs']}..{dram['at_most_gbs']} GB/s "
             f"({dram['saturation_pct']}% of {dev_name} {dram['peak_bw_gbs']} GB/s DRAM roof, "
             f"{dram['headroom_factor']}x headroom)"),
            ("Moderate DRAM saturation: check per-kernel tail shapes (small projections) for grid starvation "
             "and per-dispatch barrier latency."),
            is_finding=False)

    # 5. Compute / NAX Throughput vs Physical Roof
    comp = axes["compute_throughput"]
    if comp["status"] == "above-roof":
        add("compute_throughput", "above-physical-roof", "high", comp["headroom_factor"], "modeled",
            (f"prefill/matmul rate {comp['achieved_tflops']} TFLOP/s exceeds {dev_name} "
             f"{comp['peak_tflops']} TFLOP/s physical ceiling ({comp['saturation_pct']}%)"),
            ("Verify FLOP counting, precision calibration (FP16 vs BF16 NAX), and GPU timestamp period_ns."))
    elif comp["status"] == "compute-starved":
        nax_note = ""
        if comp.get("nax_stream_share_pct") is not None:
            nax_note = f"; NAX matrix stream share {comp['nax_stream_share_pct']}%"
        elif comp.get("coopmat_time_share_pct") is not None:
            nax_note = f"; coopmat/NAX kernel share {comp['coopmat_time_share_pct']}%"
        add("compute_throughput", "sub-roof-compute", "high", comp["headroom_factor"], "modeled",
            (f"prefill/matmul achieves {comp['achieved_tflops']}..{comp['at_most_tflops']} TFLOP/s — only "
             f"{comp['saturation_pct']}% of {dev_name} {comp['peak_tflops']} TFLOP/s compute ceiling "
             f"({comp['headroom_factor']}x headroom{nax_note})"),
            ("Verify KHR_cooperative_matrix / NAX lowering (matrix=1 in HK_FRAME_ANATOMY), check AGX3 "
             "loop CF drains and staging copies, and widen M/N/K tiles to clear the hardware ridge."))
    elif comp["status"] == "compute-bound":
        add("compute_throughput", "compute-roof", "info", comp["headroom_factor"], "modeled",
            (f"prefill/matmul reaches {comp['achieved_tflops']}..{comp['at_most_tflops']} TFLOP/s "
             f"({comp['saturation_pct']}% of {dev_name} {comp['peak_tflops']} TFLOP/s compute roof)"),
            ("Near the physical compute/NAX ceiling: only lower-FLOP algorithms (sparse attention, smaller "
             "precision, fewer layers/passes) can push prefill higher."),
            is_finding=False)

    bottlenecks.sort(key=lambda b: (_SEVERITY_ORDER[b["severity"]], -(b["headroom_factor"] or 0.0), b["kind"]))
    ranked = [{"rank": i + 1, **b} for i, b in enumerate(bottlenecks)]
    primary = ranked[0] if ranked else None
    return primary, ranked, findings


def analyze(paths, *, gpu=None, gpu_cores=None, model=None, context=roofline.DEFAULT_CONTEXT, top=10):
    """Build a ``coreglass/vk-bottleneck/v1`` Trace-vs-Physical-Bound report over ``paths``."""
    if not paths:
        raise ValueError("give at least one Vulkan/Honeykrisp trace or shader-statistics file")
    if type(top) is not int or top < 1:
        raise ValueError("top must be a positive integer")

    collected = _collect_inputs(paths)
    if not collected["sources"]:
        reasons = "; ".join(f"{s['src']}: {s['error']}" for s in collected["skipped"])
        raise ValueError(f"no recognized Vulkan/Honeykrisp receipts ({reasons})")

    distinct_devices = {_device_identity(d) for d in collected["devices"] if d}
    if len(distinct_devices) > 1:
        raise ValueError(
            f"mixed GPU devices cannot share one bottleneck verdict ({', '.join(collected['devices'])}); "
            "run vk-bottleneck separately per device")

    physical, resolved_cores, profile_note = _resolve_profile(gpu, collected["devices"], gpu_cores=gpu_cores)
    caveats = list(collected["caveats"])
    if profile_note:
        caveats.append(profile_note)
    elif gpu and physical and collected["devices"]:
        prof_plain = _plain(physical["name"])
        if not all(prof_plain in _plain(d) or (physical.get("profile_key") == "m5-max"
                   and re.search(r"\bg17c\b|\bg18c\b", _plain(d))) for d in collected["devices"]):
            caveats.append(f"cross-device roof projection: physical bounds are {physical['name']} ({physical['matched_by']}), "
                           f"while trace captured on {', '.join(collected['devices'])}")

    model_roof = None
    if model is not None:
        if physical is None:
            raise ValueError("--model requires a hardware calibration (--gpu PROFILE or a recognized device)")
        prof = roofline.load_profile(gpu or physical["profile_key"])
        try:
            stats = model_stats.model_stats(model)
        except model_stats.StatsError as exc:
            raise ValueError(str(exc)) from exc
        mb = roofline.model_bounds(prof, stats, context=context)
        model_roof = {
            "model": mb["model"].get("model") or Path(mb["model"]["file"]).name,
            "context": mb["context"],
            "decode_bound": mb["decode"]["bound"],
            "decode_tps_ceiling": round(mb["decode"]["tps_ceiling"], 2),
            "decode_floor_ms": round(mb["decode"]["floor_ms"], 3),
            "prefill_bound": mb["prefill"]["bound"],
            "prefill_tps_ceiling": round(mb["prefill"]["tps_ceiling"], 2),
            "prefill_floor_ms": round(mb["prefill"]["floor_ms"], 3),
            "prov": "modeled",
        }

    top_kernels = []
    for tr in collected["traces"]:
        top_kernels.extend(tr.get("top_kernels") or [])
    top_kernels.sort(key=lambda k: -(k.get("gpu_ms") or 0.0))

    axes = {
        "dram_bandwidth": _axis_dram(collected["traces"], physical, top),
        "compute_throughput": _axis_compute(collected["traces"], physical, top),
        "gpu_activity": _axis_activity(collected["traces"]),
        "grid_parallelism": _axis_grid(collected["traces"], resolved_cores, top),
        "shader_compiler": _axis_shaders(collected["shaders"], top),
    }

    primary, bottlenecks, findings = _synthesize_bottlenecks(axes, physical, top_kernels, collected["shaders"])

    return {
        "schema": SCHEMA,
        "prov": "modeled",
        "ok": not findings,
        "sources": collected["sources"],
        "devices": collected["devices"],
        "physical_bounds": physical,
        "model_roofline": model_roof,
        "primary_bottleneck": primary,
        "axes": axes,
        "bottlenecks": bottlenecks[:top],
        "top_kernels": top_kernels[:top],
        "findings": findings,
        "caveats": caveats,
        "skipped": collected["skipped"],
    }


def inspect(paths, *, gpu=None, gpu_cores=None, model=None, context=roofline.DEFAULT_CONTEXT, top=10):
    return analyze(paths, gpu=gpu, gpu_cores=gpu_cores, model=model, context=context, top=top)


def describe(report):
    """Render a concise, decision-ready Trace-vs-Physical-Bound bottleneck summary."""
    pb = report.get("physical_bounds")
    header = "Honeykrisp / Vulkan Trace-vs-Physical-Bound Report"
    if pb:
        cores = f", {pb['gpu_cores']} GPU cores" if pb.get("gpu_cores") else ""
        prec = f" {pb['precision']}" if pb.get("precision") else ""
        roof_line = (f"Physical roof: {pb['name']} ({pb['peak_tflops']:g} TFLOP/s{prec}, "
                     f"{pb['peak_bw_gbs']:g} GB/s DRAM, ridge {pb['ridge_flops_per_byte']:g} FLOP/B"
                     f"{cores}; {pb['prov']}, {pb['matched_by']})")
    else:
        roof_line = "Physical roof: not captured (pass --gpu m5-max or a Proofline .json calibration)"

    verdict = "clean (no findings)" if report["ok"] else f"{len(report['findings'])} finding(s)"
    lines = [f"{header}: {verdict}", f"  {roof_line}"]
    if report.get("devices"):
        lines.append(f"  Captured device(s): {', '.join(report['devices'])}")

    if prim := report.get("primary_bottleneck"):
        fac = f" [{prim['headroom_factor']}x headroom]" if prim.get("headroom_factor") else ""
        lines.append(f"  PRIMARY BOTTLENECK ({prim['severity']} · {prim['kind']}){fac}: {prim['detail']}")
        lines.append(f"    Lever: {prim['lever']}")

    if mr := report.get("model_roofline"):
        lines.append(f"  Model roof ({mr['model']} @ ctx={mr['context']}): "
                     f"decode <= {mr['decode_tps_ceiling']} tok/s ({mr['decode_bound']}), "
                     f"prefill <= {mr['prefill_tps_ceiling']} tok/s ({mr['prefill_bound']})")

    axes = report["axes"]
    lines.append("Axes:")
    dram = axes["dram_bandwidth"]
    if dram["status"] == "not-captured":
        lines.append(f"  dram_bandwidth: not captured ({dram['note']})")
    else:
        sat = f" ({dram['saturation_pct']}% of {dram['peak_bw_gbs']} GB/s, {dram['headroom_factor']}x)" if dram.get("saturation_pct") is not None else ""
        rng = f"{dram['achieved_gbs']}" if dram["achieved_gbs"] == dram["at_most_gbs"] else f"{dram['achieved_gbs']}..{dram['at_most_gbs']}"
        lines.append(f"  dram_bandwidth [{dram['status']}]: {rng} GB/s over {dram['gpu_ms']} ms{sat}")

    comp = axes["compute_throughput"]
    if comp["status"] == "not-captured":
        lines.append(f"  compute_throughput: not captured ({comp['note']})")
    elif comp["status"] == "nax-telemetry-only":
        lines.append(f"  compute_throughput [nax-telemetry-only]: NAX stream share {comp['nax_stream_share_pct']}% "
                     f"(time share {comp['nax_time_share_pct']}%)")
    else:
        sat = f" ({comp['saturation_pct']}% of {comp['peak_tflops']} TFLOP/s, {comp['headroom_factor']}x)" if comp.get("saturation_pct") is not None else ""
        rng = f"{comp['achieved_tflops']}" if comp["achieved_tflops"] == comp["at_most_tflops"] else f"{comp['achieved_tflops']}..{comp['at_most_tflops']}"
        lines.append(f"  compute_throughput [{comp['status']}]: {rng} TFLOP/s over {comp['gpu_ms']} ms{sat}")

    act = axes["gpu_activity"]
    if act["status"] == "not-captured":
        lines.append(f"  gpu_activity: not captured ({act['note']})")
    elif act.get("gpu_busy_pct") is not None:
        busy_s = f"{act['gpu_busy_ms']:.3f}" if isinstance(act.get("gpu_busy_ms"), (int, float)) else str(act.get("gpu_busy_ms"))
        wall_s = f"{act['wall_ms']:.3f}" if isinstance(act.get("wall_ms"), (int, float)) else str(act.get("wall_ms"))
        bits = [f"busy {act['gpu_busy_pct']}% ({busy_s} / {wall_s} ms)"]
        if act.get("host_total_ms"):
            bits.append(f"host {act['host_total_ms']} ms")
        if act.get("untimed"):
            bits.append(f"untimed {act['untimed']['count']} ({act['untimed']['gap_ms']} ms gap)")
        if act.get("barriers_per_dispatch") is not None:
            bits.append(f"{act['barriers_per_dispatch']} barriers/disp")
        lines.append(f"  gpu_activity [{act['status']}]: " + ", ".join(bits))
    else:
        lines.append(f"  gpu_activity [{act['status']}]: {act['spans']} dispatches, {act['gpu_busy_ms']} ms GPU, "
                     f"fixed dispatch <= {act['fixed_dispatch_us']} us ({act['fixed_dispatch_share_pct']}%)")

    grid = axes["grid_parallelism"]
    if grid["status"] == "not-captured":
        lines.append(f"  grid_parallelism: not captured ({grid['note']})")
    else:
        lines.append(f"  grid_parallelism [{grid['status']}]: {grid['starved_time_pct']}% of GPU time below "
                     f"{grid['gpu_cores']} workgroups ({grid['starved_gpu_ms']} / {grid['total_gpu_ms']} ms)")

    sh = axes["shader_compiler"]
    if sh["status"] == "not-captured":
        lines.append(f"  shader_compiler: not captured ({sh['note']})")
    else:
        occ = f", worst occ {sh['worst_occupancy_pct']}% ({sh['worst_occupancy_shader']})" if sh.get("worst_occupancy_pct") is not None else ""
        agx3 = sh.get("agx3_totals") or {}
        agx3_s = ""
        if agx3:
            agx3_bits = [f"{k}={v}" for k, v in agx3.items() if v]
            if agx3_bits:
                agx3_s = ", AGX3(" + ", ".join(agx3_bits) + ")"
        scratch_s = f", {sh['scratch_only_shaders']} scratch-only" if sh.get("scratch_only_shaders") else ""
        lines.append(f"  shader_compiler [{sh['status']}]: {sh['shader_count']} shader(s) ({'/'.join(sh['isas'])}), "
                     f"{sh['spilling_shaders']} spilling{scratch_s}, max regs {sh['max_registers']}{occ}{agx3_s}")
        for c in sh.get("occupancy_cliffs") or []:
            lines.append(f"    occupancy cliff: {c['shader']} ({c['gprs']} gprs -> {c['threads']}/1024 threads, "
                         f"{c['occupancy_pct']}%) — cut {c['regs_to_cut_next']} gprs for {c['next_threads']} threads")

    if report["bottlenecks"]:
        lines.append("Ranked bottlenecks:")
        for b in report["bottlenecks"]:
            fac = f" [{b['headroom_factor']}x]" if b.get("headroom_factor") else ""
            lines.append(f"  {b['rank']}. [{b['severity']}] {b['kind']}{fac}: {b['detail']}")
            lines.append(f"     -> {b['lever']}")

    if report["caveats"]:
        lines.append("Caveats:")
        for c in report["caveats"][:10]:
            lines.append(f"  - {c}")
    return "\n".join(lines)
