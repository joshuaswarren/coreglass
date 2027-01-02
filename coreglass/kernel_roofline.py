"""Per-dispatch work/DRAM roofline alongside occupancy, residency and measured stalls.

A launch limit is a residency ceiling, not a multiplier on FLOP/s. No
counter is inferred from runtime, shader registers or a wall-clock trace.
"""

import csv
import json
import math
from pathlib import Path

from . import metal_counters, ncu_counters, sass_l2

SCHEMA = "coreglass/kernel-roofline/v1"
REPORT_SCHEMA = "coreglass/kernel-roofline-report/v1"
PROVENANCE = ("measured", "replay", "modeled", "demo")
_PERCENT = ("occupancy_pct", "occupancy_ceiling_pct", "occupancy_target_pct", "register_pressure_pct", "issue_pct")
_DISPLAY = tuple((k, k.removesuffix("_pct").replace("_", " "), "%") for k in _PERCENT) + (
    ("registers_per_thread", "registers/thread", ""), ("temp_registers", "temp registers", ""),
    ("uniform_registers", "uniform registers", ""), ("spilled_bytes", "spills", " B"),
    ("shared_bank_conflicts", "shared-memory bank conflicts", ""),
)
_OBSERVATIONS = ("dram_bytes", "l2_theoretical_sectors", *(key for key, _, _ in _DISPLAY))
_NATIVE = {"ncu_csv": "cuda", "isolated_metal_json": "metal"}
_SOURCE_PAGE = "ncu_source_csv"  # goes with ncu_csv: the SASS table of the same launch


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key}: expected a nonempty label")
    return value


def _number(value, key, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{key}: expected a {'positive' if positive else 'nonnegative'} finite number")
    return value


def _provenance(row):
    value = row.get("prov")
    if value not in PROVENANCE:
        raise ValueError(f"prov: expected one of {', '.join(PROVENANCE)}")
    return value


def _counter_set(doc, values):
    if not isinstance(doc, dict) or not isinstance(doc.get(values), dict) or not doc[values]:
        raise ValueError(f"expected a counter object with unit and named {values}")
    return {"unit": _text(doc, "unit"), values: {k: _number(v, k) for k, v in sorted(doc[values].items())}}


def _snapshot(row):
    if not isinstance(row, dict):
        raise ValueError("expected a dispatch object")
    if row.keys() & {_SOURCE_PAGE, *_NATIVE}:
        raise ValueError("resolve native counter inputs with coreglass kernel-roofline before loading the report")
    dispatch = {key: _text(row, key) for key in ("name", "workload", "source")}
    dispatch.update({key: _number(row.get(key), key, positive=key == "gpu_us") for key in ("work_flops", "gpu_us")})
    for key in _OBSERVATIONS:
        if key in row:
            value = _number(row[key], key)
            if key in _PERCENT and value > 100:
                raise ValueError(f"{key}: expected percentage points from 0 to 100")
            dispatch[key] = value
    if "l2_scope" in row:
        dispatch["l2_scope"] = _text(row, "l2_scope")
    for key, values in (("residency", "limits"), ("stalls", "values")):
        if key in row:
            dispatch[key] = _counter_set(row[key], values)
    return dispatch


def _l2_point(row, calibration, prov):
    """The launch on an L2 roofline. The sectors are modeled, so this is the traffic asked of L2 per measured time."""
    flops, gpu_us = row["work_flops"], row["gpu_us"]
    traffic = row["l2_theoretical_sectors"] * sass_l2.SECTOR_BYTES
    provs = (prov, calibration["prov"])
    point = {"prov": "demo" if "demo" in provs else "replay" if prov == "replay" else "modeled",
             **({"scope": row["l2_scope"]} if "l2_scope" in row else {}), "bytes": traffic, "achieved_gbps": (traffic / gpu_us) / 1000,
             "intensity_flops_per_byte": flops / traffic if traffic else None}
    if "l2_gbps" in calibration:
        compute_floor = (flops / calibration["peak_gflops"]) / 1000
        l2_floor = (traffic / calibration["l2_gbps"]) / 1000
        floor = max(compute_floor, l2_floor)
        point.update({"compute_floor_us": compute_floor, "l2_floor_us": l2_floor,
                      "ideal_roof": "l2" if l2_floor > compute_floor else "compute",
                      "roof_gflops": (flops / floor) / 1000 if floor else None,
                      "roof_utilization_pct": 100 * (floor / gpu_us) if floor else None})
    return point


def _analyze_dispatch(row, calibration, prov):
    flops, gpu_us, traffic = row["work_flops"], row["gpu_us"], row.get("dram_bytes")
    compute_floor = (flops / calibration["peak_gflops"]) / 1000
    dram_floor = (traffic / calibration["dram_gbps"]) / 1000 if traffic is not None else None
    floor = max(compute_floor, dram_floor) if dram_floor is not None else None
    roof = "unmeasured"
    if floor:
        roof = ("ridge" if math.isclose(compute_floor, dram_floor, rel_tol=1e-9) else
                "compute" if compute_floor > dram_floor else "dram")
    result = {"name": row["name"], "workload": row["workload"], "source": row["source"], "gpu_us": gpu_us,
              "achieved_gflops": (flops / gpu_us) / 1000,
              "achieved_dram_gbps": (traffic / gpu_us) / 1000 if traffic is not None else None,
              "intensity_flops_per_byte": flops / traffic if traffic else None,
              "compute_floor_us": compute_floor, "dram_floor_us": dram_floor,
              "roof_floor_us": floor, "roof_gflops": (flops / floor) / 1000 if floor else None,
              "ideal_roof": roof, "roof_utilization_pct": 100 * (floor / gpu_us) if floor else None,
              **{key: row[key] for key in _OBSERVATIONS if key in row}}
    if "l2_theoretical_sectors" in row:
        result["l2"] = _l2_point(row, calibration, prov)
    if "residency" in row:
        limits = row["residency"]["limits"]
        cap = min(limits.values())
        binding = [key for key, value in limits.items() if value == cap]
        next_cap = min((v for k, v in limits.items() if k != "registers"), default=None)
        # This is room before another reported cap binds, not predicted occupancy or speedup.
        register_room = next_cap - cap if binding == ["registers"] and next_cap is not None else None
        result["residency"] = {**row["residency"], "lowest_reported_limit": cap, "binding": binding,
                               "register_only_room": register_room}
    if "stalls" in row:
        stalls = row["stalls"]
        result["stalls"] = {"unit": stalls["unit"], "ranked": [
            {"reason": key, "value": value}
            for key, value in sorted(stalls["values"].items(), key=lambda item: (-item[1], item[0]))]}
    if "occupancy_pct" in row and "occupancy_ceiling_pct" in row:
        result["occupancy_gap_points"] = row["occupancy_ceiling_pct"] - row["occupancy_pct"]
    return result


def analyze(doc):
    """Derive both ceilings and comparisons from normalized, self-contained evidence."""
    if isinstance(doc, dict) and doc.get("schema") == REPORT_SCHEMA:
        doc = doc.get("capture")
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} capture")
    capture = {"schema": SCHEMA, "prov": _provenance(doc),
               **{key: _text(doc, key) for key in ("backend", "device", "precision")}}
    if capture["backend"] not in ("cuda", "vulkan", "metal"):
        raise ValueError("backend: expected cuda, vulkan, or metal")
    calibration = doc.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError("calibration: expected device compute and DRAM peaks")
    capture["calibration"] = calibration = {"prov": _provenance(calibration), "source": _text(calibration, "source"),
        **{key: _number(calibration.get(key), key, positive=True) for key in ("peak_gflops", "dram_gbps", "l2_gbps")
           if key != "l2_gbps" or key in calibration}}
    entries = doc.get("dispatches")
    if not isinstance(entries, list) or not entries:
        raise ValueError("dispatches: expected at least one profiled dispatch")
    dispatches = []
    for i, entry in enumerate(entries):
        try:
            dispatches.append(_snapshot(entry))
        except ValueError as exc:
            raise ValueError(f"dispatches[{i}]: {exc}") from exc
    by_name = {row["name"]: row for row in dispatches}
    if len(by_name) != len(dispatches):
        raise ValueError("dispatch names must be unique within one capture")
    capture["dispatches"] = dispatches
    comparisons = []
    if "baseline" in doc:
        name = _text(doc, "baseline")
        if name not in by_name:
            raise ValueError(f"baseline: no dispatch named {name!r}")
        capture["baseline"] = name
        before = by_name[name]
        for row in dispatches:
            if row is before or (row["workload"], row["work_flops"]) != (before["workload"], before["work_flops"]):
                continue
            comparisons.append({"baseline": name, "candidate": row["name"],
                "gpu_speedup": before["gpu_us"] / row["gpu_us"],
                **{f"{key}_delta": row[key] - before[key] for key in _OBSERVATIONS if key in row and key in before}})
    return {"schema": REPORT_SCHEMA, "ok": True, "capture": capture,
            "ridge_flops_per_byte": calibration["peak_gflops"] / calibration["dram_gbps"],
            "dispatches": [_analyze_dispatch(row, calibration, capture["prov"]) for row in dispatches], "comparisons": comparisons}


def _metal_sample(text, device):
    doc = json.loads(text)
    if not isinstance(doc, dict) or not isinstance(doc.get("counters"), dict):
        raise ValueError("isolated_metal_json: expected a Metal gpudebug counters object")
    parsed = metal_counters.parse_gpudebug(doc)
    meta = parsed["meta"]
    if meta["device"] and meta["device"] != device:
        raise ValueError("Metal device in the capture does not match the calibrated device")
    frame = doc.get("frame")
    if isinstance(frame, dict) and str(frame.get("Consistent state", "")).lower() == "no":
        raise ValueError("Metal counter window did not hold its performance state")
    values = {key: value["value"] for scope in parsed["scopes"] for key, value in scope["counters"].items()}
    names = {"temp_registers": "temp_registers", "uniform_registers": "uniform_registers",
             "register_pressure_influence": "register_pressure_pct", metal_counters.SPILLED: "spilled_bytes",
             metal_counters.OCCUPANCY: "occupancy_pct", metal_counters.OCCUPANCY_TARGET: "occupancy_target_pct"}
    result = {dst: values[src] for src, dst in names.items() if src in values}
    # Apple's Limiter and Utilization are rates relative to the same unit's peak.
    # Their difference is not a fraction of launch time.
    stalls = metal_counters.unit_stall_points(values)
    if stalls:
        result["stalls"] = {"unit": "points of unit peak (limiter minus utilization)", "values": stalls}
    if meta["gpu_ms"] is not None:
        result["gpu_us"] = meta["gpu_ms"] * 1000
    return result, meta["cores"]


def _source_page(row, folder, launch):
    """L2 sectors, and FLOPs unless the row has them, of the SASS table of the kernel that the details page timed."""
    path = folder / _text(row, _SOURCE_PAGE)
    work = sass_l2.launch_work(path.read_text(encoding="utf-8"), count_flops="work_flops" not in row)
    if not sass_l2.same_kernel(work["kernel"], launch.name):
        raise ValueError(f"{path.name} is of {work['kernel']!r}, and the timed launch is of {launch.name!r}")
    return {key: value for key, value in work.items() if key != "kernel"}, f", SASS: {path.name}"


def _native_dispatch(row, folder, backend, device):
    sources = row.keys() & _NATIVE.keys() if isinstance(row, dict) else set()
    if isinstance(row, dict) and _SOURCE_PAGE in row and "ncu_csv" not in row:
        raise ValueError(f"{_SOURCE_PAGE} needs the ncu_csv of the same launch for its duration")
    if not sources:
        return row
    if len(sources) != 1:
        raise ValueError("use just one native capture per dispatch")
    key = next(iter(sources))
    if backend != _NATIVE[key]:
        raise ValueError(f"{key} requires backend {_NATIVE[key]}")
    overlap = row.keys() & {"gpu_us", "source", "stalls", "residency", *_OBSERVATIONS}
    if overlap:
        raise ValueError(f"{key} supplies dispatch counters; do not mix in {', '.join(sorted(overlap))}")
    path = folder / _text(row, key)
    text = path.read_text(encoding="utf-8")
    work = {}
    if key == "ncu_csv":
        launches = ncu_counters.parse(text)
        if len(launches) != 1:
            raise ValueError(f"{path.name}: expected one Nsight Compute launch, got {len(launches)}")
        sample = ncu_counters.kernel_sample(launches[0])
        source = f"Nsight Compute: {path.name}, launch {launches[0].ident}"
        if _SOURCE_PAGE in row:
            work, page = _source_page(row, folder, launches[0])
            source += page
    else:
        sample, cores = _metal_sample(text, device)
        source = f"Metal gpudebug: {path.name}" + (f" ({cores})" if cores else "")
    return {"source": source, **work, **{key: row[key] for key in ("name", "workload", "work_flops") if key in row}, **sample}


def inspect(path):
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and doc.get("schema") == SCHEMA and isinstance(doc.get("dispatches"), list):
        try:
            doc = {**doc, "dispatches": [_native_dispatch(row, path.parent, doc.get("backend"), doc.get("device"))
                                         for row in doc["dispatches"]]}
        except csv.Error as exc:
            raise ValueError(f"not a Nsight Compute CSV: {exc}") from exc
    return analyze(doc)


def _l2_line(point):
    scope = f" ({point['scope']})" if "scope" in point else ""
    line = f"L2, theoretical sectors{scope} over GPU time: {point['achieved_gbps']:.4g} GB/s"
    if point["intensity_flops_per_byte"] is not None:
        line += f", {point['intensity_flops_per_byte']:.4g} FLOP/B"
    if point.get("roof_utilization_pct") is not None:
        line += (f", {point['ideal_roof']} roof at {max(point['compute_floor_us'], point['l2_floor_us']):.4g} µs "
                 f"({point['roof_utilization_pct']:.3g}% of ideal)")
        if point["roof_utilization_pct"] > 100:
            line += "; L1 may serve some of these sectors"
    return line


def describe(report):
    cap = report["capture"]
    cal = cap["calibration"]
    lines = [f"{cap['device']} {cap['backend']} {cap['precision']} kernel roofline ({cap['prov']})",
             f"Roofs: {cal['peak_gflops']:g} GFLOP/s, {cal['dram_gbps']:g} GB/s ({cal['prov']}; {cal['source']}); "
             f"ridge {report['ridge_flops_per_byte']:.4g} FLOP/B"]
    for row in report["dispatches"]:
        line = f"{row['name']}: {row['gpu_us']:.4g} µs, {row['achieved_gflops']:.4g} GFLOP/s"
        if row["roof_floor_us"]:
            line += (f", {row['achieved_dram_gbps']:.4g} GB/s, {row['ideal_roof']} roof "
                     f"at {row['roof_floor_us']:.4g} µs ({row['roof_utilization_pct']:.3g}% of ideal)")
            if row["intensity_flops_per_byte"] is not None:
                line += f", {row['intensity_flops_per_byte']:.4g} FLOP/B"
            if row["roof_utilization_pct"] > 100:
                line += "; check clock, calibration, work and counter scope"
        else:
            line += "; no combined roof (missing DRAM traffic or no work/traffic)"
        lines.append(line)
        counters = [f"{label} {row[key]:g}{unit}" for key, label, unit in _DISPLAY if key in row]
        lines.append("  " + (", ".join(counters) or "occupancy and register counters not captured"))
        if "l2" in row:
            lines.append("  " + _l2_line(row["l2"]))
        if "residency" in row:
            limits = row["residency"]
            line = (f"  Lowest reported residency: {limits['lowest_reported_limit']:g} {limits['unit']} "
                    f"({', '.join(limits['binding'])})")
            if limits["register_only_room"] is not None:
                line += f"; +{limits['register_only_room']:g} before the next reported cap (not a speedup prediction)"
            lines.append(line)
        if "stalls" in row:
            stalls = row["stalls"]
            lines.append(f"  Stalls ({stalls['unit']}): " + ", ".join(
                f"{s['reason']}={s['value']:g}" for s in stalls["ranked"]))
    for pair in report["comparisons"]:
        line = f"{pair['baseline']} → {pair['candidate']}: {pair['gpu_speedup']:.3g}× same-work GPU launch speedup"
        for key, label in (("occupancy_pct_delta", "occupancy points"), ("registers_per_thread_delta", "registers/thread"),
                           ("dram_bytes_delta", "DRAM bytes")):
            if key in pair:
                line += f", {pair[key]:+g} {label}"
        lines.append(line)
    return "\n".join(lines)
