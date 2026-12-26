"""Per-launch counters from long-form Nsight Compute CSV (`--page details --csv`).

Use explicit `--metrics` names, not display labels. SM and DRAM throughput are
separate percentages of peak; WarpStateStats ratios are warp cycles in a state
per issue-active cycle, not shares of GPU time. Counter collection can replay kernels:
these are launch measurements, not a timeline or end-to-end timing.
"""

import csv
import io
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from operator import itemgetter

_METRIC = ("ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value")
_HEADER = set(_METRIC)
_IDENTITY = ("Process ID", "Device", "Context", "Stream", "ID", "Kernel Name")
_STATE = re.compile(r"smsp__average_warps_issue_stalled_([a-z_]+)_per_issue_active\.ratio")
_PC_STATE = "smsp__pcsamp_warps_issue_stalled_"
_BANK_CONFLICTS = {
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum": "Shared-memory bank conflicts",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": "Shared-memory bank conflicts (loads)",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum": "Shared-memory bank conflicts (stores)",
}
_TIME_MS = {"ns": 1e-6, "us": 1e-3, "µs": 1e-3, "ms": 1., "s": 1e3,
            "nsecond": 1e-6, "usecond": 1e-3, "msecond": 1., "second": 1e3}
_BYTES = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9,
          "B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9}
_LIMITS = {"registers": "registers", "shared_mem": "shared memory", "warps": "warps", "blocks": "blocks",
           "barriers": "barriers"}
_STATE_NOTES = {
    "long_scoreboard": "Waiting on an L1TEX dependency",
    "short_scoreboard": "Waiting on a non-L1TEX MIO dependency, often shared memory",
    "math_pipe_throttle": "Waiting for a math pipeline slot",
    "barrier": "Waiting at a block barrier",
}

# Nsight Compute identifiers, not its localized display names. Use elapsed
# throughput for both SM and DRAM so neither is inflated by excluding idle cycles.
_PERCENT = {
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "SM throughput",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "DRAM throughput",
    "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed": "ALU throughput",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "Achieved occupancy",
    "smsp__issue_active.avg.pct_of_peak_sustained_active": "Scheduler issue utilization",
    "lts__t_sector_hit_rate.pct": "L2 sector hit rate",
}


@dataclass
class Launch:
    name: str
    ident: str
    cc: str
    grid: str
    block: str
    metrics: dict[str, tuple[float, str]] = field(default_factory=dict)

    def value(self, name, scales=None):
        if (metric := self.metrics.get(name)) is not None:
            value, unit = metric
            if scales is None:
                return value
            if unit in scales:
                return value * scales[unit]
        return None


def parse(text):
    """Read the native metric table, ignoring profiler banners and app stdout."""
    launches = {}
    metric_of = None
    for cells in csv.reader(io.StringIO(text.lstrip("\ufeff"))):
        if "Metric Name" in cells and _HEADER <= set(cells):
            # Bind only the columns we use, including when another header
            # starts a section. Missing optional columns share a blank slot.
            width = len(cells)
            columns = {name: i for i, name in enumerate(cells)}
            metric_of = itemgetter(*(columns[c] for c in _METRIC))
            key_of = itemgetter(*(columns.get(c, width) for c in _IDENTITY))
            details_of = itemgetter(*(columns.get(c, width) for c in ("CC", "Grid Size", "Block Size")))
            continue
        if metric_of is None or len(cells) != width:
            continue
        cells.append("")
        ident, name, metric, unit, raw = metric_of(cells)
        if not ident.isdecimal() or not name or not metric:
            continue  # in particular, a rule/result row is not a metric
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue  # e.g. N/A or an instanced metric, not a launch scalar
        if not math.isfinite(value):
            continue
        key = key_of(cells)
        launch = launches.get(key)
        if launch is None:
            launch = launches[key] = Launch(name, ident, *details_of(cells))
        # A metric can be shown in multiple sections; it still describes one
        # launch, not multiple work items to sum.
        launch.metrics.setdefault(metric, (value, unit))
    return list(launches.values())


def rows(launches):
    """Yield (label, value, unit, provenance, note) for xray's attribution table."""
    names = Counter(launch.name for launch in launches)
    seen = Counter()
    for launch in launches:
        seen[launch.name] += 1
        scope = launch.name
        if names[scope] > 1:
            scope += f" [#{seen[launch.name]}]"
        for label, value, unit, prov, note in _rows(launch):
            yield f"{scope} · {label}", value, unit, prov, note


def _rows(launch):
    duration = launch.value("gpu__time_duration.sum", _TIME_MS)
    if duration is not None:
        details = [f"launch {launch.ident}"]
        details.extend(f"{label} {value}" for label, value in
                       (("CC", launch.cc), ("grid", launch.grid), ("block", launch.block)) if value)
        yield "Kernel duration", duration, "ms", "measured", ", ".join(details)
    for name, label in _PERCENT.items():
        if (value := launch.value(name, {"%": 1})) is not None:
            yield label, value, "%", "measured", None
    if (value := launch.value("launch__registers_per_thread")) is not None:
        yield "Registers per thread", value, "registers/thread", "measured", "Launch metadata"
    if (value := launch.value("sm__maximum_warps_per_active_cycle_pct", {"%": 1})) is not None:
        yield "Theoretical occupancy", value, "%", "modeled", "Nsight Compute launch limit, not a runtime counter"

    limits = {label: value for name, label in _LIMITS.items()
              if (value := launch.value(f"launch__occupancy_limit_{name}")) is not None}
    if limits:
        lowest = min(limits.values())
        binding = " + ".join(label for label, value in limits.items() if value == lowest)
        for label, value in limits.items():
            note = f"Lowest reported block limit: {binding}" if value == lowest and len(limits) > 1 else None
            yield f"Block limit: {label}", value, "blocks/SM", "modeled", note

    total, directions = _dram_traffic(launch)
    for direction, count in directions.items():
        yield f"DRAM bytes {direction}", count, "B", "measured", None
    if total is not None:
        yield "DRAM bytes", total, "B", "measured", None
        if duration is not None and duration > 0:
            yield ("Achieved DRAM bandwidth", total / (duration * 1e6), "GB/s", "measured",
                   "DRAM bytes per profiled launch time")
    for key, label in _BANK_CONFLICTS.items():
        if (value := launch.value(key)) is not None:
            yield label, value, "conflicts", "measured", None
    # Only an explicitly named producer measurement can describe the register file.
    # No L1TEX event can stand in for it.
    for key in ("register_file_bank_conflicts", "Register File Bank Conflicts"):
        if (value := launch.value(key, {u: 1 for u in ("count", "conflicts", "events")})) is not None:
            yield "Register-file bank conflicts", value, "conflicts", "measured", "Explicit producer counter"
            break

    for name, (value, _) in launch.metrics.items():
        if name.startswith(_PC_STATE):
            state = name.removeprefix(_PC_STATE)
            population = "not issued" if state.endswith("_not_issued") else "all cycles"
            yield (f"Warp PC samples ({population}): {state.removesuffix('_not_issued')}", value,
                   "samples", "measured", "Sample count, not warp cycles or a percentage")
        if (match := _STATE.fullmatch(name)) and match[1] != "selected":
            state = match[1]
            yield f"Warp state: {state}", value, "warp cycles/issue-active cycle", "measured", _STATE_NOTES.get(state)


def _dram_traffic(launch):
    total = launch.value("dram__bytes.sum", _BYTES)
    directions = {}
    for direction in ("read", "write"):
        count = launch.value(f"dram__bytes_{direction}.sum", _BYTES)
        if count is None:
            count = launch.value(f"dram__bytes_op_{direction}.sum", _BYTES)
        if count is not None:
            directions[direction] = count
    if total is None and len(directions) == 2:
        total = sum(directions.values())
    return total, directions


def kernel_sample(launch):
    """Normalize counters for one launch without filling absent counters with zero."""
    percent = {"%": 1}
    sample = {
        "gpu_us": launch.value("gpu__time_duration.sum", {k: v * 1000 for k, v in _TIME_MS.items()}),
        "dram_bytes": _dram_traffic(launch)[0],
        "occupancy_pct": launch.value("sm__warps_active.avg.pct_of_peak_sustained_active", percent),
        "occupancy_ceiling_pct": launch.value("sm__maximum_warps_per_active_cycle_pct", percent),
        "issue_pct": launch.value("smsp__issue_active.avg.pct_of_peak_sustained_active", percent),
        "registers_per_thread": launch.value("launch__registers_per_thread"),
        "shared_bank_conflicts": launch.value("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"),
    }
    result = {key: value for key, value in sample.items() if value is not None}
    limits = {label: value for key, label in _LIMITS.items()
              if (value := launch.value(f"launch__occupancy_limit_{key}")) is not None}
    if limits:
        result["residency"] = {"unit": "blocks/SM", "limits": limits}
    stalls = {match[1]: value for key, (value, _) in launch.metrics.items()
              if (match := _STATE.fullmatch(key)) and match[1] != "selected"}
    if stalls:
        result["stalls"] = {"unit": "warp cycles/issue-active cycle", "values": stalls}
    return result
