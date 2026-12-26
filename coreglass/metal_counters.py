"""Apple GPU hardware counters for `coreglass xray`: Metal 4 Neural Accelerator
(NAX) throughput, register pressure and occupancy.

Three Apple tools export the same counters (Instruments' "Performance Limiters"
set) in three shapes, and each decodes here to the same scopes:

  xctrace   `xcrun xctrace export` XML of the `metal-gpu-counter-intervals`
            table: samples of the whole GPU over time. When the file also holds
            `metal-gpu-intervals`, only samples during compute work count (all GPU work when
            no interval is labeled compute), so window drawing does not dilute a kernel.
  xcode     the Metal debugger's counter table exported as CSV: one row per
            encoder, so each encoder is a scope of its own.
  gpudebug  JSON of `{"counters": {...}}` with the statistics `gpudebug` prints
            per counter (`average`, `min`, `max`, `unit`), keyed
            `group--counter` or nested by group; optional `shader` and `frame`.

How the counters read (Apple's definitions): a *Utilization* is the share of a
unit's peak work that was done; a *Limiter* also counts the time the unit had
work but stalled. So `limiter - utilization` is the unit's stall. An *Influence*
is how strongly one cause (register pressure, L1 pressure, memory stalls) lowers
the occupancy the GPU's occupancy manager aims for. None of them is a share of
run time, and they do not add up to 100.

A counter the export does not carry stays absent. It is never read as zero.
"""

import bisect
import csv
import io
import math
import re
from xml.etree import ElementTree

KIND = "gpu-counters"
COUNTER_TABLE = "metal-gpu-counter-intervals"
WINDOW_TABLE = "metal-gpu-intervals"
RAW_TABLE = "gpu-counter-value"

NAX_UTIL = "neural_accelerator_utilization"
NAX_LIMITER = "neural_accelerator_limiter"
OCCUPANCY = "kernel_occupancy"
OCCUPANCY_TARGET = "occupancy_manager_target"
SPILLED = "spilled_bytes"

# Hardware units with a Limiter/Utilization pair.
_UNITS = {
    "f16": "F16", "f32": "F32", "integer_and_conditional": "Integer and Conditional",
    "integer_and_complex": "Integer and Complex", "control_flow": "Control Flow",
    "l1_cache": "L1 Cache", "last_level_cache": "Last Level Cache", "mmu": "MMU",
    "address_generation": "Address Generation", "texture_read": "Texture Read",
    "texture_write": "Texture Write", "neural_accelerator": "Neural Accelerator",
}
# Totals over several units, or back-pressure from them: reported, never named as the limit.
_AGGREGATES = {"instruction_throughput": "Instruction Throughput",
               "compute_shader_launch": "Compute Shader Launch"}
INFLUENCES = {
    "register_pressure_influence": "Register Pressure Influence",
    "l1_cache_pressure_influence": "L1 Cache Pressure Influence",
    "memory_request_stalls_influence": "Memory Request Stalls Influence",
    "texture_decompression_stalls_influence": "Texture Decompression Stalls Influence",
}
# counter -> (label, unit), in report order. Labels and units are Apple's.
COUNTERS = {
    NAX_UTIL: ("Neural Accelerator Utilization", "%"),
    NAX_LIMITER: ("Neural Accelerator Limiter", "%"),
    OCCUPANCY: ("Kernel Occupancy", "%"),
    "total_occupancy": ("Total Occupancy", "%"),
    OCCUPANCY_TARGET: ("Occupancy Manager Target", "%"),
    "compute_simd_groups_inflight": ("Compute SIMD Groups Inflight", "SIMD groups"),
    **{key: (label, "%") for key, label in INFLUENCES.items()},
    "l1_register_residency": ("L1 Register Residency", "%"),
    "register_l1_read_bandwidth": ("Register L1 Read Bandwidth", "GiB/s"),
    "register_l1_write_bandwidth": ("Register L1 Write Bandwidth", "GiB/s"),
    **{f"{unit}_{suffix}": (f"{label} {suffix.capitalize()}", "%")
       for unit, label in {**_AGGREGATES, **_UNITS}.items() if unit != "neural_accelerator"
       for suffix in ("limiter", "utilization")},
}
# gpudebug's per-shader compiler statistics: name -> (counter, label, unit)
_SHADER = {"Temp registers": ("temp_registers", "Temp Registers", "registers"),
           "Uniform registers": ("uniform_registers", "Uniform Registers", "registers"),
           "Spilled bytes": (SPILLED, "Spilled Bytes", "B")}
# Accept explicit count-valued events from producer exports, not a percentage
# influence or a threadgroup/register-file inference from an ISA listing.
BANK_COUNTS = {
    "register_file_bank_conflicts": ("Register-file bank conflicts", "conflicts"),
    "threadgroup_memory_bank_conflicts": ("Threadgroup-memory bank conflicts", "conflicts"),
}
_COUNT_UNITS = {"conflict", "conflicts", "count", "counts", "events"}
LABELS = {**COUNTERS, **BANK_COUNTS, **{key: (label, unit) for key, label, unit in _SHADER.values()}}

# Heuristic cut-offs, in counter points. Published M5 profiles put background influence at
# 0-2 points and a tile that thrashes L1 at 50, so 5 separates them.
INFLUENCE_FLOOR = 5.0
LIMITER_FLOOR = 10.0
STALL_FLOOR = 10.0
NAX_IDLE = 0.5
UNDERFILLED = 0.75
FLAT = 1.0


def counter_key(name):
    """`Kernel Occupancy`, `3.Kernel Occupancy` and `occupancy--kernel_occupancy` -> `kernel_occupancy`."""
    name = re.sub(r"^\s*\d+\.", "", str(name)).split("--")[-1]
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _number(value):
    """A finite float, or None: an empty or non-numeric cell is not captured, never zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------------------
# xctrace XML
# ---------------------------------------------------------------------------

def is_xctrace_export(path):
    """Whether a file opens as an xctrace table export; reads its first 4 KB only."""
    with open(path, errors="replace") as f:
        return "<trace-query-result" in f.read(4096)


# Cell types no used column has. Labels are unique per sample, so keeping theirs costs the most memory.
_UNUSED = {"formatted-label", "percent", "uint32", "boolean"}


def _rows(path, tables):
    """(table, {column: (text, fmt)}) per row, streamed: an export can be gigabytes.

    Every table's name is added to `tables`, also when it has no rows. xctrace writes a value
    once with id="N" and points back to it with ref="N"; both the cells and the elements
    nested in them define ids. An empty cell is a <sentinel/>."""
    seen, table, columns, node = {}, None, [], None
    for event, el in ElementTree.iterparse(path, events=("start", "end")):
        tag = el.tag
        if event == "start":
            if tag == "node":
                node = el
        elif tag == "row":
            cells = {}
            for column, cell in zip(columns, el):
                if "ref" in cell.attrib:
                    cells[column] = seen.get(cell.attrib["ref"])
                elif cell.tag != "sentinel":
                    cells[column] = ((cell.text or "").strip(), cell.get("fmt", ""))
            yield table, cells
            if node is not None:
                node.clear()  # drop the finished rows, or the tree keeps every one of them
        elif tag == "schema":
            table = el.get("name")
            tables.add(table)
            columns = [col.findtext("mnemonic", "") for col in el.findall("col")]
        elif "id" in el.attrib and tag not in _UNUSED:
            seen[el.attrib["id"]] = ((el.text or "").strip(), el.get("fmt", ""))


def _span(cells):
    """A row's (start, end) in ns, or None."""
    start, dur = (_number((cells.get(column) or ("",))[0]) for column in ("start", "duration"))
    return (start, start + dur) if start is not None and dur and dur > 0 else None


def _merge(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _covered(windows, start, end):
    """ns of [start, end) inside the merged windows."""
    total = 0.0
    for i in range(max(0, bisect.bisect_right(windows, [start, math.inf]) - 1), len(windows)):
        if windows[i][0] >= end:
            break
        total += max(0.0, min(end, windows[i][1]) - max(start, windows[i][0]))
    return total


def _scan(path, windows=None):
    """One pass: time-weighted counter sums (inside `windows` when given) and the GPU work spans."""
    found = {"tables": set(), "sums": {}, "rows": 0, "device": None, "compute": [], "work": []}
    for table, cells in _rows(path, found["tables"]):
        span = _span(cells)
        if table == WINDOW_TABLE and span and windows is None:
            channel = cells.get("channel-name") or ("", "")
            found["compute" if "compute" in (channel[1] or channel[0]).lower() else "work"].append(span)
        if table != COUNTER_TABLE:
            continue
        found["rows"] += 1
        gpu, name = cells.get("gpu"), cells.get("name")
        found["device"] = found["device"] or (gpu and (gpu[1] or gpu[0])) or None
        key = counter_key(name[1] or name[0]) if name else None
        value = _number((cells.get("value") or ("",))[0])
        if key not in COUNTERS or span is None or value is None:
            continue
        weight = span[1] - span[0] if windows is None else _covered(windows, *span)
        if weight <= 0:
            continue
        total = found["sums"].setdefault(key, [0.0, 0.0, value, value, 0])
        total[0] += value * weight
        total[1] += weight
        total[2], total[3] = min(total[2], value), max(total[3], value)
        total[4] += 1
    return found


def parse_xctrace(path):
    """Time-weighted counter means of an xctrace export, or None when it holds no counter table."""
    found = _scan(path)
    if COUNTER_TABLE not in found["tables"]:
        if RAW_TABLE not in found["tables"]:
            return None
        return {"tool": "xctrace", "scopes": [], "meta": {}, "flags": [
            f"{RAW_TABLE} rows carry counter ids without names: export the {COUNTER_TABLE} table instead"]}
    # Compute work alone when any is labeled so: these counters describe kernels, and samples taken
    # while only the window server draws would pull every mean toward zero.
    windows = _merge(found["compute"] or found["work"])
    sums = _scan(path, windows)["sums"] if windows else found["sums"]
    counters = {key: {"value": weighted / weight, "min": low, "max": high, "samples": count}
                for key, (weighted, weight, low, high, count) in sums.items()}
    flags = []
    if not found["rows"]:
        flags.append("the export has a counter table but no rows: record with a GPU counter set "
                     "(Instruments > Recording Options > Performance Limiters)")
    elif not counters:
        flags.append("no occupancy, register-pressure or Neural Accelerator samples during GPU work: "
                     "record with the Performance Limiters counter set")
    elif not windows:
        flags.append("counters are averaged over the whole recording, idle GPU time included: put the "
                     f"{WINDOW_TABLE} table in the same file to count compute work only")
    return {"tool": "xctrace", "scopes": [{"name": None, "counters": counters}] if counters else [],
            "meta": {"device": found["device"],
                     "gpu_work_ms": round(sum(e - b for b, e in windows) / 1e6, 3) if windows else None},
            "flags": flags}


# ---------------------------------------------------------------------------
# Xcode counter CSV
# ---------------------------------------------------------------------------

MAX_ENCODERS = 12  # how many get their readings spelled out; every encoder is filed, because --diff judges the rows


def is_xcode_csv(text):
    line = text[:4096].lstrip("\ufeff \t\r\n").split("\n", 1)[0]
    return "Encoder FunctionIndex" in line and "Encoder Label" in line


def parse_xcode_csv(text):
    """One scope per compute encoder of the Metal debugger's counter table."""
    table = csv.reader(io.StringIO(text.lstrip("\ufeff \t\r\n")))
    header = [h.strip() for h in next(table)]
    columns = {}
    for i, name in enumerate(header):  # Xcode repeats some names; the first column wins
        columns.setdefault(counter_key(name), i)
    # Resolve the projection once in report order. A debugger export often contains
    # unrelated columns and only a subset of the counters this parser knows about.
    projection = [(key, columns[key]) for key in COUNTERS if key in columns]
    labels = tuple(columns.get(key) for key in ("commandbuffer_label", "encoder_label", "index"))
    scopes, other, seen = [], 0, {}
    for cells in table:
        width = len(cells)
        counters = {key: {"value": value} for key, i in projection
                    if i < width and (value := _number(cells[i].strip())) is not None}
        if not counters:
            continue
        # Xcode writes 0.00, not a blank, in the compute columns of a render encoder
        if not any(counters.get(key, {}).get("value") for key in (OCCUPANCY, NAX_UTIL, NAX_LIMITER)):
            other += 1
            continue
        command, encoder, index = (cells[i].strip() if i is not None and i < width else "" for i in labels)
        name = " / ".join(filter(None, (command, encoder))) or f"encoder {index or len(scopes) + 1}"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:  # equal labels must not fold into one row
            name += f" #{seen[name]}"
        scopes.append({"name": name, "counters": counters})
    flags = []
    if other:
        flags.append(f"{other} encoder(s) without kernel occupancy left out")
    if len(scopes) > MAX_ENCODERS:
        flags.append(f"readings cover the first {MAX_ENCODERS} of {len(scopes)} compute encoders; "
                     "the rows and --diff cover them all")
    if not scopes:
        flags.append("no compute encoder with counters in the export")
    return {"tool": "xcode", "scopes": scopes,
            "meta": {"compute_encoders": len(scopes)}, "flags": flags}


# ---------------------------------------------------------------------------
# gpudebug JSON
# ---------------------------------------------------------------------------

def _gpudebug_stats(doc):
    counters = doc.get("counters")
    if not isinstance(counters, dict):
        return {}
    flat = {}
    for name, stat in counters.items():
        if not isinstance(stat, dict):
            continue
        for key, entry in [(name, stat)] if "average" in stat else stat.items():
            if isinstance(entry, dict) and "average" in entry:
                flat.setdefault(counter_key(key), entry)
    return {key: stat for key, stat in flat.items()
            if key in COUNTERS or (key in BANK_COUNTS and str(stat.get("unit", "")).strip().casefold() in _COUNT_UNITS)}


def is_gpudebug(doc):
    return bool(_gpudebug_stats(doc))


def parse_gpudebug(doc):
    counters, flags, unread = {}, [], []
    for key, stat in _gpudebug_stats(doc).items():
        value = _number(stat.get("average"))
        if value is None:
            unread.append(LABELS[key][0])
            continue
        counters[key] = {"value": value, "min": _number(stat.get("min")), "max": _number(stat.get("max"))}
    shader = doc.get("shader") if isinstance(doc.get("shader"), dict) else {}
    for name, (key, _label, _unit) in _SHADER.items():
        if (value := _number(shader.get(name))) is not None:
            counters[key] = {"value": int(value)}
    frame = doc.get("frame") if isinstance(doc.get("frame"), dict) else {}
    if str(frame.get("Consistent state", "")).lower() == "no":
        flags.append("the GPU did not hold its performance state: do not compare this profile's time")
    if unread:
        flags.append("counters without a numeric average left out: " + ", ".join(unread))
    gpu_ms = re.fullmatch(r"([\d.]+) ms", str(frame.get("GPU time", "")))
    return {"tool": "gpudebug", "scopes": [{"name": None, "counters": counters}] if counters else [],
            "meta": {"device": doc.get("device"), "cores": frame.get("Cores"),
                     "gpu_ms": _number(gpu_ms[1]) if gpu_ms else None}, "flags": flags}


# ---------------------------------------------------------------------------
# Reading the counters
# ---------------------------------------------------------------------------

def unit_stall_points(values):
    """Limiter minus utilization for hardware units with both counters, not aggregate back-pressure."""
    return {unit: limit - util for unit in _UNITS
            if (limit := values.get(f"{unit}_limiter")) is not None
            and (util := values.get(f"{unit}_utilization")) is not None and limit >= util}


def verdict(values):
    """What limits one scope, from {counter: value}. Every field is None when its counters are absent.

    limit     the unit with the highest limiter, when that reaches LIMITER_FLOOR
    stall     that unit's limiter - utilization
    pressure  the strongest occupancy influence, when it reaches INFLUENCE_FLOOR
    """
    out = {"limit": None, "limiter": None, "stall": None, "pressure": None, "influence": None}
    limiters = [(values[f"{unit}_limiter"], unit) for unit in _UNITS if f"{unit}_limiter" in values]
    if limiters:
        value, unit = max(limiters)
        if value >= LIMITER_FLOOR:
            out["limit"], out["limiter"] = _UNITS[unit], value
            if (util := values.get(f"{unit}_utilization")) is not None:
                out["stall"] = max(0.0, value - util)
    influences = [(values[key], key) for key in INFLUENCES if key in values]
    if influences:
        value, key = max(influences)
        if value >= INFLUENCE_FLOOR:
            out["pressure"], out["influence"] = INFLUENCES[key].removesuffix(" Influence"), value
    return out


def summary(v):
    """A verdict in a few words, for a before -> after line."""
    parts = [f"{v['pressure']} on occupancy"] if v["pressure"] else []
    if v["limit"]:
        parts.append(f"{v['limit']} limiter {v['limiter']:.1f}%")
    return ", ".join(parts) or "no dominant limit"


def reading(values):
    """The sentences a lane should read first for one scope."""
    v, lines = verdict(values), []
    if v["pressure"]:
        lines.append(f"occupancy is held down by {v['pressure']} (influence {v['influence']:.1f}%)")
    if v["limit"]:
        line = f"top limiter: {v['limit']} {v['limiter']:.1f}%"
        if v["stall"] is not None:
            line += f", stalled {v['stall']:.1f} points"
            if v["stall"] >= STALL_FLOOR:
                line += " (the unit has work but waits)"
            elif v["limit"] == _UNITS["neural_accelerator"]:
                line += " (the matrix units are fed: less or cheaper matrix work is the way forward)"
        lines.append(line)
    elif any(f"{unit}_limiter" in values for unit in _UNITS):
        lines.append(f"no unit's limiter reaches {LIMITER_FLOOR:.0f}%")
    nax, spilled = values.get(NAX_UTIL), values.get(SPILLED)
    if nax is not None and max(nax, values.get(NAX_LIMITER, 0.0)) < NAX_IDLE:
        lines.append("the Neural Accelerators did no work")
    occupancy, target = values.get(OCCUPANCY), values.get(OCCUPANCY_TARGET)
    if occupancy is not None and target and not v["pressure"] and occupancy < UNDERFILLED * target:
        lines.append(f"kernel occupancy {occupancy:.1f}% is well under the {target:.1f}% target with no pressure "
                     "counter active: check grid size, barriers and gaps between dispatches")
    register = values.get("register_pressure_influence")
    if spilled and register is not None:
        lines.append(f"{spilled} B spilled, register pressure influence {register:.1f}%: "
                     + ("the spills cost occupancy" if register >= INFLUENCE_FLOOR
                        else "the spills are not what limits occupancy"))
    return lines


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------

_HIGHER_IS_WORSE = {*INFLUENCES, SPILLED}


def _scopes_of(report):
    """{(tool_kind, scope): {counter: value}} from a report's rows, so a saved report diffs like a receipt.

    A counter two receipts both report has no single value and is dropped."""
    scopes, repeated = {}, set()
    for row in report.get("attribution", []):
        key, value = row.get("counter"), row.get("value")
        if key not in LABELS or isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        where = (str(row.get("tool_kind")), row.get("scope"))
        if key in scopes.setdefault(where, {}):
            repeated.add((where, key))
        scopes[where][key] = value
    for where, key in repeated:
        scopes[where].pop(key, None)
    return scopes


def _change(key, delta):
    if abs(delta) < FLAT:
        return "flat"
    if key in _HIGHER_IS_WORSE:
        return "worse" if delta > 0 else "better"
    if key == NAX_UTIL:
        return "better" if delta > 0 else "worse"
    return "changed"  # occupancy or a limiter going up is neither good nor bad on its own


def compare(before, after):
    """Per-scope counter changes between two reports, or [] when either has none.

    Only NAX utilization, the pressure influences and spills get better/worse: the fastest
    published M5 kernels run at low occupancy, and a limiter also rises when its unit does more."""
    b_scopes, a_scopes = _scopes_of(before), _scopes_of(after)
    out = []
    for where, b in b_scopes.items():
        a = a_scopes.get(where)
        shared = [key for key in b if a and key in a]
        if not shared:
            continue
        rows = [{"counter": key, "label": LABELS[key][0], "unit": LABELS[key][1],
                 "before": b[key], "after": a[key], "delta": round(a[key] - b[key], 3),
                 "change": _change(key, a[key] - b[key])} for key in shared]
        rows.sort(key=lambda r: ({"worse": 0, "better": 1, "changed": 2, "flat": 3}[r["change"]], -abs(r["delta"])))
        out.append({"tool_kind": where[0], "scope": where[1],
                    "before": verdict(b), "after": verdict(a),
                    "shift": f"{summary(verdict(b))} -> {summary(verdict(a))}", "rows": rows})
    return out


def compare_markdown(scopes):
    lines, more = [], len(scopes) - MAX_ENCODERS
    if more > 0:  # the largest regressions first; `rows` opens with the worst counter of its scope
        scopes = sorted(scopes, key=lambda s: (s["rows"][0]["change"] != "worse", -abs(s["rows"][0]["delta"])))
    for s in scopes[:MAX_ENCODERS]:
        title = "Metal counters" + (f": {s['scope']}" if s["scope"] else "")
        lines += ["", f"## {title.replace('|', '/')}", "", f"limit: {s['shift']}", "",
                  "| counter | before | after | delta | change |", "|---|---|---|---|---|"]
        moved = [r for r in s["rows"] if r["change"] != "flat"]
        for r in moved:
            unit = "%" if r["unit"] == "%" else f" {r['unit']}"
            points = " points" if r["unit"] == "%" else unit
            lines.append(f"| {r['label']} | {r['before']:g}{unit} | {r['after']:g}{unit} | "
                         f"{r['delta']:+g}{points} | {r['change']} |")
        flat = len(s["rows"]) - len(moved)
        if flat:
            lines.append(f"| {flat} counter(s) moved less than {FLAT:g} | | | | flat |")
    if more > 0:
        lines += ["", f"{more} more scope(s) compared: leave out --compare to list them all"]
    return lines
