"""Per-kernel compiler counters for `coreglass xray --diff`: did this build use more
registers, spill, or lose occupancy, kernel by kernel?

Every xray parser that reads a compiler's per-kernel statistics files them here under
one vocabulary, next to its display rows: Mesa shader stats (RADV, Honeykrisp AGX,
Intel Xe) for Vulkan, metal-xray's AIR profile for Metal, and cuda-xray and ptxas
output for CUDA. A display row shows whichever number matters most, so its unit
changes when a kernel starts to spill; these counters never change meaning.

These are static numbers from the compiler. `metal_counters` holds the ones the GPU
measures while it runs. A counter a receipt does not carry stays absent, never zero.
"""

import math
from collections import deque

# counter -> (label, unit, the direction that is worse: 1 up, -1 down, 0 neither).
# Size and memory-layout counters are reported but not judged: unrolling a loop adds
# instructions on purpose, and a larger tile uses more shared memory on purpose.
COUNTERS = {
    "registers": ("Registers", "registers", 1),
    "spill_ops": ("Spills and fills", "ops", 1),
    "spill_bytes": ("Spilled bytes", "B", 1),
    "spilled_registers": ("Spilled registers", "registers", 1),
    "scratch_bytes": ("Scratch memory", "B", 1),
    "local_bytes": ("Local memory", "B", 1),
    "local_ops": ("Local memory instructions", "ops", 1),
    "occupancy": ("Theoretical occupancy", "%", -1),
    "max_waves": ("Max waves", "waves", -1),
    "max_threads": ("Max threads", "threads", -1),
    "max_warps": ("Max warps", "warps", -1),
    "cycles": ("Estimated cycles", "cycles", 1),
    "latency": ("Estimated latency", "cycles", 1),
    "inverse_throughput": ("Estimated inverse throughput", "cycles", 1),
    "wait_carriers": ("Wait carriers", "ops", 1),
    "cf_drains": ("Control-flow drains", "ops", 1),
    "loop_cf_drains": ("Loop control-flow drains", "ops", 1),
    "staging_copies": ("Staging copies", "ops", 1),
    "loop_immediates": ("Loop immediates", "ops", 1),
    "loop_uniform_copies": ("Loop uniform copies", "ops", 1),
    "scalar_registers": ("Scalar registers", "registers", 0),
    "instructions": ("Instructions", "instrs", 0),
    "air_simd_mma": ("SIMD-group 8x8 MMA", "sites", 0),
    "air_matmul2d": ("Metal 4 matmul2d", "sites", 0),
    "air_multiply_adds": ("Multiply-add calls", "sites", 0),
    "air_fp_ops": ("FP arithmetic", "sites", 0),
    "air_loads": ("Loads", "sites", 0),
    "air_stores": ("Stores", "sites", 0),
    "preamble_instructions": ("Preamble instructions", "instrs", 0),
    "native_instructions": ("Native instructions", "instrs", 0),
    "native_immediate_loads": ("Native immediate loads", "ops", 0),
    "texture_operations": ("Texture operations", "ops", 0),
    "code_bytes": ("Code size", "B", 0),
    "shared_bytes": ("Shared or threadgroup memory", "B", 0),
    "barriers": ("Barriers", "barriers", 0),
    "control_barriers": ("Control barriers", "barriers", 0),
    "memory_barriers": ("Memory barriers", "barriers", 0),
    "workgroup_barriers": ("Workgroup control barriers", "barriers", 0),
    "subgroup_barriers": ("Subgroup control barriers", "barriers", 0),
    "subgroup_ops": ("Subgroup operations", "ops", 0),
}
_COUNTER_ORDER = {key: index for index, key in enumerate(COUNTERS)}
_KNOWN_COUNTERS = COUNTERS.keys()


def _number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def unsigned_count(value):
    """A whole, nonnegative count from a compiler receipt, or None."""
    if type(value) is int and 0 <= value < 2**64:
        return value
    if type(value) is float and 0 <= value < 2**64 and value.is_integer():
        return int(value)
    return None


def total(*values):
    """The sum of the values that are there, or None when none is."""
    present = [v for v in map(_number, values) if v is not None]
    return sum(present) if present else None


def subgroups(threads, width):
    """Lane fill describes one workgroup, not the fraction of resident SIMD groups."""
    if not threads or not width:
        return {}
    groups = (threads + width - 1) // width
    return {"wave_size": width, "threads_per_workgroup": threads, "subgroups_per_workgroup": groups,
            "lane_fill_pct": round(100 * threads / (groups * width), 1)}


def resources(occupancy, space, size, spill, *, prov="measured", limit=None):
    """Keep compiler limits and modeled ratios separate from the numeric counters used by --diff."""
    result = {}
    if occupancy:
        result["occupancy"] = occupancy
    if size is not None:
        memory = {"space": space, "bytes": size, "prov": prov}
        if limit:
            memory.update(limit_bytes=limit, pct_of_limit=round(100 * size / limit, 1))
        result["shared_memory"] = memory
    if spill and spill > 0:
        result["warnings"] = ["register-spill"]
    return result


def kernel(name, src, ident=None, *, resources=None, **counters):
    """One kernel's counters as a list of zero or one record, ready to extend a receipt's
    `kernels`. `ident` names the kernel more exactly than `name` does (a mangled name, a
    source hash); it is tried first when two reports are paired."""
    counters = {key: value for key, value in counters.items() if _number(value) is not None}
    if not counters and not resources:
        return []
    row = {"kernel": str(name), "src": src, "counters": counters}
    if ident:
        row["ident"] = str(ident)
    if resources:
        row.update(resources)
    return [row]


def shader_spill(isa, fields):
    """Return (observed count, exact total). One positive counter proves a spill, not the total."""
    if isa == "amd" and "spilled" in fields:
        return fields["spilled"], fields["spilled"]
    keys = ("spilled_vgprs", "spilled_sgprs") if isa == "amd" else ("spills", "fills")
    first, second = (fields.get(k) for k in keys)
    if first is None or second is None:
        return first or second or None, None
    count = first + second
    return count, count


def shader(row, src):
    """The counters of one shader-stats row (`xray.parse_shaderdb_text`, `pipeline_stats.parse`)."""
    f, isa = row["fields"], row.get("isa", "agx")
    counters = {"scratch_bytes": f.get("scratch"), "instructions": f.get("instrs", f.get("instructions")),
                "code_bytes": f.get("code_size"), "cycles": f.get("cycles"), "latency": f.get("latency"),
                "inverse_throughput": f.get("inv_throughput"),
                "shared_bytes": f.get("lds", f.get("workgroup_memory_size"))}
    _, spill_total = shader_spill(isa, f)
    if isa == "amd":
        counters.update(registers=f.get("vgprs"), scalar_registers=f.get("sgprs"), max_waves=f.get("max_waves"),
                        spilled_registers=spill_total)
    else:
        counters.update(registers=f.get("grf") if isa == "intel" else f.get("gprs", f.get("registers")),
                        spill_ops=spill_total)
    if isa == "agx":
        counters.update(max_threads=f.get("threads"), wait_carriers=f.get("carriers"),
                        preamble_instructions=f.get("preamble_inst"), native_instructions=f.get("native"),
                        native_immediate_loads=f.get("native_ldimm"))
        for key in ("cf_drains", "loop_cf_drains", "staging_copies", "loop_immediates",
                    "loop_uniform_copies", "texture_operations"):
            if key in f:
                counters[key] = f[key]
    elif isa == "intel":  # the thread count follows from the register mode
        counters["occupancy"] = (row.get("occupancy") or {}).get("pct")
    elif isa == "nvidia":  # the most warps an SM can hold differs by chip, so there is no percentage
        counters["max_warps"] = f.get("max_warps")
    return kernel(row["stage"], src, ident=row.get("source_blake3"), resources=row.get("resources"), **counters)


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------

def _pair(before, after, name):
    """Pair two lists of kernels that share `name(kernel)`: (pairs, rest of before, rest of after).

    Several kernels can share a name (Mesa names none of them, and templates share a short one).
    Those are paired by equal counters first, and the rest in capture order, but only when both
    sides have equally many left: with one added or removed there is no telling which is which."""
    groups = {}
    for side, kernels in enumerate((before, after)):
        for k in kernels:
            groups.setdefault(name(k), ([], []))[side].append(k)
    pairs, rest = [], ([], [])
    for key, (b, a) in groups.items():
        how = "name" if len(b) == len(a) == 1 else "order"
        if key is not None and how == "order":
            # Equal-counters matches first: bucket the after side so each
            # before kernel does one dict lookup, not a scan — name-colliding
            # template instantiations make the linear version quadratic.
            buckets = {}
            for i, x in enumerate(a):
                buckets.setdefault(tuple(sorted(x["counters"].items())), deque()).append(i)
            used_b, used_a = set(), set()
            for j, k in enumerate(b):
                bucket = buckets.get(tuple(sorted(k["counters"].items())))
                if bucket:
                    i = bucket.popleft()
                    pairs.append((k, a[i], how))
                    used_b.add(j)
                    used_a.add(i)
            b = [k for j, k in enumerate(b) if j not in used_b]
            a = [x for i, x in enumerate(a) if i not in used_a]
        if key is not None and len(b) == len(a):
            pairs += [(x, y, how) for x, y in zip(b, a)]
        else:
            rest[0].extend(b)
            rest[1].extend(a)
    return pairs, *rest


def _pairs(before, after):
    pairs = []
    for name in (lambda k: (k.get("tool_kind"), k["ident"]) if k.get("ident") else None,
                 lambda k: (k.get("tool_kind"), k["kernel"])):
        found, before, after = _pair(before, after, name)
        pairs += found
    # one kernel per side from the same tool is a before and after of it, whatever it is called now
    if not pairs and len(before) == len(after) == 1 and before[0].get("tool_kind") == after[0].get("tool_kind"):
        return [(before[0], after[0], "only kernel")], [], []
    return pairs, before, after


def worse_by(row):
    """How far a `worse` row moved, for a gate: percent of its before value, or points for a
    counter that is a percentage. From zero it is infinite. None for any other row."""
    if row.get("change") != "worse":
        return None
    if row["unit"] == "%":
        return abs(row["delta"])
    return math.inf if row["before"] == 0 else 100.0 * abs(row["delta"]) / abs(row["before"])


def _shared_counters(b, a):
    """The known counters with finite measurements on both sides of a kernel match."""
    before, after = b["counters"], a["counters"]
    # Most producers emit only a few counters. Intersect before converting any
    # values, then retain vocabulary order for ties in compare()'s stable sort.
    if min(len(before), len(after)) <= len(COUNTERS) // 2:
        shared = before.keys() & after.keys() & _KNOWN_COUNTERS
        keys = sorted(shared, key=_COUNTER_ORDER.__getitem__)
    else:
        # Dense reports already benefit from walking the short, ordered vocabulary.
        keys = COUNTERS
    for key in keys:
        old, new = _number(before.get(key)), _number(after.get(key))
        if old is not None and new is not None:
            yield key, old, new


def _pair_name(b, a):
    return b["kernel"] if b["kernel"] == a["kernel"] else f"{b['kernel']} -> {a['kernel']}"


def _rows(b, a, how, shared):
    name = _pair_name(b, a)
    for key, old, new in shared:
        if old == new:
            continue
        label, unit, bad = COUNTERS[key]
        delta = new - old
        yield {"tool_kind": a.get("tool_kind"), "kernel": name, "paired_by": how, "counter": key, "label": label,
               "unit": unit, "before": old, "after": new, "delta": round(delta, 3),
               "delta_pct": round(100.0 * delta / old, 2) if old and unit != "%" else None,
               "change": "changed" if not bad else "worse" if delta * bad > 0 else "better"}


_BACKENDS = {"shaderdb:agx/xe-stats": "Vulkan SPIR-V", "vulkan:pipeline-stats": "Vulkan SPIR-V",
             "metal-xray:analyze": "Metal AIR"}
# Per-lane 32-bit equivalents. Xe GRFs are vector registers; older reports lack the ISA.
_REGISTER_UNITS = {"agx": ("AGX GPR16", 0.5), "amd": ("VGPR", 1), "nvidia": ("NVIDIA GPR", 1),
                   "intel": ("GRF", None)}


def _pressure(k):
    backend = _BACKENDS[k["tool_kind"]]
    unit, scale = (("live regs32", 1) if backend == "Metal AIR" else
                   _REGISTER_UNITS.get(k.get("isa"), ("registers", None)))
    regs = unsigned_count(k["counters"].get("registers"))
    occ = k.get("occupancy") or {}
    pct = _number(occ.get("pct"))
    if pct is not None and not 0 <= pct <= 100:
        pct = None
    return {"backend": backend, "registers": regs, "register_unit": unit,
            "regs32": regs * scale if regs is not None and scale is not None else None,
            "occupancy_pct": pct, "occupancy_basis": occ.get("basis") if pct is not None else None}


def _cross_row(b, a):
    old, new = _pressure(b), _pressure(a)
    if old["backend"] == new["backend"]:
        return None
    if all(None in (old[key], new[key]) for key in ("occupancy_pct", "registers")):
        return None

    def delta(key):
        return None if None in (old[key], new[key]) else round(new[key] - old[key], 3)

    return {"kernel": _pair_name(b, a), "paired_by": "name" if b["kernel"] == a["kernel"] else "only kernel",
            "prov": "modeled", "before": old, "after": new,
            "occupancy_delta_pp": delta("occupancy_pct"), "regs32_delta": delta("regs32")}


def _cross_index(kernels, single):
    """Capture order and identical counter values convey no identity across compilers."""
    index = {}
    for i, k in enumerate(kernels):
        if k.get("tool_kind") in _BACKENDS:
            name = "" if single else k["kernel"]
            index[name] = i if name not in index else None
    return index


def _cross_backend(before, after, single, top):
    b, a = _cross_index(before, single), _cross_index(after, single)
    used_b, used_a, rows = set(), set(), []
    for name in sorted(b.keys() & a.keys()):
        i, j = b[name], a[name]
        if i is None or j is None:
            continue
        if row := _cross_row(before[i], after[j]):
            used_b.add(i)
            used_a.add(j)
            rows.append(row)
    if not rows:
        return {}, before, after
    return ({"cross_backend": {"compared": len(rows), "rows": rows[:top]}},
            [k for i, k in enumerate(before) if i not in used_b],
            [k for j, k in enumerate(after) if j not in used_a])


def compare(before, after, top=10):
    """The counters that moved between two reports, worst first, or None when neither has any.
    `top` bounds the lists; `gate_worst` and the counts cover every kernel."""
    b_all, a_all = before.get("kernels") or [], after.get("kernels") or []
    if not b_all and not a_all:
        return None
    pairs, b_rest, a_rest = _pairs(b_all, a_all)
    cross, b_rest, a_rest = _cross_backend(b_rest, a_rest, len(b_all) == len(a_all) == 1, top)
    rows = []
    still = in_order = no_shared = 0
    for b, a, how in pairs:
        shared = list(_shared_counters(b, a))
        if not shared:
            # A name match is not a measurement. For example, ptxas can
            # report registers while a SASS-only dump has instruction counts.
            no_shared += 1
            continue
        moved = list(_rows(b, a, how, shared))
        rows += moved
        still += not moved
        in_order += how == "order"
    rows.sort(key=lambda r: ({"worse": 0, "better": 1, "changed": 2}[r["change"]], -(worse_by(r) or 0),
                             r["kernel"]))
    return {**cross, "compared": len(pairs) - no_shared, "unchanged": still,
            "no_shared_counters": no_shared, "in_order": in_order,
            "worse": sum(r["change"] == "worse" for r in rows), "better": sum(r["change"] == "better" for r in rows),
            "moved": len(rows), "rows": rows[:top],
            "gate_worst": rows[0] if rows and rows[0]["change"] == "worse" else None,
            "only_before": len(b_rest), "only_after": len(a_rest),
            "unpaired": {"before": [k["kernel"] for k in b_rest[:top]], "after": [k["kernel"] for k in a_rest[:top]]}}


def _value(value, unit):
    return f"{value:g}%" if unit == "%" else f"{value:,}"


def _pressure_text(side):
    pct, regs = side["occupancy_pct"], side["registers"]
    occupancy = f"{pct:g}%" if pct is not None else "occupancy not captured"
    pressure = f"{regs:,} {side['register_unit']}" if regs is not None else "registers not captured"
    if side["regs32"] is not None and side["regs32"] != regs:
        pressure += f" ({side['regs32']:g} regs32)"
    return f"{side['backend']}: {occupancy}, {pressure}"


def _cross_markdown(cross):
    def delta(value, unit):
        return f"{value:+g} {unit}" if value is not None else "–"

    lines = ["", "### Vulkan SPIR-V vs Metal AIR", "",
             ("Occupancy is modeled. Vulkan reports allocation; AIR estimates live registers. "
              "Deltas are after minus before, not regression checks."), "",
             "| kernel | before | after | occupancy delta | register pressure delta |",
             "|---|---|---|---|---|"]
    for row in cross["rows"]:
        name = row["kernel"].replace("|", "/")
        if row["paired_by"] == "only kernel":
            name += " (only kernel on each side)"
        lines.append(f"| {name} | {_pressure_text(row['before'])} | {_pressure_text(row['after'])} | "
                     f"{delta(row['occupancy_delta_pp'], 'points')} | {delta(row['regs32_delta'], 'regs32')} |")
    if more := cross["compared"] - len(cross["rows"]):
        lines += ["", f"{more} more kernel{'s' if more != 1 else ''} (--top)."]
    return lines


def compare_markdown(block):
    if not block:
        return []

    def count(n, what="kernel"):
        return f"{n} {what}{'' if n == 1 else 's'}"

    lines = ["", "## Kernel counters"]
    cross = block.get("cross_backend")
    if not cross or block["compared"]:
        lines += ["", (f"{count(block['compared'])} compared, {block['unchanged']} unchanged; "
                       f"{count(block['worse'], 'counter')} worse, {block['better']} better.")]
    if block["rows"]:
        lines += ["", "| kernel | counter | before | after | delta | change |", "|---|---|---|---|---|---|"]
        for r in block["rows"]:
            pct = f" ({r['delta_pct']:+g}%)" if r["delta_pct"] is not None else ""
            delta = f"{r['delta']:+g} points" if r["unit"] == "%" else f"{r['delta']:+,} {r['unit']}{pct}"
            lines.append(f"| {r['kernel'].replace('|', '/')} | {r['label']} | {_value(r['before'], r['unit'])} | "
                         f"{_value(r['after'], r['unit'])} | {delta} | {r['change']} |")
    if block["moved"] > len(block["rows"]):
        lines += ["", f"{block['moved'] - len(block['rows'])} more counters moved (--top)."]
    if block["in_order"]:
        lines += ["", (f"{count(block['in_order'])} share a name with others and were paired in capture order: "
                       "capture both sides with the same workload.")]
    if no_shared := block.get("no_shared_counters"):
        lines += ["", f"Not compared: {count(no_shared, 'matched kernel')} with no shared numeric counters."]

    if block["only_before"] or block["only_after"]:
        names = [f"{side}: {', '.join(n.replace('|', '/') for n in block['unpaired'][side])}"
                 for side in ("before", "after") if block["unpaired"][side]]
        lines += ["", (f"Not compared: {count(block['only_before'])} only in before, {block['only_after']} only in "
                       f"after ({'; '.join(names)}).")]
    if cross:
        lines += _cross_markdown(cross)
    return lines
