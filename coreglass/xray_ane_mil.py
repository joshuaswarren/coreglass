"""Apple Neural Engine MIL analyzers for `coreglass xray`: what mil-hwxc made of a MIL program. Dispatch plans, ANEC and
ANEP packages, with the programs per operation, fusion, chain tasks, SRAM budget and DMA.

Split out of ``xray_ane.py`` (G12), which keeps the timings; ``coreglass.xray`` re-exports the entry points."""

import re
from collections import Counter

from coreglass import (
    guards,
)
from coreglass.xray_common import (
    _comp,
    _counter,
    _diagnose_empty,
    _dicts,
    _head,
    _src,
)


def _count(value):
    return value if type(value) is int and 0 <= value < 1 << 64 else None

def _total(rows, key):
    """A partial sum would read as the whole program pack."""
    values = [_count(row.get(key)) for row in rows]
    return sum(values) if values and None not in values else None

def _bindings(programs):
    """Surface bindings, not unique allocations: intermediates can be bound by several programs."""
    surfaces = []
    for p in programs:
        for key in ("inputs", "outputs"):
            bindings = p.get(key)
            if not isinstance(bindings, list) or not all(isinstance(b, dict) for b in bindings):
                return None
            surfaces.extend(bindings)
    return surfaces

def _programs(d):
    """Keep a missing entry unknown in totals instead of silently summing the other programs."""
    rows = d.get("programs")
    programs = [p if isinstance(p, dict) else {} for p in rows] if isinstance(rows, list) else []
    # A single-program ANEC manifest can mirror the program at top level or omit the list.
    if not programs and d.get("operation") and _ANEC_SCHEMA.fullmatch(d.get("schema", "")):
        programs = [d]
    # Dry-run and some ANEC writers put workspace on the chain, not its sole program.
    scratch = d.get("scratch")
    if d.get("schedule") == "chain" and len(programs) == 1 and isinstance(scratch, dict):
        if _count(programs[0].get("scratchBytes")) is None:
            programs[0] = {**programs[0], "scratchBytes": scratch.get("bytes")}
    return programs

def _compile_stats(programs, src):
    """Comparable compile counters. Only include a dimension reported across the entire pack."""
    surfaces = _bindings(programs)
    stats = {
        "programs": (len(programs), "programs", "programs"),
        "task_descriptors": (_total(programs, "taskDescriptors"), "task descriptors", "TDs"),
        "program_bytes": (_total(programs, "bytes"), "program images", "B"),
        "constant_bytes": (_total(programs, "constantBytes"), "constants", "B"),
        "scratch_bytes": (_total(programs, "scratchBytes"), "scratch workspace", "B"),
        "dma_read_bytes": (_total(programs, "dmaReadBytes"), "DMA reads", "B"),
        "dma_write_bytes": (_total(programs, "dmaWriteBytes"), "DMA writes", "B"),
        "dma_spill_bytes": (_total(programs, "dmaSpillBytes"), "reported DMA spill", "B"),
    }
    if surfaces is not None:
        stats.update({
            "surface_bindings": (len(surfaces), "surface bindings", "bindings"),
            "surface_allocation_bytes": (_total(surfaces, "allocationBytes"), "bound surface allocation", "B"),
            "surface_logical_bytes": (_total(surfaces, "logicalBytes"), "bound logical tensors", "B"),
        })
    rows = [_counter("ane", f"ane_{key}", label, value, unit, src,
                     note="Sum over bindings, not unique memory" if key.startswith("surface_") else None)
            for key, (value, label, unit) in stats.items() if value is not None and programs]
    return rows, {key: value for key, (value, _, _) in stats.items()}

def _surface_note(p):
    surfaces = _bindings([p])
    if surfaces is None:
        return "surfaces unknown"
    size = _total(surfaces, "allocationBytes")
    size_text = f"{size} B surfaces" if size is not None else "surface size unknown"
    return f"{len(p['inputs'])} in / {len(p['outputs'])} out, {size_text}"

def _name(value):
    return isinstance(value, str) and bool(value.strip())

def _chain_tasks(tasks, descriptors):
    """A task is a descriptor, not a source op: a tiled op can occur many times."""
    if not isinstance(tasks, list) or len(tasks) != descriptors:
        return None
    counts = Counter()
    for i, task in enumerate(tasks):
        if not isinstance(task, dict) or _count(task.get("index")) != i or not _name(task.get("operation")):
            return None
        counts[task["operation"]] += 1
    return counts

def _fusion(p, i, scope, rows, unknowns, src):
    # mil-hwxc's `fused` names consumer results, not the operations that produced them.
    for key, unit, sep in (("fused", "results", ", "), ("fusedOps", "ops", " → ")):
        if key not in p:
            continue
        names = p[key]
        if isinstance(names, list) and all(map(_name, names)):
            rows.append(_counter("ane", f"ane_fused_{unit}", f"MIL fused {unit}", len(names), unit, src,
                                 scope=scope, note=sep.join(names)))
        else:
            unknowns.append({"what": "invalid MIL fusion", "program": i, "values": [key]})
    if p.get("operation") == "chain" and "fused" not in p and "fusedOps" not in p:
        unknowns.append({"what": "MIL fusion not reported", "program": i, "values": ["fused", "fusedOps"]})

def _spill_diagnostics(p, budget, scope, out, src):
    if spill := _count(p.get("dmaSpillBytes")):
        out["flags"].append(f"{scope}: {spill} B reported DMA spill")
    used = _count(p.get("sramBytes"))
    if used is None:
        return
    limit = _count(p.get("sramBudgetBytes")) or _count(budget)
    out["attribution"].append(_counter("ane", "ane_sram_bytes", "SRAM working set", used, "B", src,
                                       scope=scope, note=f"budget {limit} B" if limit else None))
    if limit and used > limit:
        out["attribution"].append(_counter("ane", "ane_sram_over_budget_bytes", "SRAM over budget",
                                           used - limit, "B", src, scope=scope, prov="modeled"))
        out["flags"].append(f"{scope}: {used} B SRAM exceeds {limit} B budget; DMA spill risk")

def _bound_intermediates(programs):
    """Match ANEC `name` or plan `tensor` across programs, retaining each binding once even with fan-out."""
    inputs, outputs = {}, {}
    for i, p in enumerate(programs):
        for key, bindings in (("inputs", inputs), ("outputs", outputs)):
            for b in p[key]:
                name = b.get("tensor", b.get("name"))
                if not _name(name):
                    return {}
                bindings.setdefault(name, []).append((i, b))
    shared = {}
    for name, writes in outputs.items():
        reads = inputs.get(name)
        if reads and len({i for i, _ in writes + reads}) > 1:
            shared[name] = [b for _, b in writes + reads]
    return shared

def _intermediate_dma(programs, out, src):
    shared = _bound_intermediates(programs)
    if not shared:
        return
    names = ", ".join(list(shared)[:6])
    out["flags"].append(f"inter-program tensors ({len(shared)}): {names}; possible DMA traffic; check MIL fusion")
    bindings = [b for group in shared.values() for b in group]
    if (size := _total(bindings, "allocationBytes")) is not None:
        out["attribution"].append(_counter("ane", "ane_intermediate_binding_bytes", "intermediate bindings",
                                           size, "B", src, note="Padded allocations per binding, not DMA traffic"))
    if (size := _total(bindings, "logicalBytes")) is not None:
        out["attribution"].append(_counter("ane", "ane_intermediate_dma_bytes", "potential intermediate DMA",
                                           size, "B", src, prov="modeled",
                                           note="One logical transfer per write/read binding, not measured spills"))

def _mil_counts(groups, d, stats, rows, unknowns, src):
    for op, group in groups.items():
        tds = _total(group, "taskDescriptors")
        rows.append(_counter("ane", "ane_op_programs", "programs", len(group), "programs", src,
                             scope=f"MIL {op}", note=f"{tds} TDs" if tds is not None else None))
    if d.get("schedule") != "chain":
        return
    tasks = _chain_tasks(d.get("tasks"), stats["task_descriptors"]) if stats["programs"] == 1 else None
    if tasks is None:
        unknowns.append({"what": "incomplete MIL chain task map", "values": ["tasks"]})
        return
    for op, count in tasks.items():
        rows.append(_counter("ane", "ane_chain_tasks", "chain tasks", count, "TDs", src, scope=f"MIL {op}"))

def _mil_breakdown(d, programs, out, stats, unknowns, src):
    rows = out["attribution"]
    groups = {}
    for i, p in enumerate(programs):
        if _name(p.get("operation")):
            groups.setdefault(p["operation"], []).append(p)
        scope = f"program {i} ({p.get('operation', '?')})"
        _fusion(p, i, scope, rows, unknowns, src)
        _spill_diagnostics(p, d.get("sramBudgetBytes"), scope, out, src)
    if scratch := stats["scratch_bytes"]:
        count = sum(bool(p["scratchBytes"]) for p in programs)
        out["flags"].append(f"{count} of {len(programs)} programs carry scratch workspace ({scratch} B)")
    if stats.get("surface_bindings"):
        _intermediate_dma(programs, out, src)
    _mil_counts(groups, d, stats, rows, unknowns, src)

def _hwxc_plan(d, path):
    """mil-hwxc dispatch plan (`--dry-run`): what the compiler produced for each MIL operation."""
    src = _src(path)
    programs = _programs(d)
    counters, stats = _compile_stats(programs, src)
    out = {"tool": "mil-hwxc", "kind": "plan", "attribution": counters, "headroom": [], "flags": [], "compile": [],
           "meta": {"programs": len(programs), "schedule": d.get("schedule") or "per-op",
                    "task_descriptors": stats["task_descriptors"]}}
    observations, unknowns = [], []
    for i, p in enumerate(programs):
        if _count(p.get("taskDescriptors")) is not None:
            out["compile"].append(_comp(
                "ane", f"{p.get('operation', '?')} ({p.get('file', '?')})", p["taskDescriptors"], "TDs", src,
                note=f"encoder {p.get('encoder')}, {_surface_note(p)}"))
        # knife anti-fabrication (#14477): ANE op names are unmodeled — they
        # record verbatim as observations, and a plan row missing its
        # operation/encoder/taskDescriptor fields is an explicit unknown,
        # never a silent zero.
        if p.get("operation"):
            observations.append({"what": "ANE operation",
                                 "program": i, "values": [p["operation"]]})
        missing = [f for f in ("operation", "encoder") if p.get(f) is None]
        if _count(p.get("taskDescriptors")) is None:
            missing.append("taskDescriptors")
        if missing:
            unknowns.append({"what": "plan program fields absent",
                             "program": i, "values": missing})
    _mil_breakdown(d, programs, out, stats, unknowns, src)
    if observations or unknowns:
        out["evidence"] = {"observations": observations,
                           "unknowns": unknowns,
                           "limitations": ["ANE op semantics are not "
                                           "modeled; op names print "
                                           "verbatim from the plan"]}
    if d.get("deviceCalls") is False:
        out["flags"].append("dry-run plan: no device calls were made")
    _diagnose_empty(out, "no usable MIL dispatch-plan rows", ["programs"])
    return out

# ANEC program-pack manifest (mil-hwxc `--format anec` output): schema
# "mil-hwxc.h<T>-anec-package.v<N>" — per-program op type, task descriptors,
# program/constant/scratch bytes and surface allocations.
_ANEC_SCHEMA = re.compile(r"^mil-[a-z0-9]+\.[a-z0-9]+-anec-package\.v\d+$")

def _anec_package(d, path):
    """An ANEC program-pack manifest: per-program op/TD/byte counters plus the
    package's dispatch plan and fused-chain intermediates."""
    src = _src(path)
    programs = _programs(d)
    out = {"tool": "mil-hwxc", "kind": "anec-package", "attribution": [], "headroom": [],
           "flags": [], "meta": {}, "timeline": [], "compile": []}
    out["attribution"], stats = _compile_stats(programs, src)
    const_bytes, scratch_bytes = stats["constant_bytes"], stats["scratch_bytes"]
    alloc_bytes, logical_bytes = stats.get("surface_allocation_bytes"), stats.get("surface_logical_bytes")
    observations, unknowns = [], []
    for i, p in enumerate(programs):
        sizes = [f"{size} B {label}" for key, label in (("bytes", "program"), ("constantBytes", "constants"),
                                                       ("scratchBytes", "scratch"))
                 if (size := _count(p.get(key))) is not None]
        note = ", ".join([str(p.get("encoder") or "?"), *sizes, _surface_note(p)])
        if _count(p.get("taskDescriptors")) is not None:
            out["compile"].append(_comp("ane", f"{p.get('operation', '?')} ({p.get('file', '?')})",
                                        p["taskDescriptors"], "TDs", src, note=note))
        # knife anti-fabrication (#14477): op names record verbatim; absent
        # fields are explicit unknowns, never silent zeros.
        if p.get("operation"):
            observations.append({"what": "ANE operation", "program": i, "values": [p["operation"]]})
        missing = [f for f in ("operation", "encoder", "taskDescriptors") if p.get(f) is None]
        if missing:
            unknowns.append({"what": "package program fields absent", "program": i, "values": missing})
    _mil_breakdown(d, programs, out, stats, unknowns, src)
    # v1 lists intermediate names; v2 marks tensors role=intermediate.
    tensors = d.get("tensors")
    tensor_map = tensors.values() if isinstance(tensors, dict) else _dicts(tensors)
    intermediates = max(
        sum(1 for t in tensor_map if isinstance(t, dict) and t.get("role") == "intermediate"),
        len(d.get("intermediates") or []))
    package_bytes = _count(d.get("bytes"))
    if package_bytes is None:
        package_bytes = stats["program_bytes"]
    if package_bytes and const_bytes:
        out["headroom"].append(_head(
            "constant share of package", round(100.0 * const_bytes / package_bytes, 1), 100.0, "%", src,
            prov="modeled", note=f"{const_bytes} B of constants baked into {package_bytes} B of program image"))
    if alloc_bytes and logical_bytes and alloc_bytes > 2 * logical_bytes:
        out["headroom"].append(_head(
            "surface allocation expansion", round(alloc_bytes / logical_bytes, 1), 1.0, "x logical", src,
            prov="measured", note=f"nchw tiling pads {logical_bytes} B of logical tensors to "
                                  f"{alloc_bytes} B of allocated surfaces"))
    out["meta"] = {"schema": d.get("schema"), "target": d.get("target"), "encoder": d.get("encoder"),
                   "artifact_format": d.get("artifactFormat"), "programs": len(programs),
                   "task_descriptors": stats["task_descriptors"],
                   "package_bytes": package_bytes, "constant_bytes": const_bytes,
                   "scratch_bytes": scratch_bytes,
                   "intermediates": intermediates,
                   "dispatch_plan": d.get("dispatchPlan")}
    if observations or unknowns:
        out["evidence"] = {"observations": observations, "unknowns": unknowns,
                           "limitations": [("ANE op semantics are not modeled; op names print "
                                            "verbatim from the manifest")]}
    # Workbook #224 (@anemll findings): static quant lint — silent FP16
    # fallback, FP8 groups wider than 64, and edge-of-range zero-points.
    out["flags"].extend(guards.anec_quant_lint(d))
    _diagnose_empty(out, "no usable ANEC package rows", ["programs"])
    return out

def _anep_package(d, path):
    """An H18G ANEP pack: up to 1,024 one-tile programs on driver slots, so one row per program kind."""
    src, programs, kinds = _src(path), _programs(d), {}
    for p in programs:
        kinds.setdefault(str(p.get("kind") or "?"), []).append(p)

    def note(rows):
        size = _total(rows, "bytes")
        return f"{len(rows)} programs, " + ("size unknown" if size is None else f"{size} B")

    layout = d.get("iovaLayout") if isinstance(d.get("iovaLayout"), dict) else {}
    counters, stats = _compile_stats(programs, src)
    slots = _count(layout.get("slotCount"))
    if slots is not None:
        counters.append(_counter("ane", "ane_slots", "driver slots", slots, "slots", src))
    out = {"tool": "mil-hwxc", "kind": "anep-package", "attribution": counters, "headroom": [], "flags": [],
           "compile": [_comp("ane", kind, _total(rows, "taskDescriptors"), "TDs", src, note=note(rows))
                       for kind, rows in sorted(kinds.items())],
           "meta": {"schema": d.get("schema"), "target": d.get("target"), "soc": d.get("soc"),
                    "artifact_format": d.get("artifactFormat"), "programs": len(programs),
                    "task_descriptors": stats["task_descriptors"],
                    "package_bytes": stats["program_bytes"], "slots": slots,
                    "rows": d.get("rows"), "column_tiles": d.get("columnTiles")}}
    _diagnose_empty(out, "no usable ANEP package rows", ["programs"])
    return out
