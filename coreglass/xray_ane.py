"""Apple Neural Engine receipt analyzers for `coreglass xray`: ane-run timings, mil-hwxc plans,
anec packages and island maps.

Split out of ``xray.py`` (G14 modular vendor analyzers); ``coreglass.xray`` re-exports the
entry points."""

import math
import re
import statistics
from collections import Counter

from coreglass import (
    guards,
)
from coreglass.xray_common import (
    _att,
    _comp,
    _counter,
    _dicts,
    _finite,
    _head,
    _latency,
    _src,
    _track_row,
)

# ---------------------------------------------------------------------------
# ANE: per-call latency (ane-run, mil-hwxc benchmark) and compile statistics (mil-hwxc)
# ---------------------------------------------------------------------------

_ANE_EXEC = re.compile(
    r"(?:(\S+) )?exec ms over (\d+) calls(?: \((\d+) samples?\))?: min ([\d.]+) p10 ([\d.]+) p25 ([\d.]+) "
    r"median ([\d.]+) p75 ([\d.]+) p90 ([\d.]+) p99 ([\d.]+) max ([\d.]+)(?: mean ([\d.]+))?(?: \(pipeline (\d+)\))?")

_ANE_WALL = re.compile(r"pipeline wall ([\d.]+) ms for (\d+) calls = ([\d.]+) ms/call throughput \(([\d.]+) calls/s\)")

_HWXC = re.compile(r"^compiled target=(\S+) artifacts=(\d+)(?: format=(\S+))? output=(\S+)\s*$", re.M)

def _latency_rows(out, s, src, component="ane", share=None):
    """One per-call latency summary -> a timeline row, an attribution row, tail and throughput headroom."""
    label = s["label"] or "exec"
    out["timeline"].append({"track": "ane", "label": label, "spans": s["calls"],
                            "busy_ms": round(s["mean"] * s["samples"], 3)
                            if _finite(s.get("mean")) and _finite(s.get("samples")) else None,
                            "wall_ms": None, "busy_pct": None,
                            "median_us": round(s["median"] * 1e3, 2) if _finite(s.get("median")) else None,
                            "p99_us": round(s["p99"] * 1e3, 2) if _finite(s.get("p99")) else None,
                            "prov": "measured", "src": src})
    out["attribution"].append(_att(component, label, s["median"] if _finite(s["median"]) else None,
                                   "ms/call", src, share=share,
                                   note=f"{s['samples']} samples, min {s['min']:g}, p99 {s['p99']:g}, "
                                        f"max {s['max']:g} ms"))
    if s["samples"] >= 20 and s["median"] and _finite(s["median"]) and _finite(s["p99"]) \
            and s["p99"] > 1.5 * s["median"]:
        out["flags"].append(f"{label}: p99 {s['p99']:g} ms is {s['p99'] / s['median']:.1f}x the median "
                            f"{s['median']:g} ms — tail latency")
    if s.get("mean") and s["min"] and s["samples"] > 1 and _finite(s["mean"]) and _finite(s["min"]):
        out["headroom"].append(_head(f"{label} calls/s", round(1e3 / s["mean"], 2), round(1e3 / s["min"], 2),
                                     "calls/s", src, prov="modeled",
                                     note="ceiling: every call as fast as the fastest observed call"))

def _ane_text(text, path):
    """An ane-run log: `--time` summaries, pipeline walls, and mil-hwxc compile lines, in any mix."""
    src = _src(path)
    out = {"tool": "ane-run", "kind": "exec-time", "attribution": [], "headroom": [], "flags": [], "meta": {},
           "timeline": [], "compile": []}
    runs = []
    for m in _ANE_EXEC.finditer(text) if "exec ms over" in text else ():
        label, calls, samples, lo, _p10, _p25, med, _p75, _p90, p99, hi, mean, _pipe = m.groups()
        runs.append({"label": label, "calls": int(calls), "samples": int(samples or calls), "min": float(lo),
                     "median": float(med), "p99": float(p99), "max": float(hi),
                     "mean": float(mean) if mean else None})
    labelled = len(runs) > 1 and all(r["label"] for r in runs)  # one line per program of one model
    total = sum(r["median"] for r in runs)
    for r in sorted(runs, key=lambda r: -r["median"])[:16]:
        share = r["median"] / total if labelled and total and _finite(r["median"]) else None
        _latency_rows(out, r, src, share=round(share, 4) if _finite(share) else None)
    if len(runs) > 16:
        out["flags"].append(f"{len(runs)} exec summaries in the log; the 16 slowest are shown")
    for m in _ANE_WALL.finditer(text) if "pipeline wall " in text else ():
        wall, calls, per_call, rate = m.groups()
        out["attribution"].append(_att("ane", "pipeline throughput", float(rate), "calls/s", src,
                                       note=f"{calls} calls in {wall} ms wall, {per_call} ms/call"))
    for m in _HWXC.finditer(text) if "compiled target=" in text else ():
        target, artifacts, fmt, output = m.groups()
        count = _count(int(artifacts)) if len(artifacts) <= 20 else None
        if count is None:
            continue
        out["attribution"].append(_counter("ane", "ane_artifacts", "compiled artifacts", count,
                                           "artifacts", src, scope=target))
        out["compile"].append(_comp("ane", f"mil-hwxc {target}", count, "artifacts", src,
                                    note=f"format {fmt}, output {output}" if fmt else f"output {output}"))
    if not runs and out["compile"]:
        out["tool"], out["kind"] = "mil-hwxc", "compile"
    return out if runs or out["compile"] or out["attribution"] else None

def _ane_raw(values, path):
    """`ane-run --time-raw FILE`: every call's exec time in ns, in call order."""
    src = _src(path)
    out = {"tool": "ane-run", "kind": "exec-time-raw", "attribution": [], "headroom": [], "flags": [], "meta": {},
           "timeline": []}
    ms = [v / 1e6 for v in values if _finite(v)]
    if not ms:
        return out
    _latency_rows(out, _latency("per-call exec", ms), src)
    if len(ms) < 2:
        return out
    half = len(ms) // 2
    first, second = sum(ms[:half]) / half, sum(ms[half:]) / (len(ms) - half)
    # A zero first-half mean is a wedged sampler only when the zeros are a
    # coherent pattern: a fully dead series, or a clean all-zero half that
    # flips to an all-nonzero half at the boundary. Zeros mixed with real
    # samples are genuine near-zero exec times, not a dead sampler.
    second_half = ms[half:]
    if first == 0 and (all(v == 0 for v in ms) or all(v > 0 for v in second_half)):
        out["flags"].append(f"the first {half} exec samples report a 0 ms mean; drift is not measurable "
                            "and the sampler may be reporting nothing")
    elif first != 0 and abs(second - first) / first >= 0.02:
        out["flags"].append(f"exec time drifts {100 * (second - first) / first:+.1f}% from the first half of the "
                            f"calls to the second ({first:.3f} to {second:.3f} ms mean)")
    return out

_ANE_CALL = re.compile(r"^(\S+)\t(\d+)\t(\d+)\t(\d+(?:\.\d+)?)\t(\S+)(?:\t-?\d+)?$")

def _ane_call_rows(text):
    """((prompt, step), program, wall ms, exec ms) per CALL row, the rows with no exec time, and every nonblank line."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    calls, missing = [], 0
    for m in filter(None, (_ANE_CALL.match(ln.strip(" \r")) for ln in lines if "\t" in ln)):
        try:
            exec_ms = float(m.group(5))
        except ValueError:  # float(text) only ever raises ValueError: text that
            # is merely huge becomes inf and is refused by the isfinite check below
            exec_ms = math.nan
        wall_ms = float(m.group(4))
        if not math.isfinite(exec_ms) or exec_ms < 0 or not math.isfinite(wall_ms) or wall_ms < 0:
            # "None", "nan", "inf": the run printed no usable exec or wall time
            missing += 1
        else:
            calls.append(((m.group(1), int(m.group(2))), int(m.group(3)), wall_ms, exec_ms))
    return calls, missing, len(lines)

def _ane_calls(text, path):
    """omarchy-ane resident decode `timings.tsv` (tools/qwen_m2_decode.py): one row per ane-session CALL with the
    prompt, step, program index, host round-trip ms around the CALL, the device exec ms the session reports, and
    (newer runs) the CPU of the decode thread. Host round-trip minus device exec is the per-call send, read and
    session IPC cost: the host-versus-device split of every submit."""
    if "\t" not in text:
        return None
    calls, missing, lines = _ane_call_rows(text)
    if not calls or len(calls) + missing < 0.9 * lines:
        return None
    src = _src(path)
    out = {"tool": "omarchy-ane", "kind": "call-timeline", "attribution": [], "headroom": [], "flags": [],
           "meta": {}, "timeline": []}
    wall, dev = sum(c[2] for c in calls), sum(c[3] for c in calls)
    host = [max(c[2] - c[3], 0.0) for c in calls]
    out["timeline"] = [
        _track_row("ane device", src, [c[3] * 1e6 for c in calls], dev * 1e6, wall * 1e6, label="exec per CALL"),
        _track_row("host round-trip", src, [h * 1e6 for h in host], sum(host) * 1e6, wall * 1e6,
                   label="CALL wall minus exec")]
    out["attribution"] += [
        _att("ane", "ANE exec (device)", round(dev, 3), "ms", src, share=round(dev / wall, 4) if wall else None,
             note=f"{len(calls)} calls; share of the summed CALL wall"),
        _att("host", "host round-trip outside exec", round(sum(host), 3), "ms", src,
             share=round(sum(host) / wall, 4) if wall else None,
             note="send + read + session IPC around each CALL")]
    progs = {}
    for _step, prog, w, e in calls:
        p = progs.setdefault(prog, [0.0, 0.0, 0])
        p[0], p[1], p[2] = p[0] + w, p[1] + e, p[2] + 1
    for prog, (w, e, n) in sorted(progs.items(), key=lambda kv: -kv[1][1])[:12]:
        out["attribution"].append(_att("ane", f"program {prog}", round(e, 3), "ms", src,
                                       share=round(e / dev, 4) if dev else None,
                                       note=f"{n} calls, host round-trip +{w - e:.3f} ms"))
    steps = {}
    for step, _prog, w, e in calls:
        s = steps.setdefault(step, [0.0, 0.0])
        s[0], s[1] = s[0] + w, s[1] + e
    step_wall = statistics.median(s[0] for s in steps.values())
    step_dev = statistics.median(s[1] for s in steps.values())
    if wall:
        out["headroom"].append(_head("ANE exec share of CALL wall", round(100.0 * dev / wall, 1), 100.0, "%", src,
                                     prov="modeled", note="device exec / host round-trip, summed over every CALL"))
    if step_wall and step_dev:
        out["headroom"].append(_head("ANE steps/s", round(1e3 / step_wall, 2), round(1e3 / step_dev, 2), "steps/s",
                                     src, prov="modeled",
                                     note="ceiling: each step as fast as its device exec, no host round-trip"))
    late = sum(1 for c in calls if c[3] > c[2] + 0.05)
    if late:
        out["flags"].append(f"{late} calls report device exec above the host round-trip around them: the exec and "
                            "wall columns disagree on units or clocks")
    if wall and sum(host) > dev:
        out["flags"].append(f"host round-trip outside exec is {100 * sum(host) / wall:.0f}% of CALL wall: "
                            "session IPC, not the ANE, bounds these calls")
    if missing:
        out["flags"].append(f"{missing} calls carry no exec time and are left out")
    out["meta"] = {"calls": len(calls), "steps": len(steps), "programs": len(progs),
                   "step_wall_ms_median": round(step_wall, 3), "step_exec_ms_median": round(step_dev, 3)}
    return out

def _hwxc_benchmark(d, path):
    """mil-hwxc `tools/h13_run_linux.py --benchmark-json`: wall time around the libane calls of each program.
    `submit` is the ANE executing; transfer and readback are host copies."""
    src = _src(path)
    out = {"tool": "mil-hwxc", "kind": "benchmark", "attribution": [], "headroom": [], "flags": [], "timeline": [],
           "meta": {"package": d.get("package"), "iterations": d.get("iterations"), "warmup": d.get("warmup"),
                    "kernel": (d.get("host") or {}).get("kernel")}}
    e2e = (d.get("endToEnd") or {}).get("medianSeconds")
    end = e2e * 1e3 if _finite(e2e) else 0
    for p in _dicts(d.get("programs")):
        name = f"{p.get('operation', '?')} ({p.get('file', '?')})"
        submit = p.get("submitSeconds") or {}
        samples = [v * 1e3 for v in submit.get("samples") or [] if _finite(v)]
        if samples:
            s = _latency(f"{name} submit", samples)
            if _finite(submit.get("medianSeconds")):  # the producer's own median, as for transfer and readback
                s["median"] = round(submit["medianSeconds"] * 1e3, 4)
            share = s["median"] / end if end and _finite(end) and _finite(s["median"]) else None
            _latency_rows(out, s, src, share=round(share, 4) if _finite(share) else None)
        for part, label in (("transferSeconds", "transfer"), ("readbackSeconds", "readback")):
            med = (p.get(part) or {}).get("medianSeconds")
            if _finite(med):
                share = med * 1e3 / end if end and _finite(end) else None
                out["attribution"].append(_att("host", f"{name} {label}", round(med * 1e3, 4), "ms/call", src,
                                               share=round(share, 4) if _finite(share) else None))
    if end and _finite(end):
        out["attribution"].append(_att("host", "end to end", round(end, 4), "ms/iteration", src,
                                       note="first transfer to last readback; includes host composition "
                                            "between programs"))
    return out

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
    return out

def _ane_islands(d, path):
    """omarchy-ane.parakeet-encoder-islands.v1: per-variant wall time and ANE
    call counts from an attention-islands encoder run."""
    src = _src(path)
    out = {"tool": "omarchy-ane", "kind": "encoder-islands", "attribution": [], "headroom": [],
           "flags": [], "meta": {}, "timeline": [], "compile": []}
    variants = d.get("variants") if isinstance(d.get("variants"), dict) else {}
    for name, v in sorted((kv for kv in variants.items() if isinstance(kv[1], dict)),
                          key=lambda kv: -(kv[1].get("elapsed_s")
                                         if isinstance(kv[1].get("elapsed_s"), (int, float))
                                         else 0)):
        elapsed = v.get("elapsed_s")
        if not isinstance(elapsed, (int, float)):
            continue  # malformed variant row skips cleanly
        calls = v.get("ane_calls")
        n_calls = len(calls) if isinstance(calls, list) else None
        exec_ms = sum(c["exec_ms"] for c in calls
                      if isinstance(c, dict) and isinstance(c.get("exec_ms"), (int, float))) \
            if isinstance(calls, list) else 0.0
        counts = v.get("island_counts") or {}
        note_bits = []
        if n_calls is not None:
            note_bits.append(f"{n_calls} ane calls")
        if counts:
            note_bits.append("islands " + "/".join(f"{k}={n}" for k, n in sorted(counts.items())))
        # Variants are alternatives, not partitions of one run, so no share is
        # meaningful: elapsed_s is reported raw, never as a fraction of a
        # summed alternative-time total.
        out["attribution"].append(_att(
            "ane", f"{name} encoder wall", round(elapsed, 3), "s", src,
            share=None, note="; ".join(note_bits) or None))
        if exec_ms:
            out["attribution"].append(_att(
                "ane", f"{name} ANE exec", round(exec_ms, 3), "ms", src,
                share=None, note="sum of per-call exec_ms over ane_calls"))
        if n_calls:
            out["compile"].append(_comp("ane", f"{name} ane submissions", n_calls, "calls", src))
        hidden = v.get("hidden_vs_golden")
        if isinstance(hidden, dict) and hidden.get("bit_exact") is False:
            out["flags"].append(f"{name}: encoder hidden output not bit-exact vs golden "
                                f"(rel_l2={hidden.get('rel_l2')}, max_abs={hidden.get('max_abs')})")
        if v.get("tokens_equal_golden") is False or v.get("transcript_equal_golden") is False:
            out["flags"].append(f"{name}: output diverged from the golden transcript "
                                f"(wer={v.get('wer_vs_golden_transcript')})")
    model = d.get("model") or {}
    out["meta"] = {"host": d.get("host"), "model": model.get("repo"),
                   "fixture": (d.get("fixture") or {}).get("name"), "variants": len(variants)}
    if not variants:
        out["flags"].append("no variant rows in the receipt")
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
    return {"tool": "mil-hwxc", "kind": "anep-package", "attribution": counters, "headroom": [], "flags": [],
            "compile": [_comp("ane", kind, _total(rows, "taskDescriptors"), "TDs", src, note=note(rows))
                        for kind, rows in sorted(kinds.items())],
            "meta": {"schema": d.get("schema"), "target": d.get("target"), "soc": d.get("soc"),
                     "artifact_format": d.get("artifactFormat"), "programs": len(programs),
                     "task_descriptors": stats["task_descriptors"],
                     "package_bytes": stats["program_bytes"], "slots": slots,
                     "rows": d.get("rows"), "column_tiles": d.get("columnTiles")}}
