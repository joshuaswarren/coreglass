"""Apple Neural Engine receipt analyzers for `coreglass xray`: ane-run timings, mil-hwxc plans,
anec packages and island maps.

Split out of ``xray.py`` (G14 modular vendor analyzers); ``coreglass.xray`` re-exports the
entry points."""

import math
import re
import statistics

from coreglass import (
    guards,
)
from coreglass.xray_common import (
    _att,
    _comp,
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
        out["compile"].append(_comp("ane", f"mil-hwxc {target}", int(artifacts), "artifacts", src,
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

def _hwxc_plan(d, path):
    """mil-hwxc dispatch plan (`--dry-run`): what the compiler produced for each MIL operation."""
    src = _src(path)
    programs = _dicts(d.get("programs"))
    out = {"tool": "mil-hwxc", "kind": "plan", "attribution": [], "headroom": [], "flags": [], "compile": [],
           "meta": {"programs": len(programs), "schedule": d.get("schedule") or "per-op",
                    "task_descriptors": sum(p.get("taskDescriptors") or 0 for p in programs)}}
    observations, unknowns = [], []
    for i, p in enumerate(programs):
        surfaces = _dicts(p.get("inputs")) + _dicts(p.get("outputs"))
        if p.get("taskDescriptors") is not None:  # without the count, `unknowns` below names it
            out["compile"].append(_comp(
                "ane", f"{p.get('operation', '?')} ({p.get('file', '?')})", p["taskDescriptors"], "TDs", src,
                note=f"encoder {p.get('encoder')}, {len(p.get('inputs') or [])} in / {len(p.get('outputs') or [])} out, "
                     f"{sum(s.get('allocationBytes') or 0 for s in surfaces)} B surfaces"))
        # knife anti-fabrication (#14477): ANE op names are unmodeled — they
        # record verbatim as observations, and a plan row missing its
        # operation/encoder/taskDescriptor fields is an explicit unknown,
        # never a silent zero.
        if p.get("operation"):
            observations.append({"what": "ANE operation",
                                 "program": i, "values": [p["operation"]]})
        missing = [f for f in ("operation", "encoder", "taskDescriptors")
                   if p.get(f) is None]
        if missing:
            unknowns.append({"what": "plan program fields absent",
                             "program": i, "values": missing})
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
    # v2 manifests mirror the single program's fields at top level; v1 packs
    # list programs only. Never double-count the mirror.
    programs = _dicts(d.get("programs")) or ([d] if d.get("operation") else [])
    out = {"tool": "mil-hwxc", "kind": "anec-package", "attribution": [], "headroom": [],
           "flags": [], "meta": {}, "timeline": [], "compile": []}
    prog_bytes = sum(p.get("bytes") or 0 for p in programs)
    const_bytes = sum(p.get("constantBytes") or 0 for p in programs)
    scratch_bytes = sum(p.get("scratchBytes") or 0 for p in programs)
    alloc_bytes = 0
    logical_bytes = 0
    scratchy = 0
    observations, unknowns = [], []
    for i, p in enumerate(programs):
        surfaces = _dicts(p.get("inputs")) + _dicts(p.get("outputs"))
        surf_alloc = sum(s.get("allocationBytes") or 0 for s in surfaces)
        surf_logical = sum(s.get("logicalBytes") or 0 for s in surfaces)
        alloc_bytes += surf_alloc
        logical_bytes += surf_logical
        if p.get("scratchBytes"):
            scratchy += 1
        note = (f"{p.get('encoder') or '?'}, {p.get('bytes')} B program "
                f"({p.get('constantBytes')} B constants, {p.get('scratchBytes')} B scratch), "
                f"{len(_dicts(p.get('inputs')))} in / {len(_dicts(p.get('outputs')))} out, "
                f"{surf_alloc} B surfaces")
        if p.get("taskDescriptors") is not None:  # without the count, `unknowns` below names it
            out["compile"].append(_comp("ane", f"{p.get('operation', '?')} ({p.get('file', '?')})",
                                        p["taskDescriptors"], "TDs", src, note=note))
        # knife anti-fabrication (#14477): op names record verbatim; absent
        # fields are explicit unknowns, never silent zeros.
        if p.get("operation"):
            observations.append({"what": "ANE operation", "program": i, "values": [p["operation"]]})
        missing = [f for f in ("operation", "encoder", "taskDescriptors") if p.get(f) is None]
        if missing:
            unknowns.append({"what": "package program fields absent", "program": i, "values": missing})
    # v1 lists intermediate names; v2 marks tensors role=intermediate.
    tensors = d.get("tensors")
    tensor_map = tensors.values() if isinstance(tensors, dict) else _dicts(tensors)
    intermediates = max(
        sum(1 for t in tensor_map if isinstance(t, dict) and t.get("role") == "intermediate"),
        len(d.get("intermediates") or []))
    if scratchy:
        out["flags"].append(f"{scratchy} of {len(programs)} programs carry scratch workspace "
                            f"({scratch_bytes} B SRAM-resident spill space)")
    package_bytes = d.get("bytes") or prog_bytes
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
                   "task_descriptors": sum(p.get("taskDescriptors") or 0 for p in programs),
                   "package_bytes": package_bytes or None, "constant_bytes": const_bytes or None,
                   "scratch_bytes": scratch_bytes or None,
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
    src, programs, kinds = _src(path), _dicts(d.get("programs")), {}
    for p in programs:
        kinds.setdefault(str(p.get("kind") or "?"), []).append(p)

    def total(rows, key):
        """None unless every program states the count: a sum over some of them would read as the whole."""
        values = [p.get(key) for p in rows]
        return sum(values) if values and all(map(_finite, values)) else None

    def note(rows):
        size = total(rows, "bytes")
        return f"{len(rows)} programs, " + ("size unknown" if size is None else f"{size} B")

    layout = d.get("iovaLayout") if isinstance(d.get("iovaLayout"), dict) else {}
    return {"tool": "mil-hwxc", "kind": "anep-package", "attribution": [], "headroom": [], "flags": [],
            "compile": [_comp("ane", kind, total(rows, "taskDescriptors"), "TDs", src, note=note(rows))
                        for kind, rows in sorted(kinds.items())],
            "meta": {"schema": d.get("schema"), "target": d.get("target"), "soc": d.get("soc"),
                     "artifact_format": d.get("artifactFormat"), "programs": len(programs),
                     "task_descriptors": total(programs, "taskDescriptors"),
                     "package_bytes": total(programs, "bytes"), "slots": layout.get("slotCount"),
                     "rows": d.get("rows"), "column_tiles": d.get("columnTiles")}}
