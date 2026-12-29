"""Vulkan / AMD / Intel shader and pipeline analyzers for `coreglass xray`: Chrome and Vulkan
traces, shaderdb stats, occupancy and pipeline statistics.

Split out of ``xray.py`` (G14 modular vendor analyzers); ``coreglass.xray`` re-exports the
entry points."""

import re
import statistics
from collections import Counter
from operator import itemgetter
from typing import TypeGuard

from coreglass import (
    kernel_counters,
    pipeline_stats,
    spirv,
    token_ab,
    vulkan_stats,
)
from coreglass.xray_common import (
    _att,
    _comp,
    _component,
    _counter,
    _dicts,
    _finite,
    _g,
    _gpu_waits,
    _head,
    _phase_counter_rows,
    _plural,
    _positive,
    _spans_record,
    _src,
    _union,
)


def _chrome_trace(events, path):
    """Chrome / Perfetto Trace Event JSON: complete (X) spans and begin/end (B/E) pairs, in microseconds. A track
    is the event's process name, else its category, else its pid."""
    procs, raw, stack = {}, [], {}
    malformed = 0
    for e in events:
        if not isinstance(e, dict):
            continue
        # pid/tid only pair B with E: repr keeps them hashable whatever the
        # receipt carries, and never mis-pairs two values
        ph, key = e.get("ph"), (repr(e.get("pid")), repr(e.get("tid")))
        if ph == "M" and e.get("name") == "process_name":
            args = e.get("args")
            procs[key[0]] = args.get("name") if isinstance(args, dict) else None
        elif ph == "X":
            if _finite(e.get("ts")):
                raw.append((e, e["ts"], e["dur"] if _finite(e.get("dur")) else 0))
            else:
                malformed += 1
        elif ph == "B":
            # a begin we could not time still holds its level on the stack
            # (None): its own E must close that level, not the span beneath it
            stack.setdefault(key, []).append(e if _finite(e.get("ts")) else None)
            if not _finite(e.get("ts")):
                malformed += 1
        elif ph == "E":
            if stack.get(key):
                begin = stack[key].pop()
                if begin is None:
                    pass  # a dropped begin's own end: the pair is gone
                elif _finite(e.get("ts")):
                    raw.append((begin, begin["ts"], e["ts"] - begin["ts"]))
                else:
                    malformed += 1
    spans = [(str(procs.get(repr(e.get("pid"))) or e.get("cat") or f"pid {e.get('pid')}"), str(e.get("name") or "?"),
              ts * 1e3, dur * 1e3) for e, ts, dur in raw]
    out = _spans_record("chrome-trace", "trace-events", _src(path), spans)
    unclosed = sum(len(v) for v in stack.values())
    if unclosed:
        out["flags"].append(f"{unclosed} begin events without an end: those spans are not counted")
    if malformed:
        out["flags"].append(f"{malformed} record(s) skipped: a declared time was not a number")
    return out

# ---------------------------------------------------------------------------
# Vulkan (Honeykrisp on Apple Silicon Linux, any ICD elsewhere): timeline + compile stats
# ---------------------------------------------------------------------------

_DISPATCH_COUNTERS = {
    "subgroup_occupancy_pct": ("Subgroup occupancy", "%"),
    "dispatch_stall_cycles": ("Dispatch stall cycles", "cycles"),
    "nax_active_cycles": ("NAX active cycles", "cycles"),
    "nax_stall_cycles": ("NAX stall cycles", "cycles"),
}

def _count_dispatch(totals, name, counters):
    """Counters are deltas for this dispatch. A missing sample contributes to neither sum nor divisor."""
    invalid = 0
    for key, value in counters.items():
        if key not in _DISPATCH_COUNTERS:
            continue
        if key == "subgroup_occupancy_pct":
            valid = _finite(value) and 0 <= value <= 100
        else:
            valid = type(value) is int and 0 <= value < 1 << 64
        if not valid:
            invalid += 1
            continue
        total, count = totals.get((name, key), (0, 0))
        totals[name, key] = total + value, count + 1
    return invalid

_VK_WAITS = {"vkWaitForFences", "vkWaitSemaphores", "vkWaitSemaphoresKHR", "vkQueueWaitIdle", "vkDeviceWaitIdle"}

def _vulkan_phase_intervals(spans):
    for track, name, start, dur in spans:
        if dur < 0 or not name.strip():
            continue
        api = name.split(maxsplit=1)[0]
        component = _component(track)
        if component == "gpu":
            if api in ("vkCmdDispatch", "vkCmdDispatchIndirect", "vkCmdDispatchBase"):
                yield "gpu", "vk_dispatch_ms", "GPU dispatch", start, start + dur
            elif _gpu_waits(name):
                yield "gpu", "vk_gpu_wait_ms", "explicit GPU wait or idle", start, start + dur
        elif component in ("cpu", "host"):
            if api in _VK_WAITS:
                yield "host", "vk_wait_ms", "Vulkan wait", start, start + dur
            elif api in ("vkQueueSubmit", "vkQueueSubmit2", "vkQueueSubmit2KHR"):
                yield "host", "vk_queue_submit_ms", "queue submit", start, start + dur
            elif api == "vkCreateComputePipelines":
                yield "host", "vk_pipeline_create_ms", "compute pipeline creation", start, start + dur

def _vulkan_phase_rows(out, spans, src):
    """A layer trace uses one clock. Do not infer prompt boundaries from the first/last GPU work."""
    windows = {}
    for track, name, start, dur in spans:
        phase = name.lower()
        if phase in ("prefill", "ttft") and dur > 0 and _component(track) in ("cpu", "host"):
            windows.setdefault(phase, []).append((start, start + dur))
    if windows and any(_component(track) == "gpu" and name.strip() and name.split(maxsplit=1)[0] in _VK_WAITS
                       for track, name, _, _ in spans):
        out["flags"].append("Vulkan host wait on a GPU track: excluded from phase wait counters")
    for phase, ranges in windows.items():
        if len(ranges) != 1:
            out["flags"].append(f"multiple {phase} spans: no single request window for stall counters")
            continue
        start, end = ranges[0]
        label = "time to first token" if phase == "ttft" else "marker window"
        out["attribution"].append(_counter("host", f"{phase}_ms", label, (end - start) / 1e6,
                                           "ms", src, scope=phase))
        out["attribution"].extend(_phase_counter_rows(phase, (start, end), _vulkan_phase_intervals(spans), src))

def _vulkan_trace(d, path):
    """Vulkan timeline receipt (schema "vulkan-trace/1"): the capturing layer (a VK_LAYER trace or a
    Honeykrisp instrumented build) has already decoded API calls into spans of (track, name, ts_ns, dur_ns)."""
    src = _src(path)
    spans, totals = [], {}
    malformed = invalid = 0
    for s in _dicts(d.get("spans")):
        if not (_finite(s.get("ts_ns")) and _finite(s.get("dur_ns"))):
            malformed += 1
            continue
        track, name = str(s.get("track") or "gpu"), str(s.get("name") or "span")
        duration = int(s["dur_ns"])
        spans.append((track, name, int(s["ts_ns"]), duration))
        counters = s.get("counters")
        if (isinstance(counters, dict) and duration > 0 and _component(track) == "gpu"
                and name != "gpu.pass" and not _gpu_waits(name)):
            invalid += _count_dispatch(totals, name, counters)
    out = _spans_record("vulkan", "timeline", src, spans)
    _vulkan_phase_rows(out, spans, src)
    for (name, key), (total, count) in totals.items():
        label, unit = _DISPATCH_COUNTERS[key]
        mean = unit == "%"
        out["attribution"].append(_counter(
            "gpu", key, label, round(total / count, 3) if mean else total, unit, src, scope=name,
            prov="modeled" if mean and count > 1 else "measured",
            note=f"{'Mean' if mean else 'Sum'} over {count} dispatch(es) with this counter"))
    if invalid:
        out["flags"].append(f"{invalid} invalid counter value(s) omitted from GPU dispatches")
    out["meta"] = {"device": d.get("device"), "layer": d.get("layer"), "api_version": d.get("api_version")}
    drops = d.get("dropped_spans")
    if drops:
        out["flags"].append(f"{drops} spans dropped by the capture layer: per-track totals undercount")
    if malformed:
        out["flags"].append(f"{malformed} record(s) skipped: a declared time was not a number")
    return out

_DECODE_WORK = ("device", "driver", "model", "quantization", "prompt_id", "decode_config")

def _decode_uint(value, minimum=0) -> TypeGuard[int]:
    return type(value) is int and minimum <= value < 2**63

def _decode_window(capture):
    if not isinstance(capture, dict):
        return None
    start, end, tokens = (capture.get(k) for k in ("start_ns", "end_ns", "tokens"))
    if _decode_uint(start) and _decode_uint(end) and _decode_uint(tokens, 1) and end > start:
        return start, end, tokens
    return None

def _decode_dispatch_bounds(spans):
    for row in spans:
        if not isinstance(row, dict) or not isinstance(row.get("track"), str):
            raise TypeError("malformed trace span")
        if row["track"] != "gpu":
            continue
        name = row.get("name")
        if not isinstance(name, str):
            raise TypeError("unnamed GPU span")
        if name.startswith("vkCmdDispatch"):
            ts, dur = row.get("ts_ns"), row.get("dur_ns")
            if not _decode_uint(ts) or not _decode_uint(dur, 1):
                raise ValueError("invalid dispatch timestamp")
            yield ts, ts + dur

def _decode_dispatch_ns(trace, start, end):
    if (not isinstance(trace, dict) or trace.get("schema") != "vulkan-trace/1"
            or type(trace.get("dropped_spans")) is not int or trace["dropped_spans"] != 0
            or not isinstance(trace.get("spans"), list)):
        return None
    try:
        intervals = [(max(start, a), min(end, b)) for a, b in _decode_dispatch_bounds(trace["spans"])
                     if max(start, a) < min(end, b)]
    except (TypeError, ValueError):
        return None
    return _union(intervals) if intervals else None

def _decode_rate(arm):
    """Use the capture window or a quoted rate, never mix the two."""
    if "capture" in arm:
        if "tok_s" not in arm and (window := _decode_window(arm["capture"])):
            start, end, tokens = window
            wall_ns = end - start
            return tokens * 1e9 / wall_ns, wall_ns / tokens / 1e6, window
    elif (rate := _positive(arm.get("tok_s"))) is not None and _finite(ms := 1000 / rate):
        return rate, ms, None
    return None

def _vulkan_decode_arm(out, side, arm, src, prov):
    if not isinstance(arm, dict) or not all(
            isinstance(arm.get(k), str) and arm[k].strip() for k in ("engine", "source")):
        out["flags"].append(f"{side}: engine or source not captured")
        return None
    if not (timing := _decode_rate(arm)):
        out["flags"].append(f"{side}: supply exactly one of tok_s or capture, with a positive rate or valid window")
        return None
    rate, ms, window = timing
    label = f"{side}: {arm['engine']}"
    derived = "demo" if prov == "demo" else "modeled"
    out["attribution"].extend([
        _att("gpu", f"{label} decode rate", rate, "tok/s", src, derived if window else prov, note=arm["source"]),
        _att("gpu", f"{label} wall time", ms, "ms/token", src, derived, note="1000 / decode rate"),
    ])
    if window:
        start, end, tokens = window
        if (ns := _decode_dispatch_ns(arm["capture"].get("trace"), start, end)) is not None:
            return rate, ms, ns / tokens / 1e6
    out["flags"].append(f"{side}: complete in-window GPU dispatch timing not captured")
    return rate, ms, None

def _decode_work_mismatches(baseline, reference):
    left, right = (arm.get("workload") for arm in (baseline, reference))
    if not isinstance(left, dict) or not isinstance(right, dict):
        return list(_DECODE_WORK)
    return [key for key in _DECODE_WORK
            if not isinstance(left.get(key), str) or not left[key].strip() or left[key] != right.get(key)]

def _decode_rank(out, d, base_ms, ref_ms, base_gpu, ref_gpu, src, prov):
    if missing := _decode_work_mismatches(d["baseline"], d["reference"]):
        out["flags"].append(f"Matched workload not established ({', '.join(missing)}); no bottleneck ranking")
    elif base_gpu is not None and ref_gpu is not None:
        if d["baseline"]["capture"]["tokens"] != d["reference"]["capture"]["tokens"]:
            out["flags"].append("Decode windows have different token counts; no bottleneck ranking")
            return
        rows = [(base_gpu - ref_gpu, "Observed GPU dispatch coverage"),
                ((base_ms - base_gpu) - (ref_ms - ref_gpu), "Time outside observed GPU dispatches")]
        for value, label in sorted(rows, reverse=True):
            out["attribution"].append(_att("gpu", label, value, "ms/token delta", src, prov,
                                          note="Baseline minus reference; positive makes the baseline slower"))
        out["flags"].append("A timing delta is not a root cause. Time outside GPU dispatches can include "
                            "other GPU work, submission, waits, host work or idle time.")

def _vulkan_decode_compare(d, path):
    src, prov = _src(path), d.get("prov")
    out = {"tool": "Vulkan decode", "kind": "vulkan-decode-compare", "attribution": [], "headroom": [], "flags": []}
    if prov not in ("measured", "replay", "demo"):
        out["flags"].append("Receipt provenance must be measured, replay or demo")
        return out
    a, b = (_vulkan_decode_arm(out, side, d.get(side), src, prov) for side in ("baseline", "reference"))
    if a is None or b is None:
        return out
    derived = "demo" if prov == "demo" else "modeled"
    base_rate, base_ms, base_gpu = a
    ref_rate, ref_ms, ref_gpu = b
    if _finite(ratio := ref_rate / base_rate):
        out["attribution"].append(_att("gpu", "Reference / baseline decode rate", ratio, "x", src, derived,
                                      note="Descriptive ratio; check workload and capture flags before comparing"))
    out["attribution"].append(_att("gpu", "Baseline minus reference wall time", base_ms - ref_ms, "ms/token",
                                  src, derived, note="Descriptive gap; not evidence of a bottleneck"))
    _decode_rank(out, d, base_ms, ref_ms, base_gpu, ref_gpu, src, derived)
    return out

def _spirv_sites(row, counters):
    scope = (f"{counters['workgroup_barriers']} workgroup, {counters['subgroup_barriers']} subgroup"
             if "workgroup_barriers" in counters else "execution scope not resolved")
    for label, key in (("subgroup ops", "subgroup_ops"), (f"control barriers ({scope})", "control_barriers"),
                       ("memory barriers", "memory_barriers")):
        row(label, counters[key], "site" if counters[key] == 1 else "sites")


def _spirv_rows(out, src, name, occ, counters, pressure):
    def row(label, value, unit, note=None):
        out["compile"].append(_comp(name, label, value, unit, src, note=note, prov="modeled"))

    resources = {"register_pressure": pressure}
    warnings = []
    if occ:
        resources["occupancy"] = occ
        dims = "×".join(map(str, occ["local_size"]))
        row(f"workgroup {dims}", occ["threads_per_workgroup"], "threads")
        for model in occ.get("scenarios", [occ]):
            width = model["wave_size"]
            what = "if subgroup size" if "scenarios" in occ else "subgroup size"
            groups = _plural(model["subgroups_per_workgroup"], "subgroup")
            row(f"lane fill ({what} {width}, {groups}/workgroup)", model["lane_fill_pct"], "%")
        if "wave_size" in occ and occ["threads_per_workgroup"] % occ["wave_size"]:
            warnings.append("partial-subgroup")
            out["flags"].append(f"{name}: partial subgroup — check the workgroup size against the subgroup width")
    else:
        out["flags"].append(f"{name}: fixed workgroup size not captured; lane fill needs the specialized dimensions")

    _spirv_sites(row, counters)
    row("register pressure proxy", pressure["peak_live_ids"], "peak live IDs", pressure["basis"])
    across = pressure["live_across_barrier"]
    if across:
        warnings.append("live-across-barrier")
        out["flags"].append(f"{name}: linear estimate of values live across a control barrier: {across}. "
                            "Check whether shorter live ranges reduce register pressure.")
    if warnings:
        resources["warnings"] = warnings
    out["kernels"].extend(kernel_counters.kernel(name, src, resources=resources, **counters))


def _spirv(text, path, module="", width=None):
    """Standalone assembly or inline compiler evidence. Never open a file named by a receipt."""
    if not isinstance(text, str) or "OpEntryPoint" not in text:
        return None
    out = {"tool": "vulkan", "kind": "spirv", "attribution": [], "headroom": [], "compile": [], "kernels": [],
           "flags": ["Static SPIR-V: lane fill is not measured occupancy. Sites are not stall counts. "
                     "The live-ID estimate ignores control flow and does not count hardware registers."]}
    try:
        for name, occ, counters, pressure in spirv.analyze(text, width):
            _spirv_rows(out, _src(path), f"{module}: {name}" if module else name, occ, counters, pressure)
    except ValueError:
        return None
    return out if out["kernels"] else None


def _pipeline_shaders(out, path, rows):
    for _, p in rows:
        if "spirv" not in p:
            continue
        module = p.get("module") or "pipeline"
        shader = _spirv(p["spirv"], path, module, p.get("subgroup_size"))
        if not shader:
            out["flags"].append(f"{module}: no complete SPIR-V compute entry point; static analysis skipped")
            continue
        for key in ("compile", "kernels", "flags"):
            out.setdefault(key, []).extend(shader[key])


def _vulkan_compile(d, path):
    """Vulkan compile statistics (schema "vulkan-compile-stats/1"): per-pipeline stage compiles as timed by the
    driver (Honeykrisp shader compile, cache hit/miss via VK_EXT_pipeline_creation_cache_control)."""
    src = _src(path)
    out = {"tool": "vulkan", "kind": "compile-stats", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    rows = []
    hits = bad_ms = 0
    for p in _dicts(d.get("pipelines")):
        ms = p.get("compile_ms")
        if _finite(ms):
            ms = float(ms)
        else:
            ms = 0.0
            bad_ms += 1
        hits += bool(p.get("cache_hit"))
        rows.append((ms, p))

    time_key = itemgetter(0)
    total_ms = sum(map(time_key, rows))
    rows.sort(key=time_key, reverse=True)
    _compile_stages(out, src, rows, total_ms)
    _pipeline_shaders(out, path, rows)
    if rows:
        out["headroom"].append(_head("pipeline cache hit share", round(100.0 * hits / len(rows), 1), 100.0, "%", src,
                                     prov="modeled", note="share of pipeline compiles served from the cache"))
    else:
        out["flags"].append("no pipeline rows in the receipt")
    if bad_ms:
        out["flags"].append(f"{bad_ms} pipeline row(s) with an unreadable compile_ms counted as 0")
    out["meta"] = {"device": d.get("device"), "pipelines": len(rows),
                   "total_compile_ms": round(total_ms, 3), "cache_hits": hits}
    return out


def _compile_stages(out, src, rows, total_ms):
    per_stage = {}
    attribution = out["attribution"]
    for ms, p in rows:
        stage = str(p.get("stage") or "shader")
        stats = per_stage.get(stage)
        if stats is None:
            stats = per_stage[stage] = [0.0, 0]
        stats[0] += ms
        stats[1] += 1
        if ms and len(attribution) < 12:
            attribution.append(_att(
                "gpu", f"{stage} compile {p.get('module') or ''}".strip(), round(ms, 3), "ms", src,
                share=round(ms / total_ms, 4) if total_ms else None,
                note="cache hit" if p.get("cache_hit") else None))
    out["compile"] = [_comp("gpu", f"{stage} compiles", n, "pipelines", src, note=f"{round(ms, 3)} ms total")
                      for stage, (ms, n) in sorted(per_stage.items(), key=lambda kv: -kv[1][0])]

# ---------------------------------------------------------------------------
# AGX / Xe shaderdb stderr text
# ---------------------------------------------------------------------------

# AGX: "CS shader: 2823 instrs, 2610 alu, ..., 67 gprs, ..., 0:0 spills:fills, ..."
# (comma-separated, field order per src/util/shader_stats.xml AGX2).
# Intel/brw (Xe): "SIMD16 shader: 1234 instructions. 2 loops. 5678 cycles.
# 0:0 spills:fills, 17 sends, scheduled with mode top-down. ..." — period-
# separated sentences, different label vocabulary.
_SHADER_LINE = re.compile(r"^(CS SIMD(?:8|16|32)|[A-Za-z][A-Za-z0-9]{0,7})\s+shader:\s*(.*)$")

# A script that dumps many shaders can name each one before its line: "-- lse_base: CS shader: ...", or
# "shaderdb nt k4s8 CS shader: ...". Only these two marks count: a name from any other text would be a guess.
_SHADER_NAME = re.compile(r"^(?:--|shaderdb)\s+(\S.*?):?\s+(?=(?:CS SIMD(?:8|16|32)|[A-Z]{2,3})\s+shader:)")

_NUM_LABEL = re.compile(r"(?:^|\s|(?<!\d),)(\d+(?:,\d{3})*)\s+([A-Za-z][A-Za-z0-9 _/-]*?)(?=,|$)")

_SPILLS_FILLS = re.compile(r"(\d+):(\d+)\s+spills:fills")

# Mesa RADV (`RADV_DEBUG=shaderstats`, src/amd/vulkan/radv_pipeline.c): a shader-name
# line ("<name>:"), then "*** SHADER STATS ***", then "Name: value" lines
# (Driver pipeline hash, SGPRs, VGPRs, Spilled SGPRs, Spilled VGPRs, Code size,
# LDS size, Scratch size, Subgroups per SIMD), closed by a line of asterisks.
_RADV_NAME = re.compile(r"^(\S[^:]*):\s*$")

_RADV_OPEN = re.compile(r"^\*+\s*SHADER STATS\s*\*+\s*$")

_RADV_CLOSE = re.compile(r"^\*{5,}\s*$")

_RADV_FIELD = re.compile(r"^([A-Za-z][A-Za-z0-9 _-]*?):\s*(.+?)\s*$")

# RADV stat names (the AMD isa of src/util/shader_stats.xml) -> shaderdb field
# keys. The hashes are not counters and stay out. "Subgroups per SIMD" is the
# per-SIMD occupancy cap and maps to the shared max_waves note field; the ACO
# rows (Instructions to VOPD) carry the instruction mix and the static cost model.
_RADV_KEY = pipeline_stats.KEYS["amd"]

# RADV_DEBUG=shaders additionally emits a header between the optional name
# line and the stats block: "shader: MESA_SHADER_*", "source_blake3: {...}",
# "workgroup_size: x, y, z", "num_ssbos: n" (radv_shader.c dump path). Those
# lines must not break block detection; workgroup_size/num_ssbos are
# occupancy counters and source_blake3 is the join key back to the SPIR-V.
_RADV_HEADER_NUM = {"num_ssbos": "num_ssbos"}

# brw_to_binary.cpp: "... Promoted N constants. GRF registers: N. Compacted A to B bytes (P%)"


def _radv_stage(header):
    """Stage label for a nameless stats block, from its `shader: MESA_SHADER_*` header."""
    ms = (header.get("shader") or "").removeprefix("MESA_SHADER_").lower()
    return f"{ms} shader" if ms else "shader"

_BRW_GRF = re.compile(r"GRF registers:\s*(\d+)")

_BRW_COMPACT = re.compile(r"Compacted (\d+) to (\d+) bytes")

_BRW_PROMOTED = re.compile(r"Promoted (\d+) constants")

def _brw_fields(rest):
    """Parse an Intel/brw `* shader:` stat line (period-separated sentences)."""
    fields = {}
    for pat, key, group in ((_BRW_GRF, "grf", 1), (_BRW_COMPACT, "code_size", 2),
                            (_BRW_PROMOTED, "promoted_constants", 1)):
        m = pat.search(rest)
        if m:
            fields[key] = int(m.group(group))
            rest = rest[:m.start()] + rest[m.end():]
    for seg in re.split(r"\.\s*", rest):
        m = _SPILLS_FILLS.search(seg)
        if m:
            fields["spills"] = int(m.group(1))
            fields["fills"] = int(m.group(2))
        # "17 sends" can share a sentence with spills:fills after a comma
        for num, label in re.findall(r"(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _-]*?)(?=,|\.|$)", seg):
            key = label.strip().lower().replace(" ", "_")
            if key in ("spills:fills",):
                continue
            fields.setdefault(key, int(num.replace(",", "")))
    return fields

def parse_shaderdb_text(text, path):
    """Parse `* shader:` statistics lines (Honeykrisp AGX and Intel/brw) and
    Mesa RADV `RADV_DEBUG=shaderstats` stat blocks (radv_pipeline.c) into rows.

    A real shaderdb dump is mostly disassembly and source listings, and the
    parser runs last in the ingest chain so every unclaimed receipt pays the
    scan. Instead of a Python loop over every line, two `str.find` scans jump
    the cursor straight to the next line containing "shader" or "SHADER" —
    the only lines any pattern can consume — so the disassembly body costs
    two memchr passes, not a strip plus a regex battery per line."""
    rows = []
    n = len(text)
    pos = 0
    while True:
        a = text.find("shader", pos)
        b = text.find("SHADER", pos)
        if a < 0:
            cand = b
        elif b < 0:
            cand = a
        else:
            cand = min(a, b)
        if cand < 0:
            break
        ls = text.rfind("\n", 0, cand) + 1
        le = text.find("\n", cand)
        if le < 0:
            le = n
        stripped = text[ls:le].strip()
        # RADV block: "*** SHADER STATS ***", "Name: value" stat rows, then an
        # asterisk closer. Above the open line sits an optional "<name>:" line
        # and — with RADV_DEBUG=shaders — "key: value" header lines
        # (shader:/source_blake3:/workgroup_size:/num_ssbos:). Scan back
        # through that header so it never swallows the block.
        if _RADV_OPEN.match(stripped):
            name, header = "", {}
            pe = ls - 1
            for _ in range(6):
                if pe <= 0:
                    break
                ps = text.rfind("\n", 0, pe) + 1
                prev = text[ps:pe].strip()
                nm = _RADV_NAME.match(prev)
                fm = _RADV_FIELD.match(prev)
                if nm:
                    name = name or nm.group(1).strip().lower()
                elif fm:
                    header[fm.group(1).strip().lower()] = fm.group(2)
                else:
                    break
                pe = ps - 1
            fields = {}
            pos = le + 1
            closed = False
            while pos < n:
                be = text.find("\n", pos)
                if be < 0:
                    be = n
                if _RADV_CLOSE.match(text[pos:be].strip()):
                    pos = be + 1
                    closed = True
                    break
                fm = _RADV_FIELD.match(text[pos:be].strip())
                if fm and fm.group(1) in _RADV_KEY:
                    try:
                        fields[_RADV_KEY[fm.group(1)]] = int(fm.group(2).replace(",", ""))
                    except ValueError:
                        pass
                pos = be + 1
            if fields:
                if "valu" in fields or "salu" in fields:
                    fields["alu"] = fields.get("valu", 0) + fields.get("salu", 0)
                for hk, fk in _RADV_HEADER_NUM.items():
                    try:
                        fields[fk] = int(header[hk])
                    except (KeyError, ValueError):
                        pass
                stage = name or _radv_stage(header)
                row = {"stage": stage, "isa": "amd", "fields": fields,
                       "raw": f"{stage}: SHADER STATS"}
                for hk in ("workgroup_size", "source_blake3"):
                    if header.get(hk):
                        row[hk] = header[hk]
                rows.append(row)
            if not closed:
                pos = n
            continue
        pos = le + 1
        if "shader:" not in stripped:
            continue  # both row regexes need the literal "shader:" marker
        named = _SHADER_NAME.match(stripped)
        m = _SHADER_LINE.match(stripped[named.end():] if named else stripped)
        if not m:
            continue
        stage, rest = m.group(1), m.group(2)
        fields = {}
        rest2 = _SPILLS_FILLS.sub(lambda mm: f"{mm.group(1)} spills, {mm.group(2)} fills", rest)
        for num, label in _NUM_LABEL.findall(rest2):
            key = label.strip().lower().replace(" ", "_")
            digits = num.replace(",", "")
            if len(digits) <= 20 and (count := int(digits)) < 2**64:
                fields[key] = count
        # Intel/brw lines are period-separated; the AGX comma regex can still
        # pick up spills:fills/sends from them, so prefer the richer parse.
        isa = "agx"
        if stage.startswith("CS SIMD"):
            isa = "intel"
            for key, name in (("grf_registers", "grf"), ("scratch_memory_size", "scratch")):
                if key in fields:
                    fields[name] = fields.pop(key)
        elif ". " in rest or stage.upper().startswith("SIMD"):
            bf = _brw_fields(rest)
            if len(bf) > len(fields):
                fields, isa = bf, "intel"
        if not fields:
            continue
        rows.append({"stage": named[1] if named else stage, "isa": isa, "fields": fields, "raw": stripped})
    return rows

def occupancy_amd(r):
    """Theoretical occupancy for an AMD/RADV shaderdb row."""
    return vulkan_stats.occupancy_amd(r["fields"])

def occupancy_xe(r):
    """Theoretical occupancy for an Intel Xe shaderdb row."""
    return vulkan_stats.occupancy_xe(r["fields"])

def occupancy_agx(r):
    """Theoretical occupancy and GPR cliff for an Apple AGX / Honeykrisp shader."""
    return vulkan_stats.occupancy_agx(r)

def _shader_view(r):
    """One shader's spill and register numbers in its own ISA's terms. RADV counts spilled registers per subgroup
    and keeps SGPRs and VGPRs apart (different register files: never summed); AGX, Intel and NVIDIA count spill and
    fill instructions; Intel's register count is its GRF allocation. `spill_known` is False when the driver reported
    no spill counter at all: zero is then not a measurement."""
    f, isa = r["fields"], r.get("isa", "agx")
    if isa == "amd":
        spill_unit = "spilled regs"
        note = f"{f.get('spilled_vgprs', '?')} spilled VGPRs / {f.get('spilled_sgprs', '?')} spilled SGPRs"
        regs, unit = f.get("vgprs", 0), "vgprs"
        regs_note = f"{regs} VGPRs / {f.get('sgprs', '?')} SGPRs" if "vgprs" in f else None
    else:
        spill_unit = "spill-ops"
        note = f"{f.get('spills', '?')} spills / {f.get('fills', '?')} fills"
        regs, unit = (f.get("grf", 0), "grfs") if isa == "intel" else (f.get("gprs", f.get("registers", 0)), "gprs")
        regs_note = f"{regs} {unit}" if regs else None
    spill, total = kernel_counters.shader_spill(isa, f)
    return {"spill": spill or 0, "spill_unit": spill_unit, "spill_known": total is not None,
            "spill_note": note if spill else None, "regs": regs, "regs_unit": unit, "regs_note": regs_note}

# Field keys -> note labels, shared across ISAs. Covers the counters Mesa's
# shader_stats.xml can emit that used to parse but never surface: AGX2's
# cost-model and AGX3 fields (fscib/ic, native code, wait carriers, control-
# flow drains, staging copies, in-loop copies — what M5/Borealis NAX kernels
# spend), GenISA's occupancy fields (workgroup/shared memory, live registers,
# VRT, push constants, dispatch width — the B60 Jay backend emits all of
# them), and RADV's header/ACO extras.
_SHADER_NOTES = (("alu", "alu"), ("fscib", "fscib"), ("ic", "ic"), ("valu", "VALU"), ("salu", "SALU"),
                 ("vmem", "VMEM"), ("smem", "SMEM"), ("vopd", "VOPD"),
                 ("vmem_clauses", "VMEM clauses"), ("smem_clauses", "SMEM clauses"),
                 ("copies", "copies"), ("branches", "branches"), ("loops", "loops"),
                 ("presched_sgprs", "pre-sched SGPRs"), ("presched_vgprs", "pre-sched VGPRs"),
                 ("inputs", "inputs"), ("outputs", "outputs"), ("num_ssbos", "SSBOs"),
                 ("native", "native instrs"), ("native_ldimm", "native ldimm"),
                 ("carriers", "wait carriers"), ("cf_drains", "CF drains"),
                 ("loop_cf_drains", "loop CF drains"), ("staging_copies", "staging copies"),
                 ("loop_immediates", "loop immediates"), ("loop_uniform_copies", "loop uniform copies"),
                 ("texture_operations", "texture ops"),
                 ("latency", "latency cycles"), ("inv_throughput", "inverse throughput"), ("sends", "sends"),
                 ("cycles", "cycles"), ("uniforms", "uniforms"), ("threads", "threads"),
                 ("preamble_inst", "preamble inst"), ("max_waves", "max waves"), ("max_warps", "max warps"),
                 ("reg_spills", "spills to other registers"), ("reg_fills", "fills from other registers"),
                 ("lds", "B LDS"),
                 ("code_size", "B code"),
                 ("workgroup_memory_size", "B workgroup mem"), ("max_live_registers", "max live regs"),
                 ("vrt_size", "B VRT"), ("vrt_threads", "vrt threads"),
                 ("push_constant_ranges", "push const ranges"), ("push_constant_registers", "push const regs"),
                 ("dispatch_width", "dispatch width"), ("max_dispatch_width", "max dispatch width"))

def _shaderdb(path, rows):
    src = _src(path)
    # The same shader is often dumped once per pipeline compile; collapse
    # identical stat lines and keep the multiplicity in the note.
    dedup = {}
    for r in rows:
        key = (r["stage"], r.get("isa"), tuple(sorted(r["fields"].items())),
               r.get("workgroup_size"), r.get("source_blake3"))
        dedup.setdefault(key, {"stage": r["stage"], "isa": r.get("isa", "agx"), "fields": r["fields"],
                               "workgroup_size": r.get("workgroup_size"),
                               "source_blake3": r.get("source_blake3"), "count": 0})
        dedup[key]["count"] += 1
    for r in dedup.values():
        r["view"] = _shader_view(r)
        r["resources"] = vulkan_stats.shader_resources(r["isa"], r["fields"], r["view"]["spill"])
        r["occupancy"] = r["resources"].get("occupancy")
    kernels = [k for r in dedup.values() for k in kernel_counters.shader(r, src)]  # all of them, in capture order
    rows = sorted(dedup.values(), key=lambda r: -(r["view"]["spill"] or r["view"]["regs"]
                                                  or r["fields"].get("instructions", r["fields"].get("instrs", 0))))
    unique = len(rows)
    rows = rows[:16]
    isas = sorted({r["isa"] for r in dedup.values()})
    out = {"tool": "shaderdb", "kind": "agx/xe-stats", "attribution": [], "headroom": [],
           "flags": [], "meta": {"shaders": unique, "shown": len(rows), "isas": isas}, "kernels": kernels}
    top_regs = max(dedup.values(), key=lambda r: r["view"]["regs"], default=None)
    gpr_max = top_regs["view"]["regs"] if top_regs else 0
    named = Counter(r["stage"] for r in dedup.values())
    seen_labels = Counter()
    scratch_max = max((r["fields"].get("scratch", 0) for r in dedup.values()), default=0)
    for r in rows:
        f, v = r["fields"], r["view"]
        scratch = f.get("scratch", 0)
        instrs = f.get("instrs", f.get("instructions"))
        label = (f"{r['stage']} shader ({instrs} instrs)" if instrs
                 else f"{r['stage']} shader ({f.get('code_size', '?')} B)")
        seen_labels[label] += 1
        if seen_labels[label] > 1:
            label += f" #{seen_labels[label]}"
        note_bits = [b for b in (v["spill_note"], f"{scratch} B scratch" if scratch else None, v["regs_note"]) if b]
        note_bits += [f"{f[k]} {name}" for k, name in _SHADER_NOTES if f.get(k)]
        if r["occupancy"]:
            note_bits.append(vulkan_stats.occupancy_text(r["occupancy"]))
        if r.get("workgroup_size"):
            note_bits.append(f"workgroup {r['workgroup_size']}")
        if r.get("source_blake3"):
            note_bits.append(f"blake3 {r['source_blake3'].strip('{} ').split(',')[0]}")
        if r["count"] > 1:
            note_bits.append(f"x{r['count']} compiles")
        if v["spill"] and v["spill_known"]:
            value, unit = v["spill"], v["spill_unit"]
        elif v["regs"]:
            value, unit = v["regs"], v["regs_unit"]
        else:
            value, unit = instrs or 0, "instrs"
        out["attribution"].append(_att("gpu", label, value, unit, src, share=None, note="; ".join(note_bits) or None))
        if named[r["stage"]] == 1:  # the label has the instruction count, which changes with the build; a diff pairs by this
            out["attribution"][-1]["pair_as"] = f"{r['stage']} shader"
        occ = r["occupancy"]
        if not v["spill"] and r["isa"] == "agx" and occ and occ["threads"] < vulkan_stats.AGX_MAX_THREADS:
            cliff = (f" — cut {occ['regs_to_cut_next']} gprs to <= {occ['next_step_max_gprs']} for "
                     f"{occ['next_threads']} threads" if occ.get("regs_to_cut_next") else "")
            out["flags"].append(f"{label}: {v['regs']} gprs drops AGX residency to "
                                f"{occ['threads']}/{occ['cap']} threads ({occ['pct']}%){cliff}")
        if r["isa"] == "agx" and (f.get("loop_cf_drains") or 0) > 0:
            out["flags"].append(f"{label}: {f['loop_cf_drains']} AGX3 loop control-flow drain(s) — "
                                "async ops serialize inside a loop")
    for r in dedup.values():
        if r["view"]["spill"]:
            scratch = r["fields"].get("scratch")
            extra = f", {scratch} B scratch" if scratch is not None else ""
            out["flags"].append(f"{r['stage']} shader: {r['view']['spill_note']}{extra} — register pressure spills "
                                "to memory")
    if unique:
        # a shader whose driver reports no spill counter is not spill-free, it is unknown
        known = [r for r in dedup.values() if r["view"]["spill_known"]]
        spill_free = sum(1 for r in known if not r["view"]["spill"])
        has_scratch = any("scratch" in r["fields"] for r in dedup.values())
        out["meta"]["max_gprs"] = gpr_max
        if has_scratch:
            out["meta"]["max_scratch_bytes"] = scratch_max
        spill_total = None
        if len(known) == unique and ("amd" not in isas or isas == ["amd"]):
            spill_total = sum(r["view"]["spill"] for r in known)
            out["meta"]["total_spill_ops"] = spill_total
        if len(known) < unique:
            out["evidence"] = {"unknowns": [{"what": "spill counters the driver did not report",
                                             "values": [r["stage"] for r in dedup.values()
                                                        if not r["view"]["spill_known"]][:16]}]}
        alu_total = sum(r["fields"].get("alu", 0) for r in dedup.values())
        instr_total = sum(r["fields"].get("instrs", r["fields"].get("instructions", 0))
                          for r in dedup.values() if r["fields"].get("alu"))
        spill_unit = "spilled regs" if isas == ["amd"] else "ops"
        out["compile"] = [_comp("shader", label, value, unit, src) for label, value, unit, reported in (
            ("unique shaders", unique, "shaders", True), ("spill-free shaders", spill_free, "shaders", known),
            ("spill and fill ops, all shaders", spill_total, spill_unit, spill_total is not None),
            ("largest register count", gpr_max, top_regs["view"]["regs_unit"], True),
            ("largest scratch", scratch_max, "B", has_scratch)) if reported]
        shared = (r for r in dedup.values() if "shared_memory" in r["resources"])
        peak = max(shared, key=lambda r: r["resources"]["shared_memory"]["bytes"], default=None)
        if peak:
            memory = peak["resources"]["shared_memory"]
            out["compile"].append(_comp("shader", "largest shared memory", memory["bytes"], "B", src,
                                        note=f"{peak['stage']}: {memory['space']} per workgroup"))
        if alu_total:
            out["compile"].append(_comp("shader", "ALU instructions, all shaders",
                                        alu_total, "instrs", src))
        occ_rows = [r for r in dedup.values() if r.get("occupancy")]
        if occ_rows:
            worst = min(occ_rows, key=lambda r: r["occupancy"]["pct"])
            best = max(occ_rows, key=lambda r: r["occupancy"]["pct"])
            below = sum(1 for r in occ_rows if r["occupancy"]["pct"] < 50.0)
            out["meta"].update({"worst_occupancy_pct": worst["occupancy"]["pct"],
                                "best_occupancy_pct": best["occupancy"]["pct"],
                                "low_occupancy_shaders": below})
            out["compile"].append(_comp(
                "shader", "worst occupancy", worst["occupancy"]["pct"], "%", src,
                note=f"{worst['stage']} shader: {vulkan_stats.occupancy_text(worst['occupancy'])}", prov="modeled"))
            if below:
                out["headroom"].append(_head(
                    "occupancy below 50%", round(100.0 * below / len(occ_rows), 1),
                    100.0, "%", src, prov="modeled",
                    note=f"{below} of {len(occ_rows)} shaders below 50% theoretical occupancy"))
        if known:
            out["headroom"].append(_head(
                "spill-free shader share", 100.0 * spill_free / len(known),
                100.0, "%", src, prov="modeled",
                note=f"{spill_free} of {len(known)} shaders with complete spill counters have zero spills"))
        if alu_total and instr_total:
            out["headroom"].append(_head(
                "ALU instruction share", 100.0 * alu_total / instr_total,
                100.0, "%", src, prov="measured",
                note="ALU ops as a share of all instructions across captured shaders"))
    return out

def _pipeline_stats(path, found):
    """`pipeline_stats.parse` output: the same shader rows as a Mesa shaderdb log, named by pipeline."""
    out = _shaderdb(path, found["rows"])
    out.update(tool="vulkan", kind="pipeline-stats", flags=found["flags"] + out["flags"])
    out["meta"]["source"] = found["source"]
    if found["unmapped"]:
        out.setdefault("evidence", {}).setdefault("unknowns", []).append(
            {"what": "statistics coreglass has no counter for", "values": found["unmapped"]})
    return out

def _decode_ab(path, runs):
    """`token_ab.parse` output: ms, dispatches and submissions per token of each arm, and which comparisons hold."""
    src = _src(path)
    out = {"tool": "omarchy-mlx", "kind": "decode-ab", "attribution": [], "headroom": [], "flags": [], "compile": [],
           "meta": {"runs": len(runs)}}
    for group, arms in token_ab.arms(runs).items():
        for arm, members in arms.items():
            slow = {}
            for prompt in token_ab.prompts(members):
                ms = [t for t, _ in token_ab.times(members, prompt)]
                unit = "rounds" if len(ms) > len(members) else "runs"
                note = f"median of {len(ms)} {unit}, {_g(min(ms))} to {_g(max(ms))}" if len(ms) > 1 else "one run"
                out["attribution"].append(_att("gpu", f"{group} {prompt}, arm {arm}", round(statistics.median(ms), 3), "ms/token",
                                               src, note=note))
                for t, run, over in token_ab.slowed(members, prompt):
                    if over > slow.get(id(run), (0,))[0]:
                        slow[id(run)] = (over, run, f"{prompt} took {_g(t)} ms per token, {100 * over:.1f}% over the fastest")
            for _, run, text in slow.values():
                state = [text.format(_g(v)) for text, v in (("load {}", run.load), ("chip at {} C", run.die)) if v is not None]
                out["flags"].append(f"{token_ab.title(group, run)}, arm {arm}: slowed: {text} of its arm"
                                    + (f" (at the start: {', '.join(state)})" if state else ""))
            counts = [run.trace[letter] for run, letter in members if letter in run.trace]
            for i, unit in enumerate(("dispatches/token", "submissions/token")):
                for value in dict.fromkeys(c[i] for c in counts if c[i] is not None):
                    out["attribution"].append(_att("gpu", f"{group}, arm {arm}", value, unit, src, note="dispatch trace"))
            for run, letter in members:
                if other := [p for at, p in run.other_tokens if at == letter]:
                    out["flags"].append(f"{token_ab.title(group, run)}, arm {arm}: other tokens than arm A for {', '.join(other)}, "
                                        "so its times are of different work")
                if run.exit:
                    out["flags"].append(f"{token_ab.title(group, run)}, arm {arm}: the process ended with exit {run.exit}")
        base, *rest = arms
        for arm in rest:
            gaps = token_ab.gaps(arms[base], arms[arm])
            for g in gaps:
                out["compile"].append(_comp("gpu", f"{group} {g.prompt}, arm {arm} / arm {base}", round(g.median, 4), "x time", src,
                                            note=f"medians; {g.fastest:.4f} by the fastest runs; arm {arm} is faster in {g.faster} of "
                                                 f"{g.pairs} pairs of runs"))
            if unsettled := [g.prompt for g in gaps if g.unsettled]:
                out["flags"].append(f"{group}: no winner between arm {base} and arm {arm} for {', '.join(unsettled)}: runs were slowed, "
                                    "and the fastest runs, the medians and the means do not agree. Repeat it on a quiet host")
    return out
