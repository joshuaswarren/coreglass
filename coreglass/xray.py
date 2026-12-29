"""Unified cross-vendor x-ray ingestion (JOSHUA #12799).

One `coreglass xray` command reads the receipts the fleet's profiler tools
already emit and prints bottleneck attribution plus roofline headroom, so a
kernel lane sees where the time goes before it patches anything.

Supported receipts (content-sniffed, any mix in one invocation):

  cuda-xray analyze    schema "cuda-xray-analyze/1"  (`cuda-xray analyze --out`)
                       per-kernel registers, spill loads/stores, local memory,
                       occupancy, labeled heuristics
  cuda-xray dossier    schema "cuda-xray-dossier/1"  (`cuda-xray dossier --out`)
                       gate.sol_headroom_pct / max_sol_pct / e2e_share_pct
  cuda-xray world      schema "cuda-xray-world-model/1"
                       per-kernel sol_pct headroom history
  cuda-xray llmprobe   schema "cuda-xray-llmprobe/1" (`cuda-xray llmprobe --out`):
                       paired ABBA LLM endpoint probe — per-arm decode tok/s,
                       TTFT and wall medians, primary-metric verdict
  cuda-xray pick       schema "cuda-xray-pick/3" (`cuda-xray pick --out`):
                       palindromic ABBA variant selection — per-candidate
                       paired speedup vs baseline plus the winner verdict
  cuda-xray pick cache schema "cuda-xray-pick-cache/3" (`pick.json`): per-SM
                       index of cached pick winners
  cuda-xray diff       schema "cuda-xray-diff-receipt/3" (`cuda-xray diff-test`):
                       bitwise/numeric parity and pick eligibility of a variant set
  cuda-xray verify-sync schema "cuda-xray-verify-sync/1" (`cuda-xray verify-sync --out`):
                       CPU-only Lachesis/evtchk sync pre-gate — decode status,
                       litmus match, evtchk provenance, warning_counts
  cuda-xray dev-check  schema "cuda-xray-dev-check/1" (`cuda-xray dev-check --out`):
                       fast CPU inner-loop verdict plus gated verify_sync block,
                       register/spill resources, and FIX_BEFORE_GPU blockers
  cuda-xray tile-ir    schema "cuda-xray-tile-ir/1" (`cuda-xray tile-ir --out`):
                       Tile IR / cubin visibility — per-kernel Tile IR
                       provenance, target-SM coverage, registers/spill/SASS
                       footprint
  cuda-xray safe-kernel schema "cuda-xray-safe-kernel/1" (`cuda-xray safe-kernel
                       --out`): the safe-kernel gate — zero-spill cubin plus
                       cuBLASLt output parity, verdict and perf share of the
                       cuBLASLt reference
  metal-xray analyze   {"air_profile", "cost_estimate"} JSON
                       (`metal-xray analyze --output-format json`): register
                       proxy, threadgroup bytes, barriers, per-workload
                       mem/compute/launch split, dominant regime
  metal-xray shader    {"kind": "shader_profile"} JSON: per-kernel GPU seconds
  profile              measured by the shader profiler for a launched process
  metal-xray stream    {"kind": "stream_xray"} JSON: a captured window's critical
                       path — GPU busy vs SSD/CPU stalls — plus per-event
                       forensics and hotspot layers
  cpu-xray receipt     {"host", "memory_probe", "static_discovery"} JSON
                       (the live-receipt shape): stream GB/s, MLP probe,
                       hotspot exclusive % and Amdahl ceilings
  AGX/Xe shaderdb      driver stderr text: "CS shader: N instrs, ...,
                       N:N spills:fills, ..." lines (AGX_MESA_DEBUG=shaderdb
                       on Honeykrisp; the same stats framework on ANV/Xe)
  omarchy-mlx census   analysis-*.json ({"steady", "top_kernels_by_gpu_ms"}):
                       per-kernel GPU-time shares and gpu busy fraction
  vulkan trace         schema "vulkan-trace/1": spans already decoded by a VK_LAYER
                       trace or a Honeykrisp instrumented build
                       ({track, name, ts_ns, dur_ns} per API call)

Timeline traces (one span model: track, name, start, duration):

  omarchy-mlx profile  NDJSON written with MLX_OMARCHY_GPU_PROFILE=<path>
                       (first record {"k":"meta","period_ns":...}): one GPU span
                       per Vulkan compute dispatch, host cost of record, submit
                       and join
  metal-xray timeline  `sushi.timeline.v1` JSONL ({"lane","event","ts_ns",
                       "dur_ns"}): GPU dispatches by kernel, CPU, SSD, memory
  Chrome trace         {"traceEvents": [...]} or a bare event list (metal-xray
                       `stream.pftrace.json`, Perfetto exports): X and B/E spans
  cuda-xray profile    schema "cuda-xray-profile/1": Nsight Systems timeline
                       summary (per-kernel time, GPU busy share, idle gaps)
  cuda-xray trace      schema "cuda-xray-trace-analysis/1": hotspots mapped to
                       source
  ane-run --time       "exec ms over N calls ...: min ... p99 ... mean ..." lines
                       and "pipeline wall ..." lines from an ane-run log
  ane-run --time-raw   one integer per line: per-call exec time in ns, call order
  mil-hwxc benchmark   schema "mil-hwxc.h13-linux-benchmark.v1": per-program
                       transfer / submit / readback samples on the ANE
  driver stats         `agx_stats` / `ane_stats` sysfs dumps (the producer
                       contract's `key value` lines): cumulative busy_ns and
                       jobs, pstate/power/util gauges; one dump carries no
                       rate — `--diff` two
  hawkeye check        schema "coreglass/hawkeye-check/v1": a Hawkeye matrix
                       cell check — naive vs optimized kernel times plus
                       the profiler metrics that prove the strategy engaged

Integrity guards (`coreglass guard` and the Workbook #75/#76/#88 checks):

  torch compile report schema "coreglass/torch-compile-report/v1": per
                       code-object recompile counts and guard-failure reasons
                       — recompile storms and integer-attribute guards
  iso claim            schema "coreglass/iso-claim/v1": a speedup claim with
                       per-arm token counts and wall times — iso-token-only
                       evidence without wall-clock parity is flagged
  quant manifest       schema "coreglass/quant-manifest/v1": per-tensor dtype
                       rows of a selective-quantization manifest — FP8/INT4 on
                       conv/selector/norm tensors is a violation
  ptx gate report      schema "coreglass/ptx-gate-report/v1": the Workbook #88
                       TensorLean static PTX/kernel gate — int32 index wrap,
                       async-proxy sync hazards, scale-align/empty-KV
                       boundary findings, or verify-ptx barrier, WGMMA and spill findings
  split-K trace        schema "coreglass/splitk-trace/v1": ordered per-rank
                       kernel launches — flags an autotune memset injected
                       before a split_k>1 GEMM, and whether all TP ranks
                       show it (consensus) or only some (divergence)
  onedisp trace        stderr capture with `SDPA-ONEDISP refuse=` lines
                       (MLX_OMARCHY_SDPA_ONEDISP_DEBUG): per-clause refusal
                       census with the gate-value signatures for each veto
  looped MoE           schema "coreglass/looped-moe/v1": per-layer, per-loop
                       expert amplification, adjacent Jaccard and router entropy
                       (see coreglass.looped_moe for an example receipt)
  roofline             schema "coreglass/roofline/v1": modeled latency floor and optional measured headroom
  locate error         schema "coreglass/locate-error/v1": first divergent checkpoint and tensor element

Compile statistics:

  mil-hwxc plan        schema "mil-hwxc.h13-linux-plan.v1": ANE programs and
                       task descriptors per MIL operation
  anec package         schema "mil-hwxc.h<T>-anec-package.v<N>": ANEC program-pack
                       manifest — per-program op/task-descriptor/byte counters
                       and the package's dispatch plan
  mil-hwxc compile     "compiled target=H13 artifacts=N ..." lines
  hk frame anatomy     an HK_FRAME_ANATOMY log (Honeykrisp sampled submits):
                       compute-stream NAX matrix flags, per-program
                       instr/gpr/spill counters, stream timings
  vulkan compile       schema "vulkan-compile-stats/1": per-pipeline stage compiles
                       timed by the driver (Honeykrisp on Apple Silicon Linux),
                       with pipeline-cache hit share
  shaderdb             the AGX/Xe lines above, summarized per file

Every row keeps `prov`/`src` per docs/DESIGN.md. Derived numbers (headroom
percentages, regime shares) are `modeled` with the rule stated; raw counters
are `measured`.
"""

import json
import math
import re
import statistics
from pathlib import Path

from coreglass import bench_gates, gate, guards, locate_error, looped_moe, roofline
from coreglass.xray_common import (
    _DEVICE, _att, _comp, _component, _dicts, _head, _jsonl, _quantile, _share01,
    _spans_record, _src, _track_row, _union,
)
from coreglass.xray_cpu import _cpu_xray
from coreglass.xray_cuda import (
    _CU_BARRIERS, _CU_BYTES, _CU_CMEM, _CU_COMPILING, _CU_CTIME, _CU_PROPS,
    _CU_REGS, _CU_SASS_ARCH, _CU_SASS_FN, _CU_SASS_LINE, _STALL_HINT,
    _apply_verify_sync_gate, _attach_dally_tax, _bytes_note, _cuda_analyze,
    _cuda_dev_check, _cuda_diff_receipt, _cuda_dossier, _cuda_inst_count,
    _cuda_llmprobe, _cuda_pick, _cuda_pick_cache, _cuda_profile,
    _cuda_ptxas_sass_text, _cuda_safe_kernel, _cuda_tile_ir, _cuda_trace,
    _cuda_verify_sync, _cuda_width_total, _cuda_world, _dally_tax_receipt,
    _lachesis_verify_flags, _llmprobe_completion_texts, _pick_speedup,
    _stall_rows, cuda_resources,
)
from coreglass.xray_metal import (
    _TG_PER_CORE, _metal_analyze, _metal_dispatch_profile, _metal_shader_profile,
    _metal_stream_xray,
)

REPORT_SCHEMA = "coreglass/xray-report/v2"
BUNDLE_SCHEMA = "coreglass/v1"

# ---------------------------------------------------------------------------
# Normalized record shapes
#
# parse_* returns a dict:
#   tool        producer name
#   kind        receipt kind
#   attribution [{component, label, value, unit, share?, note?, prov, src}]
#   headroom    [{label, value, ceiling, unit, note?, prov, src}]
#   flags       [str]  compiler-pressure / caveats a lane should read first
#   meta        {chip?, host?, kernel_name?, ...} free-form context
#   timeline    [{track, label, spans, busy_ms, wall_ms, busy_pct, median_us, p99_us, prov, src}]   (optional)
#   compile     [{target, label, value, unit, note?, prov, src}]                                    (optional)
#   evidence    {observations?, inferences?, unknowns?, limitations?}                                (optional)
#
# `evidence` is the anti-fabrication envelope (knife port, site mine Joshua
# #14477): observations are raw facts read off the receipt, inferences are
# modeled/derived claims, unknowns are things the parser saw but cannot
# interpret (unmodeled GPU/ANE opcodes print verbatim — never guessed),
# and limitations name what the parse did not cover or truncated. A field
# absent from the receipt is an unknown, never a zero.
# ---------------------------------------------------------------------------




_MLX_HOST = {"b": ("dur", "command-buffer begin"), "s": ("dur", "submit"),
             "j": ("wait", "join wait")}  # record kind -> (its host-cost field in ns, label)


def _unwrap(ticks, bits):
    """Device ticks as one increasing series; the counter wraps at 2^bits."""
    if not ticks or not 0 < bits < 64:
        return list(ticks)
    m, out = 1 << bits, [ticks[0]]
    for prev, raw in zip(ticks, ticks[1:]):
        d = (raw - prev) % m
        out.append(out[-1] + (d - m if d > m >> 1 else d))
    return out


def _mlx_gpu_spans(records, meta, names, period):
    """GPU spans by the rule of omarchy-mlx's own scripts/profile_analyze.py, plus each submission's last tick in ns.
    Submissions go in id order, records in the order written. On Honeykrisp the start stamp marks the stream start,
    not the dispatch's, so a dispatch that follows another timed dispatch in its submission runs from that one's end
    to its own end."""
    timed = [r for r in records if r.get("k") == "d" and "t0" in r and "t1" in r]
    chain_ends = any(key in (meta.get("device") or "").lower() for key in ("apple", "honeykrisp"))
    if not timed:  # buffer-level mode: one span per command buffer
        timed, chain_ends = [r for r in records if r.get("k") == "b" and "t0" in r and "t1" in r], False
    subs = {}
    for r in timed:
        subs.setdefault(r.get("s", 0), []).append(r)
    ordered = [r for sid in sorted(subs) for r in subs[sid]]
    ticks = _unwrap([t for r in ordered for t in (r["t0"], r["t1"])], int(meta.get("valid_bits") or 64))
    spans, prev, ends = [], (None, None), {}
    for r, t0, t1 in zip(ordered, ticks[0::2], ticks[1::2]):
        ends[r.get("s", 0)] = max(ends.get(r.get("s", 0), 0), t1 * period)
        start = min(prev[1] if chain_ends and prev[0] == r.get("s", 0) else t0, t1)
        e = r.get("e")
        name = "command buffer" if r["k"] == "b" else names[e] if isinstance(e, int) and 0 <= e < len(names) \
            else f"kernel {e}"
        spans.append(("gpu", name, start * period, (t1 - start) * period))
        prev = (r.get("s", 0), t1)
    return spans, ends


def _period(meta):
    """meta.period_ns (VkPhysicalDeviceLimits::timestampPeriod: ns per GPU tick) when it is a usable number. It
    differs per driver (RADV derives it from the kernel's GPU counter frequency, ANV from the timestamp
    frequency), so a missing one is never guessed."""
    p = meta.get("period_ns")
    ok = isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and p > 0
    return float(p) if ok else None


def _host_bounds(records):
    """Host-clock bounds on when each joined submission finished on the GPU: not before the host entered
    vkQueueSubmit (k=q queue_t0, else the k=s submit start), not after its join returned (k=j t + wait; the join
    completes the encoder's newest submission). A late join only widens the bound, it never moves it."""
    start, out = {}, {}
    for r in records:
        if r.get("k") == "q" and r.get("queue_t0"):
            start[r.get("s")] = r["queue_t0"]
        elif r.get("k") == "s" and "t" in r:
            start.setdefault(r.get("s"), r["t"] - (r.get("dur") or 0))
    for r in records:
        if r.get("k") == "j" and r.get("s") in start and "t" in r:
            out.setdefault(r["s"], (start[r["s"]], r["t"] + (r.get("wait") or 0)))
    return out


def _gpu_clock(ends, bounds, period):
    """GPU ticks checked against the host clock. Between the first and the last joined submission, the time between
    their last GPU ticks (ticks x period_ns) must fall inside what the host clock allows: from the later one's submit
    minus the earlier one's join return, to the later one's join return minus the earlier one's submit. Queued or
    late-joined work only widens that window, so it never fails a correct period; a wrong tick unit is off by the
    period itself (10x for a 10 ns counter) and fails once the window is tighter than 2x. Returns None when the trace
    cannot tell."""
    common = sorted(s for s in ends if s in bounds)
    if len(common) < 2:
        return None
    a, z = common[0], common[-1]
    lo, hi, dev = bounds[z][0] - bounds[a][1], bounds[z][1] - bounds[a][0], ends[z] - ends[a]
    if hi < 1e6:
        return None
    mid = (max(lo, 0) + hi) / 2
    ratio = dev / mid
    return {"joined_submissions": [a, z], "host_min_ms": round(lo / 1e6, 3), "host_max_ms": round(hi / 1e6, 3),
            "device_ms": round(dev / 1e6, 3), "ratio": round(ratio, 4), "period_ns": period,
            "implied_period_ns": round(period / ratio, 4) if ratio > 0 else None,
            "ok": 0.5 * lo <= dev <= 2.0 * hi}


def _tick_flags(out, records, raw_period, period, ends, host_wall):
    """The tick-unit checks of a GPU profile, as flags a lane must read first; records the clock check in meta."""
    if not period:
        return [f"meta.period_ns is {raw_period!r}, not a positive number: GPU ticks cannot become time, so the GPU "
                "spans are left out"]
    flags = []
    gpu = next((t for t in out["timeline"] if t["track"] == "gpu"), None)
    if gpu and host_wall and gpu["busy_ms"] * 1e6 > 1.05 * host_wall:
        flags.append(f"GPU busy {gpu['busy_ms']} ms exceeds the {host_wall / 1e6:.3f} ms the host profiled: "
                     f"impossible, so period_ns {period} is too large")
    clock = _gpu_clock(ends, _host_bounds(records), period)
    if clock:
        out["meta"]["gpu_clock"] = clock
        a, z = clock["joined_submissions"]
        if not clock["ok"]:
            implied = (f"the host clock implies about {clock['implied_period_ns']} ns per tick, so every GPU time "
                       "in this record is off by that factor" if clock["implied_period_ns"]
                       else "the GPU ticks did not advance with the host clock")
            flags.append(f"GPU clock check FAILED: {clock['device_ms']} ms of GPU ticks between the ends of joined "
                         f"submissions {a} and {z}, where the host clock allows {clock['host_min_ms']} to "
                         f"{clock['host_max_ms']} ms (x{clock['ratio']}); period_ns {period} looks wrong, {implied}")
    return flags


def _mlx_gpu_profile(records, bad, path):
    """omarchy-mlx GPU profiler stream (overlay/mlx/backend/omarchy/gpu_profiler.h). GPU ticks times
    meta.period_ns are nanoseconds; host costs are host-clock nanoseconds."""
    src = _src(path)
    meta = next((r for r in records if r.get("k") == "meta"), {})
    names = next((r.get("names") for r in records if r.get("k") == "kn"), None) or []
    period = _period(meta)
    spans, ends = _mlx_gpu_spans(records, meta, names, period) if period else ([], {})
    host, record, end, floor = {}, [], {}, None
    for r in records:
        k = r.get("k")
        if k in _MLX_HOST:
            key, label = _MLX_HOST[k]
            host[label] = host.get(label, 0) + (r.get(key) or 0)
        elif k == "d" and r.get("h"):
            record.append(r["h"])
        if k == "end":
            end = r
        elif k == "cal":
            floor = r.get("floor_ns")
    out = _spans_record("omarchy-mlx", "gpu-profile", src, spans)
    host_wall = end["t"] - meta["host_t0"] if "t" in end and "host_t0" in meta else 0
    for label, ns in host.items():
        if ns:
            # Each host cost is summed over the window's records, so on a short or
            # misaligned window the sum can pass the window itself (a 5 ms
            # command-buffer begin inside a 4 ms host window, say). That is a
            # broken receipt, not a 1250% share: `_share01` drops the share
            # instead of letting it skew a ranking, and the overflow is flagged.
            share = _share01(ns / host_wall) if host_wall else None
            if host_wall and share is None:
                out["flags"].append(
                    f"host {label} {round(ns / 1e6, 3)} ms exceeds the "
                    f"{round(host_wall / 1e6, 3)} ms host window: the receipt's host "
                    f"timestamps do not line up, so its host shares are left out")
            out["attribution"].append(_att(
                "host", label, round(ns / 1e6, 3), "ms", src, share=share,
                note="share of the process's profiled host time"
                     + ("; includes waiting for the GPU" if label == "join wait" else "")))
    if record:  # a deferred dispatch reports queue-to-record time, and those overlap: a sum is not wall time
        out["attribution"].append(_att("host", "dispatch record, median", round(statistics.median(record) / 1e3, 1),
                                       "us/dispatch", src, note="host time from queueing a dispatch to recording it"))
    out["meta"] = {"device": meta.get("device"), "wheel": meta.get("wheel"), "label": meta.get("label") or None,
                   "dispatches": end.get("dispatches"), "submissions": end.get("submissions"),
                   "barriers": end.get("barriers"), "barriers_skipped": end.get("barriers_skipped"),
                   "submit_floor_ns": floor, "period_ns": period}
    out["flags"] = _tick_flags(out, records, meta.get("period_ns"), period, ends, host_wall) + out["flags"]
    if any(r.get("k") == "d" for r in records):
        out["flags"].append("per-dispatch profile: two timestamps and a barrier per dispatch perturb scheduling; "
                            "these timings are not release performance")
    if end.get("dropped"):
        out["flags"].append(f"{end['dropped']} dispatch records dropped: per-kernel totals undercount")
    if not end:
        out["flags"].append("no end record: the process did not exit cleanly, the trace may be cut short")
    if bad:
        out["flags"].append(f"{bad} unreadable lines skipped")
    return out


def _sushi_timeline(records, bad, path):
    """metal-xray `sushi.timeline.v1`: a GPU dispatch is named by its kernel, every other event by its event name."""
    spans = []
    for r in records:
        if "ts_ns" in r and r.get("event"):
            kernel = (r.get("meta") or {}).get("kernel") if r["event"] == "gpu.dispatch" else None
            spans.append((str(r.get("lane") or "?").lower(), str(kernel or r["event"]), int(r["ts_ns"]),
                          int(r.get("dur_ns") or 0)))
    out = _spans_record("metal-xray", "timeline", _src(path), spans)
    if bad:
        out["flags"].append(f"{bad} unreadable lines skipped")
    return out


def _chrome_trace(events, path):
    """Chrome / Perfetto Trace Event JSON: complete (X) spans and begin/end (B/E) pairs, in microseconds. A track
    is the event's process name, else its category, else its pid."""
    procs, raw, stack = {}, [], {}
    for e in events:
        if not isinstance(e, dict):
            continue
        ph, key = e.get("ph"), (e.get("pid"), e.get("tid"))
        if ph == "M" and e.get("name") == "process_name":
            procs[e.get("pid")] = (e.get("args") or {}).get("name")
        elif ph == "X" and "ts" in e:
            raw.append((e, e["ts"], e.get("dur") or 0))
        elif ph == "B" and "ts" in e:
            stack.setdefault(key, []).append(e)
        elif ph == "E" and "ts" in e and stack.get(key):
            begin = stack[key].pop()
            raw.append((begin, begin["ts"], e["ts"] - begin["ts"]))
    spans = [(str(procs.get(e.get("pid")) or e.get("cat") or f"pid {e.get('pid')}"), str(e.get("name") or "?"),
              ts * 1e3, dur * 1e3) for e, ts, dur in raw]
    out = _spans_record("chrome-trace", "trace-events", _src(path), spans)
    unclosed = sum(len(v) for v in stack.values())
    if unclosed:
        out["flags"].append(f"{unclosed} begin events without an end: those spans are not counted")
    return out


# ---------------------------------------------------------------------------
# Vulkan (Honeykrisp on Apple Silicon Linux, any ICD elsewhere): timeline + compile stats
# ---------------------------------------------------------------------------

def _vulkan_trace(d, path):
    """Vulkan timeline receipt (schema "vulkan-trace/1"): the capturing layer (a VK_LAYER trace or a
    Honeykrisp instrumented build) has already decoded API calls into spans of (track, name, ts_ns, dur_ns)."""
    src = _src(path)
    spans = []
    for s in _dicts(d.get("spans")):
        if "ts_ns" in s and "dur_ns" in s:
            spans.append((str(s.get("track") or "gpu"), str(s.get("name") or "span"),
                          int(s["ts_ns"]), int(s["dur_ns"])))
    out = _spans_record("vulkan", "timeline", src, spans)
    out["meta"] = {"device": d.get("device"), "layer": d.get("layer"), "api_version": d.get("api_version")}
    drops = d.get("dropped_spans")
    if drops:
        out["flags"].append(f"{drops} spans dropped by the capture layer: per-track totals undercount")
    return out


def _vulkan_compile(d, path):
    """Vulkan compile statistics (schema "vulkan-compile-stats/1"): per-pipeline stage compiles as timed by the
    driver (Honeykrisp shader compile, cache hit/miss via VK_EXT_pipeline_creation_cache_control)."""
    src = _src(path)
    out = {"tool": "vulkan", "kind": "compile-stats", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    rows = _dicts(d.get("pipelines"))
    total_ms = sum(float(p.get("compile_ms") or 0) for p in rows)
    hits = sum(1 for p in rows if p.get("cache_hit"))
    per_stage = {}
    for p in sorted(rows, key=lambda p: -float(p.get("compile_ms") or 0)):
        stage = str(p.get("stage") or "shader")
        ms = float(p.get("compile_ms") or 0)
        per_stage.setdefault(stage, [0.0, 0])
        per_stage[stage][0] += ms
        per_stage[stage][1] += 1
        if ms:
            out["attribution"].append(_att(
                "gpu", f"{stage} compile {p.get('module') or ''}".strip(), round(ms, 3), "ms", src,
                share=round(ms / total_ms, 4) if total_ms else None,
                note="cache hit" if p.get("cache_hit") else None))
    out["attribution"] = out["attribution"][:12]
    out["compile"] = [_comp("gpu", f"{stage} compiles", n, "pipelines", src, note=f"{round(ms, 3)} ms total")
                      for stage, (ms, n) in sorted(per_stage.items(), key=lambda kv: -kv[1][0])]
    if rows:
        out["headroom"].append(_head("pipeline cache hit share", round(100.0 * hits / len(rows), 1), 100.0, "%", src,
                                     prov="modeled", note="share of pipeline compiles served from the cache"))
    else:
        out["flags"].append("no pipeline rows in the receipt")
    out["meta"] = {"device": d.get("device"), "pipelines": len(rows),
                   "total_compile_ms": round(total_ms, 3), "cache_hits": hits}
    return out


# ---------------------------------------------------------------------------
# ANE: per-call latency (ane-run, mil-hwxc benchmark) and compile statistics (mil-hwxc)
# ---------------------------------------------------------------------------

_ANE_EXEC = re.compile(
    r"(?:(\S+) )?exec ms over (\d+) calls(?: \((\d+) samples?\))?: min ([\d.]+) p10 ([\d.]+) p25 ([\d.]+) "
    r"median ([\d.]+) p75 ([\d.]+) p90 ([\d.]+) p99 ([\d.]+) max ([\d.]+)(?: mean ([\d.]+))?(?: \(pipeline (\d+)\))?")
_ANE_WALL = re.compile(r"pipeline wall ([\d.]+) ms for (\d+) calls = ([\d.]+) ms/call throughput \(([\d.]+) calls/s\)")
_HWXC = re.compile(r"^compiled target=(\S+) artifacts=(\d+)(?: format=(\S+))? output=(\S+)\s*$", re.M)


def _latency(label, ms):
    """The summary ane-run prints, from per-call exec times in ms (same quantile indices as tools/ane-run.c)."""
    lat, n = sorted(ms), len(ms)
    return {"label": label, "calls": n, "samples": n, "min": lat[0], "median": lat[n // 2],
            "p99": lat[n * 99 // 100], "max": lat[-1], "mean": sum(lat) / n}


def _latency_rows(out, s, src, component="ane", share=None):
    """One per-call latency summary -> a timeline row, an attribution row, tail and throughput headroom."""
    label = s["label"] or "exec"
    out["timeline"].append({"track": "ane", "label": label, "spans": s["calls"],
                            "busy_ms": round(s["mean"] * s["samples"], 3) if s.get("mean") else None,
                            "wall_ms": None, "busy_pct": None, "median_us": round(s["median"] * 1e3, 2),
                            "p99_us": round(s["p99"] * 1e3, 2), "prov": "measured", "src": src})
    out["attribution"].append(_att(component, label, s["median"], "ms/call", src, share=share,
                                   note=f"{s['samples']} samples, min {s['min']:g}, p99 {s['p99']:g}, "
                                        f"max {s['max']:g} ms"))
    if s["samples"] >= 20 and s["median"] and s["p99"] > 1.5 * s["median"]:
        out["flags"].append(f"{label}: p99 {s['p99']:g} ms is {s['p99'] / s['median']:.1f}x the median "
                            f"{s['median']:g} ms — tail latency")
    if s.get("mean") and s["min"] and s["samples"] > 1:
        out["headroom"].append(_head(f"{label} calls/s", round(1e3 / s["mean"], 2), round(1e3 / s["min"], 2),
                                     "calls/s", src, prov="modeled",
                                     note="ceiling: every call as fast as the fastest observed call"))


def _ane_text(text, path):
    """An ane-run log: `--time` summaries, pipeline walls, and mil-hwxc compile lines, in any mix."""
    src = _src(path)
    out = {"tool": "ane-run", "kind": "exec-time", "attribution": [], "headroom": [], "flags": [], "meta": {},
           "timeline": [], "compile": []}
    runs = []
    for m in _ANE_EXEC.finditer(text):
        label, calls, samples, lo, _p10, _p25, med, _p75, _p90, p99, hi, mean, _pipe = m.groups()
        runs.append({"label": label, "calls": int(calls), "samples": int(samples or calls), "min": float(lo),
                     "median": float(med), "p99": float(p99), "max": float(hi),
                     "mean": float(mean) if mean else None})
    labelled = len(runs) > 1 and all(r["label"] for r in runs)  # one line per program of one model
    total = sum(r["median"] for r in runs)
    for r in sorted(runs, key=lambda r: -r["median"])[:16]:
        _latency_rows(out, r, src, share=round(r["median"] / total, 4) if labelled and total else None)
    if len(runs) > 16:
        out["flags"].append(f"{len(runs)} exec summaries in the log; the 16 slowest are shown")
    for m in _ANE_WALL.finditer(text):
        wall, calls, per_call, rate = m.groups()
        out["attribution"].append(_att("ane", "pipeline throughput", float(rate), "calls/s", src,
                                       note=f"{calls} calls in {wall} ms wall, {per_call} ms/call"))
    for m in _HWXC.finditer(text):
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
    ms = [v / 1e6 for v in values]
    _latency_rows(out, _latency("per-call exec", ms), src)
    half = len(ms) // 2
    first, second = sum(ms[:half]) / half, sum(ms[half:]) / (len(ms) - half)
    if first and abs(second - first) / first >= 0.02:
        out["flags"].append(f"exec time drifts {100 * (second - first) / first:+.1f}% from the first half of the "
                            f"calls to the second ({first:.3f} to {second:.3f} ms mean)")
    return out


_ANE_CALL = re.compile(r"^(\S+)\t(\d+)\t(\d+)\t(\d+(?:\.\d+)?)\t(\S+)(?:\t-?\d+)?$")


def _ane_call_rows(text):
    """((prompt, step), program, wall ms, exec ms) per CALL row, the rows with no exec time, and every nonblank line."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    calls, missing = [], 0
    for m in filter(None, (_ANE_CALL.match(ln.strip(" \r")) for ln in lines)):
        try:
            exec_ms = float(m.group(5))
        except ValueError:
            exec_ms = math.nan
        if not math.isfinite(exec_ms) or exec_ms < 0:  # "None", "nan", "inf": the run printed no usable exec time
            missing += 1
        else:
            calls.append(((m.group(1), int(m.group(2))), int(m.group(3)), float(m.group(4)), exec_ms))
    return calls, missing, len(lines)


def _ane_calls(text, path):
    """omarchy-ane resident decode `timings.tsv` (tools/qwen_m2_decode.py): one row per ane-session CALL with the
    prompt, step, program index, host round-trip ms around the CALL, the device exec ms the session reports, and
    (newer runs) the CPU of the decode thread. Host round-trip minus device exec is the per-call send, read and
    session IPC cost: the host-versus-device split of every submit."""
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
    end = ((d.get("endToEnd") or {}).get("medianSeconds") or 0) * 1e3
    for p in _dicts(d.get("programs")):
        name = f"{p.get('operation', '?')} ({p.get('file', '?')})"
        submit = p.get("submitSeconds") or {}
        if submit.get("samples"):
            s = _latency(f"{name} submit", [v * 1e3 for v in submit["samples"]])
            if submit.get("medianSeconds") is not None:  # the producer's own median, as for transfer and readback
                s["median"] = round(submit["medianSeconds"] * 1e3, 4)
            _latency_rows(out, s, src, share=round(s["median"] / end, 4) if end else None)
        for part, label in (("transferSeconds", "transfer"), ("readbackSeconds", "readback")):
            med = (p.get(part) or {}).get("medianSeconds")
            if med is not None:
                out["attribution"].append(_att("host", f"{name} {label}", round(med * 1e3, 4), "ms/call", src,
                                               share=round(med * 1e3 / end, 4) if end else None))
    if end:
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
        surfaces = (p.get("inputs") or []) + (p.get("outputs") or [])
        out["compile"].append(_comp(
            "ane", f"{p.get('operation', '?')} ({p.get('file', '?')})", p.get("taskDescriptors"), "TDs", src,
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
        out["compile"].append(_comp("ane", f"{p.get('operation', '?')} ({p.get('file', '?')})",
                                    p.get("taskDescriptors"), "TDs", src, note=note))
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




# ---------------------------------------------------------------------------
# AGX / Xe shaderdb stderr text
# ---------------------------------------------------------------------------

# AGX: "CS shader: 2823 instrs, 2610 alu, ..., 67 gprs, ..., 0:0 spills:fills, ..."
# (comma-separated, field order per src/util/shader_stats.xml AGX2).
# Intel/brw (Xe): "SIMD16 shader: 1234 instructions. 2 loops. 5678 cycles.
# 0:0 spills:fills, 17 sends, scheduled with mode top-down. ..." — period-
# separated sentences, different label vocabulary.
_SHADER_LINE = re.compile(r"^(CS SIMD(?:8|16|32)|[A-Za-z][A-Za-z0-9]{0,7})\s+shader:\s*(.*)$")
_NUM_LABEL = re.compile(r"(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _/-]*?)(?=,|$)")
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
_RADV_KEY = {"SGPRs": "sgprs", "VGPRs": "vgprs", "Spilled SGPRs": "spilled_sgprs",
             "Spilled VGPRs": "spilled_vgprs", "Code size": "code_size",
             "LDS size": "lds", "Scratch size": "scratch",
             "Subgroups per SIMD": "max_waves", "Instructions": "instrs", "Copies": "copies",
             "Branches": "branches", "Latency": "latency", "Inverse Throughput": "inv_throughput",
             "VMEM Clause": "vmem_clauses", "SMEM Clause": "smem_clauses", "Pre-Sched SGPRs": "presched_sgprs",
             "Pre-Sched VGPRs": "presched_vgprs", "VALU": "valu", "SALU": "salu", "VMEM": "vmem",
             "SMEM": "smem", "VOPD": "vopd",
             "Combined inputs": "inputs", "Combined outputs": "outputs"}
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
    Mesa RADV `RADV_DEBUG=shaderstats` stat blocks (radv_pipeline.c) into rows."""
    rows = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        # RADV block: "*** SHADER STATS ***", "Name: value" stat rows, then an
        # asterisk closer. Above the open line sits an optional "<name>:" line
        # and — with RADV_DEBUG=shaders — "key: value" header lines
        # (shader:/source_blake3:/workgroup_size:/num_ssbos:). Scan back
        # through that header so it never swallows the block.
        if _RADV_OPEN.match(stripped):
            name, header = "", {}
            j = i - 1
            while j >= 0 and i - j <= 6:
                prev = lines[j].strip()
                nm = _RADV_NAME.match(prev)
                fm = _RADV_FIELD.match(prev)
                if nm:
                    name = name or nm.group(1).strip().lower()
                elif fm:
                    header[fm.group(1).strip().lower()] = fm.group(2)
                else:
                    break
                j -= 1
            fields = {}
            j = i + 1
            while j < len(lines) and not _RADV_CLOSE.match(lines[j].strip()):
                fm = _RADV_FIELD.match(lines[j].strip())
                if fm and fm.group(1) in _RADV_KEY:
                    try:
                        fields[_RADV_KEY[fm.group(1)]] = int(fm.group(2).replace(",", ""))
                    except ValueError:
                        pass
                j += 1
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
            i = j + 1
            continue
        i += 1
        m = _SHADER_LINE.match(stripped)
        if not m:
            continue
        stage, rest = m.group(1), m.group(2)
        fields = {}
        rest2 = _SPILLS_FILLS.sub(lambda mm: f"{mm.group(1)} spills, {mm.group(2)} fills", rest)
        for num, label in _NUM_LABEL.findall(rest2):
            key = label.strip().lower().replace(" ", "_")
            fields[key] = int(num.replace(",", ""))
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
        rows.append({"stage": stage, "isa": isa, "fields": fields, "raw": stripped})
    return rows


# Per-SIMD VGPR register-file size for the occupancy estimate, in
# wave64-VGPR units — ac_gpu_info.c num_physical_wave64_vgprs_per_simd:
# 768 for the RDNA3 dGPUs (NAVI31/32) and all of GFX12 (RDNA4), 512 for the
# other GFX10+ parts. We quote the dGPU figure (the parts coreglass
# qualifies); wave32 doubles it (64 / wave_size in radv_get_max_waves).
# GFX10_3+ allocation granularity is 8 (wave64) / 16 (wave32) and the
# per-SIMD wave ceiling is max_waves_per_simd = 16.
_OCC_PHYS_W64_VGPRS = 768
_OCC_MAX_WAVES_PER_SIMD = 16


def _occ_align(v, g):
    return -(-v // g) * g


def occupancy_amd(r):
    """Theoretical occupancy for an AMD/RADV shader (GFX12/RDNA4, RDNA3).

    ``max_waves`` is the driver's own ``Subgroups per SIMD`` — already the
    per-SIMD wave count capped at the hardware ceiling, used unclamped.
    With no driver count, the register-file estimate follows
    radv_get_max_waves: min(16, physical_vgprs // align(vgprs, g)) with
    physical_vgprs = 768 (wave64) / 1536 (wave32) and g = 8 / 16. pct
    saturates at 100 when the driver count exceeds the documented
    GFX10_3+ ceiling."""
    f = r["fields"]
    wave32 = f.get("wave") == 32
    cap = _OCC_MAX_WAVES_PER_SIMD
    if f.get("max_waves"):
        subgroups = int(f["max_waves"])
    elif f.get("vgprs"):
        phys = _OCC_PHYS_W64_VGPRS * (2 if wave32 else 1)
        subgroups = min(cap, phys // _occ_align(int(f["vgprs"]),
                                                16 if wave32 else 8))
    else:
        return None
    if subgroups <= 0:
        return None
    return {"subgroups_per_simd": subgroups, "cap": cap,
            "pct": min(100.0, round(100.0 * subgroups / cap, 1)),
            "wave_size": 32 if wave32 else 64}


def occupancy_xe(r):
    """Theoretical occupancy for an Intel Xe/Xe2 shader (Arc Pro B60).

    A Vector Engine has 8 hardware threads and the register file is not a
    shared pool: each thread's GRF seat is fixed — 128 registers in
    small-GRF mode, 256 in large-GRF mode (Intel Xe GPU architecture
    guide). grf <= 128 runs small mode (8 threads); grf > 128 must be
    large mode (4 threads)."""
    f = r["fields"]
    grf = f.get("grf") or f.get("grf_registers")
    if not grf:
        return None
    warps = 8 if int(grf) <= 128 else 4
    return {"warps": warps, "cap": 8, "pct": round(100.0 * warps / 8, 1)}


def _shader_view(r):
    """One shader's spill and register numbers in its own ISA's terms. RADV counts spilled registers per subgroup
    and keeps SGPRs and VGPRs apart (different register files: never summed); AGX and Intel count spill and fill
    instructions; Intel's register count is its GRF allocation."""
    f, isa = r["fields"], r.get("isa", "agx")
    if isa == "amd":
        sv, ss = f.get("spilled_vgprs", 0), f.get("spilled_sgprs", 0)
        return {"spill": sv + ss, "spill_unit": "spilled regs",
                "spill_note": f"{sv} spilled VGPRs / {ss} spilled SGPRs" if sv or ss else None,
                "regs": f.get("vgprs", 0), "regs_unit": "vgprs",
                "regs_note": f"{f.get('vgprs', 0)} VGPRs / {f.get('sgprs', 0)} SGPRs" if "vgprs" in f else None}
    spills, fills = f.get("spills", 0), f.get("fills", 0)
    regs, unit = (f.get("grf", 0), "grfs") if isa == "intel" else (f.get("gprs", f.get("registers", 0)), "gprs")
    return {"spill": spills + fills, "spill_unit": "spill-ops",
            "spill_note": f"{spills} spills / {fills} fills" if spills or fills else None,
            "regs": regs, "regs_unit": unit, "regs_note": f"{regs} {unit}" if regs else None}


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
                 ("preamble_inst", "preamble inst"), ("max_waves", "max waves"), ("lds", "B LDS"),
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
        r["occupancy"] = (occupancy_amd(r) if r["isa"] == "amd"
                          else occupancy_xe(r) if r["isa"] == "intel" else None)
    rows = sorted(dedup.values(), key=lambda r: -(r["view"]["spill"] or r["view"]["regs"]
                                                  or r["fields"].get("instructions", r["fields"].get("instrs", 0))))
    unique = len(rows)
    rows = rows[:16]
    isas = sorted({r["isa"] for r in dedup.values()})
    out = {"tool": "shaderdb", "kind": "agx/xe-stats", "attribution": [], "headroom": [],
           "flags": [], "meta": {"shaders": unique, "shown": len(rows), "isas": isas}}
    spill_total = sum(r["view"]["spill"] for r in dedup.values())
    top_regs = max(dedup.values(), key=lambda r: r["view"]["regs"], default=None)
    gpr_max = top_regs["view"]["regs"] if top_regs else 0
    scratch_max = max((r["fields"].get("scratch", 0) for r in dedup.values()), default=0)
    for r in rows:
        f, v = r["fields"], r["view"]
        scratch = f.get("scratch", 0)
        instrs = f.get("instrs", f.get("instructions"))
        label = (f"{r['stage']} shader ({instrs} instrs)" if instrs
                 else f"{r['stage']} shader ({f.get('code_size', '?')} B)")
        note_bits = [b for b in (v["spill_note"], f"{scratch} B scratch" if scratch else None, v["regs_note"]) if b]
        note_bits += [f"{f[k]} {name}" for k, name in _SHADER_NOTES if f.get(k)]
        if r.get("workgroup_size"):
            note_bits.append(f"workgroup {r['workgroup_size']}")
        if r.get("source_blake3"):
            note_bits.append(f"blake3 {r['source_blake3'].strip('{} ').split(',')[0]}")
        if r["count"] > 1:
            note_bits.append(f"x{r['count']} compiles")
        value, unit = ((v["spill"], v["spill_unit"]) if v["spill"] else (v["regs"], v["regs_unit"]) if v["regs"]
                       else (instrs or 0, "instrs"))
        out["attribution"].append(_att("gpu", label, value, unit, src, share=None, note="; ".join(note_bits) or None))
        if v["spill"]:
            out["flags"].append(f"{label}: {v['spill_note']}, {scratch} B scratch — register pressure spills "
                                "to memory")
        elif r["isa"] == "agx" and v["regs"] >= 64:
            out["flags"].append(f"{label}: {v['regs']} gprs at zero spills — near the AGX occupancy edge")
    if unique:
        spill_free = sum(1 for r in dedup.values() if not r["view"]["spill"])
        out["meta"].update({"max_gprs": gpr_max, "max_scratch_bytes": scratch_max,
                            "total_spill_ops": spill_total})
        alu_total = sum(r["fields"].get("alu", 0) for r in dedup.values())
        instr_total = sum(r["fields"].get("instrs", r["fields"].get("instructions", 0))
                          for r in dedup.values() if r["fields"].get("alu"))
        spill_unit = "spilled regs" if isas == ["amd"] else "ops"
        out["compile"] = [_comp("shader", label, value, unit, src) for label, value, unit in (
            ("unique shaders", unique, "shaders"), ("spill-free shaders", spill_free, "shaders"),
            ("spill and fill ops, all shaders", spill_total, spill_unit),
            ("largest register count", gpr_max, top_regs["view"]["regs_unit"]),
            ("largest scratch", scratch_max, "B"))]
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
                note=f"{worst['stage']} shader ({worst['occupancy'].get('subgroups_per_simd', worst['occupancy'].get('warps'))} of {worst['occupancy']['cap']})"))
            if below:
                out["headroom"].append(_head(
                    "occupancy below 50%", round(100.0 * below / len(occ_rows), 1),
                    100.0, "%", src, prov="modeled",
                    note=f"{below} of {len(occ_rows)} shaders below 50% theoretical occupancy"))
        out["headroom"].append(_head(
            "spill-free shader share", 100.0 * spill_free / unique,
            100.0, "%", src, prov="modeled",
            note="share of unique captured shaders with zero spill/fill ops"))
        if alu_total and instr_total:
            out["headroom"].append(_head(
                "ALU instruction share", 100.0 * alu_total / instr_total,
                100.0, "%", src, prov="measured",
                note="ALU ops as a share of all instructions across captured shaders"))
    return out


# ---------------------------------------------------------------------------
# Honeykrisp frame anatomy: the opt-in sampled-submit profiler
# (HK_FRAME_ANATOMY log). S = sampled submit, R = render stream, C = compute
# stream; C records carry the NAX `matrix=` flag and `cs=` per-program
# instr/gpr/spill counters; R records carry fb stats and `fs=`/`vs=` counters.
# Field grammar per hk_frame_anatomy.c.
# ---------------------------------------------------------------------------
_HKFA_HEADER = re.compile(r"^# hk frame anatomy pid=\d+ chip=(\w+)\(0x([0-9a-fA-F]+)\)"
                          r" ts_hz=(\d+) every=(\d+) ts=(\w+) ring_recs=(\d+)")
_HKFA_END = re.compile(r"^# end submits=(\d+) sampled=(\d+) unretired=(\d+)"
                       r" notes=(\d+) dropped=(\d+)")
_HKFA_SUBMIT = re.compile(r"^S s=(\d+) q=(\d+) pt=(\d+) cmds=(\d+) recs=(\d+) dropped=(\d+)"
                          r" cpu_ns=(-?\d+) result=(-?\d+)")
_HKFA_COMPUTE = re.compile(r"^C s=(\d+) cb=(\d+) i=(\d+) dispatches=(\d+) api=(\d+)"
                           r" flushes=(\d+) merged=(\d+) imm=(\d+) rq=(\d+)"
                           r" matrix=(\d+) scratch=(\S)")
_HKFA_RENDER = re.compile(r"^R s=(\d+) cb=(\d+) i=(\d+) fb=(\d+)x(\d+)x(\d+) ms=(\d+)"
                          r" tile=(\d+)x(\d+) tib=(\d+)B draws=(\d+) api=(\d+)")
# fs= entries append :ss<sample-shading>, cs= entries append :n<threads>:w<groups>
# :x<indirect>, vs= entries stop after sp<spills+fills> — the tails are optional.
_HKFA_PROG = re.compile(r"\b(fs|vs|cs)=([0-9a-f]{8}):d(\d+):i(\d+):g(\d+):t(\d+):sp(\d+)"
                        r"(?::sc(\d+))?(?::ss(\d+))?(?::n(\d+):w(\d+):x(\d+))?")
_HKFA_PRE = re.compile(r"\bpre=(\d+):d(\d+)(?::t(\d+)|:indirect)")
_HKFA_TSNS = re.compile(r"\bts_ns=([\d,]+)")
_HKFA_US = re.compile(r"\b(dur_us|vtx_us|gap_us|frg_us|total_us)=([\d.]+)")
# Record fields the grammar documents but this handler does not model — they
# are listed verbatim under evidence.unknowns, never silently dropped.
_HKFA_UNMODELED = re.compile(
    r"\b(pass|flags|xcb|rp|rp_head|rp_tail|rp_next|rt\d+|z|zls|area|pet|cov|st|pt|"
    r"apibar|apibar_n|fs_other|vs_other|cs_other|pre_other|bar|prior|ts|scratch|"
    r"prims<)=")


def _hk_anatomy(text, path):
    """An HK_FRAME_ANATOMY log: Honeykrisp's sampled-submit profiler (the
    Borealis lane's capture). Compute records flag NAX (cooperative-matrix)
    streams and bind each program's instr/gpr/thread/spill counters to the
    dispatch that ran it; render records do the same per stage."""
    src = _src(path)
    lines = text.splitlines()
    header = next((_HKFA_HEADER.match(ln) for ln in lines[:40]
                   if _HKFA_HEADER.match(ln)), None)
    submits, streams = [], []
    observations, unmodeled = [], set()
    end = None
    for ln in lines:
        if ln.startswith("#"):
            end = _HKFA_END.match(ln) or end
            continue
        unmodeled.update(_HKFA_UNMODELED.findall(ln))
        m = _HKFA_SUBMIT.match(ln)
        if m:
            submits.append({"s": int(m[1]), "cmds": int(m[4]), "recs": int(m[5]),
                            "dropped": int(m[6]), "cpu_ns": int(m[7]), "result": int(m[8])})
            continue
        m = _HKFA_COMPUTE.match(ln)
        if m:
            ts = _HKFA_TSNS.search(ln)
            us = {k: float(v) for k, v in _HKFA_US.findall(ln)}
            pre = _HKFA_PRE.findall(ln)
            # precompute programs are a real counter surface but unmodeled —
            # record their dispatch counts verbatim as observations.
            for prog, d, t in pre:
                observations.append(
                    {"what": "precompute dispatch",
                     "stream": f"s{m[1]}.{m[2]}.{m[3]}",
                     "values": [f"program {prog}: {d} dispatch(es)"
                                + (f", {t} threads" if t else ", indirect")]})
            streams.append({"kind": "C", "s": int(m[1]), "cb": int(m[2]), "i": int(m[3]),
                            "dispatches": int(m[4]), "api": int(m[5]), "flushes": int(m[6]),
                            "merged": int(m[7]), "matrix": m[10] == "1",
                            "dur_us": us.get("dur_us"),
                            "ts": [int(t) for t in ts[1].split(",")] if ts else [],
                            "progs": _HKFA_PROG.findall(ln)})
            continue
        m = _HKFA_RENDER.match(ln)
        if m:
            ts = _HKFA_TSNS.search(ln)
            us = {k: float(v) for k, v in _HKFA_US.findall(ln)}
            # render stamps are vtx start, vtx end, frag start, frag end
            t = [int(x) for x in ts[1].split(",")] if ts else []
            streams.append({"kind": "R", "s": int(m[1]), "cb": int(m[2]), "i": int(m[3]),
                            "fb": f"{m[4]}x{m[5]}x{m[6]}", "ms": int(m[7]),
                            "draws": int(m[11]), "api": int(m[12]),
                            "dur_us": us.get("total_us"), "us": us,
                            "ts": t,
                            "progs": _HKFA_PROG.findall(ln)})
    if not header and len(streams) + len(submits) < 2:
        return None
    # Timed spans go through the shared decode: per-track busy share and the
    # top stream names as attribution, in the usual (track, name, ts, dur) ns.
    # ts_ns stamps write 0 for "not written" — a stage with a missing stamp is
    # dropped from the range, never read as epoch 0.
    spans = []
    for st in streams:
        t = st["ts"]
        ranges = []
        if st["kind"] == "R" and len(t) == 4:
            ranges = [(a, b) for a, b in ((t[0], t[1]), (t[2], t[3]))
                      if a > 0 and b > a]
        elif st["kind"] == "C" and len(t) >= 2 and t[0] > 0 and t[1] > t[0]:
            ranges = [(t[0], t[1])]
        if not ranges:
            continue
        name = (f"{'compute' if st['kind'] == 'C' else 'render'} stream "
                f"s{st['s']}.{st['cb']}.{st['i']}")
        if st["kind"] == "C" and st["matrix"]:
            name += " [NAX]"
        spans.append(("gpu", name, ranges[0][0], ranges[-1][1] - ranges[0][0]))
    out = _spans_record("honeykrisp", "frame-anatomy", src, spans)
    if header:
        out["meta"].update({"chip": header[1], "chip_id": f"0x{header[2]}",
                            "ts_hz": int(header[3]), "every": int(header[4]),
                            "ts_mode": header[5]})
    # Per-program counters deduped by hash — the same binary can appear on
    # several streams; a program seen on any matrix stream is NAX-compiled.
    progs = {}
    for st in streams:
        for p in st["progs"]:
            kind, h, d, i, g, t, sp, sc, ss, n, w, x = p
            entry = progs.setdefault((kind, h), {"kind": kind, "hash": h, "instrs": int(i),
                                                 "gprs": int(g), "threads": int(t),
                                                 "spill": int(sp),
                                                 "scratch": int(sc) if sc != "" else None,
                                                 "ss": None, "n": None, "w": None,
                                                 "x": None,
                                                 "draws": 0, "streams": 0, "matrix": False})
            entry["draws"] += int(d)
            entry["streams"] += 1
            entry["matrix"] = entry["matrix"] or (st["kind"] == "C" and st["matrix"])
            # Per-occurrence launch fields aggregate across streams — the same
            # binary can be dispatched with different geometry each time.
            if ss != "":
                entry["ss"] = max(entry["ss"] or 0, int(ss))
            for key, val in (("n", n), ("w", w), ("x", x)):
                if val != "":
                    entry[key] = (entry[key] or 0) + int(val)
    for (kind, h), p in sorted(progs.items(), key=lambda kv: -kv[1]["instrs"]):
        nax = ", NAX" if p["matrix"] else ""
        extra = (f", {p['n']} thr x {p['w']} grp, indirect x{p['x']}" if p["n"] is not None
                 else (f", sample-shading x{p['ss']}" if p["ss"] else ""))
        scratch = (f"{p['scratch']} B scratch" if p["scratch"] is not None
                   else "scratch not reported")
        out["attribution"].append(_att(
            "gpu", f"{kind} program {h}", p["instrs"], "instrs", src,
            note=f"{p['gprs']} gprs, {p['threads']} threads, {p['spill']} spill-ops, "
                 f"{scratch}, {p['draws']} draws{nax}{extra}"))
        if p["spill"]:
            out["flags"].append(f"{kind} program {h}: {p['spill']} spill-ops, "
                                f"{scratch} — register pressure spills to memory")
    matrix_streams = [s for s in streams if s["kind"] == "C" and s["matrix"]]
    if matrix_streams:
        out["flags"].append(
            f"{len(matrix_streams)} compute stream(s) run on the NAX matrix engine "
            f"({sum(s['dispatches'] for s in matrix_streams)} dispatches)")
    for s in submits:
        if s["result"]:
            out["flags"].append(f"submit s={s['s']} finished result={s['result']}")
        if s["dropped"]:
            out["flags"].append(f"submit s={s['s']} dropped {s['dropped']} anatomy record(s)")
    if end and (end[3] != "0" or end[4] != "0" or end[5] != "0"):
        out["flags"].append(f"anatomy ring lost records: unretired={end[3]} notes={end[4]} dropped={end[5]}")
    n_c = sum(1 for s in streams if s["kind"] == "C")
    n_r = len(streams) - n_c
    spill_free = sum(1 for p in progs.values() if not p["spill"])
    total_us = sum(s["dur_us"] for s in streams if s["dur_us"] is not None)
    if n_c:
        out["headroom"].append(_head(
            "NAX matrix stream share", round(100.0 * len(matrix_streams) / n_c, 1), 100.0, "%", src,
            prov="measured", note=f"{len(matrix_streams)} of {n_c} compute streams carry the "
                                  "matrix=1 flag (DRM_ASAHI_COMPUTE_USES_MATRIX)"))
    if progs:
        out["headroom"].append(_head(
            "spill-free program share", round(100.0 * spill_free / len(progs), 1), 100.0, "%", src,
            prov="modeled", note=f"{spill_free} of {len(progs)} unique programs show zero spill-ops"))
    out["meta"].update({"submits": len(submits), "streams": len(streams),
                        "compute_streams": n_c, "render_streams": n_r,
                        "matrix_streams": len(matrix_streams), "programs": len(progs),
                        "dispatches": sum(s["dispatches"] for s in streams if s["kind"] == "C"),
                        "stream_time_us": round(total_us, 1) if total_us else None,
                        "sampled": int(end[2]) if end else None,
                        "unretired": int(end[3]) if end else None})
    out["compile"] = [_comp("gpu", label, value, unit, src) for label, value, unit in (
        ("sampled submits", len(submits), "submits"),
        ("stream records", len(streams), "streams"),
        ("NAX (matrix) compute streams", len(matrix_streams), "streams"),
        ("unique programs", len(progs), "programs"),
        ("program spill ops", sum(p["spill"] for p in progs.values()), "ops"),
        ("largest program gpr count", max((p["gprs"] for p in progs.values()), default=0), "gprs"),
        ("total stream time", round(total_us, 1), "us")) if value or unit in ("streams", "submits")]
    # #14477: fields the grammar documents but this handler does not model
    # list verbatim under unknowns; vs programs emit no :sc tail, so their
    # scratch bytes are an explicit unknown, never a silent zero.
    unknowns = []
    if unmodeled:
        unknowns.append({"what": "unmodeled anatomy record fields",
                         "values": sorted(unmodeled)})
    no_scratch = sorted(h for (kind, h), p in progs.items() if p["scratch"] is None)
    if no_scratch:
        unknowns.append({"what": "program scratch bytes not emitted",
                         "values": no_scratch})
    if observations or unknowns:
        out["evidence"] = {"observations": observations, "unknowns": unknowns,
                           "limitations": [("vs= program tails carry no :sc "
                                            "scratch counter; sync/barrier and "
                                            "render-pass fields are named but "
                                            "not interpreted")]}
    return out


# ---------------------------------------------------------------------------
# omarchy-mlx per-op census (analysis-*.json)
# ---------------------------------------------------------------------------

def _omarchy_census(d, path):
    src = _src(path)
    out = {"tool": "omarchy-mlx", "kind": "op-census", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    steady = d.get("steady") or {}
    top = d.get("top_kernels_by_gpu_ms") or []
    total_ms = steady.get("gpu_ms_total") or sum(t[1] for t in top if len(t) > 1)
    if total_ms:
        for name, ms, *rest in top[:12]:
            count = rest[0] if rest else None
            share = ms / total_ms if total_ms else None
            out["attribution"].append(_att(
                "gpu", name, round(ms, 3), "gpu-ms", src,
                share=round(share, 4) if share else None,
                note=f"{count} dispatches" if count else None))
    busy = steady.get("gpu_busy_fraction")
    if busy is not None:
        out["headroom"].append(_head("GPU busy fraction", busy * 100, 100.0, "%", src,
                                     note=f"steady tok/s {steady.get('tok_s_from_wall')}, "
                                          f"{steady.get('dispatches_per_token_median')} dispatches/token"))
    wall = steady.get("wall_ms_median")
    gpu = steady.get("gpu_ms_median")
    if wall and gpu:
        out["attribution"].append(_att(
            "host", "host+submit share per token", round(wall - gpu, 3), "ms", src,
            prov="modeled", share=round((wall - gpu) / wall, 4),
            note="wall median minus GPU median; rule: steady window"))
    out["meta"].update({"tok_s": steady.get("tok_s_from_wall"),
                        "tokens": d.get("tokens")})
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


def _hawkeye_check(d, path):
    """A coreglass/hawkeye-check/v1 receipt: naive vs optimized kernel times
    plus the profiler counters that prove the strategy engaged. When the
    named cell exists in the matrix the verdict is recomputed from the
    receipt's numbers — the receipt's own flags are never trusted."""
    src = _src(path)
    out = {"tool": "hawkeye", "kind": "check", "attribution": [], "headroom": [],
           "flags": [], "meta": {}, "timeline": []}
    chip, strategy = d.get("chip"), d.get("strategy")
    out["meta"] = {"chip": chip, "strategy": strategy, "workload": d.get("workload"),
                   "naive_us": d.get("naive_us"), "optimized_us": d.get("optimized_us")}

    # Recompute the cell check when the matrix has the cell; fall back to the
    # receipt's own verdict fields otherwise.
    evald = None
    try:
        from . import hawkeye
        _dir, cfg, problems = hawkeye._load_cell(chip, strategy)
        if cfg is not None:
            evald = hawkeye.evaluate_check(cfg, d)
    except (ImportError, SystemExit, OSError, ValueError):
        evald = None
    if evald is not None:
        out["meta"]["verdict"] = evald["verdict"]
        out["meta"]["speedup"] = evald["speedup"]
        out["meta"]["expected_gain_min"] = evald["expected_gain_min"]
        out["meta"]["checks"] = evald["checks"]
        out["flags"] += [f"check: {p}" for p in evald["problems"]]
        for c in evald["checks"]:
            if c["got"] is not None:
                out["attribution"].append(_att(
                    "gpu", f"{chip}/{strategy} {c['metric']}", c["got"], "counter", src,
                    note=f"{c['backend']}: want {c['op']} {c['want']}; "
                         f"{'ok' if c['ok'] else 'FAILED'}"))
    else:
        out["flags"].append(f"no matrix cell for {chip}/{strategy}; "
                            "receipt verdict taken as reported")
        out["meta"]["verdict"] = d.get("verdict")
        out["meta"]["speedup"] = d.get("speedup")

    naive_us, opt_us = d.get("naive_us"), d.get("optimized_us")
    if isinstance(naive_us, (int, float)) and isinstance(opt_us, (int, float)) \
            and naive_us > 0 and opt_us > 0:
        out["meta"]["speedup"] = round(naive_us / opt_us, 3)
        out["headroom"].append(_head(
            f"{chip}/{strategy} optimized kernel time vs naive", opt_us, naive_us, "us", src,
            note="headroom = share of naive kernel time eliminated"))
    return out


# ---------------------------------------------------------------------------
# cpu-xray CLI text (`pprof` markdown report)
# ---------------------------------------------------------------------------

# cpu_xray.pprof.render_pprof: "# pprof: `src`" header, a sample-count line,
# then "| # | Function | Attributed % | Flat % | Cumulative % | Hot line |".
_PPROF_ROW = re.compile(
    r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
    r"\s*([0-9.]+)\s*\|\s*`([^`]*)`\s*\|")


def _cpuxray_pprof_text(text, path):
    """cpu-xray `pprof` markdown output: per-function attributed/flat/cumulative
    sample-percent table (discovery evidence, sampled)."""
    src = _src(path)
    rows = []
    for line in text.splitlines():
        m = _PPROF_ROW.match(line.strip())
        if not m:
            continue
        rows.append({"function": m.group(2), "attributed_pct": float(m.group(3)),
                     "flat_pct": float(m.group(4)), "cumulative_pct": float(m.group(5)),
                     "where": m.group(6)})
    if not rows:
        return None
    out = {"tool": "cpu-xray", "kind": "pprof-text", "attribution": [], "headroom": [],
           "flags": ["sampled profile — discovery evidence only; confirm with abba"],
           "meta": {"functions": len(rows)}, "timeline": [], "compile": []}
    for r in rows[:16]:
        # flat% in the report is already the real share of all samples; do not
        # renormalize over the listed subset.
        out["attribution"].append(_att(
            "cpu", r["function"], r["flat_pct"], "%", src,
            share=round(r["flat_pct"] / 100.0, 4),
            note=(f"{r['where']}; attributed {r['attributed_pct']}%, "
                  f"cumulative {r['cumulative_pct']}%") if r["where"] else
                 f"attributed {r['attributed_pct']}%, cumulative {r['cumulative_pct']}%"))
    return out


# ---------------------------------------------------------------------------
# Driver engine counters (producer contract: agx_stats / ane_stats sysfs dumps)
# ---------------------------------------------------------------------------

_KV_INT = re.compile(r"^([A-Za-z_][A-Za-z0-9_.-]*)\s+(-?\d+)\s*$")
# GPU+ANE overlap counters (docs/DESIGN.md "Producer contract"): the
# coordinating engine reports the overlap share and the host's fence-stall
# total; the ANE reports its transient bank budget and compiled prefix-block
# granularity.
_STATS_KEYS = ({"busy_ns", "jobs", "pstate", "power_mw",
                "gpu_busy_ns", "gpu_total_ns", "submit_count", "kick_count",
                "gpu_ane_overlap_pct", "host_fence_stall_ms",
                "transient_ane_bank_mib", "prefix_block_granularity"}
               | {f"util{i}" for i in range(1, 5)})


def _engine_stats(text, path):
    """Driver engine-counter dump: an `agx_stats` or `ane_stats` sysfs file, one
    `key value` integer pair per line. Keys `busy_ns`, `jobs`, `pstate`, `power_mw`
    and `util1..4` are the producer contract in docs/DESIGN.md; `gpu_busy_ns`,
    `gpu_total_ns`, `submit_count` and `kick_count` are the hawkeye probe's
    vocabulary and parse alongside them. All are measured; a single dump carries
    no rate — `--diff` two dumps gives the raw since-boot deltas, and a busy
    fraction additionally needs the wall time between captures."""
    counters, kv_lines, other = {}, 0, 0
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = _KV_INT.match(ln)
        if m:
            counters[m.group(1)] = int(m.group(2))
            kv_lines += 1
        else:
            other += 1
    if kv_lines < 3 or not (set(counters) & _STATS_KEYS) or other > kv_lines:
        return None
    src = _src(path)
    gpu_hints = {"pstate", "power_mw", "gpu_busy_ns", "gpu_total_ns",
                 "submit_count", "kick_count"} | {f"util{i}" for i in range(1, 5)}
    ane_hints = {"transient_ane_bank_mib", "prefix_block_granularity"}
    if "ane_stats" in path.name:
        engine = "ane"
    elif "agx_stats" in path.name or set(counters) & gpu_hints:
        engine = "gpu"
    elif set(counters) & ane_hints:
        engine = "ane"
    else:
        engine = None  # busy_ns/jobs alone do not say which engine wrote them
    comp = engine or "host"
    kind = {"gpu": "agx-counters", "ane": "ane-counters"}.get(engine, "engine-counters")
    out = {"tool": "driver-stats", "kind": kind, "attribution": [], "headroom": [],
           "flags": [], "meta": {"engine": engine or "unknown", "counters": counters,
                                 "keys": len(counters)},
           "timeline": []}
    if engine is None:
        out["flags"].append("the shared counter keys name no engine: save the dump under "
                            "agx_stats or ane_stats so it lands on the right row")
    busy_ns, jobs = counters.get("busy_ns"), counters.get("jobs")
    if isinstance(busy_ns, int):
        out["attribution"].append(_att(comp, "cumulative engine busy", round(busy_ns / 1e6, 3),
                                       "ms", src, note="counter since boot", monotonic=True))
    if isinstance(jobs, int):
        out["attribution"].append(_att(comp, "completed jobs", jobs, "jobs", src,
                                       note="counter since boot", monotonic=True))
    if busy_ns is not None or jobs is not None:
        out["flags"].append("single snapshot: a busy fraction needs a second dump and the "
                            "wall time between captures — `coreglass xray --diff` two captures "
                            "gives the raw since-boot deltas (e.g. delta ms and delta jobs), "
                            "not a fraction or a rate")
    gbusy, gtotal = counters.get("gpu_busy_ns"), counters.get("gpu_total_ns")
    if isinstance(gbusy, int):
        out["attribution"].append(_att(comp, "GPU busy in the sampled window",
                                       round(gbusy / 1e6, 3), "ms", src))
    if isinstance(gbusy, int) and isinstance(gtotal, int) and gtotal > 0:
        out["headroom"].append(_head("GPU busy fraction of the sampled window",
                                     round(100.0 * gbusy / gtotal, 1), 100.0, "%", src,
                                     prov="modeled", note="gpu_busy_ns / gpu_total_ns"))
    if isinstance(gtotal, int):
        out["attribution"].append(_att(comp, "sampled window", round(gtotal / 1e6, 3), "ms", src))
    for key, label, unit, mono in (("submit_count", "submissions", "submissions", True),
                                   ("kick_count", "kicks", "kicks", True),
                                   ("pstate", "performance state", "pstate", False),
                                   ("power_mw", "firmware average power", "mW", False)):
        v = counters.get(key)
        if isinstance(v, int):
            out["attribution"].append(_att(comp, label, v, unit, src, monotonic=mono))
    for i in range(1, 5):
        v = counters.get(f"util{i}")
        if isinstance(v, int):
            out["attribution"].append(_att(comp, f"firmware util{i}", v, "raw", src,
                                           note="unscaled firmware Utilization field"))
    overlap = counters.get("gpu_ane_overlap_pct")
    if isinstance(overlap, int):
        out["attribution"].append(_att(
            comp, "GPU/ANE busy overlap in the sampled window", overlap, "%", src,
            note="share of the window where both engines executed work; "
                 "a low share is the pipeline-bubble signal"))
        if 0 <= overlap <= 100:
            out["headroom"].append(_head(
                "GPU/ANE overlap of the sampled window", overlap, 100.0, "%", src,
                note="headroom_pct is the serial share: window where only one engine ran"))
        else:
            out["flags"].append(f"gpu_ane_overlap_pct {overlap} is outside 0-100")
    stall = counters.get("host_fence_stall_ms")
    if isinstance(stall, int):
        out["attribution"].append(_att(
            comp, "host blocked on engine fences", stall, "ms", src,
            note="counter since boot", monotonic=True))
    bank = counters.get("transient_ane_bank_mib")
    if isinstance(bank, int):
        out["attribution"].append(_att(
            comp, "transient ANE bank workspace", bank, "MiB", src,
            note="SRAM bank MiB held for transient intermediates"))
    gran = counters.get("prefix_block_granularity")
    if isinstance(gran, int):
        out["attribution"].append(_att(
            comp, "KV prefix block granularity", gran, "raw", src,
            note="prefix-cache block granularity the engine pipeline was built for "
                 "(driver-defined units)"))
    return out


# ---------------------------------------------------------------------------
# perf stat (Linux CPU PMU counters): default text, -x CSV, -j JSON
# ---------------------------------------------------------------------------

# Hybrid core PMUs: drivers/perf/apple_m1_cpu_pmu.c (M1 icestorm/firestorm, M2 blizzard/avalanche)
# and Intel hybrid (tools/perf/Documentation/intel-hybrid.txt).
_PERF_CLUSTER = {"apple_icestorm_pmu": "E-cores", "apple_blizzard_pmu": "E-cores", "cpu_atom": "E-cores",
                 "apple_firestorm_pmu": "P-cores", "apple_avalanche_pmu": "P-cores", "cpu_core": "P-cores"}
_PERF_BAD = r"<not (?:counted|supported)>"
_PERF_TEXT = re.compile(rf"^\s*({_PERF_BAD}|\d[\d,.]*)\s+(?:(msec)\s+)?(\S+)(.*)$")
_PERF_CSV = re.compile(rf"^({_PERF_BAD}|\d[\d.]*)([,;|\t])")
_PERF_ELAPSED = re.compile(r"([\d.]+)(?:\s+\+-\s+[\d.]+)?\s+seconds time elapsed")


def _perf_num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None  # <not counted> / <not supported>


def _perf_row(value, event, pct, var=None):
    pct = _perf_num(pct) if pct not in (None, "") else None
    return {"value": _perf_num(value), "bad": str(value).startswith("<"), "event": event,
            "pct": pct, "var": var}


def _perf_text_rows(text):
    """(rows, runs, elapsed s) of perf stat's default output, or None."""
    if "Performance counter stats for" not in text:
        return None
    rows = []
    for line in text.splitlines():
        m = _PERF_TEXT.match(line)
        if not m or m.group(3) == "seconds":
            continue
        rest = m.group(4)
        pct = re.search(r"\((\d+(?:\.\d+)?)%\)\s*$", rest)
        var = re.search(r"\(\s*\+-\s*([\d.]+)%\s*\)", rest)
        rows.append(_perf_row(m.group(1), m.group(3), pct and pct.group(1), var and var.group(1)))
    runs = re.search(r"\((\d+) runs\)", text)
    el = _PERF_ELAPSED.search(text)
    return rows, int(runs.group(1)) if runs else 1, float(el.group(1)) if el else None


def _perf_csv_rows(text):
    """perf stat -x<sep>: value, unit, event, [variance% with -r], runtime, pct, ..."""
    rows, var_seen = [], False
    for line in text.splitlines():
        m = _PERF_CSV.match(line)
        f = line.split(m.group(2)) if m else []
        if len(f) < 5 or not re.search(r"[A-Za-z]", f[2]):
            continue
        var = f[3][:-1] if f[3].endswith("%") else None
        var_seen |= var is not None
        rows.append(_perf_row(f[0], f[2], f[5] if var is not None else f[4], var))
    # CSV and JSON do not print the run count; None = repeated (-r), count unknown
    return (rows, None if var_seen else 1, None) if len(rows) >= 2 else None


def _perf_json_rows(records):
    rows = [_perf_row(r["counter-value"], r["event"], r.get("pcnt-running"),
                      None if r.get("variance") is None else f"{r['variance']:.2f}")
            for r in records if "counter-value" in r and "event" in r]
    return rows, None if any(r["var"] for r in rows) else 1, None


def _perf_split(event):
    """`pmu/name/mod` or `name:mod` -> (pmu or None, name, mod)."""
    if "/" in event:
        pmu, name, mod = (event.split("/") + ["", ""])[:3]
    else:
        pmu, (name, _, mod) = None, event.partition(":")
    return pmu, {"cpu-cycles": "cycles"}.get(name, name), mod


def _perf_stat(parsed, path):
    rows, runs, elapsed_s = parsed
    src = _src(path)
    out = {"tool": "perf", "kind": "stat", "attribution": [], "headroom": [], "flags": [],
           "meta": {"runs": runs}}
    groups, order = {}, []
    for r in rows:
        pmu, name, mod = _perf_split(r["event"])
        r.update(pmu=pmu, name=name, mod=mod)
        groups.setdefault(name, []).append(r)
        if pmu not in order:
            order.append(pmu)
        if name == "task-clock" and r["value"] is not None:
            out["attribution"].append(_att("cpu", "task-clock", r["value"], "ms", src))
    if elapsed_s is not None:
        out["attribution"].append(_att("host", "time elapsed", round(elapsed_s * 1000, 3), "ms", src))
    counts = {}  # (name, pmu) -> (raw count, prov, pct, var)
    for name in ("instructions", "cycles", "branches", "branch-misses"):
        grp = groups.get(name, [])
        pcts = [0.0 if r["bad"] else (r["pct"] if r["pct"] is not None else 100.0) for r in grp]
        # Each cluster's event only counts while the task runs there; perf scales it by
        # 1/(running share) as if multiplexed. Shares summing to 100% are a pure cluster
        # split, so count * share / 100 is the real count. -x/-j floor each share to an
        # integer (100 * run / ena on u64), so two clusters can sum to 98.
        split = len(grp) > 1 and abs(sum(pcts) - 100.0) <= 2.0
        for r, pct in zip(grp, pcts):
            if r["value"] is None:
                continue
            if split or pct >= 100.0:
                value = round(r["value"] * pct / 100.0)
                prov = "modeled" if runs != 1 and pct < 100.0 else "measured"
            else:
                value, prov = round(r["value"]), "modeled"
                out["flags"].append(f"{r['event']} counted {pct:.2f}% of the time (multiplexed): "
                                    "value is perf's scaled estimate")
            counts[(name, r["pmu"])] = (value, prov, pct, r["var"])
    if any(pct < 100.0 for (_, _, pct, _) in counts.values()) and len(order) > 1:
        out["flags"].append("perf scaled each cluster's counts by 1/(share of time on that cluster); "
                            "rows carry count x counted% / 100" + (" (approximate under -r: perf averages "
                                                                   "scaled counts)" if runs != 1 else ""))
    total_ins = sum(v[0] for (n, _), v in counts.items() if n == "instructions")
    for pmu in order:
        label = f"{_PERF_CLUSTER[pmu]} ({pmu})" if pmu in _PERF_CLUSTER else (pmu or "all CPUs")
        mine = [r for r in rows if r["pmu"] == pmu]
        if mine and all(r["bad"] for r in mine):
            out["flags"].append(f"{label}: not counted, no task time on that PMU")
            continue
        ins, cyc = counts.get(("instructions", pmu)), counts.get(("cycles", pmu))
        br, bm = counts.get(("branches", pmu)), counts.get(("branch-misses", pmu))
        if ins:
            bits = [f"{100.0 * ins[0] / total_ins:.1f}% of instructions retired" if total_ins else None,
                    f"counted {ins[2]:.2f}% of task time" if ins[2] < 100.0 else None,
                    f"+-{ins[3]}% over {runs or 'repeated'} runs" if ins[3] else None]
            out["attribution"].append(_att("cpu", f"instructions, {label}", ins[0], "instrs", src,
                                           prov=ins[1], note="; ".join(b for b in bits if b) or None))
        if ins and cyc and cyc[0]:
            out["attribution"].append(_att("cpu", f"IPC, {label}", round(ins[0] / cyc[0], 4), "insn/cycle",
                                           src, prov=ins[1], note=f"{ins[0]} instructions / {cyc[0]} cycles"))
        if br and bm and br[0]:
            out["attribution"].append(_att("cpu", f"branch-miss rate, {label}", round(100.0 * bm[0] / br[0], 4),
                                           "%", src, prov=bm[1], note=f"{bm[0]} misses / {br[0]} branches"))
    if any(r["mod"] == "u" for r in rows):
        out["flags"].append("user-space only (:u): kernel work is not in these counts")
    return out


def _perf_stat_text(text, path):
    parsed = _perf_text_rows(text) or _perf_csv_rows(text)
    return _perf_stat(parsed, path) if parsed else None


# ---------------------------------------------------------------------------
# Detection and ingestion
# ---------------------------------------------------------------------------

_RING_ROW = re.compile(r"^\s*(\d+) (\d+) (\d+) (\d+)(?: (\d+)(?: (\d+)(?: (\S+))?)?)?\s*$")


def _ring_timeline(text, path):
    """Driver stats-ring dump (schema-less text): an `ane_timeline` or `agx_timeline` debugfs ring, lines
    `seq submit_ns start_ns end_ns tasks rc [tmst]`, newest submission first (DESIGN.md producer contract).

    Contributes three timeline rows per ring: exec (start to end, the device busy span), dispatch
    (submit to start, the in-driver submit path), and host-gap (one submission's end to the next
    submit: completion signalling, the return to user space, the caller's own work, the next ioctl
    entry - a host-side interval, not driver time). Flags rows out of newest-first ring order (a dump
    taken mid-wrap) and rc != 0 submissions. Capture one device per dump: a glob that matches two
    rings concatenates them and reads as one wrapped ring."""
    rows = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = _RING_ROW.match(ln)
        if not m:
            return None  # a non-ring line: this file belongs to another parser
        rows.append({"seq": int(m[1]), "submit": int(m[2]), "start": int(m[3]), "end": int(m[4]),
                     "rc": int(m[6]) if m[6] else 0})
    if len(rows) < 2:
        return None
    head = next((ln for ln in text.splitlines() if ln.startswith("#")), "")
    named = True
    if "agx_timeline" in head or "agx_timeline" in path.name:
        track = "gpu"
    elif "ane_timeline" in head or "ane_timeline" in path.name:
        track = "ane"
    else:
        track = "ane"  # the omarchy-ane ring is the ABI-1 producer that exists today
        named = False
    out = {"tool": "omarchy-ane" if track == "ane" else "omarchy-gpu", "kind": "ring-timeline",
           "attribution": [], "headroom": [], "flags": [], "meta": {}, "timeline": []}
    if not named:
        out["flags"].append("the dump names no ring device: classified as ane; an AGX ring "
                            "would read as ANE here")
    submits = [r["submit"] for r in rows]
    wraps = sum(1 for a, b in zip(submits, submits[1:]) if b > a)  # the ring reads newest-first
    if wraps:
        out["flags"].append(f"{wraps} rows out of newest-first ring order: the dump crossed a wrap")
    rows.sort(key=lambda r: r["submit"])
    rc_bad = sum(1 for r in rows if r["rc"])
    if rc_bad:
        out["flags"].append(f"{rc_bad} submissions report rc != 0: their exec time is suspect")
    src = _src(path)
    durs = [max(r["end"] - r["start"], 0) for r in rows]
    iv = [(r["start"], r["end"]) for r in rows if r["end"] > r["start"]]
    busy, wall = _union(iv), max(r["end"] for r in rows) - min(r["start"] for r in rows)
    if wall <= 0:
        out["flags"].append("the ring holds no timed rows")
        return out
    out["timeline"].append(_track_row(track, src, durs, busy, wall, label="exec"))
    dispatch = [max(r["start"] - r["submit"], 0) for r in rows]
    out["timeline"].append(_track_row(track, src, dispatch, sum(dispatch), sum(dispatch), label="dispatch"))
    gaps = [b["submit"] - a["end"] for a, b in zip(rows, rows[1:]) if b["submit"] > a["end"]]
    if gaps:
        out["timeline"].append(_track_row(track, src, gaps, sum(gaps), sum(gaps), label="host-gap"))
    comp = _component(track)
    out["headroom"].append(_head(f"{track} busy in the ring window", round(100.0 * busy / wall, 1), 100.0, "%",
                                 src, prov="modeled", note="exec spans / ring window"))
    call_cost = busy + sum(dispatch)
    out["headroom"].append(_head(f"{comp} dispatch share of a call", round(100.0 * sum(dispatch) / call_cost, 1),
                                 100.0, "%", src, prov="modeled",
                                 note="submit-to-start / submit-to-completion: the in-driver submit path's share"))
    out["meta"] = {"rows": len(rows), "out_of_order": wraps, "rc_failures": rc_bad}
    return out


_ONEDISP_ROW = re.compile(r"^SDPA-ONEDISP refuse=(\S+)((?: +\w+=\S+)*)\s*$")
_ONEDISP_FIELD = re.compile(r"(\w+)=(\S+)")


def _onedisp_text(text, path):
    """omarchy-mlx SDPA-ONEDISP debug lines (omarchy-mlx#985): a stderr capture from a
    decode run under MLX_OMARCHY_SDPA_ONEDISP=1 + MLX_OMARCHY_SDPA_ONEDISP_DEBUG=1 prints
    `SDPA-ONEDISP refuse=<clause> <gate fields>` once per refused opt-in call. This
    receipt counts refusals by clause and keeps the distinct gate-value signatures, so
    the clause that vetoes real-decode shapes is visible without a debugger. An accepted
    call prints nothing: only refused clauses appear."""
    src = _src(path)
    per_reason = {}   # reason -> [count, {(fields minus refuse) signature: n}]
    refused = 0
    malformed = 0
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or "SDPA-ONEDISP" not in ln:
            continue
        m = _ONEDISP_ROW.match(ln)
        if not m:
            malformed += 1
            continue
        refused += 1
        reason, rest = m.group(1), m.group(2)
        fields = _ONEDISP_FIELD.findall(rest)
        sig = " ".join(f"{k}={v}" for k, v in fields)
        count, sigs = per_reason.setdefault(reason, [0, {}])
        count += 1
        sigs[sig] = sigs.get(sig, 0) + 1
        per_reason[reason][0] = count
    if not refused and not malformed:
        return None
    out = {"tool": "omarchy-mlx", "kind": "onedisp-trace", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    for reason, (count, sigs) in sorted(per_reason.items(), key=lambda kv: -kv[1][0]):
        top = sorted(sigs.items(), key=lambda kv: -kv[1])
        note = "; ".join(f"({n}x) {s}" for s, n in top[:4])
        out["attribution"].append(_att(
            "gpu", f"onedisp refusals on clause `{reason}`", count, "calls", src,
            share=round(count / refused, 4) if refused else None,
            note=note or None))
    out["attribution"].append(_att(
        "gpu", "onedisp refused opt-in calls", refused, "calls", src,
        note=f"{len(per_reason)} distinct clause(s): "
             + ", ".join(sorted(per_reason)) if per_reason else None))
    out["meta"] = {"refused_calls": refused, "reasons": sorted(per_reason),
                   "malformed_lines": malformed}
    if malformed:
        out["flags"].append(f"{malformed} SDPA-ONEDISP lines did not parse: "
                            "a changed debug format reads as absent refusals")
    out["flags"].append("only refused opt-in calls print: an accepted call (or a run with "
                        "MLX_OMARCHY_SDPA_ONEDISP_DEBUG unset) leaves no line")
    return out


# ---------------------------------------------------------------------------
# v0.3 diagnostics: ODR duplicates, spill cliffs, CP-KV, bandwidth profiler
# ---------------------------------------------------------------------------

def _dump_num(v):
    """Coerce a numeric dump field; None/strings/bools are 0."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def _odr_elfmap(d, path):
    """`coreglass odr-scan --out` (schema "coreglass/odr-elfmap/1"): symbol
    tables from one or more .so/.metallib objects, from `nm -C --defined-only`
    output or a metallib function table. Cross-object same-name symbols are
    the ODR hazard: template instantiations and static tables colliding
    between Metal/C++ kernel headers of one link unit."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "odr-elfmap", "attribution": [], "headroom": [],
           "flags": [], "meta": {"objects": len(d.get("objects") or [])}}
    # ODR risk tiers: lowercase nm types and u/v/w are file-local or
    # weak-object symbols the linker always folds safely, and U is
    # undefined — none is ever a duplicate-definition risk. Uppercase
    # V/W are weak/COMDAT: folded BY DESIGN, so only a hazard when the
    # folded definitions actually differ (differing size) — a silently
    # wrong pick. Everything else (T/D/B/R/...) is a strong global: any
    # definition in two objects is a link/AOT failure waiting to happen.
    _LOCAL = set("Uuvw")
    seen = {}
    for obj in d.get("objects") or []:
        p = obj.get("path", "?")
        for sym in obj.get("symbols") or []:
            name = sym.get("name") or "?"
            t = sym.get("type", "?")
            if t in _LOCAL or (len(t) == 1 and t.islower() and t.isalpha()):
                continue
            seen.setdefault(name, []).append((p, t,
                                              sym.get("demangled") or name,
                                              sym.get("size")))
    for name, hits in sorted(seen.items()):
        paths = sorted({p for p, _t, _d, _s in hits})
        label = name if len(name) <= 60 else name[:57] + "..."
        dup_in_object = len(paths) < len(hits)
        sizes = {s for s in (_s for _p, _t, _d, _s in hits) if s is not None}
        weak = all(t in ("V", "W") for _p, t, _d, _s in hits)
        risk = ((len(paths) >= 2 and not weak)
                or (weak and len(sizes) > 1)
                or (dup_in_object and len(sizes) > 1))
        if risk:
            out["flags"].append(
                f"{label}: defined in {len(paths)} objects ({', '.join(paths)}) — "
                "ODR duplicate-symbol risk at link/AOT time")
            out["attribution"].append(_att("gpu", label, len(paths), "objects", src,
                                           note=f"{len(hits)} definitions"))
        else:
            out["attribution"].append(_att("gpu", name, len(paths), "object", src,
                                           note=f"type {hits[0][1]}: {hits[0][2]}"))
    return out


def _spill_cliff(d, path):
    """`coreglass spill-cliff --out` (schema "coreglass/spill-cliff/1"): per-kernel
    register/spill rows in whatever ISA terms the dump provides. The cliff is
    >=252 registers on register-file ISAs (CUDA sm, RDNA4/AGX VGPR files hit
    allocation walls near there) and applies ONLY to spilled_regs/reg rows:
    AGX/Intel spill+fill op counts are operation counts, not register-file
    occupancy, so they get an attribution row but never trip the cliff."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "spill-cliff", "attribution": [], "headroom": [],
           "flags": [], "compile": [],
           "meta": {"platform": d.get("platform"), "kernels": 0}}
    cliff = 252
    at_cliff = 0
    for k in d.get("kernels") or []:
        name = k.get("name", "?")
        isa = k.get("isa", "rdna4")
        regs_raw = k.get("regs", k.get("gprs"))
        # Every captured kernel counts and carries its registers row when the
        # dump provides one; a regs-only kernel ({regs:255}) is a valid
        # capture below the cliff, not an empty record.
        out["meta"]["kernels"] += 1
        regs = _dump_num(regs_raw) if regs_raw is not None else None
        if k.get("spilled_regs") is not None:
            spilled = _dump_num(k.get("spilled_regs"))
            out["attribution"].append(_att("gpu", f"{name} spilled regs", spilled,
                                           "regs", src,
                                           note=f"{regs} live regs, "
                                                f"{_dump_num(k.get('scratch_bytes', 0))} B scratch"
                                                if regs else None))
            if spilled and spilled + (regs or 0) >= cliff:
                at_cliff += 1
                out["flags"].append(
                    f"{name}: {spilled} spilled regs at {regs} live — past the "
                    "252-reg allocation cliff, spills to memory")
        elif k.get("spills") is not None:
            # Spill+fill op counts (AGX/Intel dumps): operations, not
            # register-file occupancy — never compared to the 252 cliff.
            spills = _dump_num(k.get("spills"))
            fills = _dump_num(k.get("fills"))
            out["attribution"].append(_att("gpu", f"{name} spill+fill ops",
                                           spills + fills, "ops", src,
                                           note=f"{spills} spills / {fills} fills"))
        if regs is not None:
            out["attribution"].append(_att("gpu", f"{name} registers", regs,
                                           "regs", src))
    out["compile"].append(_comp("gpu", "kernels at or past the spill cliff",
                                at_cliff, "kernels", src))
    out["compile"].append(_comp("gpu", "captured kernels", out["meta"]["kernels"],
                                "kernels", src))
    if out["meta"]["kernels"]:
        out["headroom"].append(_head(
            "kernels below the spill cliff", 100.0 * (out["meta"]["kernels"] - at_cliff)
            / out["meta"]["kernels"], 100.0, "%", src, prov="measured",
            note="share of captured kernels with no >=252-reg spill"))
    return out


def _cp_kv(d, path):
    """`coreglass cp-kv --out` (schema "coreglass/cp-kv/1"): per-window KV-cache
    prefix accounting from a serving loop — queued, evicted, and cache-hit token
    counts. Eviction against a hot queue is the contention signature this
    counter exists to catch."""
    src = _src(path)
    uuid = d.get("gpu_uuid") or "unknown"
    out = {"tool": "coreglass", "kind": "cp-kv", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"gpu_uuid": uuid}}
    out["attribution"].append(_att("gpu", "gpu uuid", uuid, "id", src))
    windows = d.get("windows") or []
    for i, w in enumerate(windows, 1):
        queued = w.get("queued_tokens", 0)
        evicted = w.get("evicted_tokens", 0)
        hits = w.get("cache_hit_tokens", 0)
        out["attribution"].append(_att("gpu", f"window queued tokens", queued,
                                       "tokens", src, note=f"window {i}"))
        out["attribution"].append(_att("gpu", "window cache-hit tokens", hits,
                                       "tokens", src, note=f"window {i}"))
        if evicted:
            rate = 100.0 * evicted / queued if queued else 0.0
            out["flags"].append(f"window {i}: evicting {rate:.0f}% of queued tokens "
                                f"({evicted}/{queued}) — KV cache thrashing")
        if i == 1 or evicted:
            out["attribution"].append(_att("gpu", "window evicted tokens", evicted,
                                           "tokens", src, note=f"window {i}"))
    if windows:
        q = sum(w.get("queued_tokens", 0) for w in windows)
        e = sum(w.get("evicted_tokens", 0) for w in windows)
        h = sum(w.get("cache_hit_tokens", 0) for w in windows)
        out["compile"].append(_comp("gpu", "queued tokens, all windows", q, "tokens", src))
        out["compile"].append(_comp("gpu", "evicted tokens, all windows", e, "tokens", src))
        out["compile"].append(_comp("gpu", "cache-hit tokens, all windows", h, "tokens", src))
        out["compile"].append(_comp("gpu", "windows", len(windows), "windows", src))
    return out


# Numeric but never bool: isinstance(True, int) is True in Python, and a
# True/False counter is nonsense, not a 1/0 rate.
def _num(v):
    return bool(isinstance(v, (int, float)) and not isinstance(v, bool))


def _coda_dma(d, path):
    """`coreglass coda-dma --out` (schema "coreglass/coda-dma/1"): Coda's
    coalesced-DMA counter (arXiv:2612.22688) — pages moved per PCIe DMA
    transfer. One page per transfer means every 4 KiB pays the full
    transfer setup; a coalesced transfer spreads that setup over many
    pages, so the average pages-per-transfer is the efficiency number."""
    src = _src(path)
    uuid = d.get("gpu_uuid") or "unknown"
    out = {"tool": "coreglass", "kind": "coda-dma", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"gpu_uuid": uuid}}
    out["attribution"].append(_att("gpu", "gpu uuid", uuid, "id", src))
    # Accept both shapes Coda's harness emits: per-transfer legs (a list of
    # dicts) or aggregates ({transfers, pages, bytes}). Anything else is
    # malformed, never a crash.
    transfers = d.get("transfers")
    malformed = False
    if isinstance(transfers, list):
        legs = []
        for t in transfers:
            if isinstance(t, dict) and _num(t.get("pages")) and t["pages"] >= 0:
                legs.append(t)
            else:
                malformed = True
        pages = sum(t["pages"] for t in legs)
        nbytes = sum(t["bytes"] for t in legs if _num(t.get("bytes")) and t["bytes"] >= 0)
        n = len(legs)
    elif _num(transfers):
        n = transfers
        pages = d.get("pages") if _num(d.get("pages")) else None
        nbytes = d.get("bytes") if _num(d.get("bytes")) else None
        if pages is None or n < 0:
            malformed = True
    else:
        malformed = True
        n, pages, nbytes = 0, None, None
    if malformed:
        partial = "; no rate computed" if (not n or pages is None) else             f"; rate computed from {n} valid leg(s) only"
        out["flags"].append("coda-dma receipt malformed: transfers/pages/bytes "
                            f"not numeric or negative{partial}")
    if not n or pages is None or pages < 0:
        if not malformed:
            out["flags"].append("coda-dma receipt carries no usable transfer/pages counts; no rate rows emitted")
        return out
    per = pages / n
    out["attribution"].append(_att("gpu", "DMA transfers", n, "transfers", src))
    out["attribution"].append(_att("gpu", "pages transferred", pages, "pages", src))
    out["attribution"].append(_att("gpu", "pages per transfer", round(per, 6),
                                   "pages/transfer", src))
    if nbytes:
        out["compile"].append(_comp("gpu", "bytes moved by DMA", nbytes, "bytes", src))
    out["compile"].append(_comp("gpu", "transfers", n, "transfers", src))
    if per < 2.0:
        out["flags"].append(
            f"{per:.1f} pages/transfer across {n} DMA transfers — under-coalesced; "
            f"each page (page size from the harness, typically 4 KiB) pays full "
            f"transfer setup (Coda: batch contiguous pages)")
    return out


def _coda_smcopy(d, path):
    """`coreglass coda-smcopy --out` (schema "coreglass/coda-smcopy/1"): Coda's
    SM-copy interference counter (arXiv:2612.22688) — SM-driven copies run
    overlapped with kernel execution, and the overlapped share of the kernel
    window is how much of the kernel's time the copies contend for."""
    src = _src(path)
    uuid = d.get("gpu_uuid") or "unknown"
    out = {"tool": "coreglass", "kind": "coda-smcopy", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"gpu_uuid": uuid}}
    out["attribution"].append(_att("gpu", "gpu uuid", uuid, "id", src))
    copies = d.get("copies", 0)
    nbytes = d.get("copy_bytes", 0)
    busy = d.get("kernel_busy_s")
    overlapped = d.get("overlapped_s")
    numeric = (_num(copies) and _num(nbytes)
               and (busy is None or (_num(busy) and busy > 0))
               and (overlapped is None or _num(overlapped)))
    if not numeric:
        out["flags"].append("coda-smcopy receipt malformed: copies/bytes/window fields not numeric; no share computed")
        return out
    if copies:
        out["attribution"].append(_att("gpu", "SM copies", copies, "copies", src))
    if nbytes:
        out["attribution"].append(_att("gpu", "SM copy bytes", nbytes, "bytes", src))
        out["compile"].append(_comp("gpu", "SM copy bytes", nbytes, "bytes", src))
    if busy and overlapped is not None:
        share = min(overlapped / busy, 1.0)
        out["attribution"].append(_att("gpu", "kernel busy window", busy, "s", src))
        out["attribution"].append(_att("gpu", "copy-overlapped window", overlapped, "s", src))
        out["compile"].append(_comp("gpu", "copy/kernel interference share",
                                    round(share, 6), "share", src))
        if share > 0.25:
            out["flags"].append(
                f"SM copies overlap {100.0 * share:.0f}% of the kernel busy window — "
                f"copy/kernel contention; move copies off the kernel's SMs or shrink the copy")
    return out


def _bw_profile(d, path):
    """`coreglass bw --out` (schema "coreglass/bw/1"): FreeToken's overlapped
    simultaneous contention probe — PCIe DMA (B_P) and host CPU GEMV (B_H)
    measured concurrently, yielding the residual bandwidth B_R, the crossover
    cache size, and the optimal miss split q* = m * B_P / B_H."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "bw", "attribution": [], "headroom": [],
           "flags": [], "compile": [],
           "meta": {"gpu_uuid": d.get("gpu_uuid") or "unknown",
                    "gpu_name": d.get("gpu_name")}}
    dp, gp, ov = d.get("dma_probe") or {}, d.get("gemv_probe") or {}, d.get("overlap") or {}
    dp_s = _dump_num(dp.get("seconds")) or None
    gp_s = _dump_num(gp.get("seconds")) or None
    b_p = _dump_num(dp.get("bytes")) / dp_s / 1e9 if dp_s else None
    b_h = _dump_num(gp.get("bytes")) / gp_s / 1e9 if gp_s else None
    if b_p is not None:
        out["attribution"].append(_att("gpu", "PCIe DMA rate", round(b_p, 6),
                                       "GB/s", src, note=f"B_P from {dp.get('bytes')} B"))
    if b_h is not None:
        out["attribution"].append(_att("gpu", "host GEMV rate", round(b_h, 6),
                                       "GB/s", src, note=f"B_H from {gp.get('bytes')} B"))
    if ov.get("seconds"):
        out["attribution"].append(_att("gpu", "overlap wall", ov["seconds"], "s", src))
        # Contention: the overlapped run should cost about as much as the
        # longer probe alone (perfect overlap). Past 1.25x the two probes
        # are fighting for the same bus (<80% of perfect-overlap
        # efficiency) — flag it. The old sum-of-parts rule missed every
        # genuinely contended run whose overlap still beat the serial sum
        # (e.g. 0.9 s overlapped against 0.5 + 0.5 s parts).
        t_max = max(_dump_num(dp.get("seconds")), _dump_num(gp.get("seconds")))
        if t_max and ov["seconds"] > 1.25 * t_max:
            out["flags"].append(
                f"overlapped run ({ov['seconds']} s) is "
                f"{ov['seconds'] / t_max:.2f}x the longer probe ({t_max} s) — the two "
                "probes contend instead of overlapping")
    if b_p and b_h:
        out["compile"].append(_comp("gpu", "PCIe DMA vs GEMV rate ratio",
                                    round(b_h / b_p, 6), "x", src))
        # Crossover cache size: the miss pool size m at which fetching via
        # PCIe (rate B_P) breaks even with computing via GEMV (rate B_H) is
        # m * B_P / B_H — dimensionless ratio times the pool size in GB.
        m_bytes = d.get("miss_bytes") or d.get("model_bytes") or gp.get("cache_bytes")
        if m_bytes:
            m_gb = m_bytes / 1e9
            out["compile"].append(_comp("gpu", "crossover cache size",
                                        round(m_gb * b_p / b_h, 9), "GB", src,
                                        note=f"m = {m_gb:g} GB"))
        # q* is the fraction of the miss pool served via PCIe; an explicit 0
        # miss ratio must survive (or-mask made miss_ratio_m=0 fall back to
        # 1.0 and report q*=2.0).
        m = d.get("miss_ratio_m")
        m = 1.0 if m is None else m
        q = m * b_p / b_h
        out["compile"].append(_comp("gpu", "optimal miss split q*", round(q, 6),
                                    "fraction", src, note=f"q* = m * B_P / B_H with m={m}"))
    return out


def _twincore_parity(d, path):
    """`coreglass twincore --out` (schema "coreglass/twincore-parity/1"):
    reduction-tile bit-exactness pairs (arXiv:2612.28716) — a reference and a
    candidate tile digest per reduction tile. Any digest mismatch is a
    reduction-order change, never a rounding drift: flag it by name."""
    src = _src(path)
    kernel = d.get("kernel", "?")
    out = {"tool": "coreglass", "kind": "twincore-parity", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"kernel": kernel}}
    exact = mism = unverified = 0
    for pair in d.get("pairs") or []:
        tile = pair.get("tile", "?")
        rd, cd = pair.get("ref_digest"), pair.get("cand_digest")
        # A pair is bit-exact only when BOTH digests are present non-empty
        # strings: None == None would otherwise count an empty receipt as
        # 100% parity (w71's catch).
        verified = (isinstance(rd, str) and bool(rd)
                    and isinstance(cd, str) and bool(cd))
        if not verified:
            unverified += 1
            out["attribution"].append(_att(
                "gpu", f"tile {tile}", 0, "exact", src,
                note=f"digests missing or empty (ref {rd!r}, cand {cd!r}) — unverified"))
            out["flags"].append(
                f"{kernel} tile {tile}: ref/cand digests missing or empty — "
                "pair unverified, not counted bit-exact")
            continue
        out["attribution"].append(_att(
            "gpu", f"tile {tile}", 1 if rd == cd else 0, "exact", src,
            note=f"ref {rd} vs cand {cd}, {pair.get('elements', '?')} elements"
                 if rd != cd else None))
        if rd == cd:
            exact += 1
        else:
            mism += 1
            out["flags"].append(
                f"{kernel} tile {tile}: candidate digest {cd} differs from reference "
                f"{rd} — reduction order changed, not bit-exact")
    out["compile"].append(_comp("gpu", "bit-exact pairs", exact, "pairs", src))
    out["compile"].append(_comp("gpu", "mismatched pairs", mism, "pairs", src))
    out["compile"].append(_comp("gpu", "unverified pairs", unverified, "pairs", src))
    out["compile"].append(_comp("gpu", "tiles compared", exact + mism + unverified,
                                "tiles", src))
    if exact + mism:
        out["headroom"].append(_head(
            f"{kernel} bit-exact tile share", 100.0 * exact / (exact + mism),
            100.0, "%", src, prov="measured",
            note="reference-vs-candidate digest matches, unverified pairs excluded"))
    return out


def _cuverflo_scan(d, path):
    """`coreglass cuverflo --out` (schema "coreglass/cuverflo-scan/1"): post-compile
    incompatible-instruction scan (arXiv:2612.29125) — per-target IR instruction
    lists (ptx/spirv/air) with the target's rejected opcodes. Any unsupported
    instruction is a silent-corruption or codegen-fallback risk: flag per target."""
    src = _src(path)
    kernel = d.get("kernel", "?")
    out = {"tool": "coreglass", "kind": "cuverflo-scan", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"kernel": kernel}}
    scanned = bad = 0
    for t in d.get("targets") or []:
        ir = t.get("ir", "?")
        instrs = t.get("instructions") or []
        unsup = t.get("unsupported") or []
        if isinstance(unsup, str):
            # A bare string iterated per character ("bar.sync" -> flags for
            # b, a, r, ...) — require a list and flag the malformed receipt.
            out["flags"].append(
                f"{kernel} {ir}: 'unsupported' is a string, not a list — "
                "malformed receipt, no per-instruction scan")
            scanned += 1
            continue
        unsup = unsup or []
        scanned += 1
        out["attribution"].append(_att("gpu", f"{ir} instructions", len(instrs),
                                       "instrs", src))
        out["attribution"].append(_att("gpu", f"{ir} unsupported", len(unsup),
                                       "instrs", src,
                                       note=", ".join(unsup) if unsup else None))
        for op in unsup:
            bad += 1
            out["flags"].append(f"{kernel} {ir}: {op} is unsupported by the target — "
                                "incompatible instruction emitted")
    out["compile"].append(_comp("gpu", "targets scanned", scanned, "targets", src))
    out["compile"].append(_comp("gpu", "incompatible instructions", bad, "instrs", src))
    return out


def _torch_compile_report(d, path):
    """`coreglass guard recompiles --emit` (schema "coreglass/torch-compile-report/v1"):
    per code-object recompile counts plus the guard-failure reasons dynamo logged
    (TORCH_LOGS=recompiles). The integer-attribute guards the Workbook #75 detector
    names — `self.layer_idx == 0` specializations that collapse training TFLOPS —
    are flagged here; storms are code objects at or past the recompile limit."""
    src = _src(path)
    limit = _dump_num(d.get("recompile_limit")) or guards.DEFAULT_RECOMPILE_LIMIT
    out = {"tool": "coreglass", "kind": "torch-compile-report", "attribution": [],
           "headroom": [], "flags": [], "compile": [],
           "meta": {"recompile_limit": limit, "code_objects": 0}}
    storms = int_guards = 0
    for o in d.get("code_objects") or []:
        name = o.get("name", "?")
        n = _dump_num(o.get("recompiles"))
        out["meta"]["code_objects"] += 1
        out["attribution"].append(_att("host", f"{name} recompiles", n,
                                       "recompiles", src))
        if n >= limit:
            storms += 1
            out["flags"].append(
                f"{name}: {n} recompiles at limit {limit} — recompile storm, "
                "the graph runs eager past the dynamo cache budget")
        for g in o.get("guard_failures") or []:
            reason = g.get("reason", "") if isinstance(g, dict) else str(g)
            attr = guards.int_guard_attr(reason)
            if attr:
                int_guards += 1
                out["flags"].append(
                    f"{name}: guard on integer attribute self.{attr} "
                    f"({reason}) — specialize once as a boolean flag instead "
                    "of recompiling per int value")
    for f in d.get("static_findings") or []:
        out["flags"].append(f"static scan: {f}")
    out["compile"].append(_comp("host", "code objects seen",
                                out["meta"]["code_objects"], "objects", src))
    out["compile"].append(_comp("host", "recompile storms", storms, "objects", src))
    out["compile"].append(_comp("host", "integer-attribute guards", int_guards,
                                "guards", src))
    return out


def _iso_claim(d, path):
    """A `coreglass/iso-claim/v1` speedup-claim record: baseline and candidate
    arms with token counts and optional wall times. The Iso-Time vs Iso-Token
    guard (Workbook #75) fails an equal-token comparison that carries no
    wall-clock throughput parity evidence."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "iso-claim", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    ok, reasons = guards.iso_token_guard(d)
    out["meta"]["iso_guard_ok"] = ok
    out["flags"] += [f"iso guard: {r}" for r in reasons]
    claimed = d.get("speedup", d.get("claim"))
    if isinstance(claimed, (int, float)) and not isinstance(claimed, bool):
        out["attribution"].append(_att("host", "claimed speedup", claimed, "x", src,
                                       prov="measured"))
    for name, arm in (("baseline", d.get("baseline")), ("candidate", d.get("candidate"))):
        if isinstance(arm, dict):
            wall = arm.get("wall_s") if isinstance(arm.get("wall_s"), (int, float)) \
                and not isinstance(arm.get("wall_s"), bool) else None
            if wall is None and isinstance(arm.get("wall_ms"), (int, float)) \
                    and not isinstance(arm.get("wall_ms"), bool):
                wall = arm["wall_ms"] / 1000.0
            if isinstance(arm.get("tokens"), (int, float)) \
                    and not isinstance(arm.get("tokens"), bool) and wall:
                out["attribution"].append(_att(
                    "host", f"{name} wall-clock throughput",
                    round(arm["tokens"] / wall, 2), "tok/s", src))
    return out


def _quant_manifest(d, path):
    """`coreglass guard quant-manifest --emit` (schema "coreglass/quant-manifest/v1"):
    a selective-quantization manifest — per-tensor dtype rows for a model or
    drafter. Workbook #76's guard fails closed: FP8/INT4 on a conv projection,
    candidate selector or norm tensor is a violation, and a protected tensor
    with no recorded dtype is unverified."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "quant-manifest", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    entries = guards.quant_manifest_entries(d)
    protected = [n for n, _t in entries
                 if any(p in n.lower() for p in guards.PROTECTED_NAME_PATTERNS)]
    ok, violations = guards.quant_manifest_guard(d)
    out["meta"]["entries"] = len(entries)
    out["meta"]["protected_entries"] = len(protected)
    out["meta"]["guard_ok"] = ok
    out["flags"] += [f"quant manifest: {v}" for v in violations]
    out["attribution"].append(_att("host", "manifest tensors", len(entries),
                                   "tensors", src))
    out["attribution"].append(_att("host", "protected tensors (conv/selector/norm)",
                                   len(protected), "tensors", src,
                                   note=", ".join(protected[:8]) or None))
    return out


def _ptx_gate_report(d, path):
    """`coreglass guard ptx --emit` (schema "coreglass/ptx-gate-report/v1"):
    the Workbook #88 TensorLean static bug-pattern gate over CUDA/PTX
    source — findings carry rule names from the three classes (int32
    index wrap near 2^31, async-proxy sync hazards, unaligned scale and
    empty-KV boundaries). The gate is fail-closed at merge time; here the
    findings surface as flags so a capture can carry them next to
    runtime counters."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "ptx-gate-report", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    records = [f for f in d.get("findings") or [] if isinstance(f, dict)]
    rules = {}
    for f in records:
        rules[f.get("rule", "?")] = rules.get(f.get("rule", "?"), 0) + 1
        out["flags"].append(
            f"{f.get('file', '?')}:{f.get('line', '?')} {f.get('rule', '?')}: "
            f"{f.get('detail', '')}")
    files = d.get("files") or []
    out["meta"]["files_scanned"] = len(files)
    out["meta"]["gate_ok"] = bool(d.get("ok"))
    out["attribution"].append(_att("host", "files scanned", len(files),
                                   "files", src))
    out["attribution"].append(_att("host", "gate findings", len(records),
                                   "findings", src,
                                   note=", ".join(f"{r}×{n}" for r, n in
                                                  sorted(rules.items())) or None))
    return out


def _looped_moe(d, path):
    """Compute routing metrics from captured selections, not saved summaries."""
    rows = looped_moe.profile(d)
    src = _src(path)
    # Even for measured input IDs, the ratios and entropies are derived.
    source = d.get("prov")
    prov = source if source in ("demo", "replay") else "modeled"
    metrics = (
        ("unique_experts", "U_R", "experts/token", "mean distinct experts through R"),
        ("amplification", "U_R / k", "x", "mean distinct experts through R / k"),
        ("active_neurons", "active neurons", "neurons", "distinct routed experts with ≥1 dispatch"),
        ("k_token_union_sparsity", "k-token union sparsity", "share",
         "1 − mean |∪ top-k| / num_experts over non-overlapping k-token groups"),
        ("jaccard", "Jaccard", "ratio", "mean token intersection / union of loops R-1 and R"),
        ("h_route_bits", "H_route", "bits", "mean token entropy of full router probabilities"),
        ("selection_entropy_bits", "selection entropy", "bits", "entropy of top-k dispatch frequencies"),
    )
    attribution, flags = [], []
    model = d.get("model", "MoE")
    for row in rows:
        label = f"{model} layer {row['layer']} loop {row['loop']}"
        context = f"{row['tokens']} tokens, k={d['k']} of {d['num_experts']}"
        if source:
            context += f", {source} input"
        for key, name, unit, rule in metrics:
            if row[key] is not None:
                attribution.append(_att("moe", f"{label} {name}", row[key], unit, src,
                                        prov=prov, note=f"{rule}; {context}"))
        if row["h_route_bits"] is None:
            flags.append(f"{label}: H_route not captured (no router_probs)")
    return {"tool": "coreglass", "kind": "looped-moe", "meta": {"model": d.get("model")},
            "attribution": attribution, "headroom": [], "flags": flags}


def _roofline_report(d, path):
    # Recompute from the saved inputs. A stale or edited floor must not decide a CI gate.
    r = roofline.calculate(d["profile"], d["flops"], d["bytes"], stages=d.get("stages"),
                           measured_ms=d.get("measured_ms"))
    name = r["profile"]["name"]
    note = f"{name}: {r['bound']} limit, {r['ceiling_tflops']:.6g} TFLOP/s modeled ceiling"
    src = _src(path)
    out = {"tool": "coreglass", "kind": "roofline", "meta": {"chip": name}, "flags": [], "headroom": [],
           "attribution": [_att("gpu", "roofline latency floor", r["floor_ms"], "ms", src, prov="modeled", note=note)]}
    if "measured_ms" in r:
        out["headroom"].append(_head(f"{name} workloads/s", 1000 / r["measured_ms"], 1000 / r["floor_ms"],
                                     "workloads/s", src, prov="modeled", note=note))
        if r["measured_ms"] < r["floor_ms"]:
            out["flags"].append(f"{name}: observed latency beats the modeled floor; check counts and calibration")
    return out


def _gate_report(d, path):
    """`coreglass gate CASE.json --emit` (schema "coreglass/gate/v1"): the
    Workbook #142 pre-bench verifier verdict — five offline checks (static
    LOCAL:0/spill + SMEM ceiling, <=1 ULP accuracy, bitwise determinism,
    top-k logprob forward-KL vs BF16, c=1 vs c=N batch invariance). Each
    check's ok/detail surfaces as a flag; pass/fail lands in meta."""
    src = _src(path)
    checks = d.get("checks") or {}
    out = {"tool": "coreglass", "kind": "gate-report", "attribution": [],
           "headroom": [], "flags": [], "meta": {"case": d.get("name"),
                                                "gate_ok": bool(d.get("ok"))}}
    failed = 0
    for name in gate.CHECKS:
        c = checks.get(name)
        if not isinstance(c, dict):
            continue
        detail = str(c.get("detail") or "")
        if not c.get("ok"):
            failed += 1
            out["flags"].append(f"gate {name}: FAIL — {detail}")
        for v in c.get("violations") or []:
            out["flags"].append(f"gate {name}: {v}")
        metric = c.get("max_ulp", c.get("max_kl"))
        out["attribution"].append(_att(
            "gpu", f"gate {name}", metric if isinstance(metric, (int, float)) else int(c.get("ok")),
            "ulp" if "max_ulp" in c else ("nats" if "kl" in name or "max_kl" in c else "ok"), src,
            note=detail or None))
    out["meta"]["checks_failed"] = failed
    out["meta"]["checks_run"] = len(checks)
    return out


def _locate_report(d, path):
    if not isinstance(d.get("ok"), bool) or d["ok"] != (d["first_index"] is None):
        raise ValueError("inconsistent locate-error verdict")
    note = locate_error.describe(d)
    return {"tool": "coreglass", "kind": "locate-error", "meta": {"first_index": d["first_index"]},
            "flags": [] if d["ok"] else [note], "headroom": [],
            "attribution": [_att("gpu", "numerical divergence", int(not d["ok"]), "findings", _src(path),
                                 prov="modeled", note=note)]}


# split-K autotune forensics (clean-room). A memset-class kernel immediately
# before a split_k>1 GEMM in launch order is the injection signature: the
# autotuner zeroes the partial-sum workspace right before the split-K GEMM
# writes into it. When every TP rank shows the pattern the choice is
# unanimous (TP-consensus); partial coverage means the ranks' autotuners
# diverged — a stronger smell, since it also breaks rank symmetry.
_MEMSET_NAME = re.compile(r"memset", re.IGNORECASE)
_SPLITK_NAME = re.compile(r"split[_-]?k", re.IGNORECASE)
_GEMM_NAME = re.compile(r"gemm|matmul|nvjet|cutlass|wmma|sgemm|hgemm|dgemm", re.IGNORECASE)


def _is_memset_launch(k):
    name = str(k.get("name") or k.get("kernel") or "")
    kind = str(k.get("kind") or k.get("type") or "").lower()
    return kind == "memset" or _MEMSET_NAME.search(name) is not None


def _gemm_split_k(k):
    """The split_k factor of a GEMM-class launch (0 = not a split-K GEMM).

    An explicit ``split_k``/``splitK`` field wins. Without it, a `splitK`
    token inside a GEMM-class kernel name means the autotuner picked a
    split-K config — a split_k=1 build would carry the plain kernel name.
    """
    name = str(k.get("name") or k.get("kernel") or "")
    kind = str(k.get("kind") or k.get("type") or "").lower()
    if kind != "gemm" and not _GEMM_NAME.search(name):
        return 0
    v = k.get("split_k", k.get("splitK"))
    if isinstance(v, bool):
        v = None
    if isinstance(v, (int, float)):
        return int(v) if v > 1 else 0
    return 2 if _SPLITK_NAME.search(name) else 0


def splitk_injections(kernels):
    """(index, memset_record, gemm_record) for each memset->split_k>1 pair in
    launch order. Exported for tests and the receipt parser."""
    kern = _dicts(kernels)
    return [(i, kern[i - 1], kern[i]) for i in range(1, len(kern))
            if _is_memset_launch(kern[i - 1]) and _gemm_split_k(kern[i]) > 1]


def _splitk_trace(d, path):
    """`coreglass/splitk-trace/v1`: ordered per-rank kernel-launch records.

    {"ranks": [{"rank": 0, "kernels": [{"name", "kind"?, "split_k"?}..]}..]}
    or a single-rank {"kernels": [...]} shorthand. Detects the autotune
    signature "memset immediately before a split_k>1 GEMM" per rank and
    reports TP-consensus (all ranks injected) vs divergent coverage.
    """
    src = _src(path)
    out = {"tool": "coreglass", "kind": "splitk-trace", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    ranks = _dicts(d.get("ranks"))
    if not ranks and isinstance(d.get("kernels"), list):
        ranks = [{"rank": d.get("rank", 0), "kernels": d["kernels"]}]
    kernel_n = 0
    injected = 0
    total = 0
    names = []
    for pos, r in enumerate(ranks):
        hits = splitk_injections(r.get("kernels"))
        kern = _dicts(r.get("kernels"))
        kernel_n += len(kern)
        rank = r.get("rank", pos)
        if hits:
            injected += 1
            total += len(hits)
            _, memset_k, gemm_k = hits[0]
            names.append(f"rank {rank}: {memset_k.get('name') or memset_k.get('kernel')} -> "
                         f"{gemm_k.get('name') or gemm_k.get('kernel')} "
                         f"(split_k={_gemm_split_k(gemm_k)})")
        out["attribution"].append(_att(
            "gpu", f"rank {rank} split_k memset injections", len(hits), "pairs", src,
            note=f"{len(kern)} launches scanned"))
    n_ranks = len(ranks)
    out["meta"]["ranks"] = n_ranks
    out["meta"]["kernels_scanned"] = kernel_n
    out["meta"]["injected_ranks"] = injected
    out["attribution"].append(_att(
        "gpu", "split_k memset injections", total, "pairs", src,
        note="; ".join(names[:8]) or None))
    if n_ranks:
        share = injected / n_ranks
        out["attribution"].append(_att(
            "gpu", "TP ranks with split_k injection", injected, "ranks", src,
            share=round(share, 4), note=f"{injected} of {n_ranks}"))
        if injected == n_ranks:
            out["flags"].append(
                f"TP-consensus split-K memset injection on all {n_ranks} ranks "
                f"({total} pair(s)): the autotuner zero-fills a partial-sum workspace "
                "before every split_k>1 GEMM — one extra kernel plus workspace "
                "traffic per affected GEMM")
        elif injected:
            out["flags"].append(
                f"divergent split-K memset injection on {injected}/{n_ranks} TP ranks "
                f"({total} pair(s)): the ranks' autotuners picked different configs — "
                "expect skewed step times, not just the memset cost")
    return out


def _detect_json(d):
    if not isinstance(d, dict):
        return None
    schema = d.get("schema")
    if schema == "cuda-xray-analyze/1":
        return "cuda-analyze"
    if schema in ("cuda-xray-dossier/1",):
        return "cuda-dossier"
    if schema == "cuda-xray-world-model/1":
        return "cuda-world"
    if "cost_estimate" in d and "air_profile" in d:
        return "metal-analyze"
    if "memory_probe" in d and "static_discovery" in d:
        return "cpu-xray"
    if "steady" in d and "top_kernels_by_gpu_ms" in d:
        return "omarchy-census"
    if schema == "cuda-xray-app-wall-receipt/1":
        return "cuda-wall"
    if schema == "cuda-xray-profile/1":
        return "cuda-profile"
    if schema == "cuda-xray-trace-analysis/1":
        return "cuda-trace"
    if schema == "mil-hwxc.h13-linux-benchmark.v1":
        return "hwxc-benchmark"
    if schema == "mil-hwxc.h13-linux-plan.v1":
        return "hwxc-plan"
    if isinstance(schema, str) and _ANEC_SCHEMA.match(schema):
        return "anec-package"
    if schema == "vulkan-trace/1":
        return "vulkan-trace"
    if schema == "vulkan-compile-stats/1":
        return "vulkan-compile"
    if schema == "omarchy-ane.parakeet-encoder-islands.v1":
        return "ane-islands"
    if schema == "coreglass/hawkeye-check/v1":
        return "hawkeye-check"
    if schema == "cuda-xray-llmprobe/1":
        return "cuda-llmprobe"
    if schema == "cuda-xray-pick/3":
        return "cuda-pick"
    if schema == "cuda-xray-pick-cache/3":
        return "cuda-pick-cache"
    if schema == "cuda-xray-diff-receipt/3":
        return "cuda-diff-receipt"
    if schema == "cuda-xray-verify-sync/1":
        return "cuda-verify-sync"
    if schema == "cuda-xray-dev-check/1":
        return "cuda-dev-check"
    if schema == "cuda-xray-tile-ir/1":
        return "cuda-tile-ir"
    if schema == "cuda-xray-safe-kernel/1":
        return "cuda-safe-kernel"
    if d.get("schema_version") == "metal_xray.dispatch_profile.v1":
        return "metal-dispatch-profile"
    if schema == "coreglass/odr-elfmap/1":
        return "odr-elfmap"
    if schema == "coreglass/spill-cliff/1":
        return "spill-cliff"
    if schema == "coreglass/cp-kv/1":
        return "cp-kv"
    if schema == "coreglass/bw/1":
        return "bw"
    if schema == "coreglass/twincore-parity/1":
        return "twincore-parity"
    if schema == "coreglass/cuverflo-scan/1":
        return "cuverflo-scan"
    if schema == "coreglass/dally-tax/1":
        return "dally-tax"
    if schema == "coreglass/coda-dma/1":
        return "coda-dma"
    if schema == "coreglass/coda-smcopy/1":
        return "coda-smcopy"
    if schema == "coreglass/torch-compile-report/v1":
        return "torch-compile-report"
    if schema == "coreglass/iso-claim/v1":
        return "iso-claim"
    if schema == "coreglass/quant-manifest/v1":
        return "quant-manifest"
    if schema == "coreglass/ptx-gate-report/v1":
        return "ptx-gate-report"
    if schema == "coreglass/splitk-trace/v1":
        return "splitk-trace"
    if schema == looped_moe.SCHEMA:
        return "looped-moe"
    if schema == roofline.SCHEMA:
        return "roofline"
    if schema == locate_error.SCHEMA:
        return "locate-error"
    if schema == gate.SCHEMA:
        return "gate-report"
    if d.get("kind") == "shader_profile":
        return "metal-shader-profile"
    if d.get("kind") == "stream_xray":
        return "metal-stream-xray"
    # a kind-less shader profile: total_seconds + matched_rows + kernels with sampled "seconds"
    if ("total_seconds" in d and "matched_rows" in d
            and isinstance(d.get("kernels"), list)
            and any(isinstance(k, dict) and isinstance(k.get("seconds"), (int, float))
                    and "samples" in k for k in d["kernels"])):
        return "metal-shader-profile"
    return None


def _cuda_wall(d, path):
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "app-wall-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    # wall receipt: verified app wall time; emit as attribution vs any gpu span when present
    wall_ms = d.get("wall_ms") or d.get("app_wall_ms")
    if wall_ms:
        out["attribution"].append(_att("host", "verified app wall", wall_ms, "ms", src))
    for k in ("gpu_busy_ms", "gpu_span_ms", "kernel_ms"):
        if isinstance(d.get(k), (int, float)):
            out["attribution"].append(_att("gpu", k, d[k], "ms", src))
    return out


def parse(path):
    """Parse one receipt file into a normalized xray record, or None if unrecognized."""
    path = Path(path)
    text = path.read_text(errors="replace")
    stripped = text.lstrip()
    if stripped.startswith(("{", "[", "#")):
        try:
            d = json.loads(text)
        except json.JSONDecodeError:
            d = None
        if isinstance(d, dict) and isinstance(d.get("traceEvents"), list):
            return _chrome_trace(d["traceEvents"], path)
        if isinstance(d, dict):
            kind = _detect_json(d)
            if kind:
                fn = {"cuda-analyze": _cuda_analyze, "cuda-dossier": _cuda_dossier,
                      "cuda-verify-sync": _cuda_verify_sync, "cuda-dev-check": _cuda_dev_check,
                      "cuda-world": _cuda_world, "cuda-wall": _cuda_wall,
                      "cuda-profile": _cuda_profile, "cuda-trace": _cuda_trace,
                      "hwxc-benchmark": _hwxc_benchmark, "hwxc-plan": _hwxc_plan,
                      "anec-package": _anec_package,
                      "metal-analyze": _metal_analyze, "cpu-xray": _cpu_xray,
                      "omarchy-census": _omarchy_census,
                      "vulkan-trace": _vulkan_trace, "vulkan-compile": _vulkan_compile,
                      "ane-islands": _ane_islands,
                      "hawkeye-check": _hawkeye_check,
                      "cuda-llmprobe": _cuda_llmprobe, "cuda-pick": _cuda_pick,
                      "cuda-pick-cache": _cuda_pick_cache,
                      "cuda-diff-receipt": _cuda_diff_receipt,
                      "cuda-tile-ir": _cuda_tile_ir,
                      "cuda-safe-kernel": _cuda_safe_kernel,
                      "metal-shader-profile": _metal_shader_profile,
                      "metal-stream-xray": _metal_stream_xray,
                      "metal-dispatch-profile": _metal_dispatch_profile,
                      "odr-elfmap": _odr_elfmap, "spill-cliff": _spill_cliff,
                      "cp-kv": _cp_kv, "bw": _bw_profile,
                      "twincore-parity": _twincore_parity,
                      "cuverflo-scan": _cuverflo_scan,
                      "coda-dma": _coda_dma, "coda-smcopy": _coda_smcopy,
                      "dally-tax": _dally_tax_receipt,
                      "torch-compile-report": _torch_compile_report,
                      "iso-claim": _iso_claim,
                      "quant-manifest": _quant_manifest,
                      "ptx-gate-report": _ptx_gate_report,
                      "splitk-trace": _splitk_trace,
                      "looped-moe": _looped_moe,
                      "roofline": _roofline_report,
                      "locate-error": _locate_report,
                      "gate-report": _gate_report}[kind]
                return fn(d, path)
        if isinstance(d, list):
            return _chrome_trace(d, path) if any(isinstance(e, dict) and "ph" in e for e in d) else None
        if d is None:  # not one JSON value: a JSON-lines trace
            records, bad = _jsonl(text)
            if records and records[0].get("k") == "meta" and ("period_ns" in records[0] or "valid_bits" in records[0]):
                return _mlx_gpu_profile(records, bad, path)
            if any("lane" in r and "ts_ns" in r and "event" in r for r in records[:50]):
                return _sushi_timeline(records, bad, path)
            if any("counter-value" in r and "event" in r for r in records[:50]):
                return _perf_stat(_perf_json_rows(records), path)
    perf = _perf_stat_text(text, path)
    if perf:
        return perf
    onedisp = _onedisp_text(text, path)
    if onedisp:
        return onedisp
    ane = _ane_text(text, path)
    if ane:
        return ane
    cuda = _cuda_ptxas_sass_text(text, path)
    if cuda:
        return cuda
    pprof = _cpuxray_pprof_text(text, path)
    if pprof:
        return pprof
    ring = _ring_timeline(text, path)
    if ring:
        return ring
    stats = _engine_stats(text, path)
    if stats:
        return stats
    lines = text.split()
    if len(lines) > 1 and all(ln.isdigit() for ln in lines):
        return _ane_raw([int(ln) for ln in lines], path)
    calls = _ane_calls(text, path)
    if calls:
        return calls
    anatomy = _hk_anatomy(text, path)
    if anatomy:
        return anatomy
    rows = parse_shaderdb_text(text, path)
    if rows:
        return _shaderdb(path, rows)
    return None


def ingest(paths):
    """Parse every receipt; returns the xray report dict."""
    records, skipped = [], []
    for p in paths:
        try:
            rec = parse(p)
        except Exception as exc:  # noqa: BLE001 — one bad receipt never sinks the report
            skipped.append({"src": str(p), "error": f"parser failed: {exc}"})
            continue
        if rec is None:
            skipped.append({"src": str(p), "error": "unrecognized receipt format"})
        else:
            records.append(rec)
    return build_report(records, skipped)


def build_report(records, skipped):
    attribution, headroom, flags, sources = [], [], [], []
    tools, timeline, compiled = [], [], []
    for rec in records:
        tool_kind = f"{rec['tool']}:{rec['kind']}"
        tools.append(tool_kind)
        for row in rec["attribution"]:
            row.setdefault("prov", "measured")
            row.setdefault("tool", tool_kind)          # v2 value, unchanged
            row.setdefault("tool_name", rec["tool"])   # bare name, for grouping
            row.setdefault("tool_kind", tool_kind)     # flavor key, for filtering
            attribution.append(row)
        for row in rec["headroom"]:
            row.setdefault("tool", tool_kind)
            row.setdefault("tool_name", rec["tool"])
            row.setdefault("tool_kind", tool_kind)
        headroom.extend(rec["headroom"])
        timeline.extend({"tool": rec["tool"], "tool_name": rec["tool"],
                         "tool_kind": tool_kind, **row}
                        for row in rec.get("timeline", []))
        compiled.extend({"tool": rec["tool"], "tool_name": rec["tool"],
                         "tool_kind": tool_kind, **row}
                        for row in rec.get("compile", []))
        flags.extend(f"[{rec['kind']}] {f}" for f in rec["flags"])
        srcs = {r["src"] for key in ("attribution", "headroom", "timeline", "compile") for r in rec.get(key, [])}
        sources.extend(sorted(srcs))
    # de-dup flags preserving order
    seen, flags_u = set(), []
    for f in flags:
        if f not in seen:
            seen.add(f)
            flags_u.append(f)
    # Anti-fabrication evidence envelope (knife port, Joshua #14477):
    # observations are raw receipt facts, inferences are the modeled rows,
    # unknowns are what parsers saw but cannot interpret (unmodeled
    # GPU/ANE opcodes print verbatim), limitations name truncation and
    # analysis-not-run boundaries.
    observations, inferences, unknowns, limitations = [], [], [], []
    for rec in records:
        ev = rec.get("evidence") or {}
        observations.extend(ev.get("observations", []))
        unknowns.extend(ev.get("unknowns", []))
        limitations.extend(ev.get("limitations", []))
    for row in attribution + headroom + compiled:
        if row.get("prov") == "modeled":
            inferences.append({"tool": row.get("tool"), "label": row.get("label"),
                               "value": row.get("value"), "unit": row.get("unit")})
    if len(inferences) > 64:
        limitations.append(f"inference list truncated: {len(inferences) - 64} "
                           "modeled rows not listed")
        inferences = inferences[:64]
    for s in skipped:
        limitations.append(f"{s['src']}: {s['error']}")
    evidence = {"observations": observations, "inferences": inferences,
                "unknowns": unknowns, "limitations": limitations}
    return {"schema": REPORT_SCHEMA, "tools": tools, "sources": sorted(set(sources)),
            "attribution": attribution, "headroom": headroom, "timeline": timeline, "compile": compiled,
            "flags": flags_u, "skipped": skipped, "evidence": evidence}


SUMMARY_SCHEMA = "coreglass/xray-summary/v1"


def summarize(report, top=10):
    """The ranked bottleneck view of an xray report (`coreglass/xray-summary/v1`):
    top attribution shares, largest headroom factors, busiest device tracks, and
    the caveats. `top` bounds each ranked list; rows without a share or factor
    sort last so measured rankings stay honest."""
    top = 10 if top is None else max(int(top), 1)

    def _num(v):
        return v if isinstance(v, (int, float)) else None

    bottlenecks = []
    for a in sorted(report["attribution"],
                    key=lambda r: (-(r["share"] if _num(r.get("share")) is not None else -1.0),
                                   str(r.get("label"))))[:top]:
        bottlenecks.append({"component": a.get("component"), "label": a.get("label"),
                            "share": a.get("share"), "value": a.get("value"), "unit": a.get("unit"),
                            "prov": a.get("prov"), "tool": a.get("tool"),
                            "tool_name": a.get("tool_name"),
                            "tool_kind": a.get("tool_kind"), "src": a.get("src"),
                            "note": a.get("note")})
    headroom = []
    for h in sorted((h for h in report["headroom"] if _num(h.get("factor")) is not None),
                    key=lambda h: -h["factor"])[:top]:
        headroom.append({"label": h.get("label"), "factor": h.get("factor"),
                         "headroom_pct": h.get("headroom_pct"), "value": h.get("value"),
                         "ceiling": h.get("ceiling"), "unit": h.get("unit"), "prov": h.get("prov"),
                         "tool": h.get("tool"), "tool_name": h.get("tool_name"),
                         "tool_kind": h.get("tool_kind"),
                         "src": h.get("src"), "note": h.get("note")})
    tracks = []
    for t in sorted((t for t in report["timeline"] if _num(t.get("busy_pct")) is not None),
                    key=lambda t: -t["busy_pct"])[:top]:
        tracks.append({"track": t.get("track"), "label": t.get("label"), "spans": t.get("spans"),
                       "busy_pct": t.get("busy_pct"), "busy_ms": t.get("busy_ms"),
                       "wall_ms": t.get("wall_ms"), "median_us": t.get("median_us"),
                       "p99_us": t.get("p99_us"), "tool": t.get("tool"),
                       "tool_name": t.get("tool_name"),
                       "tool_kind": t.get("tool_kind"), "src": t.get("src")})
    return {"schema": SUMMARY_SCHEMA, "tools": report["tools"], "sources": report["sources"],
            "counts": {"receipts": len(report["tools"]), "attribution": len(report["attribution"]),
                       "headroom": len(report["headroom"]), "timeline": len(report["timeline"]),
                       "compile": len(report["compile"]), "skipped": len(report["skipped"])},
            "bottlenecks": [{"rank": i + 1, **b} for i, b in enumerate(bottlenecks)],
            "headroom": [{"rank": i + 1, **h} for i, h in enumerate(headroom)],
            "tracks": [{"rank": i + 1, **t} for i, t in enumerate(tracks)],
            "caveats": report["flags"], "skipped": report["skipped"]}


DIFF_SCHEMA = "coreglass/xray-diff/v1"


def load_report(path):
    """One receipt, or a previously written xray-report/v2 JSON, -> a report
    dict; anything else goes through the normal ingest path."""
    p = Path(path)
    try:
        d = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        d = None
    if isinstance(d, dict) and d.get("schema") == REPORT_SCHEMA:
        return d
    return ingest([p])

# Time-ish units where an increase is a regression; rate units where an
# increase is an improvement. Anything else gets the neutral "changed".
_TIME_DIFF_UNITS = {"ns", "us", "ms", "s", "gpu-ms", "cpu-ms",
                    "ms/call", "us/call", "ns/call", "ms/token", "us/token"}


def _is_time_unit(unit):
    u = str(unit or "").lower()
    return u in _TIME_DIFF_UNITS or u.endswith("-ms") or u.startswith(("ms/", "us/", "ns/", "s/"))


def _is_rate_unit(unit):
    u = str(unit or "").lower()
    return u.endswith("/s") or u in {"tok/s", "gb/s", "mb/s", "gflops", "tops"}


def _diff_direction(unit, delta, monotonic=False):
    if monotonic:
        # A since-boot counter only grows, so "up" is not a regression; the
        # delta is informational (see _att monotonic).
        return "changed"
    if _is_time_unit(unit):
        return "regression" if delta > 0 else "improvement"
    if _is_rate_unit(unit):
        return "improvement" if delta > 0 else "regression"
    return "changed"


def _diff_key(row):
    return (str(row.get("component")), str(row.get("label")),
            str(row.get("tool_kind") or row.get("tool")))


def _diff_row(row, prefix):
    return {"component": row.get("component"), "label": row.get("label"),
            "tool": row.get("tool"), "tool_name": row.get("tool_name"),
            "tool_kind": row.get("tool_kind"),
            "unit": row.get("unit"),
            prefix: row.get("value"), "share": row.get("share"),
            "src": row.get("src"), "prov": row.get("prov"), "note": row.get("note"),
            "monotonic": row.get("monotonic")}


def _diff_fold(rows):
    """One row per match key: repeated (component, label, tool) rows sum their
    values and shares so the ranked delta agrees with the per-unit totals."""
    if len(rows) == 1:
        return rows[0]
    row = dict(rows[0])
    vals = [r.get("value") for r in rows]
    row["value"] = sum(vals) if all(isinstance(v, (int, float)) for v in vals) else None
    shares = [r.get("share") for r in rows]
    row["share"] = sum(shares) if all(isinstance(s, (int, float)) for s in shares) else None
    note = row.get("note")
    row["note"] = (note + "; " if note else "") + f"{len(rows)} same-key rows summed"
    return row


def diff(before, after, top=10):
    """Before/after view of two xray reports (`coreglass/xray-diff/v1`): matched
    attribution rows ranked by absolute value delta with a direction tag
    (regression for time going up, improvement for rates going up), rows only
    in `after` as `new`, rows only in `before` as `removed`, and per-unit value
    totals. Rows whose value did not move count under `unchanged` and stay out
    of the ranked list; `top` bounds each emitted list."""
    top = 10 if top is None else max(int(top), 1)

    def _num(v):
        return v if isinstance(v, (int, float)) else None

    bmap, amap = {}, {}
    for r in before.get("attribution", []):
        bmap.setdefault(_diff_key(r), []).append(r)
    for r in after.get("attribution", []):
        amap.setdefault(_diff_key(r), []).append(r)
    bmap = {k: _diff_fold(v) for k, v in bmap.items()}
    amap = {k: _diff_fold(v) for k, v in amap.items()}

    deltas, new_rows, removed, unchanged = [], [], [], 0
    for key, b in bmap.items():
        a = amap.get(key)
        if a is None:
            removed.append(_diff_row(b, "before"))
            continue
        bv, av = _num(b.get("value")), _num(a.get("value"))
        if bv is None or av is None or av - bv == 0:
            unchanged += 1
            continue
        row = {"component": a.get("component"), "label": a.get("label"),
               "tool": a.get("tool"), "tool_name": a.get("tool_name") or b.get("tool_name"),
               "tool_kind": a.get("tool_kind") or b.get("tool_kind"),
               "unit": a.get("unit") or b.get("unit"),
               "before": bv, "after": av, "delta": round(av - bv, 6),
               "delta_pct": round(100.0 * (av - bv) / bv, 2) if bv else None,
               "direction": _diff_direction(a.get("unit") or b.get("unit"), av - bv,
                                           bool(a.get("monotonic"))),
               "src_before": b.get("src"), "src_after": a.get("src"),
               "prov": a.get("prov") or b.get("prov"), "note": a.get("note") or b.get("note")}
        bs, a_s = _num(b.get("share")), _num(a.get("share"))
        if bs is not None and a_s is not None:
            row["share_before"], row["share_after"] = bs, a_s
            row["share_delta"] = round(a_s - bs, 6)
        deltas.append(row)
    for key, a in amap.items():
        if key not in bmap:
            new_rows.append(_diff_row(a, "after"))
    deltas.sort(key=lambda r: (-abs(r["delta"]), str(r.get("label"))))

    totals = {}
    for unit in {r.get("unit") for r in before.get("attribution", [])} | \
                {r.get("unit") for r in after.get("attribution", [])}:
        bt = sum(_num(r.get("value")) or 0 for r in before.get("attribution", []) if r.get("unit") == unit)
        at = sum(_num(r.get("value")) or 0 for r in after.get("attribution", []) if r.get("unit") == unit)
        totals[str(unit)] = {"before": round(bt, 6), "after": round(at, 6),
                             "delta": round(at - bt, 6)}

    # The gate verdict is computed over the FULL row sets, before --top
    # truncates the emitted lists: a regression must trip the gate even when
    # it does not rank into the top N printed rows.
    worst = _gate_worst(deltas)
    return {"schema": DIFF_SCHEMA,
            "before": {"tools": before.get("tools", []), "sources": before.get("sources", []),
                       "skipped": before.get("skipped", [])},
            "after": {"tools": after.get("tools", []), "sources": after.get("sources", []),
                      "skipped": after.get("skipped", [])},
            "counts": {"matched": len([k for k in bmap if k in amap]),
                       "changed": len(deltas), "unchanged": unchanged,
                       "new": len(new_rows), "removed": len(removed)},
            "gate_worst": None if worst is None else
            {"pct_over_before": worst[0],
             "row": {k: v for k, v in worst[1].items() if k != "rank"}},
            "deltas": [{"rank": i + 1, **d} for i, d in enumerate(deltas[:top])],
            "new": [{"rank": i + 1, **r} for i, r in enumerate(new_rows[:top])],
            "removed": [{"rank": i + 1, **r} for i, r in enumerate(removed[:top])],
            "value_totals": totals}


def _gate_worst(deltas):
    """The worst regression over ALL matched deltas (untruncated by --top), as
    (percent_over_before, row) or None when nothing trips.

    A `regression` delta (time up, or rate down) counts by the adverse move as
    a percent of its baseline; 0 -> nonzero is infinite. `changed` and
    `improvement` rows, non-numeric values, and `new`/`removed` rows never
    trip the gate: a new or removed row has no matched baseline to measure a
    percent against, and kernel renames would read as infinite regressions
    (new/removed pairs are listed in the diff for review instead)."""
    candidates = []
    for r in deltas:
        if r.get("direction") != "regression":
            continue
        b, a = r.get("before"), r.get("after")
        if not isinstance(b, (int, float)) or not isinstance(a, (int, float)):
            continue
        pct = float("inf") if b == 0 else 100.0 * abs(a - b) / abs(b)
        candidates.append((pct, r))
    return max(candidates, key=lambda c: c[0], default=None)


def diff_gate(d):
    """The worst regression in a --diff report, as (percent_over_before, row).

    Evaluated over every row of the diff (`_gate_worst`), independent of the
    `--top` bound that truncates the emitted lists. None means pass."""
    g = d.get("gate_worst")
    return None if g is None else (g["pct_over_before"], g["row"])


def diff_markdown(d, title="xray diff"):
    """The before/after diff as a markdown table: ranked value deltas with
    their direction tag, then the new and removed rows and the per-unit totals."""
    lines = [f"# {title}", ""]
    tools_b = ", ".join(d["before"].get("tools") or []) or "?"
    tools_a = ", ".join(d["after"].get("tools") or []) or "?"
    lines.append(f"before: {tools_b}  |  after: {tools_a}")
    lines.append("")
    lines.append("| delta | direction | unit | component | label | before | after | share delta |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in d.get("deltas", []):
        share = r.get("share_delta")
        lines.append("| {delta} | {direction} | {unit} | {component} | {label} | {before} | {after} | {share} |"
                     .format(delta=_fmt(r.get("delta"), r.get("unit")), direction=r.get("direction", ""),
                             unit=r.get("unit") or "", component=r.get("component") or "",
                             label=_cell(r.get("label")), before=r.get("before"), after=r.get("after"),
                             share=f"{share:+.4f}" if isinstance(share, (int, float)) else "–"))
    if not d.get("deltas"):
        lines.append("| – | – | – | – | no matched rows moved | – | – | – |")
    for key, heading in (("new", "New in after"), ("removed", "Removed from after")):
        rows = d.get(key) or []
        if not rows:
            continue
        lines += ["", f"## {heading}", "", "| label | unit | value |", "|---|---|---|"]
        for r in rows:
            lines.append("| {label} | {unit} | {value} |".format(
                label=_cell(r.get("label")), unit=r.get("unit") or "", value=r.get("after", r.get("before"))))
    if d.get("value_totals"):
        lines += ["", "## Value totals", "", "| unit | before | after | delta |", "|---|---|---|---|"]
        for unit, t in sorted(d["value_totals"].items()):
            lines.append(f"| {unit} | {t['before']} | {t['after']} | {t['delta']} |")
    c = d.get("counts") or {}
    lines += ["", f"counts: {c.get('matched', 0)} matched, {c.get('changed', 0)} changed, "
                  f"{c.get('unchanged', 0)} unchanged, {c.get('new', 0)} new, {c.get('removed', 0)} removed"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fmt(v, unit):
    if v is None:
        return "–"
    if isinstance(v, float):
        v = round(v, 3)
    return f"{v} {unit}".strip()


def _cell(v):
    return str(v).replace("|", "\\|") if v is not None else ""


def markdown(report, title="xray"):
    lines = [f"# Coreglass x-ray: {title}", ""]
    if report["tools"]:
        lines.append("Tools: " + ", ".join(report["tools"]))
        lines.append("")
    if report["flags"]:
        lines.append("## Compiler pressure / caveats")
        lines += [f"- {f}" for f in report["flags"]]
        lines.append("")
    if report["headroom"]:
        lines.append("## Roofline headroom (largest factor first)")
        lines.append("| factor | achieved | ceiling | headroom | label | prov | src |")
        lines.append("|---|---|---|---|---|---|---|")
        rows = [h for h in report["headroom"] if h.get("factor")]
        for h in sorted(rows, key=lambda h: -(h["factor"] or 0)):
            lines.append(f"| {h['factor']}x | {_fmt(h['value'], h['unit'])} | "
                         f"{_fmt(h['ceiling'], h['unit'])} | {h.get('headroom_pct', '–')}% | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        noceil = [h for h in report["headroom"] if not h.get("ceiling")]
        for h in noceil:
            lines.append(f"| – | {_fmt(h['value'], h['unit'])} | no ceiling | – | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        # ceiling exists but value is 0 (or non-finite factor): show the ceiling honestly
        zerof = [h for h in report["headroom"]
                 if h.get("ceiling") and not h.get("factor")]
        for h in zerof:
            lines.append(f"| – | {_fmt(h['value'], h['unit'])} | "
                         f"{_fmt(h['ceiling'], h['unit'])} | {h.get('headroom_pct', '–')}% | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        lines.append("")
    if report["attribution"]:
        lines.append("## Bottleneck attribution")
        lines.append("| share | value | component | label | note | src |")
        lines.append("|---|---|---|---|---|---|")
        for a in sorted(report["attribution"],
                        key=lambda a: -(a.get("share") if a.get("share") is not None else -1)):
            share = f"{a['share'] * 100:.1f}%" if a.get("share") is not None else "–"
            note = _cell(a.get("note"))
            lines.append(f"| {share} | {_fmt(a['value'], a['unit'])} | {_cell(a['component'])} | "
                         f"{_cell(a['label'])} | {note} | `{a['src']}` |")
        lines.append("")
    if report["timeline"]:
        show = lambda v, unit="": "–" if v is None else f"{v:g}{unit}"
        lines.append("## Timeline")
        lines.append("| track | spans | busy | wall | busy share | median | p99 | tool | src |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for t in report["timeline"]:
            track = t["track"] + (f" · {_cell(t['label'])}" if t.get("label") else "")
            lines.append(f"| {_cell(track)} | {t['spans']} | {show(t['busy_ms'], ' ms')} | "
                         f"{show(t['wall_ms'], ' ms')} | {show(t['busy_pct'], '%')} | {show(t['median_us'], ' us')} | "
                         f"{show(t['p99_us'], ' us')} | {t['tool']} | `{t['src']}` |")
        lines.append("")
    if report["compile"]:
        lines.append("## Compile statistics")
        lines.append("| target | value | label | note | tool | src |")
        lines.append("|---|---|---|---|---|---|")
        for c in report["compile"]:
            lines.append(f"| {c['target']} | {_fmt(c['value'], c['unit'])} | {_cell(c['label'])} | "
                         f"{_cell(c.get('note'))} | {c['tool']} | `{c['src']}` |")
        lines.append("")
    if report["skipped"]:
        lines.append("## Skipped")
        lines += [f"- `{s['src']}`: {s['error']}" for s in report["skipped"]]
        lines.append("")
    lines.append("prov: measured = parsed counter; modeled = derived by a stated rule. "
                 "No stand-in values: a missing ceiling renders as 'no ceiling'.")
    return "\n".join(lines) + "\n"


def to_bundle(report):
    """Emit a coreglass/v1 bundle so `coreglass build` can render xray headroom
    as findings. Attribution rows without a ceiling stay report-only."""
    metrics = []
    for i, h in enumerate(report["headroom"]):
        if not h.get("ceiling"):
            continue
        metrics.append({"id": f"xray.{i}.{re.sub(r'[^a-z0-9]+', '.', h['label'].lower()).strip('.')}",
                        "component": "gpu", "label": h["label"],
                        "value": h["value"], "ceiling": h["ceiling"], "unit": h["unit"],
                        "prov": h["prov"], "src": h["src"]})
    return {"schema": BUNDLE_SCHEMA,
            "title": "x-ray receipts",
            "host": {},
            "metrics": metrics,
            "sources": sorted(set(report["sources"])),
            "not_captured": ["per-kernel attribution detail (see `coreglass xray` markdown)"]}
