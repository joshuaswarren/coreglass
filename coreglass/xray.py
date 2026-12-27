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
  Apple GPU counters   Neural Accelerator throughput, register pressure and
                       occupancy (Instruments' Performance Limiters set), from
                       an `xctrace export` XML, the Metal debugger's counter
                       CSV (per encoder) or `gpudebug` JSON; `--diff` names
                       what limits each side (coreglass.metal_counters)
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
                       and join; FLOP/s of the prefill matmuls, weight GB/s of
                       the decode ones, dispatches without a measured time,
                       EXL3 GEMV read rate, small grids
  omarchy-mlx A/B      scripts/exl3_kslab_ab_bench.py ({"slab_mb", "rows"}) and
                       scripts/rms_norm_sandwich_ab_bench.py ({"chain", "rows"})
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
                       jobs, pstate/power/util gauges, ANE clock level and
                       CPU boost; one dump carries no rate — `--diff` two
  driver ring          `ane_timeline` / `agx_timeline` debugfs dumps: exec,
                       dispatch and host gap per submission, and exec time per
                       ANE clock level
  cuda-xray wall       schema "cuda-xray-app-wall-receipt/1": verified wall time
                       of a whole process, outside and inside it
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
  model roofline       schema "coreglass/model-roofline/v1" (`roofline --model --emit`): modeled decode
                       and prefill floors of one model on one device
  split crossover      schema "coreglass/split-crossover/v1" (`split-crossover --emit`): which engine
                       each phase of a split run favors, from two embedded roofline receipts, with
                       the measured legs as the referee when the run carries them
  locate error         schema "coreglass/locate-error/v1": first divergent checkpoint and tensor element
  attunekv             schema "coreglass/attunekv/v1" (`coreglass attunekv --emit`), or
                       the event itself: positions recomputed, KV bytes kept, output
                       change of the eviction, coverage against hindsight
  neuralsplice handoff JSON lines of tools/attune_hf.py: KL of every arm against a
                       full prefill, and arms that a random choice matches

Compile statistics:

  LiteRT-LM bundle     LITERTLM v1 header or coreglass/litertlm/v1 snapshot:
                       section budgets, Core AI payload and paired drafter rates

  mil-hwxc plan        schema "mil-hwxc.h13-linux-plan.v1": ANE programs and
                       task descriptors per MIL operation
  anec package         schema "mil-hwxc.h<T>-anec-package.v<N>": ANEC program-pack
                       manifest — per-program op/task-descriptor/byte counters
                       and the package's dispatch plan
  anep package         schema "mil-hwxc.h18g-anep-package.v1": the slot-addressed
                       H18G pack - programs, task descriptors, bytes per kind
  mil-hwxc compile     "compiled target=H13 artifacts=N ..." lines
  pipeline statistics  VK_KHR_pipeline_executable_properties as llama.cpp
                       (GGML_VK_PIPELINE_STATS) or fossilize-replay
                       (--enable-pipeline-stats) prints it
  ggml-vulkan timings  llama.cpp stderr with GGML_VK_PERF_LOGGER=1: GPU time per
                       op, matmul FLOP/s and GB/s by shape, fixed dispatch cost
  decode A/B logs      omarchy-mlx's decode_steady.py, alone or in a script that
                       starts one process per arm: ms, dispatches and
                       submissions per token, and the runs that were slowed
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

import bisect
import contextlib
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from operator import itemgetter
from pathlib import Path
from typing import TypeGuard

from coreglass import (
    attunekv,
    bench_gates,
    exl3_kernels,
    gate,
    ggml_timings,
    guards,
    kernel_counters,
    kernel_roofline,
    litertlm,
    locate_error,
    looped_moe,
    matmul_rate,
    mem_cliff,
    metal_counters,
    ncu_counters,
    ncu_source,
    optimizer_facts,
    physical_bounds,
    pipeline_stats,
    rank_timeline,
    roofline,
    shader_profile,
    split_crossover,
    tco,
    token_ab,
    vk_decode_xray,
    vulkan_stats,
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
#   waterfall   [{track, name, start_ms, window_ms, busy_ms, spans, bins, prov, src}]               (optional)
#   evidence    {observations?, inferences?, unknowns?, limitations?}                                (optional)
#
# `evidence` is the anti-fabrication envelope (knife port, site mine Joshua
# #14477): observations are raw facts read off the receipt, inferences are
# modeled/derived claims, unknowns are things the parser saw but cannot
# interpret (unmodeled GPU/ANE opcodes print verbatim — never guessed),
# and limitations name what the parse did not cover or truncated. A field
# absent from the receipt is an unknown, never a zero.
# ---------------------------------------------------------------------------


def _src(path):
    return str(path)


def _finite(v):
    """A number we can judge: real, not bool, finite, and inside the float range.
    A JSON whole number past the float range would raise OverflowError inside
    math.isfinite (and again at the first division), so it is refused here."""
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        return False


def _fnum(v):
    """v as a finite float, else None. float() of a 400-digit count returns inf, float() of an int
    one past the float range raises OverflowError: neither is a measurement, so both read as missing."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _us_to_ms(us):
    """None stays None: `parse` lists such a row under evidence.unknowns, where a 0.0 would read as measured."""
    return round(us / 1e3, 3) if _finite(us) else None


def _att(component, label, value, unit, src, prov="measured", share=None, note=None,
         monotonic=None, at_most=None):
    row = {"component": component, "label": label, "value": value, "unit": unit,
           "prov": prov, "src": src}
    if monotonic:
        # A since-boot counter only ever grows: its diff delta is informational
        # (delta shown, never direction regression) and it never trips --ci-gate.
        # The delta itself stays meaningful - jobs/s over the capture interval is
        # the useful number once the wall time between captures is known.
        row["monotonic"] = True
    if at_most is not None:
        row["at_most"] = at_most  # the value is the low end of a range
    if share is not None:
        row["share"] = share
    if note:
        row["note"] = note
    return row


def _counter(component, key, label, value, unit, src, *, scope=None, prov="measured", note=None):
    row = _att(component, f"{scope}: {label}" if scope else label, value, unit, src, prov=prov, note=note)
    row["counter"] = key
    if scope:
        row["scope"] = scope
    return row


def _head(label, value, ceiling, unit, src, prov="measured", note=None):
    row = {"label": label, "value": value, "ceiling": ceiling, "unit": unit,
           "prov": prov, "src": src}
    if _finite(ceiling) and ceiling and _finite(value):
        row["headroom_pct"] = round(100.0 * (ceiling - value) / ceiling, 1)
        row["factor"] = round(ceiling / value, 3) if value else None
    if note:
        row["note"] = note
    return row


def _dicts(value):
    """The dict entries of a receipt's list field; a null field or a stray non-dict entry never sinks the receipt."""
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _positive(v):
    """A measured rate, size or duration only counts as a finite number above zero."""
    return v if _finite(v) and v > 0 else None


def _share01(v):
    """A share only counts as a finite number in [0, 1]; a producer bug must not skew rankings."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 else None


def _g(v, spec="g"):
    """A whole number past the float range cannot take a float spec (int.__format__
    converts through float and raises OverflowError): print its digits instead."""
    try:
        return format(v, spec)
    except OverflowError:
        return str(v)


def _comp(target, label, value, unit, src, note=None, prov="measured"):
    row = {"target": target, "label": label, "value": value, "unit": unit, "prov": prov, "src": src}
    if note:
        row["note"] = note
    return row


# ---------------------------------------------------------------------------
# Timeline traces: every producer decodes to spans (track, name, start_ns, dur_ns); one aggregator makes the rows
# ---------------------------------------------------------------------------

_DEVICE = (("gpu", "gpu"), ("ane", "ane"), ("neural", "ane"), ("ssd", "ssd"), ("nvme", "ssd"), ("mem", "mem"),
           ("cpu", "cpu"))


def _component(track):
    low = track.lower()
    return next((comp for key, comp in _DEVICE if key in low), "host")


def _quantile(ordered, q):
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]


def _merged(intervals):
    """Sorted, disjoint [start, end] pairs covering the same time: overlapping spans count once."""
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _outside(start, end, covered):
    """The parts of [start, end) in ns that the sorted, disjoint `covered` pairs leave free."""
    out = []
    for i in range(max(bisect.bisect_left(covered, [start]) - 1, 0), len(covered)):
        a, b = covered[i]
        if a >= end:
            break
        if a - start >= 1:  # less than 1 ns is float noise from a trace in microseconds
            out.append((start, a))
        start = max(start, b)
    if end - start >= 1:
        out.append((start, end))
    return out


def _gpu_waits(name):
    """metal-xray events on the GPU lane that mean the GPU is waiting."""
    return name == "gpu.idle" or name.startswith("gpu.wait")


def _split_passes(spans):
    """metal-xray's `gpu.pass` encloses the dispatches on its track: keep only the pass time outside them."""
    if not any(name == "gpu.pass" and _finite(start) and _finite(dur) and dur > 0
               for track, name, start, dur in spans):
        return spans  # no pass spans at all: nothing to split, keep the same rows
    passes, ran = set(), {}
    for track, name, start, dur in spans:
        if name == "gpu.pass":
            if _finite(start) and _finite(dur) and dur > 0:
                passes.add(track)
        elif _finite(dur) and dur > 0 and not _gpu_waits(name):
            ran.setdefault(track, []).append((start, start + dur))
    ran = {track: _merged(ran[track]) for track in passes if track in ran}
    out = []
    for track, name, start, dur in spans:
        free = _outside(start, start + dur, ran.get(track, [])) \
            if name == "gpu.pass" and _finite(start) and _finite(dur) and dur > 0 else None
        if free is None or free == [(start, start + dur)]:
            out.append((track, name, start, dur))
        else:
            out.extend((track, "gpu.pass outside dispatches", a, b - a) for a, b in free)
    return out


def _union(intervals):
    """Time covered by at least one interval."""
    return sum(b - a for a, b in _merged(intervals))


def _track_row(track, src, durs_ns, busy_ns, wall_ns, label=None):
    durs = sorted(durs_ns)
    pct = 100.0 * busy_ns / wall_ns if wall_ns and _finite(busy_ns) and _finite(wall_ns) else None
    med = _quantile(durs, 0.5) if durs else None
    p99 = _quantile(durs, 0.99) if durs else None
    return {"track": track, "label": label, "spans": len(durs),
            "busy_ms": round(busy_ns / 1e6, 6) if _finite(busy_ns) else None,
            "wall_ms": round(wall_ns / 1e6, 6) if wall_ns and _finite(wall_ns) else None,
            "busy_pct": round(pct, 1) if _finite(pct) else None,
            "median_us": round(med / 1e3, 2) if _finite(med) else None,
            "p99_us": round(p99 / 1e3, 2) if _finite(p99) else None,
            "prov": "measured", "src": src}


WATERFALL_BINS = 40


def _waterfall_rows(src, tracks):
    """When each track's top names ran: the covered fraction of every bin of the receipt's one shared window."""
    lo, hi = min(t["lo"] for t in tracks.values()), max(t["hi"] for t in tracks.values())
    step, rows = ((hi - lo) / WATERFALL_BINS if _finite(hi - lo) else 0), []
    for track, t in tracks.items():
        kernels = []
        for name, (ns, count) in t["top_names"]:
            if ns <= 0:
                continue
            covered, bins = _merged(t["name_iv"][name]), [0.0] * WATERFALL_BINS
            for start, end in covered:
                a, b = ((start - lo) / step if step and _finite(start - lo) else 0,
                        (end - lo) / step if step and _finite(end - lo) else 0)
                ia, ib = int(a), min(WATERFALL_BINS, math.ceil(b))
                if ia >= ib:
                    continue
                for i in range(ia + 1, ib - 1):
                    bins[i] += 1.0  # a bin strictly inside the span is fully covered
                bins[ia] += min(b, ia + 1) - a
                if ib - 1 > ia:
                    bins[ib - 1] += min(b, ib) - (ib - 1)
            busy_c = sum(b - a for a, b in covered)
            kernels.append({"track": track, "name": name,
                            "start_ms": round((covered[0][0] - lo) / 1e6, 6) if _finite(covered[0][0] - lo) else None,
                            "window_ms": round((hi - lo) / 1e6, 6) if _finite(hi - lo) else None,
                            "busy_ms": round(busy_c / 1e6, 6) if _finite(busy_c) else None, "spans": count,
                            "bins": [round(min(1.0, b), 3) for b in bins],  # float sums can pass 1.0 by an ulp
                            "prov": "measured", "src": src})
        rows += sorted(kernels, key=lambda r: r["start_ms"])
    return rows


def _spans_record(tool, kind, src, spans, top=12):
    """One timeline row per track, each track's top names as attribution (share of that track's span time), and
    the busy share of the trace window as headroom for device tracks. Busy is the time covered by spans, so two
    overlapping spans count once and the share never passes 100%; a producer that sums durations reads the same
    when its spans do not overlap. GPU waits keep their rows but are not busy time."""
    spans = _split_passes(spans)
    out = {"tool": tool, "kind": kind, "attribution": [], "headroom": [], "flags": [], "meta": {}, "timeline": []}
    tracks = {}
    for track, name, start, dur in spans:
        if not _finite(start):
            continue
        dur = max(dur, 0) if _finite(dur) else 0
        t = tracks.setdefault(track, {"durs": [], "iv": [], "names": {}, "name_iv": {},
                                      "lo": start, "hi": start + dur})
        t["durs"].append(dur)
        if dur > 0:
            t["name_iv"].setdefault(name, []).append((start, start + dur))
            if not _gpu_waits(name):
                t["iv"].append((start, start + dur))
        total = t["names"].setdefault(name, [0, 0])
        total[0] += dur
        total[1] += 1
        t["lo"], t["hi"] = min(t["lo"], start), max(t["hi"], start + dur)
    for t in tracks.values():
        t["top_names"] = sorted(t["names"].items(), key=lambda kv: -kv[1][0])[:top]
    if not tracks:
        out["flags"].append("the trace holds no timed spans")
    elif rows := _waterfall_rows(src, tracks):
        out["waterfall"] = rows
    for track, t in tracks.items():
        busy, wall, total = _union(t["iv"]), t["hi"] - t["lo"], sum(t["durs"])
        out["timeline"].append(_track_row(track, src, t["durs"], busy, wall))
        comp = _component(track)
        for name, (ns, count) in t["top_names"]:
            if ns and _finite(ns):
                out["attribution"].append(_att(comp, name, round(ns / 1e6, 6), "ms", src,
                                               share=round(ns / total, 4) if _finite(total) else None,
                                               note=f"{count} spans, avg {ns / count / 1e3:.1f} us"))
        if comp in ("gpu", "ane") and wall and busy and _finite(wall) and _finite(busy):
            out["headroom"].append(_head(f"{track} busy in the trace window", round(100.0 * busy / wall, 1), 100.0,
                                         "%", src, prov="modeled",
                                         note="time covered by spans / first start to last end"))
    return out


def _is_optbench_row(r):
    ds = r.get("dataset")
    return (isinstance(ds, str) and "optbench" in ds.lower()
            and isinstance(r.get("task_id"), str)
            and ("solved" in r or "verdict" in r))


def _optbench_eval(records, bad, path):
    """OptBench eval receipt JSONL: one row per task attempt with solved/verdict, token
    spend and wall_s (optbench_apple_eval.py --out / optbench_v5_eval.py --out). Solve
    rate and per-tier cost go to attribution; the failed-task token share goes to
    headroom — the OptBench-Apple audit found runaway failures burn most of a run's
    budget, so that is the number worth ranking."""
    src = _src(path)
    out = {"tool": "optbench", "kind": "eval-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {}, "timeline": []}
    rows = [r for r in records if _is_optbench_row(r)]
    if not rows:
        return None
    def num(v):
        return v if _finite(v) else None
    solved = [r for r in rows if r.get("solved") is True or r.get("verdict") == "pass"]
    tot_tok = sum(num(r.get("total_tokens")) or 0 for r in rows)
    fail_tok = sum(num(r.get("total_tokens")) or 0 for r in rows
                   if r.get("solved") is not True and r.get("verdict") != "pass")
    wall_s = sum(num(r.get("wall_s")) or 0 for r in rows)
    out["meta"] = {"tasks": len(rows), "solved": len(solved),
                   "solve_pct": round(100.0 * len(solved) / len(rows), 1),
                   "total_tokens": tot_tok, "wall_s": round(wall_s, 3)}
    out["attribution"].append(_att("host", "solved", len(solved), "tasks", src,
                                   share=_share01(len(solved) / len(rows)),
                                   note=f"{len(rows)} tasks"))
    tiers = {}
    for r in rows:
        t = r.get("tier") or r.get("family") or "unlabeled"
        e = tiers.setdefault(t, {"tasks": 0, "solved": 0, "tok": 0, "wall_s": 0.0})
        e["tasks"] += 1
        e["solved"] += 1 if (r.get("solved") is True or r.get("verdict") == "pass") else 0
        e["tok"] += num(r.get("total_tokens")) or 0
        e["wall_s"] += num(r.get("wall_s")) or 0
    for tier, e in sorted(tiers.items(), key=lambda kv: -kv[1]["tok"]):
        out["attribution"].append(_att(
            "host", f"tokens · {tier}", e["tok"], "tokens", src,
            share=_share01(e["tok"] / tot_tok) if tot_tok and _finite(e["tok"]) and _finite(tot_tok) else None,
            note=f"{e['solved']}/{e['tasks']} solved · {round(e['wall_s'], 1)}s wall"))
    if tot_tok:
        out["headroom"].append(_head("failed-task token spend", fail_tok, tot_tok,
                                     "tokens", src,
                                     note="share of the run's tokens spent on unsolved tasks"))
    downgraded = [r["task_id"] for r in rows
                  if r.get("verdict") == "fail"
                  and isinstance(r.get("reason"), str)
                  and "speedup" in r["reason"].lower()]
    if downgraded:
        out["flags"].append(f"{len(downgraded)} task(s) parity-exact but below the "
                            f"speed floor: {', '.join(downgraded[:5])}")
    if bad:
        out["flags"].append(f"{bad} torn JSONL line(s) skipped")
    return out


def _jsonl(text):
    """(records, unreadable line count) of a JSON-lines file; `#` lines are comments."""
    records, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            bad += 1  # a process killed while it wrote leaves a torn line
            continue
        if isinstance(rec, dict):
            records.append(rec)
    return records, bad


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
    """GPU spans by the rule of omarchy-mlx's own scripts/profile_analyze.py, their records in the same order, and each
    submission's last tick in ns.
    Submissions go in id order, records in the order written. On Honeykrisp the start stamp marks the stream start,
    not the dispatch's, so a dispatch that follows another timed dispatch in its submission runs from that one's end
    to its own end."""
    timed = [r for r in records if r.get("k") == "d" and _finite(r.get("t0")) and _finite(r.get("t1"))
             and _finite(r.get("s", 0))]
    chain_ends = any(key in (meta.get("device") or "").lower() for key in ("apple", "honeykrisp"))
    if not timed:  # buffer-level mode: one span per command buffer
        timed, chain_ends = [r for r in records if r.get("k") == "b" and _finite(r.get("t0"))
                             and _finite(r.get("t1")) and _finite(r.get("s", 0))], False
    subs = {}
    for r in timed:
        subs.setdefault(r.get("s", 0), []).append(r)
    ordered = [r for sid in sorted(subs) for r in subs[sid]]
    bits = meta.get("valid_bits")
    ticks = _unwrap([t for r in ordered for t in (r["t0"], r["t1"])],
                    int(bits) if _finite(bits) else 64)
    spans, prev, ends = [], (None, None), {}
    for r, t0, t1 in zip(ordered, ticks[0::2], ticks[1::2]):
        ends[r.get("s", 0)] = max(ends.get(r.get("s", 0), 0), t1 * period)
        start = min(prev[1] if chain_ends and prev[0] == r.get("s", 0) else t0, t1)
        e = r.get("e")
        name = "command buffer" if r["k"] == "b" else names[e] if isinstance(e, int) and 0 <= e < len(names) \
            else f"kernel {e}"
        spans.append(("gpu", name, start * period, (t1 - start) * period))
        prev = (r.get("s", 0), t1)
    return spans, ordered, ends


def _mlx_dispatches(spans, records, names=(), tickless=()):
    """The dispatches of a GPU profile for matmul_rate, with the gap before each submission's first one. A record
    without its two ticks (the producer writes them only while the query pool and the counter allow) kept its
    kernel, size and bindings: it is a dispatch with no measured time, not no dispatch."""
    found, last, end = [], None, None
    for (_, kernel, start, dur), r in zip(spans, records):
        if r.get("k") != "d":
            continue
        gap = None if r.get("s", 0) == last else start - end if end is not None else 0
        last, end = r.get("s", 0), start + dur
        binds = [b for b in r.get("b") or [] if isinstance(b, list) and len(b) == 3]
        found.append(matmul_rate.Dispatch(kernel, r.get("n") or 0, tuple(r.get(g) or 0 for g in ("gx", "gy", "gz")),
                                          binds, dur, gap))
    for r in tickless:
        e = r.get("e")
        kernel = names[e] if isinstance(e, int) and 0 <= e < len(names) else f"kernel {e}"
        binds = [b for b in r.get("b") or [] if isinstance(b, list) and len(b) == 3]
        found.append(matmul_rate.Dispatch(kernel, r.get("n") or 0, tuple(r.get(g) or 0 for g in ("gx", "gy", "gz")),
                                          binds, 0, None))
    return found


def _at_least(lo, hi, unit):
    """The value, the high end and the start of the note of a rate row: a rate from buffer sizes is a range."""
    lo, hi = (float(f"{x:.4g}") for x in (lo, hi))
    return lo, hi, "exact for these buffer sizes" if lo == hi else f"at least; at most {hi:g} {unit}"


def _mlx_matmul_rates(out, src, dispatches, top=5):
    """FLOP rate of the prefill matmuls and weight bandwidth of the one-row matmuls. matmul_rate states the rules."""
    for name, (rows, left), size, unit in (
            ("prefill matmul", matmul_rate.prefill(dispatches), "flop", "GFLOP/s"),
            ("decode weight reads", matmul_rate.decode(dispatches), "bytes", "GB/s")):  # per ns
        ns, missing = sum(r["ns"] for r in rows), sum(left.values())
        if rows:
            total = {"label": f"all {'shapes' if size == 'flop' else 'kernels'}", "calls": sum(r["calls"] for r in rows),
                     "ns": ns, size: [sum(r[size][i] for r in rows) for i in (0, 1)]}
            for r in [total, *rows[:top]] if len(rows) > 1 else rows:
                if not (_finite(r["ns"]) and r["ns"] and all(_finite(x) for x in r[size])):
                    continue
                value, most, note = _at_least(*(x / r["ns"] for x in r[size]), unit)
                kernels = ", ".join(k for k, _ in r["kernels"].most_common(2)) if r.get("kernels") else ""
                out["attribution"].append(_att(
                    "gpu", f"{name}, {r['label']}", value, unit, src, prov="modeled", at_most=most,
                    note=f"{note}; {r['calls']} calls, {r['ns'] / 1e6:.3f} ms" + (f"; {kernels}" if kernels else "")))
        if missing and _finite(missing) and _finite(ns + missing):
            out["flags"].append(f"{name}: no rate for {missing / 1e6:.3f} of "
                                f"{(ns + missing) / 1e6:.3f} ms, because the "
                                f"record does not bound the shape: {', '.join(k for k, _ in left.most_common(3))}")


def _plural(count, noun, many=None):
    return f"{count} {noun if count == 1 else many or noun + 's'}"


def _grid_note(workgroups, device):
    count = exl3_kernels.cores(device)
    return _plural(workgroups, "workgroup") + (
        f" on {count} compute units" if count else "; the number of compute units of this GPU is not known")


def _mlx_exl3(out, src, dispatches, device, top=5):
    """EXL3 GEMVs by the trellis that they read, and the fused sandwich RMSNorm. exl3_kernels states the rules."""
    rows, left = exl3_kernels.gemv(dispatches)
    names = ["EXL3 GEMV, " + (_plural(r["rows"], "row") + ", " if r["rows"] else "")
             + f"{r['outputs']} out, "
             + f"{r['bytes'][1] / 2 ** 20 if _finite(r['bytes'][1]) else math.nan:.4g} MiB" for r in rows]
    for name, r in zip(names[:top], rows, strict=False):
        if names.count(name) > 1:  # one profile holds two ways to read this trellis
            name += f", {r['way']}"
        if not (_finite(r["ns"]) and r["ns"] and all(_finite(x) for x in (*r["calls"], *r["bytes"]))):
            continue
        value, most, note = _at_least(*(calls * size / r["ns"] for calls, size in zip(r["calls"], r["bytes"])
                                        if _finite(calls * size)), "GB/s")
        calls = _plural(r["calls"][0], "call") if r["calls"][0] == r["calls"][1] else f"{r['calls'][0]} to {r['calls'][1]} calls"
        note += f"; {r['way']}, {calls}, {_plural(r['dispatches'], 'dispatch', 'dispatches')}, {r['ns'] / 1e6:.3f} ms"
        if r["way"] == "K-slabs" and r["calls"][0] == r["calls"][1] and r["calls"][0]:
            each = r["dispatches"] // r["calls"][0]
            if each and _finite(each):
                note += f"; {each} slabs of at most {math.ceil(r['bytes'][1] / each / 2 ** 20)} MiB"
        note += f"; {_grid_note(r['workgroups'], device)}"
        step = exl3_kernels.STEP
        if r["way"] == "single pass" and r["bytes"][1] > step["at"]:
            note += (f"; the loss above {step['at'] >> 20} MiB that K-slabs avoid was measured at {step['above']} to "
                     f"{step['below']} GB/s ({step['source']})")
        out["attribution"].append(_att("gpu", name, value, "GB/s", src, prov="modeled", at_most=most, note=note))
        peak = exl3_kernels.bandwidth(device) if r["bytes"][0] > exl3_kernels.UNCACHED else None
        if peak:
            out["headroom"].append(_head(f"{name}: trellis read rate", value, peak[0], "GB/s", src, prov="modeled",
                                         note=f"ceiling: read bandwidth measured on an {peak[1]}"))
    if left and _finite(left):
        out["flags"].append(f"EXL3 GEMV: no rate for {left / 1e6:.3f} ms, because a dispatch of the call has no measured "
                            "time or the record is incomplete")
    for r in exl3_kernels.sandwich(dispatches)[:top]:
        rate = r["ns"] / r["calls"] / 1e3 if _finite(r["ns"]) and _finite(r["calls"]) and r["calls"] else None
        out["attribution"].append(_att(
            "gpu", f"sandwich RMSNorm, {_plural(r['rows'], 'row')} x {r['width']}",
            round(rate, 3) if _finite(rate) else None,
            "us/boundary", src, note=f"{_plural(r['calls'], 'boundary', 'boundaries')}, "
                                     f"{r['ns'] / 1e6 if _finite(r['ns']) else math.nan:.3f} ms; "
                                     f"{_grid_note(r['rows'], device)}"))


def _mlx_grids(out, src, dispatches, device, top=3):
    """The GPU time of dispatches that are too small to give every compute unit a workgroup."""
    count = exl3_kernels.cores(device)
    if not count or not dispatches:
        return
    share, few = exl3_kernels.starved(dispatches, count)
    longest = ", ".join(f"{kernel} ({size})" for (kernel, size), _ in few.most_common(top))
    out["attribution"].append(_att(
        "gpu", "GPU time with fewer workgroups than compute units", round(100 * share, 1), "%", src, prov="modeled",
        note=f"{count} compute units" + (f"; the most time: {longest}" if few else "")))


def _mlx_untimed(out, src, dispatches, top=5):
    """Dispatches whose two stamps are the same tick. Their work ran, so the gap before them is not all idle time."""
    rows = matmul_rate.untimed(dispatches)
    if not rows:
        return
    count, first = sum(r["calls"] for r in rows), sum(d.ns <= 0 and d.gap_ns is not None for d in dispatches)
    out["flags"].append(f"{count} of {len(dispatches)} dispatches have no measured time, {first} of them the "
                        "first of a submission: their time is missing from the kernel totals and the busy share")
    for r in rows[:top]:
        notes = []
        if r["bytes"]:
            notes.append(f"each reads at least {r['bytes'] / 1e6:.1f} MB of weights")
        if r["timed"]:
            notes.append(f"{len(r['timed'])} timed calls of the same size took "
                         f"{statistics.median(r['timed']) / 1e6:.3f} ms (median)")
        if any(r["gaps"]):
            notes.append(f"the GPU looks idle for {statistics.median(r['gaps']) / 1e6:.3f} ms (median) before each, "
                         f"{sum(r['gaps']) / 1e6:.3f} ms in all")
        out["attribution"].append(_att("gpu", f"no measured time: {r['kernel']}", r["calls"], "dispatches", src,
                                       note="; ".join(notes) or "start tick = end tick"))


def _period(meta):
    """meta.period_ns (VkPhysicalDeviceLimits::timestampPeriod: ns per GPU tick) when it is a usable number. It
    differs per driver (RADV derives it from the kernel's GPU counter frequency, ANV from the timestamp
    frequency), so a missing one is never guessed."""
    p = meta.get("period_ns")
    ok = _positive(p) is not None
    return float(p) if ok else None


def _host_bounds(records):
    """Host-clock bounds on when each joined submission finished on the GPU: not before the host entered
    vkQueueSubmit (k=q queue_t0, else the k=s submit start), not after its join returned (k=j t + wait; the join
    completes the encoder's newest submission). A late join only widens the bound, it never moves it."""
    start, out = {}, {}
    for r in records:
        sid = r.get("s")
        if not isinstance(sid, (str, int, float, bool, type(None))):
            continue  # an unhashable submission id cannot key a bound
        if r.get("k") == "q" and _finite(r.get("queue_t0")):
            start[sid] = r["queue_t0"]
        elif r.get("k") == "s" and _finite(r.get("t")):
            dur = r.get("dur")
            start.setdefault(sid, r["t"] - (dur if _finite(dur) else 0))
    for r in records:
        sid = r.get("s")
        if not isinstance(sid, (str, int, float, bool, type(None))):
            continue
        if r.get("k") == "j" and _finite(r.get("t")) and sid in start:
            wait = r.get("wait")
            out.setdefault(sid, (start[sid], r["t"] + (wait if _finite(wait) else 0)))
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


_MLX_PHASE_MARKS = ("prefill_start", "prefill_done", "decode_start", "decode_done")


def _mlx_phase_bounds(path):
    records, bad = _jsonl(Path(path).read_text(encoding="utf-8"))
    times = [r.get("t") for r in records]
    if bad or any(type(t) is not int or not _finite(t) or t < 0 for t in times) or times != sorted(times):
        raise ValueError("MLX markers must be JSONL with ordered monotonic nanosecond timestamps")
    boundaries = [(r.get("p"), r["t"]) for r in records if r.get("p") in _MLX_PHASE_MARKS]
    names = tuple(p for p, _ in boundaries)
    if not names or names != _MLX_PHASE_MARKS[:len(names)]:
        raise ValueError("MLX markers must describe one run beginning at prefill_start")
    marks = dict(boundaries)
    windows = {p: (marks[f"{p}_start"], marks.get(f"{p}_done"))
               for p in ("prefill", "decode") if f"{p}_start" in marks}
    return windows, [r["t"] for r in records if r.get("p") == "tok"]


def _mlx_phase_at(windows, t):
    if _finite(t):
        for phase, (start, end) in windows.items():
            if start <= t and (end is None or t < end):
                return phase
    return None


def _mlx_phase_costs(windows, records, timed, spans):
    host, kernels = defaultdict(Counter), defaultdict(Counter)
    submits = {}
    for r in records:
        kind = r.get("k")
        if kind not in _MLX_HOST:
            continue
        phase = _mlx_phase_at(windows, r.get("t"))
        if kind == "s" and type(r.get("s")) is int:
            submits[r["s"]] = phase
        key, label = _MLX_HOST[kind]
        if phase and _finite(r.get(key)) and r[key] >= 0:
            host[phase][label] += r[key]
    for r, (_, name, _, ns) in zip(timed, spans):
        if _finite(ns) and ns >= 0:
            kernels[submits.get(r.get("s"))][name] += ns
    return host, kernels


def _mlx_phase_cost_rows(phase, host, kernels, src):
    rows = [_att("cpu", f"{phase}: {label}", ns / 1e6, "ms", src) for label, ns in host.items()]
    total = kernels.total()
    rows.extend(_att("gpu", f"{phase}: {name}", ns / 1e6, "ms", src,
                     share=_share01(ns / total) if total else None, note="share of phase's recorded GPU time")
                for name, ns in kernels.most_common(5))
    return rows


def _mlx_phase_rows(out, records, timed, spans, src, markers):
    windows, tokens = _mlx_phase_bounds(markers)
    host, kernels = _mlx_phase_costs(windows, records, timed, spans)
    rows, flags = out["attribution"], out["flags"]
    if kernels.pop(None, None):
        flags.append("GPU work without a submit in a named phase is not attributed to prefill or decode")
    if not host and not kernels:
        flags.append("no trace work matched the markers; check that they came from the same run")
    flags.append("phases use host submit times, not GPU-clock alignment; pipelined decode may start during prefill")

    for phase, (start, end) in windows.items():
        if end is None:
            flags.append(f"{phase} did not close: only observed work is shown; cause unknown")
        else:
            label = "time to first token" if phase == "prefill" else "marker window"
            rows.append(_att("host", f"{phase}: {label}", (end - start) / 1e6, "ms", str(markers)))
        rows.extend(_mlx_phase_cost_rows(phase, host[phase], kernels[phase], src))
    decode = [t for t in tokens if _mlx_phase_at(windows, t) == "decode"]
    if decode and (elapsed := decode[-1] - decode[0]) > 0:
        rows.append(_att("host", "decode: emitted token rate",
                         (len(decode) - 1) * 1e9 / elapsed, "tok/s", str(markers)))


def _mlx_memory_rows(out, path):
    # qualify_backend_context.py stores the baseline minus the sampled low-water mark.
    receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError("MLX memory input must be an omarchy-mlx context qualification receipt")  # noqa: TRY004 - the CLI reports ValueError as bad input
    context, baseline, footprint = (receipt.get(k) for k in
                                    ("tokens", "mem_available_kb_baseline", "pair_peak_footprint_kb"))
    if not all(type(x) is int and _finite(x) for x in (context, baseline, footprint)) \
            or context <= 0 or baseline < 0 or footprint > baseline:
        raise ValueError("MLX memory receipt needs tokens, baseline MemAvailable and sampled peak footprint")
    label = f"{context}-token cap"
    rows = out["attribution"]
    for name, kb in (("baseline system MemAvailable", baseline),
                     ("sampled system MemAvailable minimum", baseline - footprint)):
        rows.append(_att("mem", f"{label}: {name}", kb / 1024, "MiB", str(path)))
    steps = receipt.get("steps")
    near = steps.get("needle_near_cap") if isinstance(steps, dict) else None
    if isinstance(near, dict) and type(near.get("http")) is int and 100 <= near["http"] <= 599:
        rows.append(_att("mem", f"{label}: near-cap request HTTP status", near["http"], "status", str(path)))
    out["flags"].append("memory receipt is not phase-aligned; sampled system MemAvailable is not a Vulkan heap budget or proof of OOM")


def ingest_mlx_phases(path, markers, memory=None, **report_options):
    records, bad = _jsonl(Path(path).read_text(encoding="utf-8"))
    if not _is_mlx_gpu_profile(records) or sum(r.get("k") == "meta" for r in records) != 1:
        raise ValueError("MLX phase analysis needs one raw omarchy-mlx GPU profile run")
    out = _mlx_gpu_profile(records, bad, path, markers=markers)
    if memory is None:
        out["flags"].append("memory pressure unknown: no context qualification receipt supplied")
    else:
        _mlx_memory_rows(out, memory)
    return build_report([out], [], **report_options)


def _is_mlx_wave(row):
    return {"phase", "target", "clients", "initial_memory", "samples", "results"} <= row.keys()


def _mlx_wave_decode(results):
    first, last, tokens = [], [], []
    for row in results:
        a, b = row.get("first"), row.get("last")
        usage = row.get("usage")
        n = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if not (all(map(_finite, (a, b, n))) and 0 <= a <= b and type(n) is int and n > 0):
            return None
        first.append(a)
        last.append(b)
        tokens.append(n - 1)
    span = max(last) - min(first)
    return sum(tokens) / span if span and any(tokens) else None


def _mlx_wave_memory(wave, label, src):
    initial = wave.get("initial_memory")
    metrics = (
        ("initial system MemAvailable", initial.get("MemAvailable") if isinstance(initial, dict) else None),
        ("sampled system MemAvailable minimum", wave.get("min_available")),
        ("sampled system SwapFree minimum", wave.get("min_swap_free")),
        ("sampled cgroup memory peak", wave.get("peak_cgroup")),
    )
    return [_att("mem", f"{label}: {name}", value / 1024**3, "GiB", src)
            for name, value in metrics if _finite(value) and value >= 0]


def _mlx_wave_timing(results, label, src, rows, flags):
    failures = sum("error" in r for r in results)
    rows.append(_att("host", f"{label}: failed requests", failures, "requests", src))
    if failures:
        generation_failed = sum(r.get("error") == "generation_failed" for r in results)
        flags.append(f"{label}: {failures}/{len(results)} requests failed "
                     f"({generation_failed} generation_failed); wave TTFT and decode not reported")
        return
    ttft = [r.get("ttft") for r in results]
    if all(_finite(t) and t >= 0 for t in ttft):
        rows.append(_att("host", f"{label}: median TTFT", statistics.median(ttft) * 1000, "ms", src))
    if (rate := _mlx_wave_decode(results)) is not None:
        rows.append(_att("host", f"{label}: aggregate decode", rate, "tok/s", src,
                         note="excludes each first token; earliest first to latest last token across the wave"))


def _valid_mlx_wave(target, clients, results):
    return (type(target) is type(clients) is int and min(target, clients) > 0
            and isinstance(results, list) and len(results) == clients
            and all(isinstance(r, dict) for r in results))


def _mlx_waves(records, bad, path):
    """Stock Vulkan serving handoff: one bench.py row per concurrent wave."""
    src = _src(path)
    out = _spans_record("omarchy-mlx", "serving-waves", src, [])
    rows, flags = out["attribution"], out["flags"]
    for wave in records:
        if wave.get("phase") != "timing":
            continue
        target, clients, results = (wave.get(k) for k in ("target", "clients", "results"))
        if not _valid_mlx_wave(target, clients, results):
            flags.append("unreadable MLX timing wave skipped")
            continue
        context = f"{target // 1024}K" if target % 1024 == 0 else str(target)
        label = f"{context}/{clients}"
        rows.extend(_mlx_wave_memory(wave, label, src))
        _mlx_wave_timing(results, label, src, rows, flags)
    flags.append("memory samples bracket the wave, not its phases; system and cgroup pressure are not proof of Vulkan OOM")
    if bad:
        flags.append(f"{bad} unreadable lines skipped")
    return out


def _is_mlx_gpu_profile(records):
    return records and records[0].get("k") == "meta" and ("period_ns" in records[0] or "valid_bits" in records[0])


def _mlx_gpu_profile(records, bad, path, *, markers=None):
    """omarchy-mlx GPU profiler stream (overlay/mlx/backend/omarchy/gpu_profiler.h). GPU ticks times
    meta.period_ns are nanoseconds; host costs are host-clock nanoseconds."""
    src = _src(path)
    meta = next((r for r in records if r.get("k") == "meta"), {})
    names = next((r.get("names") for r in records if r.get("k") == "kn"), None) or []
    period = _period(meta)
    spans, timed, ends = _mlx_gpu_spans(records, meta, names, period) if period else ([], [], {})
    host, record, end, floor = {}, [], {}, None
    for r in records:
        k = r.get("k")
        if k in _MLX_HOST:
            key, label = _MLX_HOST[k]
            if _finite(r.get(key)):
                host[label] = host.get(label, 0) + r[key]
        elif k == "d" and _finite(r.get("h")):
            record.append(r["h"])
        if k == "end":
            end = r
        elif k == "cal":
            floor = r.get("floor_ns")
    out = _spans_record("omarchy-mlx", "gpu-profile", src, spans)
    host_wall = end["t"] - meta["host_t0"] if _finite(end.get("t")) and _finite(meta.get("host_t0")) else 0
    for label, ns in host.items():
        if ns and _finite(ns):
            # Each host cost is summed over the window's records, so on a short or
            # misaligned window the sum can pass the window itself (a 5 ms
            # command-buffer begin inside a 4 ms host window, say). That is a
            # broken receipt, not a 1250% share: `_share01` drops the share
            # instead of letting it skew a ranking, and the overflow is flagged.
            share = _share01(ns / host_wall) if host_wall and _finite(host_wall) else None
            if host_wall and _finite(host_wall) and share is None:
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
    tickless = [r for r in records if r.get("k") == "d" and not (_finite(r.get("t0")) and _finite(r.get("t1")))]
    dispatches = _mlx_dispatches(spans, timed, names, tickless)
    _mlx_matmul_rates(out, src, dispatches)
    _mlx_untimed(out, src, dispatches)
    _mlx_exl3(out, src, dispatches, meta.get("device"))
    _mlx_grids(out, src, dispatches, meta.get("device"))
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
    if markers is not None:
        _mlx_phase_rows(out, records, timed, spans, src, markers)
    return out


def _sushi_timeline(records, bad, path):
    """metal-xray `sushi.timeline.v1`: a GPU dispatch is named by its kernel, every other event by its event name.

    Metal 4 dispatches carry MTL4CounterHeap hardware timing plus per-dispatch
    counter metadata — `meta.grid`/`meta.tg` (dispatch and threadgroup dims),
    `pso_max_threads`/`pso_tg_bytes` (what the pipeline allows), `fc_flags`/
    `fc_ints` (live function constants), and `dropped_dispatches` on pass
    records (counter records the heap lost). That evidence is surfaced here:
    a dispatch whose threadgroup exceeds the pipeline cap flags, and dropped
    counter records flag because per-kernel totals then undercount."""
    spans = []
    dispatches = 0
    counter_meta = 0
    dropped = 0
    badrec = 0
    capped = {}
    for r in records:
        if "ts_ns" not in r or not r.get("event"):
            continue
        meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
        kernel = meta.get("kernel") if r["event"] == "gpu.dispatch" else None
        dur = r.get("dur_ns")
        # a record whose declared numbers are not numbers skips like a torn
        # line — it must not forfeit the whole trace to "parser failed"
        if not _finite(r["ts_ns"]) or (dur is not None and not _finite(dur)):
            badrec += 1
            continue
        spans.append((str(r.get("lane") or "?").lower(), str(kernel or r["event"]), int(r["ts_ns"]),
                      int(dur or 0)))
        d = meta.get("dropped_dispatches")
        if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0:
            dropped += d
        if r["event"] != "gpu.dispatch":
            continue
        dispatches += 1
        if meta.get("pso_max_threads") is not None or meta.get("fc_flags") or meta.get("fc_ints"):
            counter_meta += 1
        tg = meta.get("tg")
        pso_max = meta.get("pso_max_threads")
        if isinstance(tg, list) and len(tg) == 3 and isinstance(pso_max, (int, float)) \
                and not isinstance(pso_max, bool) and pso_max:
            try:
                threads = int(tg[0]) * int(tg[1]) * int(tg[2])
            except (TypeError, ValueError):
                threads = 0
            if threads > pso_max:
                name = str(meta.get("kernel") or "?")
                capped[name] = max(capped.get(name, (0, 0))[0], threads), pso_max
    out = _spans_record("metal-xray", "timeline", _src(path), spans)
    if dispatches:
        out["meta"]["dispatches"] = dispatches
        out["meta"]["counter_meta_dispatches"] = counter_meta
        if 0 < counter_meta < dispatches:
            out["flags"].append(f"{dispatches - counter_meta} of {dispatches} dispatches carry no "
                                f"MTL4 counter metadata: per-dispatch evidence is partial, not absent")
    for name, (threads, pso_max) in capped.items():
        out["flags"].append(f"{name}: dispatch asks {threads} threads/threadgroup against "
                            f"pso_max_threads={int(pso_max)} — the pipeline caps the threadgroup")
    if dropped:
        out["flags"].append(f"{dropped} dispatch counter records dropped: per-kernel totals undercount")
    if bad:
        out["flags"].append(f"{bad} unreadable lines skipped")
    if badrec:
        out["flags"].append(f"{badrec} record(s) skipped: a declared time was not a number")
    return out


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


# ---------------------------------------------------------------------------
# cuda-xray
# ---------------------------------------------------------------------------

# `ptxas -v` / `nvcc -Xptxas=-v` stderr resource blocks (same regexes the
# cuda-xray analyzer feeds on) and `cuobjdump --dump-sass` Function sections.
# The old loop ran up to ten regex calls on every line; the loop below gates
# each line on a cheap substring prefilter against the lowered line ("/*"
# marks a SASS instruction, the only token kind whose prefix cannot carry a
# structural token) so a multi-hundred-KLOC dump pays one match + a few `in`
# probes per instruction instead of a battery of searches.
_CU_COMPILING = re.compile(r"Compiling entry function\s+'([^']+)'(?:\s+for\s+'([^']+)')?",
                           re.IGNORECASE)
_CU_PROPS = re.compile(r"Function properties for\s+(\S+)", re.IGNORECASE)
_CU_REGS = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_CU_BARRIERS = re.compile(r"used\s+(\d+)\s+barriers", re.IGNORECASE)
_CU_BYTES = re.compile(r"(\d+)\s+bytes\s+(smem|lmem|stack frame|spill stores|spill loads)",
                       re.IGNORECASE)
_CU_CMEM = re.compile(r"(\d+)\s+bytes\s+cmem(?:\[\d+\])?", re.IGNORECASE)
_CU_CTIME = re.compile(r"Compile time\s*=\s*([0-9.]+)\s*ms", re.IGNORECASE)
_CU_SASS_FN = re.compile(r"^\s*Function\s*:\s*(\S+)")
_CU_SASS_LINE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)")
_CU_SASS_ARCH = re.compile(r"\barch\s*=\s*(sm_\S+)", re.IGNORECASE)


def cuda_resources(text):
    """Key ptxas and SASS data by (name, arch) so one SM never overwrites another's flags."""
    kernels = {}
    cur = ptxas_arch = sass_arch = None

    def structural(line, number):
        """The original check order: arch > compiling > props > function header.
        True when a structural token matched (counters on that line die)."""
        nonlocal cur, ptxas_arch, sass_arch
        if a := _CU_SASS_ARCH.search(line):
            sass_arch = a.group(1)
            cur = None  # a new cubin image has not announced its function yet
            return True
        # Compiler and disassembler sections carry their own target. A ptxas
        # properties line (including a device helper) belongs to its active
        # compilation, not the most recent cubin or same-named function.
        if m := _CU_COMPILING.search(line):
            ptxas_arch = m.group(2)
            cur = (m.group(1), ptxas_arch)
        elif m := _CU_PROPS.search(line):
            cur = (m.group(1), ptxas_arch)
        elif m := _CU_SASS_FN.match(line):
            cur = (m.group(1), sass_arch)
        if not m:
            return False
        if cur not in kernels:
            kernels[cur] = {"line": number, "sass_instrs": 0,
                            "sass_local_ops": 0, "sass_barriers": 0}
        return True

    def counters(k, line):
        if m := _CU_REGS.search(line):
            k["registers"] = max(k.get("registers", 0), int(m.group(1)))
        if m := _CU_BARRIERS.search(line):
            k["barriers"] = max(k.get("barriers", 0), int(m.group(1)))
        for num, key in _CU_BYTES.findall(line):
            key = key.lower().replace(" ", "_")
            k[key] = max(k.get(key, 0), int(num))
        for num in _CU_CMEM.findall(line):
            k["cmem"] = max(k.get("cmem", 0), int(num))
        if m := _CU_CTIME.search(line):
            k["compile_ms"] = float(m.group(1))

    for number, line in enumerate(text.splitlines(), 1):
        ll = line.lower()
        if "/*" in line and (m := _CU_SASS_LINE.match(line)):
            if "arch" in ll or "compiling" in ll or "function" in ll:
                if structural(line, number):
                    continue  # a structural token shares the line: it wins
            if cur is None:
                continue
            k = kernels[cur]
            op = m.group(1)
            k["sass_instrs"] += 1
            if op.startswith("LDL") or op.startswith("STL"):
                k["sass_local_ops"] += 1
            elif op.startswith("BAR"):
                k["sass_barriers"] += 1
            elif op.startswith("TCGEN05"):
                # Workbook #248: modeled for the SM100-compat check (ops stay in
                # the census, not the unknowns list).
                k["sass_tcgen05"] = k.get("sass_tcgen05", 0) + 1
            else:
                # knife anti-fabrication: an op the model does not read is
                # recorded verbatim under evidence.unknowns, never dropped.
                k.setdefault("unmodeled_ops", []).append(op)
            if "used" in ll or "bytes" in ll or "compile" in ll:
                counters(k, line)
            continue
        if "arch" in ll or "compiling" in ll or "function" in ll:
            if structural(line, number):
                continue
        if cur is None:
            continue
        if "used" in ll or "bytes" in ll or "compile" in ll:
            counters(kernels[cur], line)
    return kernels


# The union of the literal tokens `cuda_resources` and
# `cuobjdump_local_zero_gate` can act on, folded: a text carrying none of them
# claims nothing here.
_CUDA_TEXT_TOKENS = re.compile(
    r"/\*|arch|compiling|function|used|bytes|compile|local|fatbin|ptxas"
    r"|resource|reg|stack|shared|constant|texture|surface|sampler")


def _cuda_ptxas_sass_text(text, path):
    """Read ptxas -v resource blocks and cuobjdump --dump-sass sections."""
    if not _CUDA_TEXT_TOKENS.search(text.lower()):
        return None
    src = _src(path)
    kernels = cuda_resources(text)
    local_ok, local_reasons = bench_gates.cuobjdump_local_zero_gate(text)
    if not kernels:
        if local_ok is not None:
            out = {"tool": "cuda-xray", "kind": "cuobjdump-resource", "attribution": [],
                   "headroom": [], "flags": list(local_reasons), "meta": {"local_ok": local_ok},
                   "timeline": [], "compile": []}
            return out
        return None
    out = {"tool": "cuda-xray", "kind": "ptxas-sass", "attribution": [], "headroom": [],
           "flags": [], "meta": {"kernels": len(kernels)}, "timeline": [], "compile": [], "kernels": []}
    compile_ms_total = 0.0
    static_fail = {"local_spill": 0, "icache": 0, "tcgen05": 0}
    for (name, arch), k in kernels.items():
        label = f"{name} [{arch}]" if arch else name
        spills = k.get("spill_stores", 0) + k.get("spill_loads", 0)
        regs = k.get("registers", 0)
        # ptxas and cuobjdump print a spill line only next to a register count, and a SASS dump alone has
        # neither: spills are a measured zero in the first case and unknown in the second
        resources = k.get("registers") is not None
        out["kernels"] += kernel_counters.kernel(
            label, src, registers=k.get("registers"), spill_bytes=spills if resources else None,
            local_bytes=k.get("lmem"), shared_bytes=k.get("smem"), barriers=k.get("barriers"),
            instructions=k["sass_instrs"] or None, local_ops=k["sass_local_ops"] if k["sass_instrs"] else None)
        note_bits = []
        for key, lab in (("registers", "regs"), ("smem", "B smem"), ("cmem", "B cmem"),
                         ("lmem", "B lmem"), ("stack_frame", "B stack"),
                         ("barriers", "barriers"), ("sass_instrs", "SASS instrs"),
                         ("sass_local_ops", "local mem ops"), ("sass_barriers", "BAR ops"),
                         ("sass_tcgen05", "tcgen05 ops")):
            if k.get(key):
                note_bits.append(f"{k[key]} {lab}")
        if spills:
            out["flags"].append(f"{label}: {spills} B spill stores+loads "
                                f"({k.get('lmem', 0)} B lmem) — register spilling")
        if regs >= 128:
            out["flags"].append(f"{label}: {regs} registers — occupancy cliff risk")
        if k["sass_local_ops"]:
            out["flags"].append(f"{label}: {k['sass_local_ops']} LDL/STL ops in SASS — "
                                "local-memory traffic")
        # Workbook #248: static local-spill / L1 I-cache / tcgen05-on-SM120 checks.
        for flag in bench_gates.cuda_static_checks(
                label, k, arch=arch, tcgen05_ops=k.get("sass_tcgen05", 0)):
            out["flags"].append(flag)
            if "local_spill_bytes" in flag:
                static_fail["local_spill"] += 1
            elif "I-cache" in flag:
                static_fail["icache"] += 1
            elif "tcgen05" in flag:
                static_fail["tcgen05"] += 1
        # One stable unit per metric so --diff never hides a spill drop behind
        # a unit flip: spill bytes and SASS instrs always (when seen), and a
        # registers row only when a ptxas -v block or a cuobjdump table actually
        # reported one. A `--dump-sass` section carries no register count, and
        # `cuda_resources` leaves the key unset there — emitting it would print
        # a fabricated "0 registers" that reads as a measured zero.
        note = "; ".join(note_bits) or None
        has_regs = k.get("registers") is not None
        if has_regs:
            out["attribution"].append(_att("gpu", label, regs, "registers", src,
                                           share=None, note=note))
        out["attribution"].append(_att("gpu", f"{label} spill bytes", spills,
                                       "spill-B", src, share=None))
        if k["sass_instrs"]:
            # the SASS counters (instrs, local ops, BAR ops) stay readable even
            # when there is no register row to hang them on.
            out["attribution"].append(_att("gpu", f"{label} SASS instrs",
                                           k["sass_instrs"], "instrs", src, share=None,
                                           note=None if has_regs else note))
        if k.get("compile_ms"):
            compile_ms_total += k["compile_ms"]

    # Evidence envelope (knife port, #14477): ops the model does not
    # interpret print verbatim under unknowns — never guessed; a kernel
    # with no SASS lines is "analysis not run", never zero instructions.
    unknowns, limitations = [], []
    for (name, arch), k in kernels.items():
        label = f"{name} [{arch}]" if arch else name
        ops = sorted(set(k.get("unmodeled_ops", [])))
        if len(ops) > 96:
            ops, truncated = ops[:96], len(ops) - 96
            limitations.append(f"{label}: unmodeled opcode list truncated "
                               f"({truncated} more mnemonics)")
        if ops:
            unknowns.append({"what": "unmodeled SASS opcodes",
                             "kernel": label, "values": ops})
        if not k["sass_instrs"]:
            unknowns.append({"what": "SASS instruction mix",
                             "kernel": label,
                             "values": ["analysis not run — no dump-sass "
                                        "section for this kernel"]})
        if k.get("registers") is None:
            # A dump-sass section alone carries no register count. Say so
            # rather than let the absent key read as a measured zero.
            unknowns.append({"what": "register count",
                             "kernel": label,
                             "values": ["unmeasured — no ptxas -v block or "
                                        "cuobjdump resource table for this kernel"]})
    if unknowns or limitations:
        limitations.append("opcode model reads LDL/STL and BAR only; every "
                           "other SASS mnemonic is recorded verbatim under "
                           "evidence.unknowns")
        out["evidence"] = {"unknowns": unknowns, "limitations": limitations}

    if compile_ms_total:
        out["compile"].append(_comp("gpu", "ptxas compile time", round(compile_ms_total, 3),
                                    "ms", src))
    out["compile"].append(_comp("gpu", "kernels with resource stats", len(kernels), "kernels", src))
    out["flags"].extend(local_reasons)
    if local_ok is not None:
        out["meta"]["local_ok"] = local_ok
    if any(static_fail.values()):
        out["meta"]["static_check_failures"] = static_fail
    return out


# Ampere+ SchedulerStats stall reasons and the bounded transform each one points at
# (cuda-xray's playbook "stall-to-transform menu").
_STALL_HINT = {
    "long_scoreboard": "DRAM/L2 latency exposed — coalesce, prefetch or double-buffer loads",
    "short_scoreboard": "shared-memory latency — pad strides or swizzle to kill bank conflicts",
    "barrier": "__syncthreads imbalance — double-buffer tiles or rebalance warps",
    "mio_throttle": "MIO queue saturated — widen SMEM ops, hoist LUTs to registers",
    "lg_throttle": "LSU queue full of narrow global ops — coalesce to 128-bit loads",
    "wait": "fixed-latency dependency chains — unroll and interleave independent work",
    "math_pipe_throttle": "math pipe saturated — cut FLOPs/thread or use tensor cores",
    "not_selected": "issue-bound at healthy occupancy — cut instructions, raising occupancy will not help",
    "drain": "warps draining at exit",
    "selected": "issuing — no stall",
    "branch_resolving": "divergent branch resolution — straighten control flow",
    "no_instruction": "instruction fetch misses — L1 I-cache thrash",
    "tex_throttle": "texture/LSU pipe saturated",
    "sleeping": "warps parked by a sync primitive",
    "imc_miss": "immediate-constant cache miss",
    "dispatch_stall": "dispatch port blocked",
    "css_throttle": "constant-space pipe saturated",
    "misc": "miscellaneous stall",
}


def _bytes_note(b):
    if _finite(b):
        for div, unit in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
            if b >= div:
                return f"{b / div:.1f} {unit} moved"
    return f"{_g(b)} B moved"


def _stall_rows(out, ks, name, src, used, alt=None):
    """Attribution row + flag for a receipt's warp-stall counters (`top_stalls`, dominant first).
    Returns 1 when a row was emitted, so a kernels list without stalls falls back to the
    receipt's summary-level top_stalls. `used` holds emitted labels: --diff folds rows with the
    same key, so a duplicate kernel name gets a disambiguating suffix instead of summing."""
    # _finite, not bare isinstance: a float NaN passes isinstance but poisons the
    # ranking (-nan compares False), so a NaN row could land dominant and the
    # `>= 25.0` flag would silently fail open on it
    stalls = [s for s in ks.get("top_stalls") or []
              if isinstance(s, dict) and (type(s.get("value")) is int or _finite(s.get("value")))]
    pct = [s for s in stalls if s.get("unit") == "%"]
    if pct:
        stalls = pct  # one stable unit so --diff sees a real change, not a unit flip
    stalls.sort(key=lambda s: -s["value"])
    if not stalls:
        return 0
    dom = stalls[0]
    stall = str(dom.get("stall") or "?")
    hint = _STALL_HINT.get(stall)
    bits = [f"{s.get('stall', '?')} {_g(s['value'])}{s.get('unit') or ''}" for s in stalls[:4]]
    note = "; ".join(bits) + (f" — {hint}" if hint else "")
    label = f"{name} warp stall"
    if label in used:
        label = f"{label} [{alt or '?'}]"
    used.add(label)
    out["attribution"].append(_att("gpu", label, dom["value"], dom.get("unit") or "?", src,
                                   share=None, note=note))
    if dom.get("unit") == "%" and dom["value"] >= 25.0 and hint \
            and not stall.startswith(("selected", "drain")):
        out["flags"].append(f"{label}: dominant warp stall {stall} {_g(dom['value'])}% — {hint}")
    return 1


def _cuda_profile(d, path):
    """cuda-xray `profile --out` (Nsight Systems timeline summary + Nsight Compute kernel metrics)."""
    src = _src(path)
    tl, chip = d.get("timeline") or {}, d.get("chip")
    out = {"tool": "cuda-xray", "kind": "profile", "attribution": [], "headroom": [], "timeline": [],
           "flags": [str(w) for w in d.get("warnings") or []],
           "meta": {"chip": chip.get("chip_id") if isinstance(chip, dict) else chip, "ok": d.get("ok")}}
    kernels = _dicts(tl.get("top_kernels"))
    for k in kernels:
        share = k.get("exclusive_share_pct")
        share = k.get("raw_share_pct") if share is None else share
        out["attribution"].append(_att(
            "gpu", k.get("short_name") or k.get("kernel") or "?", _us_to_ms(k.get("total_us")), "ms", src,
            share=round(share / 100.0, 4) if _finite(share) else None,
            note=f"{k.get('calls')} calls, avg {k.get('avg_us')} us; share of the GPU trace span"))
    for m in _dicts(tl.get("memory_ops"))[:4]:
        share = m.get("share_pct")
        out["attribution"].append(_att("gpu", m.get("name") or "memory op", _us_to_ms(m.get("total_us")),
                                       "ms", src, share=round(share / 100.0, 4) if _finite(share) else None,
                                       note=f"{m.get('calls')} calls"))
    wall = tl.get("wall_span_us")
    busy_ms = _us_to_ms(tl.get("gpu_busy_us"))
    if busy_ms is not None or (isinstance(wall, (int, float)) and not isinstance(wall, bool) and wall):
        out["timeline"].append({"track": "gpu", "label": None,
                                "spans": kernel_counters.total(*(k.get("calls") for k in kernels)),
                                "busy_ms": busy_ms, "wall_ms": _us_to_ms(wall),
                                "busy_pct": tl.get("gpu_busy_pct") if busy_ms is not None else None,
                                "median_us": None, "p99_us": None, "prov": "measured", "src": src})
        if tl.get("gpu_busy_pct") is not None:
            out["headroom"].append(_head("GPU busy in the trace span", tl["gpu_busy_pct"], 100.0, "%", src,
                                         note=f"{tl.get('gap_count')} idle gaps, largest "
                                              f"{tl.get('largest_gap_us')} us"))
    if tl.get("note"):
        out["flags"].append(str(tl["note"]))
    ncu = d.get("kernel_metrics") or {}
    if not isinstance(ncu, dict):
        ncu = {}
    stall_rows = 0
    used_labels = set()
    for i, k in enumerate(_dicts(ncu.get("kernels"))):
        name = k.get("short_name") or k.get("kernel") or "?"
        sol = [k.get(key) for key in ("sol_bw_pct", "sol_memory_pct", "sol_compute_pct")
               if _finite(k.get(key))]
        if sol:
            bits = []
            if _finite(k.get("achieved_occupancy_pct")):
                bits.append(f"occupancy {k['achieved_occupancy_pct']}%")
            if _finite(k.get("l1_hit_pct")):
                bits.append(f"L1 hit {k['l1_hit_pct']}%")
            if _finite(k.get("l2_hit_pct")):
                bits.append(f"L2 hit {k['l2_hit_pct']}%")
            dram = k.get("dram_bytes")
            if type(dram) is int or _finite(dram):
                bits.append(_bytes_note(dram))
            out["headroom"].append(_head(f"SOL headroom {name}", max(sol), 100.0, "% SOL", src,
                                         note="; ".join(bits) or None))
        roof = k.get("roofline") if isinstance(k.get("roofline"), dict) else {}
        floor, took = roof.get("roofline_floor_us"), roof.get("duration_us")
        if _finite(floor) and _finite(took) and floor > 0 and took > 0:
            bits = [f"DRAM {roof.get('achieved_dram_bw_gbs')} of {roof.get('peak_bw_gbs')} GB/s"]
            if roof.get("dram_amplification_ratio") is not None:
                bits.append(f"{roof['dram_amplification_ratio']}x the ideal bytes")
            out["headroom"].append(_head(f"{name} launches/s at the DRAM floor", 1e6 / took, 1e6 / floor, "launches/s",
                                         src, prov="modeled", note="; ".join(bits)))
            if took < floor:
                out["flags"].append(f"{name}: measured time beats the modeled DRAM floor; check the chip and the bytes")
        stall_rows += _stall_rows(out, k, name, src, used_labels,
                                  k.get("id") or k.get("kernel") or str(i))
    if not stall_rows:
        _stall_rows(out, ncu, "primary kernel", src, used_labels)  # summary-only receipts
    return out


def _ncu_csv(text, path):
    src = _src(path)
    launches = ncu_counters.parse(text)
    attribution = [_att("gpu", label, value, unit, src, prov=prov, note=note)
                   for label, value, unit, prov, note in ncu_counters.rows(launches)]
    if not attribution:
        return None
    return {"tool": "nsight-compute", "kind": "ncu-counters", "attribution": attribution,
            "headroom": [], "flags": [],
            "meta": {"launches": len(launches)},
            "evidence": {"limitations": [("Nsight Compute profiles individual launches; "
                                          "these counters do not measure application time or overlap.")]}}


def _ncu_source_csv(text, path):
    scopes = ncu_source.parse(text)
    if not scopes:
        return None
    src = _src(path)
    flags = [f"{scope.name} [source {i}]: repeated PCs in {scope.duplicate_pcs} row(s); counted the first observation"
             for i, scope in enumerate(scopes, 1) if scope.duplicate_pcs]
    return {"tool": "nsight-compute", "kind": "ncu-source-counters",
            "attribution": [_att("gpu", label, value, unit, src, note=note)
                            for label, value, unit, note in ncu_source.rows(scopes)],
            "headroom": [], "flags": flags,
            "evidence": {"limitations": [
                "Hotspots are the five highest observed PCs per counter and source table. Stalls may be charged to a waiter, not the cause.",
                "All-cycle and not-issued samples overlap; do not add them. Shared bank conflicts are not register-file events.",
            ]}}


def _kernel_roofline_report(d, path):
    report = kernel_roofline.analyze(d)
    src = _src(path)
    prov = report["capture"]["prov"]
    calibration_prov = report["capture"]["calibration"]["prov"]
    roof_prov = "demo" if "demo" in (prov, calibration_prov) else "replay" if prov == "replay" else "modeled"
    rows, roofs = [], []
    for row in report["dispatches"]:
        name = row["name"]
        rows.append(_att("gpu", f"{name} · GPU duration", row["gpu_us"], "µs", src, prov=prov, note=row["source"]))
        if row["roof_gflops"]:
            roofs.append(_head(f"{name} · {row['ideal_roof']} roof", row["achieved_gflops"], row["roof_gflops"],
                               "GFLOP/s", src, prov=roof_prov,
                               note="Compute and off-chip traffic only, not an occupancy scaling estimate"))
    return {"tool": "coreglass", "kind": "kernel-roofline", "attribution": rows, "headroom": roofs,
            "flags": [line.strip() for line in kernel_roofline.describe(report).splitlines()]}


def _cuda_trace(d, path):
    """cuda-xray `analyze-trace --out`: the profile's hotspots mapped to source files."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "trace-analysis", "attribution": [], "headroom": [], "flags": [],
           "meta": {"chip": d.get("chip"), "arch": d.get("arch"), "share_scope": d.get("share_scope")}}
    for h in _dicts(d.get("hotspots")):
        share = h.get("app_e2e_share_pct")
        share = h.get("gpu_span_share_pct") if share is None else share
        matched = (h.get("source_matches") or {}).get("matched")
        out["attribution"].append(_att(
            "gpu", h.get("short_name") or h.get("base_name") or "?", _us_to_ms(h.get("total_us")), "ms",
            src, share=round(share / 100.0, 4) if _finite(share) else None,
            note=f"{h.get('calls')} calls; source {'matched' if matched else 'not matched'}"))
    if _finite(d.get("host_gap_pct")) and d["host_gap_pct"]:
        out["flags"].append(f"GPU idle {d['host_gap_pct']}% of the trace span (gaps between kernels)")
    return out


def _cuda_inst_count(inst, key):
    """One SASS instruction counter (`local_loads`, `tma_count`, `fp8_ops`, ...) as a number or None."""
    if not isinstance(inst, dict):
        return None
    v = inst.get(key)
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _cuda_width_total(inst, key):
    """The `total` of a width-bucketed counter (`global_loads`, `shared_stores`, ...) or None."""
    if not isinstance(inst, dict):
        return None
    bucket = inst.get(key)
    if not isinstance(bucket, dict):
        return None
    v = bucket.get("total")
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _cuda_analyze(d, path):
    """cuda-xray `analyze --out` (`cuda-xray-analyze/1`): per-kernel resources, the SASS instruction
    census, the occupancy ladder and labeled heuristics.

    The producer reports more than the spill/register pressure rows this parser ranks: a kernel whose
    ptxas block was unavailable still carries SASS local-load/store counts, an occupancy model that says
    how many registers to cut to gain a block per SM, and an `unavailable_fields` /
    `unavailable_reasons` map naming every counter it could not measure. Those land here as rows,
    headroom and evidence unknowns — a null counter is an unknown, never a zero."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "analyze", "attribution": [], "headroom": [],
           "flags": [], "meta": {"arch": d.get("arch"), "chip": d.get("chip")}}
    total_spills = 0
    unknowns, limitations = [], []
    kernel_facts = []
    static_fail = {"local_spill": 0, "icache": 0, "tcgen05": 0}
    out["kernels"] = []
    for k in d.get("kernels") or []:
        if not isinstance(k, dict):
            continue
        name = k.get("short_name") or k.get("name") or k.get("kernel", "?")
        inst = k.get("instructions") if isinstance(k.get("instructions"), dict) else {}
        local_ops = (_cuda_inst_count(inst, "local_loads") or 0) + (_cuda_inst_count(inst, "local_stores") or 0)
        # ptxas spills and SASS local ops are two independent measurements of the
        # same traffic. A receipt whose ptxas block was unavailable reports null
        # spill counts but real local-load/store instructions; reading only the
        # null spill keys loses the spill entirely.
        spills = (k.get("spill_stores") or 0) + (k.get("spill_loads") or 0)
        total_spills += spills
        occ = k.get("occupancy") or {}
        occ_pct = (occ.get("theoretical_occupancy_pct") if isinstance(occ, dict) else None)
        if occ_pct is None and isinstance(occ, (int, float)):
            occ_pct = occ
        regs = k.get("registers")
        arch = k.get("arch") or d.get("arch")
        out["kernels"] += kernel_counters.kernel(
            f"{name} [{arch}]" if arch else name, src, ident=f"{k.get('name') or k.get('kernel') or name} [{arch}]",
            registers=regs, spill_ops=kernel_counters.total(k.get("spill_stores"), k.get("spill_loads")),
            local_bytes=k.get("local_mem_bytes"), occupancy=occ_pct,
            local_ops=kernel_counters.total(_cuda_inst_count(inst, "local_loads"), _cuda_inst_count(inst, "local_stores")),
            instructions=_cuda_inst_count(inst, "total_instructions"))
        local_b = k.get("local_mem_bytes") or 0
        if not spills and local_ops:
            out["flags"].append(f"{name}: {local_ops} SASS local-memory ops (loads "
                                f"{_cuda_inst_count(inst, 'local_loads')}, stores "
                                f"{_cuda_inst_count(inst, 'local_stores')}) with no ptxas spill count — "
                                f"{k.get('stack_bytes') or 0} B stack frame; local traffic is real even "
                                "when the spill bytes are unmeasured")
        if spills:
            out["flags"].append(f"{name}: {spills} spill ops (stores {k.get('spill_stores')}, "
                                f"loads {k.get('spill_loads')}), {local_b} B local memory")
        if regs and regs >= 128:
            out["flags"].append(f"{name}: {regs} registers — occupancy cliff risk on "
                                f"{d.get('arch', '?')}")
        if local_b:
            out["flags"].append(f"{name}: {local_b} B local memory per thread")
        # Workbook #248: static local_spill_bytes==0 / 128 KiB L1 I-cache /
        # tcgen05-on-SM120 checks over the receipt's per-kernel facts.
        tensor = inst.get("tensor_ops") if isinstance(inst.get("tensor_ops"), dict) else {}
        for flag in bench_gates.cuda_static_checks(
                name, k, arch=k.get("arch") or d.get("arch"),
                instr_count=_cuda_inst_count(inst, "total_instructions"),
                tcgen05_ops=tensor.get("tcgen05") or 0):
            out["flags"].append(flag)
            if "local_spill_bytes" in flag:
                static_fail["local_spill"] += 1
            elif "I-cache" in flag:
                static_fail["icache"] += 1
            elif "tcgen05" in flag:
                static_fail["tcgen05"] += 1
        heur = k.get("heuristics") or []
        if isinstance(heur, dict):
            heur = [{"name": kk, "severity": vv} for kk, vv in heur.items()]
        for h in heur if isinstance(heur, list) else []:
            if not isinstance(h, dict):
                continue
            sev = str(h.get("severity", "")).lower()
            msg = str(h.get("message", ""))
            if sev in ("high", "medium") or any(
                    w in f"{h.get('name') or ''} {msg}".lower()
                    for w in ("spill", "occup", "roofline", "bound", "local")):
                out["flags"].append(f"{name}: {h.get('name', 'heuristic')} "
                                    f"[{sev or '?'}] — {msg[:160]}")
        if spills or (regs and regs >= 128) or local_b:
            note = f"{regs or '?'} regs"
            if occ_pct is not None:
                note += f", occupancy {occ_pct}"
            if local_b and not spills and not (regs and regs >= 128):
                note += f", {local_b} B local"
            out["attribution"].append(_att(
                "gpu", name,
                spills or (regs if regs and regs >= 128 else 0) or local_b,
                "spill-ops" if spills else ("registers" if regs and regs >= 128 else "bytes"),
                src, note=note))
        kernel_facts.append((name, k, occ, occ_pct, inst))

    # The producer reports one record per *template instantiation*, and demangles them
    # all to one short_name (a fattn cubin yields 36 records named flash_attn_ext_vec).
    # One row per record would repeat the same label a dozen times and bury the rest of
    # the report, so the census sums per name — the kernel the lane patches is the name.
    census, narrow_by_name = {}, {}
    for name, _k, _occ, _pct, inst in kernel_facts:
        if not inst:
            continue
        slot = census.setdefault(name, {"instantiations": 0, "source": inst.get("source"),
                                       "counters": {}, "tensor": {}, "widths": {}})
        slot["instantiations"] += 1
        for key in ("async_copy_count", "tma_count", "tma_control_count", "pdl_count",
                    "shfl_count", "atomic_count", "bar_sync_count", "total_instructions",
                    "fp8_ops", "nvfp4_ops"):
            n = _cuda_inst_count(inst, key)
            if n is not None:
                slot["counters"][key] = slot["counters"].get(key, 0) + n
        for bucket_key in ("global_loads", "global_stores", "shared_loads", "shared_stores"):
            bucket = inst.get(bucket_key) if isinstance(inst.get(bucket_key), dict) else {}
            for width in ("128b", "64b", "32b", "16b", "8b", "other"):
                n = bucket.get(width)
                if isinstance(n, int) and not isinstance(n, bool):
                    slot["widths"][f"{bucket_key}.{width}"] = (
                        slot["widths"].get(f"{bucket_key}.{width}", 0) + n)
        tensor = inst.get("tensor_ops") if isinstance(inst.get("tensor_ops"), dict) else {}
        for cls, n in tensor.items():
            if isinstance(n, int) and not isinstance(n, bool) and n:
                slot["tensor"][cls] = slot["tensor"].get(cls, 0) + n
        # narrow global loads per name, for the coalescing share below
        slots = narrow_by_name.setdefault(name, [0, 0])
        gl = inst.get("global_loads") if isinstance(inst.get("global_loads"), dict) else {}
        for width in ("64b", "32b", "16b", "8b", "other"):
            n = gl.get(width)
            if isinstance(n, int) and not isinstance(n, bool):
                slots[0] += n
        total_loads = _cuda_width_total(inst, "global_loads")
        if total_loads:
            slots[1] += total_loads

    for name, slot in census.items():
        bits = []
        for key, label in (("async_copy_count", "async copies"), ("tma_count", "TMA ops"),
                           ("tma_control_count", "TMA control ops"), ("pdl_count", "PDL ops"),
                           ("shfl_count", "SHFL ops"), ("atomic_count", "atomics"),
                           ("bar_sync_count", "BAR.SYNC ops")):
            n = slot["counters"].get(key)
            if n:
                bits.append(f"{n} {label}")
        for key, label in (("global_loads", "global loads"), ("global_stores", "global stores"),
                           ("shared_loads", "shared loads"), ("shared_stores", "shared stores")):
            total = sum(v for kk, v in slot["widths"].items() if kk.startswith(key + "."))
            if total:
                bits.append(f"{total} {label}")
        if slot["tensor"]:
            bits.append("tensor: " + ", ".join(f"{n} {cls}" for cls, n in
                                               sorted(slot["tensor"].items(), key=lambda kv: -kv[1])))
        for key, label in (("fp8_ops", "FP8 ops"), ("nvfp4_ops", "NVFP4 ops")):
            n = slot["counters"].get(key)
            if n:
                bits.append(f"{n} {label}")
        total = slot["counters"].get("total_instructions")
        if total is None:
            continue
        note = "; ".join(bits) or "no bucketed ops"
        if slot["instantiations"] > 1:
            note += f"; summed over {slot['instantiations']} instantiations"
        if slot["source"]:
            note += f" [{slot['source']}]"
        out["attribution"].append(_att("gpu", f"{name} SASS census", total, "instrs", src, note=note))
    for name, (narrow, gl_total) in narrow_by_name.items():
        # A narrow-access share is the coalescing smell the producer's heuristic names
        # but does not quantify: loads narrower than 128 b as a share of all global loads.
        if not (narrow and gl_total and _finite(narrow) and _finite(gl_total)):
            continue
        out["attribution"].append(_att(
            "gpu", f"{name} narrow global loads", narrow, "loads", src,
            share=round(narrow / gl_total, 4),
            note=f"{round(100.0 * narrow / gl_total, 1)}% of {gl_total} global loads are "
                 "under 128 b; rule: width buckets / total"))
    # The occupancy model names the cliff: how many registers to cut to gain a block
    # per SM, and what still caps it afterwards. That is the actionable headroom, and
    # it is already a factor (blocks after / active blocks). Instantiations of one
    # kernel share a short_name, so keep one row per name: the worst (lowest) occupancy,
    # since that is the one a lane must fix first.
    cliffs = {}
    for name, k, occ, occ_pct, _inst in kernel_facts:
        cliff = occ.get("next_register_cliff") if isinstance(occ, dict) else None
        if not isinstance(cliff, dict):
            continue
        after = cliff.get("net_occupancy_after_pct")
        if not isinstance(after, (int, float)) or isinstance(after, bool):
            continue
        if not isinstance(occ_pct, (int, float)) or isinstance(occ_pct, bool) or after <= occ_pct:
            continue
        prev = cliffs.get(name)
        if prev is None or occ_pct < prev[1]:
            cliffs[name] = (k, occ_pct, cliff, occ)
    for name, (k, occ_pct, cliff, occ) in cliffs.items():
        out["headroom"].append(_head(
            f"occupancy at {cliff.get('target_registers')} regs ({name})",
            occ_pct, round(cliff["net_occupancy_after_pct"], 2), "%", src, prov="modeled",
            note=(f"cap {cliff.get('target_registers')} regs from {k.get('registers')} "
                  f"(-{cliff.get('registers_to_save')}), giving "
                  f"{cliff.get('net_active_blocks_after')}/{occ.get('max_blocks_per_sm')} blocks/SM"
                  + (f"; still capped by {', '.join(cliff['other_constraints_blocking'])}"
                     if cliff.get("other_constraints_blocking") else ""))))

    # `unavailable_fields` / `unavailable_reasons` name every counter this receipt could
    # not measure: unknowns, one entry per distinct (kernel, field set), never a zero.
    unmeasured = {}
    for name, k, _occ, _pct, _inst in kernel_facts:
        missing = [f for f in (k.get("unavailable_fields") or []) if isinstance(f, str)]
        if not missing:
            continue
        reasons = k.get("unavailable_reasons") or {}
        key = (k.get("short_name") or k.get("kernel") or name, tuple(missing))
        unmeasured.setdefault(key, [f"{f} ({reasons[f]})" if reasons.get(f) else f
                                    for f in missing])
    for (kernel, missing), values in unmeasured.items():
        unknowns.append({"what": "analyze counters unavailable",
                         "kernel": kernel, "values": values})
        limitations.append(f"{kernel}: {len(missing)} counter(s) unmeasured in this receipt "
                           f"({', '.join(missing[:6])}{', ...' if len(missing) > 6 else ''})")
    if total_spills:
        out["flags"].insert(0, f"{total_spills} total spill ops across {d.get('kernel_count', '?')} kernels")
    vsg = d.get("verify_sync_gate")
    if isinstance(vsg, dict):
        _apply_verify_sync_gate(out, vsg, src, scope="analyze-summary")
    for k in _dicts(d.get("kernels")):
        kg = k.get("verify_sync_gate")
        if not isinstance(kg, dict) or not kg.get("applicable"):
            continue
        name = k.get("short_name") or k.get("name") or "?"
        prims = kg.get("detected_primitives") or []
        tpls = kg.get("matched_templates") or kg.get("recommended_templates") or []
        prim_s = ", ".join(str(p) for p in prims[:8]) or "sync primitives"
        tpl_s = f"; litmus templates: {', '.join(str(t) for t in tpls)}" if tpls else ""
        out["flags"].append(
            f"{name}: verify-sync applicable ({prim_s}){tpl_s} — run cuda-xray verify-sync before GPU")
        cmds = kg.get("recommended_commands") or []
        if cmds:
            out["flags"].append(f"{name}: suggested — {cmds[0][:200]}")
    if unknowns or limitations:
        out["evidence"] = {"unknowns": unknowns, "limitations": limitations}
    if any(static_fail.values()):
        out["meta"]["static_check_failures"] = static_fail
    return out


def _lachesis_verify_flags(d):
    """Normalize cuda-xray Lachesis receipts into coreglass xray flags."""
    flags = []
    vstat = str(d.get("verification_status") or d.get("status") or "")
    ok = bool(d.get("ok"))
    code = str(d.get("code") or "")
    if code == "EVTCHK_NOT_FOUND":
        flags.append("Lachesis pre-gate blocked: evtchk binary not found (see cuda-xray verify-sync --install-hint)")
    if vstat == "DECODED_NO_LITMUS_MATCH" and ok:
        flags.append(
            "Lachesis decode OK but no curated litmus template matched — proof_linkage abstract_model_only; "
            "run Mode B templates or --allow-blackwell-shims before claiming sync safety")
    if vstat.startswith("BLOCKED") or (not ok and vstat):
        flags.append(f"Lachesis verify-sync {vstat or 'BLOCKED'}: {d.get('refusal_reason') or d.get('hint') or code}")
    if d.get("numerical_equivalence_verified") is False:
        flags.append("numerical_equivalence_verified=false (sync/decode scope only)")
    if d.get("runtime_verified") is False:
        flags.append("runtime_verified=false (CPU pre-gate only)")
    wc = d.get("warning_counts") or {}
    if isinstance(wc, dict):
        for key, n in sorted(wc.items()):
            if n:
                flags.append(f"Lachesis warning_counts.{key}={n}")
    for w in d.get("warnings") or []:
        flags.append(f"Lachesis: {w}")
    return flags


def _apply_verify_sync_gate(out, vsg, src, *, scope):
    if not vsg.get("applicable"):
        reason = vsg.get("reason") or "not applicable"
        out["flags"].append(f"verify-sync skipped ({scope}): {reason}")
        return
    kernels_n = vsg.get("kernels_with_sync") or vsg.get("applicable_kernel_count")
    prims = vsg.get("union_primitives") or vsg.get("detected_primitives") or []
    prim_s = ", ".join(str(p) for p in prims[:10]) if prims else "sync primitives"
    note = f"union primitives: {prim_s}"
    if kernels_n is not None:
        note = f"{kernels_n} kernel(s); {note}"
    out["attribution"].append(_att(
        "host", f"verify-sync gate ({scope})", kernels_n or len(prims) or 1,
        "kernels" if kernels_n is not None else "primitives", src, note=note))
    tpls = vsg.get("union_templates") or vsg.get("matched_templates") or []
    if tpls:
        out["flags"].append(
            f"verify-sync recommended litmus templates ({scope}): {', '.join(str(t) for t in tpls[:12])}")


def _cuda_verify_sync(d, path):
    src = _src(path)
    vstat = d.get("verification_status") or d.get("status")
    out = {
        "tool": "cuda-xray", "kind": "verify-sync",
        "attribution": [], "headroom": [], "flags": [],
        "meta": {
            "verification_status": vstat,
            "ok": d.get("ok"),
            "mode": d.get("mode"),
            "decode_mode": d.get("decode_mode"),
            "entry": d.get("entry"),
            "evtchk_source": d.get("evtchk_source"),
            "verification_scope": d.get("verification_scope"),
        },
    }
    elapsed = d.get("elapsed_ms")
    if elapsed is not None:
        out["attribution"].append(_att("host", "verify-sync CPU time", elapsed, "ms", src))
    tpls = d.get("matched_templates") or []
    if tpls:
        out["flags"].append(f"matched litmus templates: {', '.join(str(t) for t in tpls)}")
    failed = d.get("failed_templates") or []
    for ft in failed:
        if isinstance(ft, dict):
            out["flags"].append(
                f"litmus template {ft.get('template')}: {ft.get('status') or ft.get('reason')}")
    out["flags"].extend(_lachesis_verify_flags(d))
    if d.get("ok") and str(vstat) in ("VERIFIED_LITMUS_CLEAN", "VERIFIED"):
        out["flags"].insert(0, f"Lachesis pre-gate clean ({vstat}); evtchk_source={d.get('evtchk_source')}")
    return out


def _cuda_dev_check(d, path):
    src = _src(path)
    verdict = d.get("verdict") or ("GO_TO_GPU" if d.get("ok") else "FIX_BEFORE_GPU")
    out = {
        "tool": "cuda-xray", "kind": "dev-check",
        "attribution": [], "headroom": [], "flags": [],
        "meta": {
            "verdict": verdict,
            "ok": d.get("ok"),
            "arch": d.get("arch"),
            "kernel": d.get("short_name") or d.get("kernel"),
            "input": d.get("input"),
        },
    }
    if d.get("elapsed_ms") is not None:
        out["attribution"].append(_att("host", "dev-check CPU time", d["elapsed_ms"], "ms", src))
    res = d.get("resources") or {}
    spills = (res.get("spill_stores") or 0) + (res.get("spill_loads") or 0)
    regs = res.get("registers")
    if regs is not None:
        out["attribution"].append(_att("gpu", "registers", regs, "regs", src))
    if spills:
        out["attribution"].append(_att("gpu", "spill traffic", spills, "spill-ops", src))
    occ = res.get("theoretical_occupancy_pct")
    out["kernels"] = kernel_counters.kernel(
        out["meta"]["kernel"] or "kernel", src, registers=regs, occupancy=occ,
        spill_ops=kernel_counters.total(res.get("spill_stores"), res.get("spill_loads")))
    if occ is not None:
        out["attribution"].append(_att("gpu", "theoretical occupancy", occ, "%", src,
                                       note=res.get("occupancy_limiter")))
    vs = d.get("verify_sync") or {}
    if vs:
        vstat = vs.get("verification_status") or vs.get("status")
        out["meta"]["verify_sync_status"] = vstat
        if vs.get("elapsed_ms") is not None:
            out["attribution"].append(_att(
                "host", "nested verify-sync", vs["elapsed_ms"], "ms", src, note=str(vstat)))
        out["flags"].extend(_lachesis_verify_flags(vs))
    for b in d.get("blockers") or []:
        if isinstance(b, dict):
            out["flags"].append(f"[BLOCKER] {b.get('code', 'BLOCKER')}: {b.get('message', '')}")
        else:
            out["flags"].append(f"[BLOCKER] {b}")
    for w in d.get("warnings") or []:
        if isinstance(w, dict):
            out["flags"].append(f"[WARNING] {w.get('code', 'WARN')}: {w.get('message', '')}")
        else:
            out["flags"].append(f"[WARNING] {w}")
    if verdict != "GO_TO_GPU":
        out["flags"].insert(0, f"dev-check verdict {verdict} — do not run on GPU until blockers cleared")
    return out


def _cuda_dossier(d, path):
    src = _src(path)
    gate = d.get("gate") or {}
    out = {"tool": "cuda-xray", "kind": "dossier", "attribution": [], "headroom": [],
           "flags": [], "meta": {"kernel": d.get("kernel"), "arch": d.get("arch"),
                                 "gate_status": gate.get("status"),
                                 "authorized": d.get("authorized")}}
    # SOL split: how saturated each roofline axis already is.
    for key, label in (("sol_bw_pct", "DRAM bw SOL"), ("sol_memory_pct", "memory SOL"),
                       ("sol_compute_pct", "SM SOL")):
        v = gate.get(key)
        if v is not None:
            out["attribution"].append(_att("gpu", label, v, "% SOL", src))
    max_sol = gate.get("max_sol_pct")
    if max_sol is not None:
        out["headroom"].append(_head(
            f"SOL headroom {d.get('kernel', '?')}", max_sol, 100.0, "% SOL", src,
            note=f"gate {gate.get('status')}; e2e share {gate.get('e2e_share_pct')}%; "
                 f"policy: {gate.get('eligibility_policy', '')}"))
    if gate.get("e2e_share_pct") is not None:
        out["attribution"].append(_att("host", "verified app e2e share",
                                       gate["e2e_share_pct"], "%", src))
    for w in gate.get("warnings") or []:
        out["flags"].append(str(w))
    if gate.get("status") and str(gate.get("status")).startswith("BLOCK"):
        out["flags"].append(f"dossier gate {gate.get('status')}: {gate.get('reason', '')}")
    return out


def _cuda_world(d, path):
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "world-model", "attribution": [], "headroom": [],
           "flags": [], "meta": {"target": d.get("canonical_target") or d.get("target"),
                                 "arch": d.get("arch")}}
    attempts = _dicts(d.get("attempts"))
    by_status = {}
    for a in attempts:
        st = str(a.get("status", "?")).upper()
        by_status[st] = by_status.get(st, 0) + 1
        sol = a.get("median_sol_headroom_pct")
        if sol is None:
            sol = a.get("worst_case_sol_headroom_pct")
        if sol is not None:
            out["headroom"].append(_head(
                f"SOL headroom attempt {a.get('attempt_id', '?')}", 100.0 - sol, 100.0,
                "%", src, note=f"status {st}"))
    if by_status:
        out["attribution"].append(_att(
            "gpu", "attempts by verdict", sum(by_status.values()), "count", src,
            note=", ".join(f"{k}={v}" for k, v in sorted(by_status.items()))))
    return out


def _pick_speedup(stats):
    """Full-precision speedup when present (the tool keeps unrounded values for internal gates)."""
    if not isinstance(stats, dict):
        return None
    sp = stats.get("geom_speedup_pct_exact")
    return stats.get("geom_speedup_pct") if sp is None else sp


def _llmprobe_completions(d):
    """{arm: its completion texts} of the probe's two arms. An arm that the receipt has no text of is there
    with none. A plain list names no arm, so it is a group of its own, alone or beside the arms."""
    samples = d.get("generation_samples")
    by_arm = samples if isinstance(samples, dict) else {}
    groups = {arm: [text for given in (by_arm.get(arm), d.get(f"{arm}_completions")) if isinstance(given, list)
                    for text in given] for arm in ("baseline", "candidate")}
    if isinstance(samples, list):
        groups = {**groups, "samples": samples} if any(groups.values()) else {"samples": samples}
    return {group: [str(text or "") for text in texts] for group, texts in groups.items()}


def _attach_dally_tax(out, d, src):
    dt = d.get("dally") or d.get("dally_tax")
    if not isinstance(dt, dict):
        return
    hidden = dt.get("hidden_size")
    layers = dt.get("n_layers")
    if not isinstance(hidden, int) or not isinstance(layers, int):
        return
    batch = int(dt.get("batch", 1))
    seq = int(dt.get("seq_len", dt.get("seq", 1)))
    bpa = int(dt.get("bytes_per_activation", 2))
    per = bench_gates.dally_tax_bytes_per_layer(
        hidden_size=hidden, batch=batch, seq_len=seq, bytes_per_activation=bpa)
    total = bench_gates.dally_tax_total_bytes(
        n_layers=layers, hidden_size=hidden, batch=batch, seq_len=seq, bytes_per_activation=bpa)
    out["attribution"].append(_att(
        "gpu", "Dally tax per layer", per, "B/layer", src, prov="modeled",
        note=f"2× batch×seq×hidden×{bpa} B activation DRAM round-trip"))
    out["compile"].append(_comp("gpu", "Dally tax all layers", total, "B", src))


def _cuda_llmprobe(d, path):
    """cuda-xray `llmprobe --out` (schema "cuda-xray-llmprobe/1"): a paired ABBA probe of two LLM
    endpoints — per-arm decode tok/s, TTFT and wall medians plus the primary-metric verdict."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "llmprobe", "attribution": [], "headroom": [],
           "flags": [], "compile": [],
           "meta": {"status": d.get("status"), "mode": d.get("mode"),
                    "primary_metric": d.get("primary_metric"),
                    "blocks": d.get("blocks")}}
    for key in ("model", "context", "device", "chip"):
        if d.get(key) is not None:
            out["meta"][key] = d[key]
    if not d.get("ok"):
        errs = "; ".join(str(e) for e in (d.get("errors") or []))
        out["flags"].append(f"llmprobe {d.get('status')}: {errs[:200]}".rstrip(": "))
    parity = d.get("output_parity") or {}
    if parity.get("all_match") is False:
        out["flags"].append(
            f"output parity failed on {len(parity.get('mismatched_prompts') or [])} prompt(s)")
    drift = d.get("drift") or {}
    for v in drift.get("violations") or []:
        out["flags"].append(f"drift: {v}")
    per_block = d.get("per_block_metrics") or {}
    for metric, unit in (("decode_tok_s", "tok/s"), ("wall_ms", "ms"), ("ttft_ms", "ms")):
        arms = per_block.get(metric) or {}
        for arm in ("baseline", "candidate"):
            vals = [v for v in arms.get(arm) or [] if isinstance(v, (int, float))]
            if vals:
                out["attribution"].append(_att("gpu", f"{arm} {metric}",
                                               round(statistics.median(vals), 3), unit, src,
                                               note=f"median of {len(vals)} block means"))
    sp = _pick_speedup(d.get("primary_stats"))
    if sp is not None:
        p_st = d.get("primary_stats") or {}
        out["headroom"].append(_head(
            f"candidate {d.get('primary_metric') or 'metric'} vs baseline", round(sp, 2), None,
            "%", src,
            note=f"verdict {d.get('status')}; holm_significant={p_st.get('holm_significant')}"))
    _attach_dally_tax(out, d, src)
    if d.get("degeneration_check", True):
        # Each arm on its own: good text from the baseline says nothing about what the candidate wrote.
        reasons = [f"{arm}: {reason}" for arm, texts in _llmprobe_completions(d).items()
                   for reason in bench_gates.degeneration_gate(texts)[1][:6]]
        out["meta"]["degeneration_ok"] = not reasons
        if reasons:
            out["flags"].extend(f"degeneration gate: {reason}" for reason in reasons)
            if d.get("ok") and d.get("primary_metric") == "decode_tok_s":
                out["flags"].append(
                    "degeneration gate: decode tok/s claim is not trustworthy until outputs pass")
    return out


def _dally_tax_receipt(d, path):
    """`coreglass dally-tax --out` (schema coreglass/dally-tax/1): modeled activation DRAM bytes."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "dally-tax", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {}}
    _attach_dally_tax(out, d, src)
    return out


def _cuda_pick(d, path):
    """cuda-xray `pick --out` (schema "cuda-xray-pick/3"): palindromic ABBA kernel-variant selection —
    per-candidate paired speedup over the baseline plus the winner verdict."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "pick", "attribution": [], "headroom": [],
           "flags": [], "meta": {"status": d.get("status"), "spec_id": d.get("spec_id"),
                                 "sm_arch": d.get("sm_arch"), "winner": d.get("winner_label"),
                                 "rounds": d.get("rounds")}}
    status = d.get("status")
    if status and status != "PICKED":
        reason = d.get("reason") or "; ".join(str(e) for e in (d.get("errors") or [])[:3])
        out["flags"].append(f"pick {status}: {str(reason)[:200]}".rstrip(": "))
    drift = d.get("drift") or {}
    for v in drift.get("violations") or []:
        out["flags"].append(f"drift: {v}")
    for lbl, st in sorted((d.get("comparisons") or {}).items()):
        sp = _pick_speedup(st)
        if sp is None:
            continue
        sig = st.get("multiplicity_adjusted_significant")
        if sig is None:
            sig = (st.get("holm") or {}).get("holm_significant")
        out["attribution"].append(_att(
            "gpu", f"{lbl} vs baseline", round(sp, 2), "%", src,
            note=f"p={st.get('p_value')}; significant={sig}"))
    if d.get("winner_label"):
        wsp = _pick_speedup(d.get("winner_stats"))
        if wsp is not None:
            out["headroom"].append(_head(
                f"pick winner {d['winner_label']}", round(wsp, 2), None, "%", src,
                note=f"{d.get('rounds')} rounds vs {d.get('baseline_label') or 'baseline'}"))
    return out


def _cuda_diff_receipt(d, path):
    """cuda-xray `diff-test` receipt (schema "cuda-xray-diff-receipt/3"): bitwise/numeric parity of the
    variant set a `pick` gates on — parity outcome and pick eligibility."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "diff-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {"spec_id": d.get("spec_id"), "ok": d.get("ok"),
                                 "eligible_for_pick": d.get("eligible_for_pick"),
                                 "all_bitwise_equal": d.get("all_bitwise_equal"),
                                 "parity_mode": d.get("parity_mode")}}
    if not d.get("ok"):
        out["flags"].append(f"diff-test failed: bug_category {d.get('bug_category')}")
    elif d.get("all_bitwise_equal") is False:
        out["flags"].append("parity passed within tolerance but not bitwise equal")
    if d.get("ok") and d.get("eligible_for_pick") is False:
        out["flags"].append("parity passed but the receipt is not pick-eligible")
    variants = d.get("variants")
    n_variants = len(variants) if isinstance(variants, (dict, list)) else 0
    if n_variants:
        cases = d.get("cases_tested")
        out["attribution"].append(_att(
            "gpu", "variants verified", n_variants, "count", src,
            note=f"{len(cases) if isinstance(cases, list) else '?'} cases tested"))
    return out


def _cuda_pick_cache(d, path):
    """cuda-xray pick cache `pick.json` (schema "cuda-xray-pick-cache/3"): the per-SM index of past
    pick winners — provenance for which kernel variant a device should launch."""
    src = _src(path)
    by_sm = d.get("by_sm")
    out = {"tool": "cuda-xray", "kind": "pick-cache", "attribution": [], "headroom": [],
           "flags": [], "meta": {"sm_arches": sorted(by_sm) if isinstance(by_sm, dict) else []}}
    if not isinstance(by_sm, dict):
        out["flags"].append("pick cache has no by_sm map")
        return out
    total, winners = 0, []
    for sm, entries in sorted(by_sm.items()):
        if not isinstance(entries, dict):
            continue
        total += len(entries)
        for key, entry in list(entries.items())[:50]:
            if isinstance(entry, dict) and entry.get("winner_label"):
                winners.append(f"{sm}:{entry.get('spec_id') or key.split('::')[0]}={entry['winner_label']}")
    if total:
        out["attribution"].append(_att(
            "gpu", "cached pick winners", total, "count", src,
            note="; ".join(winners[:12])))
    return out


def _cuda_tile_ir(d, path):
    """cuda-xray `tile-ir --out` (schema "cuda-xray-tile-ir/1"): Tile IR / cubin
    visibility — which kernels a cubin carries, which were lowered through
    Tile IR, and each one's registers/spill/SASS footprint per SM."""
    src = _src(path)
    kernels = _dicts(d.get("kernels"))
    out = {"tool": "cuda-xray", "kind": "tile-ir", "attribution": [], "headroom": [],
           "flags": [], "meta": {"cubin": d.get("cubin"), "producer": d.get("producer"),
                                 "target_archs": d.get("target_archs"),
                                 "kernels": len(kernels)}, "kernels": []}
    targets = [a for a in (d.get("target_archs") or []) if isinstance(a, str)]
    tile_ir_count, archs_seen, unknowns = 0, set(), []
    for k in kernels:
        name = k.get("short_name") or k.get("name") or "?"
        arch = k.get("arch")
        label = f"{name} [{arch}]" if arch else str(name)
        if arch:
            archs_seen.add(arch)
        spills = (k.get("spill_stores") or 0) + (k.get("spill_loads") or 0)
        regs = k.get("registers") or 0
        out["kernels"] += kernel_counters.kernel(
            label, src, ident=f"{k.get('name') or name} [{arch}]", registers=k.get("registers"),
            spill_bytes=kernel_counters.total(k.get("spill_stores"), k.get("spill_loads")),
            local_bytes=k.get("local_mem_bytes"), local_ops=k.get("sass_local_ops"),
            shared_bytes=k.get("smem_bytes"), barriers=k.get("barriers"), instructions=k.get("sass_instrs"))
        note_bits = []
        for key, lab in (("registers", "regs"), ("smem_bytes", "B smem"),
                         ("local_mem_bytes", "B lmem"), ("barriers", "barriers"),
                         ("sass_instrs", "SASS instrs"), ("sass_local_ops", "local mem ops")):
            if k.get(key):
                note_bits.append(f"{k[key]} {lab}")
        ts = k.get("tile_shape")
        if isinstance(ts, dict):
            note_bits.append("tile " + "x".join(str(ts.get(x, "?")) for x in ("m", "n", "k")))
        if spills:
            out["flags"].append(f"{label}: {spills} B spill stores+loads — Tile IR kernel spills registers")
        if regs >= 128:
            out["flags"].append(f"{label}: {regs} registers — occupancy cliff risk")
        if k.get("sass_local_ops"):
            out["flags"].append(f"{label}: {k['sass_local_ops']} LDL/STL ops in SASS — "
                                "local-memory traffic")
        if k.get("tile_ir") is True:
            tile_ir_count += 1
        elif k.get("tile_ir") is False:
            out["flags"].append(f"{label}: no Tile IR provenance — PTX/SASS-only entry "
                                "inside a Tile IR cubin")
        out["attribution"].append(_att("gpu", label, k.get("registers"), "registers", src,
                                       share=None, note="; ".join(note_bits) or None))
        out["attribution"].append(_att("gpu", f"{label} spill bytes",
                                       kernel_counters.total(k.get("spill_stores"), k.get("spill_loads")),
                                       "spill-B", src, share=None))
        if k.get("sass_instrs"):
            out["attribution"].append(_att("gpu", f"{label} SASS instrs",
                                           k["sass_instrs"], "instrs", src, share=None))
        else:
            unknowns.append({"what": "SASS instruction mix", "kernel": label,
                             "values": ["analysis not run — no dump-sass section "
                                        "for this kernel"]})
    if kernels:
        out["headroom"].append(_head(
            "Tile IR provenance share", tile_ir_count, len(kernels), "kernels", src,
            note=f"{tile_ir_count} of {len(kernels)} cubin entries carry Tile IR provenance"))
    for arch in targets:
        if arch not in archs_seen:
            out["flags"].append(f"target {arch}: no cubin entry — no kernel image for this SM")
    if not kernels:
        out["flags"].append("tile-ir receipt lists no kernels — cubin visibility unavailable")
    if unknowns:
        out["evidence"] = {"unknowns": unknowns,
                           "limitations": ["opcode mix is not dumped per kernel; only "
                                           "SASS instruction and local-op counts are carried"]}
    if d.get("compile_ms"):
        out["compile"] = [_comp("gpu", "Tile IR compile time", d["compile_ms"], "ms", src)]
    return out


def _cuda_safe_kernel(d, path):
    """cuda-xray `safe-kernel --out` (schema "cuda-xray-safe-kernel/1"): the
    safe-kernel gate — zero register spills in the cubin plus output parity
    against the cuBLASLt reference, with a PASS/FAIL verdict. The verdict is
    derived from the gate evidence when the receipt omits it, and never
    upgrades past what the gates prove."""
    src = _src(path)
    gates = d.get("gates") or {}
    out = {"tool": "cuda-xray", "kind": "safe-kernel", "attribution": [], "headroom": [],
           "flags": [], "meta": {"kernel": d.get("kernel"), "arch": d.get("arch"),
                                 "tile_ir": d.get("tile_ir")}}

    zs = gates.get("zero_spill")
    if isinstance(zs, dict) and any(k in zs for k in ("spill_stores", "spill_loads",
                                                    "local_mem_bytes", "ok")):
        spills = (zs.get("spill_stores") or 0) + (zs.get("spill_loads") or 0)
        lmem = zs.get("local_mem_bytes")
        zs_ok = zs.get("ok")
        if zs_ok is None:
            zs_ok = spills == 0 and lmem in (None, 0)
        out["meta"]["zero_spill_ok"] = zs_ok
        out["attribution"].append(_att("gpu", "spill bytes", spills, "spill-B", src))
        if not zs_ok:
            out["flags"].append(f"[GATE] zero_spill FAIL: {spills} B spill stores+loads "
                                f"({lmem} B lmem) — the safe kernel leaves the "
                                "zero-spill contract")

    par = gates.get("cublaslt_parity")
    if isinstance(par, dict) and par:
        par_ok = par.get("ok")
        mismatches = par.get("mismatches")
        max_abs = par.get("max_abs_err")
        abs_tol = par.get("abs_tol") if par.get("abs_tol") is not None else par.get("tolerance")
        if par_ok is None:
            if mismatches is not None:
                par_ok = mismatches == 0
            elif max_abs is not None and abs_tol is not None:
                par_ok = max_abs <= abs_tol
        out["meta"]["cublaslt_parity_ok"] = par_ok
        ref = par.get("reference") or "cublasLt"
        for key, unit in (("max_abs_err", "abs-err"), ("max_rel_err", "rel-err")):
            if par.get(key) is not None:
                out["attribution"].append(_att("gpu", f"cuBLASLt parity {key}",
                                               par[key], unit, src))
        if isinstance(par.get("elements_checked"), (int, float)):
            out["attribution"].append(_att("gpu", "parity elements checked",
                                           par["elements_checked"], "elements", src,
                                           note=f"reference {ref}"))
        if par_ok is False:
            out["flags"].append(f"[GATE] cublaslt_parity FAIL: max_abs_err {max_abs} "
                                f"vs tol {abs_tol} ({mismatches} mismatch(es)) — "
                                "the safe kernel diverges from the cuBLASLt reference")
        elif par_ok is True and mismatches:
            out["flags"].append(f"cuBLASLt parity passed with {mismatches} tolerated "
                                "mismatch(es)")
        if max_abs is not None and abs_tol:
            out["headroom"].append(_head("cuBLASLt parity margin", max_abs, abs_tol,
                                         "abs-err", src, note=f"reference {ref}"))

    res = d.get("resources") or {}
    gate = zs if isinstance(zs, dict) else {}
    out["kernels"] = kernel_counters.kernel(
        d.get("kernel") or "kernel", src, registers=res.get("registers"), shared_bytes=res.get("smem_bytes"),
        occupancy=res.get("theoretical_occupancy_pct"), local_bytes=gate.get("local_mem_bytes"),
        spill_bytes=kernel_counters.total(gate.get("spill_stores"), gate.get("spill_loads")))
    if res.get("registers") is not None:
        out["attribution"].append(_att("gpu", "registers", res["registers"], "regs", src))
    if res.get("smem_bytes"):
        out["attribution"].append(_att("gpu", "static smem", res["smem_bytes"], "B", src))
    if res.get("theoretical_occupancy_pct") is not None:
        out["attribution"].append(_att("gpu", "theoretical occupancy",
                                       res["theoretical_occupancy_pct"], "%", src,
                                       note=res.get("occupancy_limiter")))

    perf = d.get("perf") or {}
    if perf.get("gflops") is not None:
        out["attribution"].append(_att("gpu", "safe kernel throughput", perf["gflops"],
                                       "GFLOP/s", src))
    pct = perf.get("pct_of_cublaslt")
    if pct is not None:
        out["headroom"].append(_head("safe kernel vs cuBLASLt", pct, 100.0, "%", src,
                                     note="share of cuBLASLt reference throughput"))

    verdict = d.get("verdict")
    if verdict is None:
        oks = [out["meta"][k] for k in ("zero_spill_ok", "cublaslt_parity_ok")
               if out["meta"].get(k) is not None]
        if any(v is False for v in oks):
            verdict = "FAIL"
        elif len(oks) == 2:
            verdict = "PASS"
        else:
            verdict = "UNKNOWN"
    out["meta"]["verdict"] = verdict
    if verdict != "PASS":
        out["flags"].insert(0, f"safe-kernel verdict {verdict} — not eligible to "
                               "replace the reference GEMM path")
    if not gates:
        out["flags"].append("safe-kernel receipt carries no gates — verdict is unverified")
    return out


# ---------------------------------------------------------------------------
# metal-xray
# ---------------------------------------------------------------------------

def _metal_byte_count(value):
    """A whole, nonnegative byte count from a compiler receipt, or None."""
    if type(value) is int and 0 <= value < 2**64:
        return value
    if type(value) is float and 0 <= value < 2**64 and value.is_integer():
        return int(value)
    return None


def _metal_spill_total(air):
    """An explicit total or two measured components, never a one-sided sum."""
    reported = _metal_byte_count(air.get("spill_bytes"))
    if reported is not None:
        return reported
    stores, loads = (_metal_byte_count(air.get(key)) for key in ("spill_stores", "spill_loads"))
    if stores is not None and loads is not None:
        return _metal_byte_count(stores + loads)
    return None


def _metal_groups(threads, width):
    """Lane fill describes one workgroup, not the fraction of resident SIMD groups."""
    if not threads or not width:
        return {}
    groups = (threads + width - 1) // width
    return {"wave_size": width, "threads_per_workgroup": threads, "subgroups_per_workgroup": groups,
            "lane_fill_pct": round(100 * threads / (groups * width), 1)}


def _metal_occupancy(workloads):
    """metal-xray models each workload with SIMD32. Keep the limiting workload's geometry."""
    valid = (w for w in workloads if _finite(w.get("occupancy_factor")) and 0 <= w["occupancy_factor"] <= 1)
    worst = min(valid, key=itemgetter("occupancy_factor"), default=None)
    if worst is None:
        return None
    return {"prov": "modeled", "basis": "minimum workload occupancy_factor",
            "pct": round(100 * worst["occupancy_factor"], 1),
            **_metal_groups(_metal_byte_count(worst.get("threads_per_tg")), 32)}


def _metal_group_note(occ):
    if not occ or "subgroups_per_workgroup" not in occ:
        return ""
    return (f"{occ['subgroups_per_workgroup']} subgroups/workgroup (SIMD{occ['wave_size']}, "
            f"{occ['lane_fill_pct']:g}% lane fill)")


def _metal_analyze(d, path):
    src = _src(path)
    est = d.get("cost_estimate") or {}
    air = d.get("air_profile") or {}
    fe = air.get("field_evidence") or {}
    out = {"tool": "metal-xray", "kind": "analyze", "attribution": [], "headroom": [],
           "flags": [], "meta": {"chip": d.get("chip"),
                                 "kernel": est.get("function_name") or air.get("function_name"),
                                 "family": est.get("family"),
                                 "backend": d.get("backend")}}
    for f in est.get("bottleneck_flags") or []:
        out["flags"].append(str(f))
    regs = air.get("est_live_regs_32b")
    static_tg = _metal_byte_count(air.get("static_tg_bytes"))
    pso_static_tg = _metal_byte_count(air.get("pso_static_tg_bytes"))
    shared = pso_static_tg if pso_static_tg is not None else static_tg
    if shared is None:
        shared = _metal_byte_count(air.get("disjoint_tg_peak_bytes"))
    spill = _metal_spill_total(air)
    workloads = _dicts(est.get("workload_costs"))
    occupancy = _metal_occupancy(workloads)
    kernel = out["meta"]["kernel"] or "kernel"
    resources = kernel_counters.resources(occupancy, "threadgroup", shared, spill,
                                          prov="reflection" if pso_static_tg is not None else "modeled")
    out["kernels"] = kernel_counters.kernel(
        kernel, src, resources=resources, registers=regs, max_threads=air.get("pso_max_threads_per_tg"),
        shared_bytes=shared, spill_bytes=spill, scratch_bytes=air.get("private_alloca_bytes"),
        barriers=air.get("barriers_total"))
    if occupancy:
        note = "; ".join(filter(None, (str(kernel), occupancy["basis"], _metal_group_note(occupancy))))
        out["compile"] = [_comp("shader", "modeled subgroup occupancy", occupancy["pct"], "%", src,
                                note=note, prov="modeled")]
    if regs:
        out["attribution"].append(_att(
            "gpu", "live registers (AIR proxy)", regs, "regs32", src,
            prov="modeled",
            note=fe.get("est_live_regs_32b") or
            "backward-liveness estimate, not allocated GPU registers"))
    # Explicit zero is the known no-reservation baseline for a residency cliff.
    if static_tg is not None:
        out["attribution"].append(_att("gpu", "static threadgroup", static_tg,
                                       "B", src, prov="modeled",
                                       note=fe.get("static_tg_bytes") or
                                       "static layout hypothesis, not measured"))
    if air.get("disjoint_tg_peak_bytes") is not None:
        out["attribution"].append(_att(
            "gpu", "peak threadgroup (disjoint)", air["disjoint_tg_peak_bytes"], "B", src,
            prov="modeled",
            note=(fe.get("disjoint_tg_peak_bytes") or
                  "modeled_from_static_air_cfg_branch_exclusivity") +
            "; occupancy hinges on this"))
    if air.get("disjoint_tg_reclaimable_bytes") is not None:
        out["attribution"].append(_att(
            "gpu", "reclaimable threadgroup (disjoint)",
            air["disjoint_tg_reclaimable_bytes"], "B", src, prov="modeled",
            note=(fe.get("disjoint_tg_reclaimable_bytes") or
                  "modeled_from_static_air_cfg_branch_exclusivity") +
            "; recoverable by reordering/rescheduling"))
    if air.get("private_alloca_bytes") is not None:
        out["attribution"].append(_att("gpu", "private alloca", air["private_alloca_bytes"],
                                       "B", src, prov="modeled",
                                       note=fe.get("private_alloca_bytes") or
                                       "static layout hypothesis, not measured"))
    if pso_static_tg is not None:
        out["attribution"].append(_att(
            "gpu", "PSO static threadgroup", pso_static_tg, "B", src,
            prov="reflection", note=fe.get("pso_static_tg_bytes") or
            "driver-reported PSO threadgroup memory"))
    if air.get("pso_max_threads_per_tg") is not None:
        out["attribution"].append(_att(
            "gpu", "PSO max threads/TG", air["pso_max_threads_per_tg"], "threads", src,
            prov="reflection", note=fe.get("pso_max_threads_per_tg") or
            "reflection if supplied, not occupancy: TG-SRAM/register pressure "
            "lowers residency"))
    if spill is not None:
        if spill > 0:
            out["attribution"].append(_att("gpu", "register spill", spill, "B", src,
                                           note="spill stores+loads bytes — register "
                                                "pressure is spilling to memory"))
            out["flags"].append(
                f"register spill: {_g(spill)} B of spill stores+loads in {kernel} — "
                "live values no longer fit the registers; trim accumulators or "
                "control unrolling before trusting any speedup")
        else:
            out["attribution"].append(_att("gpu", "register spill", 0, "B", src,
                                           note="producer-reported zero spill"))
    code = air.get("code_size_bytes")
    if code is None:
        code = air.get("air_bytes")
    if isinstance(code, (int, float)) and not isinstance(code, bool) and code:
        out["attribution"].append(_att("gpu", "shader code size", code, "B", src,
                                       note="compiled shader size; a multi-x cliff "
                                            "between runs is the compiler-shape alarm"))
    kernel = out["meta"]["kernel"]
    if isinstance(kernel, str) and kernel.strip():
        for row in out["attribution"]:
            if row["label"] in METAL_SHAPE_LABELS:
                row["kernel"] = kernel
    # Real metal-xray shape: bank_conflict_arrays is a list of TG-SRAM array
    # names ("name[dim]"), flagged by a static layout hypothesis, not measured
    # hardware conflicts.
    bca = air.get("bank_conflict_arrays")
    if bca:
        names = bca if isinstance(bca, list) else [bca]
        out["attribution"].append(_att("gpu", "bank-conflict arrays", len(names),
                                       "arrays", src, prov="modeled",
                                       note=(fe.get("bank_conflict_arrays") or
                                             "static layout hypothesis, not measured conflicts")
                                          + ("; " + ", ".join(str(n) for n in names)
                                             if names else "")))
        out["flags"].append("TG-SRAM bank conflicts suspected (static layout hypothesis) "
                            "— pad or reorder: " + ", ".join(str(n) for n in names))
    # The compute mix the AIR profile counts per kernel: tensor/MMA work, SIMD-group
    # collectives, the FP32 / FP16 / int / transcendental split inside loops, and the
    # Metal 4 tensor ops. A kernel whose loop body is all transcendentals reads very
    # differently from one that is all HMMA, and the regime split alone does not say.
    for key, label in (("mma_ops", "MMA ops"), ("metal4_tensor_ops", "Metal 4 tensor ops"),
                       ("simd_collectives", "SIMD collectives")):
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "ops", src))
    loop_mix = [("loop_fp32_ops", "loop FP32 ops"), ("loop_fp16_bf16_ops", "loop FP16/BF16 ops"),
                ("loop_int_bitops", "loop int/bit ops"),
                ("loop_fdiv_transcendentals", "loop div/transcendental ops"),
                ("loop_dtype_conversions", "loop dtype conversions")]
    mix = [(label, air[key]) for key, label in loop_mix if _finite(air.get(key))]
    if mix:
        total_ops = sum(v for _, v in mix) or 1
        for label, n in mix:
            if n and _finite(total_ops):
                out["attribution"].append(_att(
                    "gpu", label, n, "ops", src, share=round(n / total_ops, 4),
                    note=f"{round(100.0 * n / total_ops, 1)}% of counted loop ops; "
                         "rule: op class / loop op total"))
    # Synchronization and atomics: barriers inside vs outside the loop (a barrier in the
    # loop stalls every iteration), device-wide barriers, and atomic traffic by space.
    for key, label in (("barriers_total", "barriers"), ("barriers_in_loop", "barriers in loop"),
                       ("device_barriers", "device barriers"),
                       ("global_atomics", "global atomics"), ("tg_atomics", "threadgroup atomics")):
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "count", src))
    # The loop/CFG shape and the global-memory access classification inside vs outside loops.
    cfg = [("num_basic_blocks", "basic blocks"), ("num_loops", "loops"),
           ("max_loop_depth", "max loop depth"), ("loop_step_hint", "loop step hint")]
    for key, label in cfg:
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "count", src))
    access = [("loop_vec_coalesced_loads", "loop vector coalesced loads"),
              ("loop_scalar_coalesced_loads", "loop scalar coalesced loads"),
              ("loop_strided_or_gather_loads", "loop strided/gather loads"),
              ("loop_uniform_loads", "loop uniform loads"),
              ("loop_global_stores", "loop global stores"),
              ("loop_tg_loads", "loop threadgroup loads"),
              ("loop_tg_stores", "loop threadgroup stores"),
              ("outer_global_loads", "outer global loads"),
              ("outer_global_stores", "outer global stores")]
    for key, label in access:
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "ops", src))
    # Per-iteration byte volume: the algorithmic tile-reuse numbers a roofline lane needs.
    for key, label in (("loop_coalesced_bytes_per_iter", "coalesced B/iter"),
                       ("loop_gather_bytes_per_iter", "gather B/iter"),
                       ("loop_uniform_bytes_per_iter", "uniform B/iter"),
                       ("loop_store_bytes_per_iter", "store B/iter")):
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "B", src,
                                           prov="modeled",
                                           note="per loop iteration, per thread"))
    if air.get("max_vec_load_bytes"):
        # the widest single load the loop body issues; 16 B is one `float4`, below that the
        # accesses are narrower than the cache line and coalescing pays for it.
        width = air["max_vec_load_bytes"]
        out["attribution"].append(_att("gpu", "max vector load width", width, "B", src,
                                       prov="modeled"))
        if width < 16:
            out["flags"].append(f"widest loop load is {width} B — below one 16 B float4; "
                                "vectorize the load to lift coalescing")
    # per-workload regime split: mem vs compute vs launch microseconds
    wcs = [w for w in workloads if _finite(w.get("est_total_us"))]  # no total, no share
    if wcs:
        total = sum(w.get("est_total_us") or 0 for w in wcs)
        if total > 0 and _finite(total):
            for part in ("est_mem_us", "est_compute_us", "est_launch_us"):
                s = kernel_counters.total(*(w.get(part) for w in wcs))
                lane = {"est_mem_us": "mem", "est_compute_us": "compute",
                        "est_launch_us": "launch"}[part]
                out["attribution"].append(_att(
                    "gpu", f"{lane} regime", None if s is None else round(s, 1), "us", src,
                    prov="modeled", share=round(s / total, 3) if s is not None and _finite(s) else None,
                    note="sum over modeled workloads; rule: cost_model regime split"))
    out["meta"]["primary_bottleneck"] = est.get("primary_bottleneck")
    out["meta"]["geomean_est_us"] = est.get("geomean_est_us")
    out["meta"]["worst_workload_est_us"] = est.get("worst_workload_est_us")
    # Compile provenance travels with the receipt: which backend derived the AIR, the
    # Metal standard it targeted, and whether the kernel ranked at all. A source-text
    # fallback (`evidence_kind: source_fallback`) is hints, not compiler evidence.
    out["meta"]["evidence_kind"] = d.get("backend") or air.get("evidence_kind")
    out["meta"]["metal_std"] = air.get("metal_std")
    prov = air.get("compile_provenance") if isinstance(air.get("compile_provenance"), dict) else {}
    if prov:
        out["meta"]["compile_provenance"] = {
            k: prov.get(k) for k in ("origin", "compiler_identity_available", "compile_succeeded",
                                    "effective_metal_std", "requested_metal_std")
            if prov.get(k) is not None}
        if prov.get("compile_succeeded") is False:
            out["flags"].append("AIR profile did not come from a successful compile — "
                                "counts are source-text heuristics, not compiler evidence")
    # Two caveats the producer attaches to a profile and this report must not lose: an
    # unresolved [[function_constant]] makes the TG/switch numbers union-summed guesses,
    # and unranked specialization evidence means the profile cannot pick a winner.
    if air.get("unspecialized_fc") is True or air.get("unresolved_function_constants"):
        fcs = air.get("unresolved_function_constants") or []
        names = [str(fc.get("name") if isinstance(fc, dict) else fc) for fc in fcs][:8]
        out["flags"].append("unspecialized [[function_constant]]s"
                            + (f" ({', '.join(names)})" if names else "")
                            + " — static TG bytes may union-sum mutually exclusive FC tiers")
    unknown_fields = sorted(k for k, v in (air.get("field_evidence") or {}).items()
                            if isinstance(v, str) and v.startswith(("unavailable", "unmeasured")))
    if unknown_fields:
        out["evidence"] = {"unknowns": [{"what": "AIR profile fields unavailable",
                                         "kernel": air.get("function_name"),
                                         "values": unknown_fields}],
                           "limitations": [f"derived by: {air['field_evidence'][f]}"
                                           for f in unknown_fields[:8]]}
    if spill is None and any(key in air for key in ("spill_bytes", "spill_stores", "spill_loads")):
        values = ["need a valid spill_bytes total or both spill_stores and spill_loads"]
        for key in ("spill_stores", "spill_loads"):
            if (count := _metal_byte_count(air.get(key))) is not None:
                values.append(f"{key}: {count} B (partial)")
        out.setdefault("evidence", {}).setdefault("unknowns", []).append({
            "what": "register spill total unavailable", "kernel": out["meta"]["kernel"], "values": values,
        })
    for arr in air.get("bank_conflict_details") or []:
        if isinstance(arr, dict) and arr.get("suggestion"):
            out["flags"].append(f"{arr.get('array', '?')}: {arr['suggestion']}")
    if est.get("eligible_for_ranking") is False:
        out["flags"].append("cost estimate not eligible for ranking: "
                            + "; ".join(est.get("limitations") or []))
    return out


def _metal_shader_profile(d, path):
    """metal-xray `engine-profile`/`shader-profile` report ({"kind": "shader_profile"}): per-kernel
    GPU seconds measured by the shader profiler for one launched process."""
    src = _src(path)
    proc = d.get("process")
    out = {"tool": "metal-xray", "kind": "shader-profile", "attribution": [], "headroom": [],
           "timeline": [], "flags": [],
           "meta": {"ok": d.get("ok"),
                    "process": proc.get("name") if isinstance(proc, dict) else proc,
                    "executable_sha256": str(d.get("executable_sha256") or "")[:16] or None,
                    "metal3_counters_forced": d.get("metal3_counters_forced"),
                    "matched_rows": d.get("matched_rows"),
                    "excluded_rows": d.get("excluded_rows"),
                    "suggested_steady_state_start_s": d.get("suggested_steady_state_start_s")}}
    total_s = d.get("total_seconds")
    if _finite(total_s) and total_s > 0:
        out["attribution"].append(_att("gpu", "sampled GPU total",
                                       round(total_s * 1e3, 3), "ms", src))
    kernels = _dicts(d.get("kernels"))
    for k in kernels[:12]:
        secs = k.get("seconds")
        if not isinstance(secs, (int, float)):
            continue
        note = f"{k.get('samples')} samples, avg {k.get('avg_us')} us"
        out["attribution"].append(_att("gpu", str(k.get("name") or "?"),
                                       round(secs * 1e3, 3), "ms", src,
                                       share=_share01(k.get("share")), note=note))
    if d.get("ok") is False:
        out["flags"].append(f"shader profile failed: {d.get('reason') or '?'}")
    for key, label in (("excluded_rows", "shader samples outside the launched process excluded"),
                       ("window_excluded_rows", "shader samples outside the time window excluded")):
        if d.get(key):
            out["flags"].append(f"{d[key]} {label}")
    if d.get("matched_rows") == 0 and d.get("ok"):
        out["flags"].append("no shader samples matched the launched process")
    for lim in d.get("limitations") or []:
        out["flags"].append(f"limitation: {lim}")
    return out


# metal-xray's threadgroup occupancy tier: "4,096 B (4 TG/c)" on a fixed pool,
# "4,096 B (25% of 128 KiB dyn pool/TG)" on a dynamic-caching chip
_TG_PER_CORE = re.compile(r"(\d+)\s*TG/c")


def _metal_dispatch_profile(d, path):
    """metal-xray `dispatch-profile` (schema_version "metal_xray.dispatch_profile.v1"): per-kernel
    GPU time from a dyld dispatch swizzle, with the threadgroup SRAM each kernel asks for and the
    threadgroups per dispatch against the chip's GPU cores. Kernels naming a declared NAX
    reference kernel (coreglass/metal_reference.py) are gated against it right here."""
    from .metal_reference import metal_reference_gate

    src = _src(path)
    chip = d.get("chip") if isinstance(d.get("chip"), dict) else {}
    out = {"tool": "metal-xray", "kind": "dispatch-profile", "attribution": [], "headroom": [],
           "timeline": [], "flags": [],
           "meta": {"chip": chip.get("chip_id") or chip.get("display_name"),
                    "device": d.get("device_name"),
                    "gpu_cores": chip.get("gpu_cores"),
                    "total_gpu_ms": d.get("total_gpu_ms"),
                    "dispatches": d.get("total_dispatches"),
                    "attribution_mode": d.get("attribution_mode"),
                    "exact_dispatch_ratio": d.get("exact_dispatch_ratio")}}
    cores = chip.get("gpu_cores")
    emitted = 0
    under_filled = []
    limit_kb = _positive(chip.get("max_tg_mem_kb"))
    limit = _metal_byte_count(limit_kb * 1024) if limit_kb else None
    out["kernels"] = []
    for i, k in enumerate(_dicts(d.get("kernels"))):
        name = str(k.get("name") or "?")
        out["flags"].extend(metal_reference_gate(k))
        shape = k.get("sample_tg")
        occ = None
        if isinstance(shape, dict):
            threads = math.prod(_metal_byte_count(shape.get(axis)) or 0 for axis in "xyz")
            occ = _metal_groups(threads, _metal_byte_count(k.get("simd_width")))
            if occ:
                occ.update(prov="modeled", basis="sample threadgroup and SIMD width")
        tg = _metal_byte_count(k.get("static_tg_bytes"))
        spill = _metal_spill_total(k)
        resources = kernel_counters.resources(occ, "threadgroup", tg, spill, prov="reflection", limit=limit)
        out["kernels"].extend(kernel_counters.kernel(
            name, src, resources=resources, shared_bytes=tg, spill_bytes=spill,
            max_threads=_metal_byte_count(k.get("max_threads_per_tg"))))
        if spill:
            out["flags"].append(f"{name}: register spill: {spill} B")
        ms = k.get("gpu_ms")
        if i >= 12 or not isinstance(ms, (int, float)) or not _finite(ms):
            continue
        emitted += 1
        pct = k.get("share_pct")
        share = _share01(pct / 100.0) if _finite(pct) else None
        bits = [f"{k.get('calls')} calls"]
        if isinstance(k.get("avg_us"), (int, float)):
            bits.append(f"avg {k['avg_us']} us")
        tgs = k.get("avg_tgs_per_call")
        if isinstance(tgs, (int, float)) and not isinstance(tgs, bool):
            bits.append(f"{tgs} TGs/call")
        if occ:
            bits.append(_metal_group_note(occ))
        if tg is not None:
            bits.append(f"{tg} B static TG ({k.get('tg_occupancy_tier') or '?'})")
            if limit:
                bits.append(f"{resources['shared_memory']['pct_of_limit']:g}% of threadgroup limit")
        if isinstance(k.get("max_threads_per_tg"), (int, float)) and k["max_threads_per_tg"]:
            bits.append(f"{k['max_threads_per_tg']} threads/TG")
        out["attribution"].append(_att("gpu", name, round(ms, 3), "ms", src,
                                       share=share, note="; ".join(bits)))
        tier = str(k.get("tg_occupancy_tier") or "")
        # the producer's tier names the threadgroups one core can host: two or
        # fewer is the occupancy ceiling the kernel's threadgroup memory sets
        per_core = _TG_PER_CORE.search(tier)
        if per_core and int(per_core.group(1)) <= 2:
            out["flags"].append(f"{name}: {tier} — the threadgroup memory allows "
                                f"{per_core.group(1)} threadgroup(s) per core, an occupancy ceiling")
        if k.get("low_grid_warning") is True and isinstance(tgs, (int, float)) and not isinstance(tgs, bool) \
                and isinstance(cores, (int, float)) and not isinstance(cores, bool):
            out["flags"].append(f"{name}: avg {tgs} TGs/dispatch against {cores} GPU cores — under-filled grid")
            under_filled.append((share or 0.0, name, tgs))
    # one grid-fill row, for the kernel that costs the most GPU time: a row per
    # kernel would rank a tiny copy kernel's 0.13 TGs/call as a 292x factor
    if under_filled and isinstance(cores, (int, float)) and not isinstance(cores, bool) and cores:
        _share, name, tgs = max(under_filled)
        out["headroom"].append(_head(f"grid fill {name}", tgs, cores, "tgs/core", src, prov="modeled",
                                     note="ceiling: every GPU core running one threadgroup"))
    total = d.get("total_gpu_ms")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        spans = d.get("total_dispatches")
        out["timeline"].append({"track": "gpu", "label": "dispatch profile",
                                "spans": spans if isinstance(spans, int) and not isinstance(spans, bool) else None,
                                "busy_ms": round(total, 3),
                                "wall_ms": None, "busy_pct": None, "median_us": None, "p99_us": None,
                                "prov": "measured", "src": src})
    ratio = d.get("exact_dispatch_ratio")
    if d.get("attribution_mode") and d.get("attribution_mode") != "exact_per_op":
        out["flags"].append(f"dispatch time is {d.get('attribution_mode')}"
                            + (f" ({100.0 * ratio:.0f}% of dispatches timed exactly)"
                               if isinstance(ratio, (int, float)) and not isinstance(ratio, bool) else ""))
    if not emitted:
        out["flags"].append("no kernel rows in the receipt")
    return out


def _metal_stream_xray(d, path):
    """metal-xray `stream-xray` report ({"kind": "stream_xray"}): a captured window's critical path —
    GPU busy vs stalls on SSD/CPU — plus per-event forensics and hotspot layers."""
    src = _src(path)
    cp = d.get("critical_path") or {}
    out = {"tool": "metal-xray", "kind": "stream-xray", "attribution": [], "headroom": [],
           "timeline": [], "flags": [],
           "meta": {"ok": d.get("ok"), "event_count": d.get("event_count"),
                    "window_ms": cp.get("window_ms")}}
    rows = (("GPU busy", "gpu", "gpu_busy_ms", "gpu_busy_pct"),
            ("GPU idle", "gpu", "gpu_idle_ms", None),
            ("stalled on SSD", "ssd", "stalled_on_ssd_ms", "stalled_on_ssd_pct"),
            ("stalled on CPU", "cpu", "stalled_on_cpu_ms", "stalled_on_cpu_pct"),
            ("unattributed idle", "host", "unattributed_idle_ms", "unattributed_idle_pct"))
    for label, comp, ms_key, pct_key in rows:
        ms = cp.get(ms_key)
        if not isinstance(ms, (int, float)):
            continue
        pct = cp.get(pct_key)
        share = _share01(pct / 100.0) if _finite(pct) else None
        out["attribution"].append(_att(comp, label, round(ms, 3), "ms", src,
                                       share=round(share, 4) if share is not None else None))
    if isinstance(cp.get("gpu_busy_pct"), (int, float)):
        out["headroom"].append(_head("GPU busy in the window", cp["gpu_busy_pct"], 100.0,
                                     "%", src, note="idle share of the captured window"))
    if isinstance(cp.get("window_ms"), (int, float)) and isinstance(cp.get("gpu_busy_ms"), (int, float)):
        out["timeline"].append({"track": "gpu", "label": "critical path",
                                "spans": d.get("event_count"),
                                "busy_ms": round(cp["gpu_busy_ms"], 3),
                                "wall_ms": round(cp["window_ms"], 3),
                                "busy_pct": cp.get("gpu_busy_pct"),
                                "median_us": None, "p99_us": None,
                                "prov": "measured", "src": src})
    ssd = d.get("ssd") if isinstance(d.get("ssd"), dict) else {}
    if ssd.get("reads"):
        out["headroom"].append(_head("SSD read bandwidth", ssd.get("active_read_gbs"), ssd.get("nvme_ceiling_gbs"),
                                     "GB/s", src, note=f"while reading; {ssd.get('wall_read_gbs')} GB/s over the window, "
                                                       f"{ssd['reads']} reads, {ssd.get('small_read_pct')}% under 64 KiB"))
    # the forensics maps key on the event name: {name: {count, total_ms, share_of_gpu_busy_pct, p50/p95}}
    for forensics, comp in ((d.get("gpu"), "gpu"), (d.get("cpu"), "cpu")):
        if not isinstance(forensics, dict):
            continue
        entries = sorted(((n, s) for n, s in forensics.items() if isinstance(s, dict)),
                         key=lambda kv: -(kv[1].get("total_ms") or 0))[:8]
        for name, st in entries:
            ms = st.get("total_ms")
            if not isinstance(ms, (int, float)):
                continue
            pct = st.get("share_of_gpu_busy_pct")
            share = _share01(pct / 100.0) if _finite(pct) else None
            note_bits = [f"{st.get('count')} events"]
            if isinstance(st.get("p95_us"), (int, float)):
                note_bits.append(f"p95 {st['p95_us']} us")
            out["attribution"].append(_att(
                comp, f"kernel {name}" if comp == "gpu" else f"host {name}",
                round(ms, 3), "ms", src,
                share=round(share, 4) if share is not None else None,
                note=", ".join(note_bits)))
    # Metal 4 counter kernels carry seconds + dispatch samples (+ optional PSO reflection fields)
    kernels = _dicts(d.get("metal4_kernels"))[:8]
    names = [k.get("name") for k in kernels]
    for i, k in enumerate(kernels):
        name, secs = k.get("name"), k.get("seconds")
        if name and _finite(secs):
            if names.count(name) > 1 and isinstance(k.get("fc_values"), dict):  # one row per pipeline variant
                name = f"{name} [{', '.join(f'{c}={v}' for c, v in sorted(k['fc_values'].items()))}]"
            note = f"{k.get('samples')} dispatches, avg {k.get('avg_us')} us"
            out["attribution"].append(_att("gpu", f"metal4 kernel {name}",
                                           round(secs * 1e3, 3), "ms", src,
                                           share=_share01(k.get("share")),
                                           note=note))
        if i == 0 and isinstance(k.get("pso_max_threads_per_tg"), int):
            # the top kernel's threadgroup cap: < 1024 signals spill-driven occupancy capping
            out["meta"]["pso_max_threads_per_tg"] = k["pso_max_threads_per_tg"]
    out["meta"].update({"dispatch_count": d.get("metal4_dispatch_count"),
                        "layer_hotspots": _dicts(d.get("layer_hotspots"))[:8]})
    if d.get("ok") is False:
        out["flags"].append(f"stream xray failed: {d.get('reason') or '?'}")
    for f in _dicts(d.get("findings")):
        sev = f.get("severity")
        cat = f.get("category")
        msg = f.get("message") or f.get("summary") or str(f)
        out["flags"].append(f"[{sev or 'info'}] {f'{cat}: ' if cat else ''}{msg}")
    return out


def _shader_profile_ab(doc, path):
    src = _src(path)
    prov = doc.get("prov", "measured")
    rows, flags = [], list(doc["findings"])
    for side in ("baseline", "candidate"):
        arm = doc[side]
        scope = f"{side} · {arm['kernel']}"
        flags.extend(f"{side}: {note}" for note in arm["notes"])
        for key, (label, unit) in shader_profile.METRICS.items():
            if key in arm["metrics"]:
                note = f"{arm['alu_pipe']} pipe" if key.startswith("alu_") and arm["alu_pipe"] else None
                rows.append(_att("gpu", f"{scope} · {label}", arm["metrics"][key], unit, src, prov=prov, note=note))
        for kind, label in shader_profile.ISA_LABELS.items():
            sites = [f"{r['pc']} {r['op']}" for r in arm["isa"]["sites"] if r["kind"] == kind]
            note = ", ".join(sites[:8]) + ("; more PCs in the shader-profile receipt" if len(sites) > 8 else "")
            rows.append(_att("gpu", f"{scope} · ISA: {label}", arm["isa"]["counts"][kind], "static instructions",
                             src, prov=prov, note=note or None))
    return {"tool": "coreglass", "kind": "shader-profile-ab", "attribution": rows, "headroom": [], "flags": flags,
            "meta": {"chip": doc["arch"]}}


def _gpudebug_profiles(doc, path):
    """A gpudebug export can hold several runs. Keep limiter pairs and replay times local to each run."""
    found = {"tool": "gpudebug", "meta": {"device": doc.get("device")}, "flags": [], "scopes": []}
    for name, profile in doc["profiles"].items():
        if not name or not isinstance(profile, dict) or not metal_counters.is_gpudebug(profile):
            continue
        run = metal_counters.parse_gpudebug(profile)
        found["flags"].extend(f"{name}: {flag}" for flag in run["flags"])
        for scope in run["scopes"]:
            scope.update(name=name, gpu_ms=run["meta"]["gpu_ms"])
            found["scopes"].append(scope)
    return _metal_counters(found, path)


def _metal_counters(found, path):
    """Apple GPU hardware counters (coreglass.metal_counters): one row per counter and scope. The
    values are percent of a unit's peak, not shares of run time, so no row carries a `share`."""
    src = _src(path)
    out = {"tool": found["tool"], "kind": metal_counters.KIND, "attribution": [], "headroom": [],
           "flags": list(found["flags"]), "meta": found["meta"]}
    for i, scope in enumerate(found["scopes"]):
        prefix = f"{scope['name']}: " if scope["name"] else ""
        values = {key: stat["value"] for key, stat in scope["counters"].items()}
        for key, (label, unit) in metal_counters.LABELS.items():
            stat = scope["counters"].get(key)
            if stat is None:
                continue
            notes = ["gpudebug reported average (not a total)"] if key in metal_counters.BANK_COUNTS else []
            util = values.get(key.replace("_limiter", "_utilization")) if key.endswith("_limiter") else None
            if util is not None:
                notes.append(f"stalled {max(0.0, stat['value'] - util):.1f} points (limiter - utilization)")
            if stat.get("min") is not None and stat.get("max") is not None:
                notes.append(f"range {_g(stat['min'], '.4g')} to {_g(stat['max'], '.4g')}")
            row = _att("gpu", prefix + label, round(stat["value"], 3), unit, src, note="; ".join(notes) or None)
            out["attribution"].append({**row, "counter": key, "scope": scope["name"]})
        for unit, delta in metal_counters.unit_stall_points(values).items():
            name = metal_counters.COUNTERS[f"{unit}_limiter"][0].removesuffix(" Limiter")
            row = _att("gpu", prefix + f"{name} stall points", round(delta, 3), "points",
                       src, prov="modeled", note="Limiter minus utilization, points of this unit's peak")
            out["attribution"].append({**row, "counter": f"{unit}_stall_points", "scope": scope["name"]})
        if scope.get("gpu_ms") is not None:
            out["attribution"].append(_att("gpu", prefix + "profiled GPU time", scope["gpu_ms"], "ms", src,
                                           note="profiler replay, not an application timing"))
        if i >= metal_counters.MAX_ENCODERS:
            continue
        nax = values.get(metal_counters.NAX_UTIL)
        if nax is not None and nax >= metal_counters.NAX_IDLE:
            out["headroom"].append(_head(f"{prefix}Neural Accelerator Utilization", round(nax, 3), 100.0, "%", src,
                                         note="ceiling: the matrix units' peak rate"))
        out["flags"].extend(prefix + line for line in metal_counters.reading(values))
    if found["meta"].get("gpu_ms") is not None:
        out["attribution"].append(_att("gpu", "profiled GPU time", found["meta"]["gpu_ms"], "ms", src,
                                       note="profiler replay, not an application timing"))
    return out


# ---------------------------------------------------------------------------
# cpu-xray
# ---------------------------------------------------------------------------

def _cpu_xray(d, path):
    """cpu-xray live receipt (`{"host", "memory_probe", "static_discovery"}`): the host's measured
    memory hierarchy, the pointer-chase ladder behind the MLP figure, and the statically ranked
    hotspots with their Amdahl ceilings.

    Two provenance traps live in this receipt. `static_discovery` is usually a *source scan*
    (`mode: static_scan`, `weight_unit: static_score`), so its `exclusive_pct` is a heuristic
    score share, not a measured CPU-work share — the producer says so in its own warnings and
    sets every Amdahl field to None. Ranking those rows as sampled percentages, or printing an
    occupancy ceiling the file does not contain, invents evidence; both are handled here."""
    src = _src(path)
    host = d.get("host") if isinstance(d.get("host"), dict) else {}
    out = {"tool": "cpu-xray", "kind": "live-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {"host": host.get("brand")}}
    # Host topology the receipt measured: cores, memory, caches, PMU availability and the
    # load the probe ran under. `quiet_for_timing` is the producer's own verdict.
    for key, label, unit in (("p_cores", "P-cores", "cores"), ("e_cores", "E-cores", "cores"),
                             ("affinity_cpus", "allowed CPUs", "cpus"),
                             ("mem_bytes", "host memory", "B"),
                             ("l3_bytes", "L3", "B"), ("p_l2_bytes", "P-core L2", "B"),
                             ("cacheline_bytes", "cache line", "B")):
        v = host.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v:
            out["attribution"].append(_att("host", label, v, unit, src,
                                           note=f"host-info: {host.get('os') or '?'}"))
    for key, label in (("pmu_counters_available", "PMU hardware counters"),
                       ("task_clock_available", "task-clock accounting")):
        if host.get(key) is not None:
            out["meta"][key] = bool(host[key])
            if host[key] is False:
                out["flags"].append(f"{label} unavailable on this host — cycle/IPC numbers "
                                    "from a probe here are wall-clock estimates, not PMU counts")
    if host.get("quiet_for_timing") is False:
        out["flags"].append(f"host was not quiet for timing (load1 {host.get('loadavg_1m')}); "
                            "wall-clock comparisons on this receipt are contended")
    if host.get("counter_source"):
        out["meta"]["counter_source"] = host["counter_source"]
    raw_probe = d.get("memory_probe")
    probe = raw_probe if isinstance(raw_probe, dict) else {}
    if raw_probe is not None and not isinstance(raw_probe, dict):
        out["flags"].append(f"memory probe {raw_probe!r} is not an object; the probe is not reported")
    gbs = _positive(probe.get("stream_read_gbs"))
    if probe.get("stream_read_gbs") is not None and gbs is None:
        out["flags"].append(f"memory probe stream_read_gbs {probe['stream_read_gbs']!r} is not a bandwidth above 0; "
                            "the probe is not reported")
    if gbs:
        out["headroom"].append(_head("stream read bandwidth", gbs, None, "GB/s", src,
                                     note="no DRAM ceiling in the receipt; compare to the "
                                          "chip's spec by hand"))
        mlp = probe.get("mlp_probe") or {}
        if mlp.get("mlp8_speedup"):
            detail = [f"{mlp['size_kb']} KiB" if mlp.get("size_kb") else None,
                      (f"{mlp['serial_ns_per_load']} -> {mlp['mlp8_effective_ns_per_load']} ns/load"
                       if mlp.get("serial_ns_per_load") is not None
                       and mlp.get("mlp8_effective_ns_per_load") is not None else None)]
            out["attribution"].append(_att(
                "cpu", "MLP-8 speedup", mlp["mlp8_speedup"], "x", src,
                note="parallel-chain MSHR probe"
                     + (f" at {detail[0]}" if detail[0] else "")
                     + (f": {detail[1]}" if detail[1] else "")))
        # The pointer-chase ladder is the measurement behind the MLP figure: one
        # ns/load per tier, with the producer's own cliff annotation where a tier
        # steps up >1.75x. Without it the receipt carries a speedup and no curve.
        ladder = _dicts(probe.get("ladder"))
        peak_kb = None
        for r in ladder:
            ns = r.get("ns_per_load")
            if not isinstance(ns, (int, float)) or isinstance(ns, bool):
                continue
            bits = []
            if r.get("cycles_per_load") is not None:
                bits.append(f"{r['cycles_per_load']} cyc/load")
            if r.get("latency_cliff_ratio"):
                bits.append(f"cliff x{r['latency_cliff_ratio']}")
            if r.get("pmu_ok") is False:
                bits.append("no PMU: ns from the wall clock")
            out["attribution"].append(_att(
                "cpu", f"latency at {r.get('size_kb')} KiB", ns, "ns/load", src,
                note="; ".join(bits) or None))
            if isinstance(r.get("size_kb"), (int, float)) and (
                    peak_kb is None or ns >= peak_kb[1]):
                peak_kb = (r["size_kb"], ns)
        if peak_kb:
            out["meta"]["latency_peak_tier_kb"] = peak_kb[0]
    if probe.get("ok") is False:
        # a failed probe carries no stream_read_gbs, so this must not sit inside that branch
        out["flags"].append(f"memory probe failed ({probe.get('error_kind') or '?'}): "
                            f"{str(probe.get('error') or 'no error text')[:160]}")
    disc = d.get("static_discovery") if isinstance(d.get("static_discovery"), dict) else {}
    # `weight_unit` names what `exclusive_pct` is a share *of*. `static_score` is a
    # heuristic source scan: real ranking signal, but not measured CPU work.
    weight_unit = disc.get("weight_unit")
    mode = str(disc.get("mode") or "")
    modeled = weight_unit in ("static_score", "static_weight") or mode.startswith(
        ("static_scan", "static_entry"))
    for h in _dicts(disc.get("hotspots"))[:8]:
        pct = h.get("exclusive_pct")
        if not _finite(pct):
            continue
        ceiling = h.get("amdahl_max_ceiling")
        note = h.get("source_location") or None
        if isinstance(ceiling, (int, float)) and not isinstance(ceiling, bool):
            note = f"{note}; Amdahl ceiling {ceiling}" if note else f"Amdahl ceiling {ceiling}"
        if modeled:
            note = (f"{weight_unit or 'static'} score share, not measured CPU work"
                    + (f"; {note}" if note else ""))
        out["attribution"].append(_att(
            "cpu", h.get("bare_name") or h.get("symbol") or "?", pct, "%", src,
            prov="modeled" if modeled else "measured",
            share=None if modeled else _share01(pct / 100.0), note=note))
        if isinstance(ceiling, (int, float)) and not isinstance(ceiling, bool) and ceiling > 1:
            # amdahl_max_ceiling is a whole-program speedup multiplier S=1/(1-p).
            # Emit it as speedup headroom: 1.0x today vs Sx if the function vanished.
            out["headroom"].append(_head(
                f"Amdahl ceiling {h.get('bare_name') or h.get('symbol')}",
                1.0, ceiling, "x program", src, prov="modeled",
                note=f"exclusive share {pct}%; cap if this function got infinitely fast"))
    for w in disc.get("warnings") or []:
        out["flags"].append(str(w))
    for key, label in (("static_weight", "static_weight"), ("mode", "mode"),
                       ("weight_unit", "weight_unit"), ("total_weight", "total_weight")):
        if disc.get(key) is not None:
            out["meta"][label] = disc[key]
    if modeled and not disc.get("warnings"):
        out["flags"].append("static discovery is a source scan; its shares rank candidate "
                            "functions, they are not measured CPU work")
    # Live receipts the producer writes next to the probe (its walkthrough emits
    # `live_compress_hc9` / `live_decode_l9`): their exec counters are real measurements
    # and the parser used to drop them whole.
    for key, rep in d.items():
        if not (str(key).startswith("live_") and isinstance(rep, dict)):
            continue
        tag = str(key)[len("live_"):]
        ec = rep.get("exec_counters") if isinstance(rep.get("exec_counters"), dict) else {}
        for ckey, label, unit2 in (("wall_ms", "wall", "ms"), ("cycles", "cycles", "cycles"),
                                   ("instructions", "instructions", "insns"),
                                   ("ipc", "IPC", "insns/cycle"), ("energy_mj", "energy", "mJ"),
                                   ("peak_rss_mb", "peak RSS", "MB")):
            v = ec.get(ckey)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v:
                out["attribution"].append(_att("cpu", f"{tag} {label}", v, unit2, src,
                                               note=f"exec counters over {ec.get('label') or '?'}"))
        if ec.get("pmu_ok") is False:
            out["flags"].append(f"{tag}: PMU counters unavailable in this run — wall time only")
        for h in _dicts(rep.get("hotspots"))[:4]:
            pct = h.get("exclusive_pct")
            if _finite(pct):
                out["attribution"].append(_att(
                    "cpu", f"{tag} {h.get('bare_name') or h.get('symbol') or '?'}", pct, "%", src,
                    share=_share01(pct / 100.0),
                    note=f"{h.get('source_location') or '?'}; live sampled share"))
        for w in rep.get("warnings") or []:
            out["flags"].append(f"{tag}: {w}")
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
# A script that dumps many shaders can name each one before its line: "-- lse_base: CS shader: ...", or
# "shaderdb nt k4s8 CS shader: ...". Only these two marks count: a name from any other text would be a guess.
_SHADER_NAME = re.compile(r"^(?:--|shaderdb)\s+(\S.*?):?\s+(?=(?:CS SIMD(?:8|16|32)|[A-Z]{2,3})\s+shader:)")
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


def _ggml_matmuls(out, src, name, unit, rows, prov, rule, top=5):
    """The rates of `rows`, [(shape text, calls, us, amount)], as one row over all shapes and the longest ones."""
    rows = [r for r in rows if _finite(r[2]) and _finite(r[3])]
    if not rows:
        return
    fastest = max(rows, key=lambda r: r[3] / r[2])
    whole = [("all shapes", *(sum(r[i] for r in rows) for i in (1, 2, 3)))] if len(rows) > 1 else []
    for i, (shape, calls, us, amount) in enumerate(whole + rows[:top]):
        note = f"{calls} dispatches, {us / 1e3:.3f} ms" + (f"; {rule}" if i == 0 else "")
        if whole and i == 0:
            note += f"; fastest: {fastest[0]} at {fastest[3] / fastest[2] / 1e3:.4g} {unit}"
        out["attribution"].append(_att("gpu", f"{name}, {shape}", float(f"{amount / us / 1e3:.4g}"), unit, src, prov=prov,
                                       note=note))


def _ggml_timings(path, found, pipelines=None, top=12):
    """`ggml_timings.parse` output: GPU time per op of a llama.cpp Vulkan run, and the rates of its matmuls. `pipelines`
    is the record of the pipeline statistics in the same log."""
    src, reports = _src(path), found["reports"]
    ops = ggml_timings.merged(reports)
    calls, total = sum(op.calls for op in ops), sum(op.us for op in ops)
    untimed = sum(op.calls for op in ops if not op.us)
    ops = [op for op in ops if op.us]
    out = {"tool": "llama.cpp", "kind": "vulkan-timings", "attribution": [], "headroom": [], "compile": [], "kernels": [],
           "meta": {"reports": len(reports), "dispatches": calls, "gpu_ms": round(total / 1e3, 3)},
           "flags": [("perf logger: a barrier follows every op, and a time includes any wait since the op before; these "
                      "timings are not release performance")]}
    if len(found["devices"]) == 1:
        out["meta"]["device"] = found["devices"][0]
    if untimed:
        rec = out if ops else pipelines or out
        rec["flags"].append(f"{untimed} dispatches took 0 us in the log: the GPU did not time them, so they have no row")
        if not ops:
            return rec
    kinds = {}
    for op in ops:
        row = kinds.setdefault(ggml_timings.kind(op), [0, 0.0])
        row[0], row[1] = row[0] + op.calls, row[1] + op.us
    ranked = sorted(kinds.items(), key=lambda kv: (-kv[1][1], kv[0]))
    rest = [row for _, row in ranked[top:]]
    if rest:
        ranked[top:] = [("other ops", [sum(r[0] for r in rest), sum(r[1] for r in rest)])]
    for name, (n, us) in ranked:
        out["attribution"].append(_att("gpu", name, round(us / n, 3), "us/dispatch", src, share=round(us / total, 4),
                                       note=f"{n} dispatches, {us / 1e3:.3f} ms"))

    many, one, together, unsized = [], [], 0.0, {}
    for op in ops:
        shape = ggml_timings.matmul(op)
        if shape is None:
            together += op.us if len(ggml_timings.members(op)) > 1 else 0.0
            continue
        text = f"{shape.inputs} in, {shape.outputs} out, {shape.type}"
        text += f", {shape.matrices} experts" if shape.matrices > 1 else ""
        text += f", batch {shape.batch}" if shape.batch > 1 else ""
        if shape.rows * shape.batch > 1:
            many.append((f"{shape.rows} rows, {text}", op.calls, op.us, ggml_timings.flop(shape) * op.calls))
        elif (size := ggml_timings.matrix_bytes(shape)) is None:
            unsized[shape.type] = unsized.get(shape.type, 0.0) + op.us
        else:
            one.append((text, op.calls, op.us, size * op.calls))
    if many:
        _ggml_matmuls(out, src, "matmul", "GFLOP/s", many, "measured", "FLOP as llama.cpp counts them")
    if one:
        _ggml_matmuls(out, src, "one-row matmul", "GB/s", one, "modeled", "a one-row matmul reads its matrix once")
    cheap = min(ops, key=lambda op: op.us / op.calls)
    fixed = cheap.us / cheap.calls
    out["attribution"].append(_att(
        "gpu", "fixed cost of a dispatch, at most", round(fixed, 3), "us/dispatch", src, prov="modeled",
        note=f"the mean of the cheapest op, {cheap.name}; for all {calls} dispatches at most {fixed * calls / 1e3:.3f} ms, "
             f"{fixed * calls / total:.1%} of the GPU time"))
    if len(reports) > 1:
        each = [sum(op.us for op in ops) / 1e3 for ops, _ in reports]
        out["attribution"].append(_att(
            "gpu", "GPU time per report, median", round(statistics.median(each), 3), "ms/report", src,
            note=f"{len(each)} reports, {min(each):.3f} to {max(each):.3f} ms; a report is one graph unless "
                 "GGML_VK_PERF_LOGGER_FREQUENCY was set"))
    if lost := ggml_timings.lost(reports):
        out["flags"].append(f"the totals in the log hold {lost / 1e3:.3f} ms more than its lines: lines are missing or mixed")
    if together:
        out["flags"].append(f"GGML_VK_PERF_LOGGER_CONCURRENT: {together / 1e3:.3f} ms are of ops timed together, so their "
                            "matmuls have no rate")
    if unsized:
        out["flags"].append(f"one-row matmul: no read rate for {sum(unsized.values()) / 1e3:.3f} ms, because the size of "
                            f"{', '.join(sorted(unsized))} is not known")
    if pipelines:
        name = f"{pipelines['tool']}:{pipelines['kind']}"
        for key in ("attribution", "headroom", "compile", "kernels"):
            out[key] += [{**row, "tool": name if key in ("attribution", "headroom") else pipelines["tool"],
                          "tool_name": pipelines["tool"], "tool_kind": name} for row in pipelines.get(key, [])]
        out["flags"] += pipelines["flags"]
        if "evidence" in pipelines:
            out["evidence"] = pipelines["evidence"]
        out["meta"] = {**pipelines["meta"], **out["meta"]}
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
                           r"(?: m5_rq=\d+)? matrix=([01]) scratch=(\S)")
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
    if " s=" not in text and "hk frame anatomy" not in text:
        return None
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
        if "=" in ln:
            unmodeled.update(_HKFA_UNMODELED.findall(ln))
        c0 = ln[:1]
        m = _HKFA_SUBMIT.match(ln) if c0 == "S" else None
        if m:
            submits.append({"s": int(m[1]), "cmds": int(m[4]), "recs": int(m[5]),
                            "dropped": int(m[6]), "cpu_ns": int(m[7]), "result": int(m[8])})
            continue
        m = _HKFA_COMPUTE.match(ln) if c0 == "C" else None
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
        m = _HKFA_RENDER.match(ln) if c0 == "R" else None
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
    nax_ns = nax_timed = 0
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
            nax_ns += t[1] - t[0]
            nax_timed += 1
        spans.append(("gpu", name, ranges[0][0], ranges[-1][1] - ranges[0][0]))
    out = _spans_record("honeykrisp", "frame-anatomy", src, spans)
    if header:
        out["meta"].update({"chip": header[1], "chip_id": f"0x{header[2]}",
                            "ts_hz": int(header[3]), "every": int(header[4]),
                            "ts_mode": header[5]})
    # Matrix use belongs to the stream. Its flag does not identify the program that used NAX.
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
    hk_kernels = []
    for (kind, h), p in sorted(progs.items(), key=lambda kv: -kv[1]["instrs"]):
        nax = ", on a NAX stream" if p["matrix"] else ""
        extra = (f", {p['n']} thr x {p['w']} grp, indirect x{p['x']}" if p["n"] is not None
                 else (f", sample-shading x{p['ss']}" if p["ss"] else ""))
        scratch = (f"{p['scratch']} B scratch" if p["scratch"] is not None
                   else "scratch not reported")
        out["attribution"].append(_att(
            "gpu", f"{kind} program {h}", p["instrs"], "instrs", src,
            note=f"{p['gprs']} gprs, {p['threads']} threads, {p['spill']} spill-ops, "
                 f"{scratch}, {p['draws']} draws{nax}{extra}"))
        resources = vulkan_stats.shader_resources("agx", p, p["spill"]) if kind == "cs" else None
        hk_kernels.extend(kernel_counters.kernel(
            f"{kind} program {h}", src, ident=h, registers=p["gprs"], max_threads=p["threads"],
            spill_ops=p["spill"], scratch_bytes=p["scratch"], instructions=p["instrs"], resources=resources))
        if p["spill"]:
            out["flags"].append(f"{kind} program {h}: {p['spill']} spill-ops, "
                                f"{scratch} — register pressure spills to memory")
    if hk_kernels:
        out["kernels"] = hk_kernels
    matrix_streams = [s for s in streams if s["kind"] == "C" and s["matrix"]]
    nax_dispatches = sum(s["dispatches"] for s in matrix_streams)
    if matrix_streams:
        out["flags"].append(
            f"{len(matrix_streams)} compute stream(s) use the NAX matrix engine ({nax_dispatches} dispatches)")
    if nax_timed:
        out["attribution"].append(_counter(
            "gpu", "nax_stream_time_ns", "Time in NAX streams", nax_ns, "ns", src,
            note=f"Sum of {nax_timed} of {len(matrix_streams)} sampled matrix streams with both GPU timestamps"))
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
        out["attribution"].append(_counter(
            "gpu", "nax_stream_dispatches", "Dispatches in NAX streams", nax_dispatches, "dispatches", src,
            note="All dispatches on sampled matrix=1 streams, including any non-matrix work"))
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
    total_ms = steady.get("gpu_ms_total") or sum(t[1] for t in top if len(t) > 1 and _finite(t[1]))
    if _finite(total_ms) and total_ms:
        for name, ms, *rest in top[:12]:
            if not _finite(ms):
                continue
            count = rest[0] if rest else None
            share = ms / total_ms
            out["attribution"].append(_att(
                "gpu", name, round(ms, 3), "gpu-ms", src,
                share=round(share, 4) if share else None,
                note=f"{count} dispatches" if count else None))
    busy = steady.get("gpu_busy_fraction")
    if _finite(busy):
        out["headroom"].append(_head("GPU busy fraction", busy * 100, 100.0, "%", src,
                                     note=f"steady tok/s {steady.get('tok_s_from_wall')}, "
                                          f"{steady.get('dispatches_per_token_median')} dispatches/token"))
    wall = steady.get("wall_ms_median")
    gpu = steady.get("gpu_ms_median")
    if wall and gpu and _finite(wall) and _finite(gpu):
        share = (wall - gpu) / wall if _finite(wall - gpu) else None
        out["attribution"].append(_att(
            "host", "host+submit share per token", round(wall - gpu, 3), "ms", src,
            prov="modeled", share=round(share, 4) if _finite(share) else None,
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
    if "|" not in text:
        return None
    src = _src(path)
    rows = []
    for line in text.splitlines():
        if "|" not in line:
            continue
        m = _PPROF_ROW.match(line.strip())
        if not m:
            continue
        rows.append({"function": m.group(2), "attributed_pct": _fnum(m.group(3)),
                     "flat_pct": _fnum(m.group(4)), "cumulative_pct": _fnum(m.group(5)),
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
            share=_share01(r["flat_pct"] / 100.0) if r["flat_pct"] is not None else None,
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
                "transient_ane_bank_mib", "prefix_block_granularity",
                "dvfs_level", "boost_held"}
               | {f"util{i}" for i in range(1, 5)})


def _engine_stats(text, path):
    """Driver engine-counter dump: an `agx_stats` or `ane_stats` sysfs file, one
    `key value` integer pair per line. Keys `busy_ns`, `jobs`, `pstate`, `power_mw`
    and `util1..4` are the producer contract in docs/DESIGN.md; `gpu_busy_ns`,
    `gpu_total_ns`, `submit_count` and `kick_count` are the hawkeye probe's
    vocabulary and parse alongside them. omarchy-ane adds the gauges `dvfs_level`
    and `boost_held`. All are measured; a single dump carries
    no rate — `--diff` two dumps gives the raw since-boot deltas, and a busy
    fraction additionally needs the wall time between captures."""
    counters, kv_lines, other = {}, 0, 0
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = _KV_INT.match(ln) if ln[-1].isdigit() else None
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
    ane_hints = {"transient_ane_bank_mib", "prefix_block_granularity", "dvfs_level", "boost_held"}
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
    if isinstance(busy_ns, int) and _finite(busy_ns):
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
    if isinstance(gbusy, int) and _finite(gbusy):
        out["attribution"].append(_att(comp, "GPU busy in the sampled window",
                                       round(gbusy / 1e6, 3), "ms", src))
    if isinstance(gbusy, int) and _finite(gbusy) and isinstance(gtotal, int) and _finite(gtotal) and gtotal > 0:
        out["headroom"].append(_head("GPU busy fraction of the sampled window",
                                     round(100.0 * gbusy / gtotal, 1) if _finite(100.0 * gbusy / gtotal) else None,
                                     100.0, "%", src,
                                     prov="modeled", note="gpu_busy_ns / gpu_total_ns"))
    if isinstance(gtotal, int) and _finite(gtotal):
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
    level = counters.get("dvfs_level")
    if isinstance(level, int) and level >= 0:
        out["attribution"].append(_att(
            comp, "clock level held", level, "level", src,
            note="the level the driver asked for when the file was read, not a measured clock; "
                 "ane_timeline has the level of each job"))
    elif level == -1:
        # The driver drops the level at every runtime suspend, so an idle ANE reads -1 after a run at level 5.
        out["flags"].append("dvfs_level -1: the driver held no clock level when the file was read, which is "
                            "also what an idle ANE reads; ane_timeline has the level of each job")
    elif isinstance(level, int):
        out["flags"].append(f"dvfs_level {level} is not a clock level")
    boost = counters.get("boost_held")
    if boost in (0, 1):
        out["attribution"].append(_att(
            comp, "CPU-cluster boost held", boost, "flag", src,
            note="1 = held when the file was read"))
    elif isinstance(boost, int):
        out["flags"].append(f"boost_held {boost} is not 0 or 1")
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
_PERF_CSV_FIRST = re.compile(r"^[\d<]", re.M)


# Arm C1-SME2 PMU. Issue queues may stall in the same cycle, so their counts are never added.
_SME_EVENTS = {
    "sme_inst_spec": ("SME speculative operations", "ops"),
    "cme_cycles": ("SME2 unit cycles", "cycles"),
    "cme_inst_retired": ("SME2 instructions retired", "instrs"),
    "cme_op_retired": ("SME2 micro-ops retired", "ops"),
    "cme_op_mmdp_issue": ("SME2 matrix multiply operations issued", "ops"),
    "cme_stall": ("SME2 stalls", "cycles"),
    "cme_stall_frontend": ("SME2 frontend stalls", "cycles"),
    "cme_stall_backend": ("SME2 backend stalls", "cycles"),
    **{f"cme_dispatch_stall_iq_{queue}": (f"SME2 dispatch stalls, {queue.upper()} queue full", "cycles")
       for queue in ("dp0", "dp1", "ld")},
}

_CME_LOAD = {
    "cme_cycles_per_load": ("SME2 unit cycles per load", "cycles/load"),
    **{f"cme_l1d_refill_{key}_per_load": (f"SME2 L1D refills per load, {label}", "refills/load")
       for key, label in (("inner", "inner"), ("outer", "outer"), ("rd", "read"), ("wr", "write"),
                          ("hwprf", "hardware prefetch"))},
}


def _cme_samples(table):
    """Best-of rows have a latency but no corresponding PMU sample."""
    samples = defaultdict(list)
    dropped = 0
    for row in table:
        mode = row.get("mode") or ""
        if not mode.startswith("cme-") or mode.endswith("-best"):
            continue
        if _fnum(row["perf_cov"]) != 1 or not _positive(_fnum(row["loads"])):
            dropped += 1
            continue
        scope = f"{row['mem']} {mode} {row['size_bytes']} B"
        for key in _CME_LOAD:
            value = _fnum(row.get(key))
            if value is not None and value >= 0:
                samples[scope, key].append(value)
    return samples, dropped


def _cme_latency(text, path):
    table = csv.DictReader(line for line in text.splitlines() if line and not line.startswith("#"))
    if not {"mem", "size_bytes", "mode", "loads", "cme_cycles_per_load", "perf_cov"} <= set(table.fieldnames or ()):
        return None
    samples, dropped = _cme_samples(table)
    src = _src(path)
    rows = []
    for (scope, key), values in samples.items():
        label, unit = _CME_LOAD[key]
        rows.append(_counter("cpu", key, label, statistics.median(values), unit, src, scope=scope,
                             prov="modeled" if len(values) > 1 else "measured",
                             note=f"Median of {len(values)} fully counted samples"))
    flags = [f"{dropped} SME2 samples without loads or full PMU coverage omitted"] if dropped else []
    return {"tool": "membench", "kind": "sme2-latency", "attribution": rows, "headroom": [], "flags": flags,
            "meta": {}}


def _perf_num(s):
    try:
        v = float(str(s).replace(",", ""))
    except (ValueError, TypeError, OverflowError):
        return None  # <not counted> / <not supported>
    return v if math.isfinite(v) else None  # a count too long for a float is no count


def _perf_row(value, event, pct, var=None):
    coverage = _perf_num(pct) if pct not in (None, "") else 100.0
    return {"value": _perf_num(value), "bad": str(value).startswith("<"), "event": event,
            "pct": coverage, "var": var}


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
    return rows, int(runs.group(1)) if runs else 1, _perf_num(el.group(1)) if el else None


def _perf_csv_rows(text):
    """perf stat -x<sep>: value, unit, event, [variance% with -r], runtime, pct, ..."""
    if not _PERF_CSV_FIRST.search(text):
        return None
    rows, var_seen = [], False
    for line in text.splitlines():
        if not (line[:1].isdigit() or line.startswith("<")):
            continue
        m = _PERF_CSV.match(line)
        f = line.split(m.group(2)) if m else []
        if len(f) < 5 or not re.search(r"[A-Za-z]", f[2]):
            continue
        var = f[3][:-1] if f[3].endswith("%") else None
        if var is not None and len(f) < 6:
            continue
        var_seen |= var is not None
        rows.append(_perf_row(f[0], f[2], f[5] if var is not None else f[4], var))
    # CSV and JSON do not print the run count; None = repeated (-r), count unknown
    if len(rows) >= 2 or (rows and _sme_key(_perf_split(rows[0]["event"])[1]) in _SME_EVENTS):
        return rows, None if var_seen else 1, None
    return None


def _perf_json_rows(records):
    rows = [_perf_row(r["counter-value"], r["event"], r.get("pcnt-running"),
                      f"{r['variance']:.2f}" if _finite(r.get("variance")) else None)
            for r in records if "counter-value" in r and isinstance(r.get("event"), str)]
    return rows, None if any(r["var"] for r in rows) else 1, None


def _perf_split(event):
    """`pmu/name/mod` or `name:mod` -> (pmu or None, name, mod)."""
    if "/" in event:
        pmu, name, mod = (event.split("/") + ["", ""])[:3]
    else:
        pmu, (name, _, mod) = None, event.partition(":")
    return pmu, {"cpu-cycles": "cycles"}.get(name, name), mod


def _sme_key(name):
    return name.lower().replace("-", "_")


def _sme_event(out, row, key, src):
    value = row["value"]
    pct = row["pct"]
    if value is None or value < 0 or pct is None or not 0 < pct <= 100:
        out["flags"].append(f"{row['event']}: no valid PMU count")
        return
    scope = row["pmu"] or "all CPUs"
    if row["mod"]:
        scope += ":" + row["mod"]
    label, unit = _SME_EVENTS[key]
    out["attribution"].append(_counter(
        "cpu", key, label, round(value), unit, src, scope=scope, prov="modeled" if pct < 100 else "measured",
        note=f"perf scaled estimate, counted {pct:g}% of the time" if pct < 100 else None))


def _perf_stat(parsed, path):
    rows, runs, elapsed_s = parsed
    src = _src(path)
    out = {"tool": "perf", "kind": "stat", "attribution": [], "headroom": [], "flags": [],
           "meta": {"runs": runs}}
    groups, order = {}, []
    for r in rows:
        pmu, name, mod = _perf_split(r["event"])
        r.update(pmu=pmu, name=name, mod=mod)
        key = _sme_key(name)
        if key in _SME_EVENTS:
            _sme_event(out, r, key, src)
            continue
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
                scaled = r["value"] * pct / 100.0
                if not _finite(scaled):
                    continue
                value = round(scaled)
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
            bits = [f"{100.0 * ins[0] / total_ins:.1f}% of instructions retired"
                    if total_ins and _finite(total_ins) else None,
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

# seq submit_ns start_ns end_ns [tasks [rc [tmst [aux [columns a later driver appends]]]]]
_RING_ROW = re.compile(r"^\s*(\d+) (\d+) (\d+) (\d+)(?: (\d+)(?: (\d+)(?: (\S+)(?: (\d+)((?: \S+)*))?)?)?)?\s*$")


def _ring_clock_levels(out, rows, src, wall):
    """Exec time per ANE clock level, from the aux column of an omarchy-ane ring: the level the driver held at
    submit + 1. The level is what the driver asked the power manager for, not a measured clock. 0 means it held
    none, never "level 0": ane.ko writes 0 when the level is turned off, refused or has no DVFS windows, and
    ane_t6021 always writes 0."""
    levels = {}
    for r in rows:
        levels.setdefault(r["aux"] - 1 if r["aux"] else None, []).append(r)
    if set(levels) == {None}:
        out["flags"].append(f"clock level not captured: the driver held none for all {len(rows)} jobs "
                            "(ane.ko: turned off, refused or no DVFS windows; ane_t6021 never reports one)")
        return {"none": len(rows)}
    ordered = sorted(levels.items(), key=lambda kv: -1 if kv[0] is None else kv[0], reverse=True)
    for level, jobs in ordered:
        where = "with no clock level held" if level is None else f"at clock level {level}"
        row = _track_row("ane", src, [max(r["end"] - r["start"], 0) for r in jobs],
                         _union([(r["start"], r["end"]) for r in jobs if r["end"] > r["start"]]), wall,
                         label=f"exec {where}")
        note = f"median exec {row['median_us']:g} us"
        if level is not None:
            note += "; the level the driver asked for, not a measured clock"
        # not "jobs": the totals of a diff add rows by unit, and ane_stats counts the same jobs since boot
        out["attribution"].append(_att("ane", f"jobs {where}", len(jobs), "ring-jobs", src, note=note))
        if len(ordered) > 1:
            out["timeline"].append(row)
    if len(ordered) > 1:
        out["flags"].append("jobs ran at different clock levels: compare exec times level by level, "
                            "not by the ring's median")
    return {"none" if level is None else str(level): len(jobs) for level, jobs in ordered}


def _ring_timeline(text, path):
    """Driver stats-ring dump (schema-less text): an `ane_timeline` or `agx_timeline` debugfs ring, lines
    `seq submit_ns start_ns end_ns tasks rc [tmst [aux]]`, newest submission first (DESIGN.md producer
    contract). Drivers only append columns: a ring that names itself may have more, and they are skipped.

    Contributes three timeline rows per ring: exec (start to end, the device busy span), dispatch
    (submit to start, the in-driver submit path), and host-gap (one submission's end to the next
    submit: completion signalling, the return to user space, the caller's own work, the next ioctl
    entry - a host-side interval, not driver time). An ANE ring with the aux column also splits exec by
    clock level. Flags rows out of newest-first ring order (a dump taken mid-wrap) and rc != 0
    submissions. Capture one device per dump: a glob that matches two rings concatenates them and
    reads as one wrapped ring."""
    lines = text.splitlines()
    head = next((ln for ln in lines if ln.startswith("#")), "")
    names = f"{head} {Path(path).name}"
    named = "agx_timeline" in names or "ane_timeline" in names
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = _RING_ROW.match(ln) if ln[0].isdigit() else None
        if not m or (m[9] and not named):
            return None  # a non-ring line: this file belongs to another parser
        rows.append({"seq": int(m[1]), "submit": int(m[2]), "start": int(m[3]), "end": int(m[4]),
                     "rc": int(m[6]) if m[6] else 0, "aux": int(m[8]) if m[8] else None})
    if len(rows) < 2:
        return None
    if "agx_timeline" in head or "agx_timeline" in path.name:
        track = "gpu"
    elif "ane_timeline" in head or "ane_timeline" in path.name:
        track = "ane"
    else:
        track = "ane"  # the omarchy-ane ring is the ABI-1 producer that exists today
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
    if call_cost:
        out["headroom"].append(_head(f"{comp} dispatch share of a call", round(100.0 * sum(dispatch) / call_cost, 1),
                                     100.0, "%", src, prov="modeled",
                                     note="submit-to-start / submit-to-completion: the in-driver submit path's share"))
    out["meta"] = {"rows": len(rows), "out_of_order": wraps, "rc_failures": rc_bad}
    # aux is a driver-defined word: only omarchy-ane's meaning is known, so only a ring named as the ANE's is read
    no_aux = sum(r["aux"] is None for r in rows)
    if track == "ane" and named and no_aux < len(rows):
        if no_aux:
            out["flags"].append(f"clock level not captured: {no_aux} of {len(rows)} rows have no aux column")
        else:
            out["meta"]["clock_levels"] = _ring_clock_levels(out, rows, src, wall)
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
    if "SDPA-ONEDISP" not in text:
        return None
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
    dp, gp, ov = (d.get(k) if isinstance(d.get(k), dict) else {} for k in ("dma_probe", "gemv_probe", "overlap"))
    dp_s, gp_s, ov_s = (_positive(p.get("seconds")) for p in (dp, gp, ov))
    rates = {}
    for key, name, label, probe, seconds in (("dma_probe", "B_P", "PCIe DMA rate", dp, dp_s),
                                             ("gemv_probe", "B_H", "host GEMV rate", gp, gp_s)):
        size = _positive(probe.get("bytes"))
        if size and seconds:
            rates[name] = size / seconds / 1e9
            out["attribution"].append(_att("gpu", label, round(rates[name], 6), "GB/s", src,
                                           note=f"{name} from {size} B"))
        elif d.get(key) is not None:
            # a rate of 0 or below is no measurement: it must not print as one, nor feed the crossover
            out["flags"].append(f"{key}: bytes and seconds must be numbers above 0; {name} is not reported")
    b_p, b_h = rates.get("B_P"), rates.get("B_H")
    if ov_s:
        out["attribution"].append(_att("gpu", "overlap wall", ov_s, "s", src))
        # Contention: the overlapped run should cost about as much as the
        # longer probe alone (perfect overlap). Past 1.25x the two probes
        # are fighting for the same bus (<80% of perfect-overlap
        # efficiency) — flag it. The old sum-of-parts rule missed every
        # genuinely contended run whose overlap still beat the serial sum
        # (e.g. 0.9 s overlapped against 0.5 + 0.5 s parts).
        t_max = max(dp_s or 0, gp_s or 0)
        if t_max and ov_s > 1.25 * t_max:
            out["flags"].append(
                f"overlapped run ({ov_s} s) is "
                f"{ov_s / t_max:.2f}x the longer probe ({t_max} s) — the two "
                "probes contend instead of overlapping")
    if b_p and b_h:
        out["compile"].append(_comp("gpu", "PCIe DMA vs GEMV rate ratio",
                                    round(b_h / b_p, 6), "x", src))
        # Crossover cache size: the miss pool size m at which fetching via
        # PCIe (rate B_P) breaks even with computing via GEMV (rate B_H) is
        # m * B_P / B_H — dimensionless ratio times the pool size in GB.
        pools = (d.get("miss_bytes"), d.get("model_bytes"), gp.get("cache_bytes"))
        m_bytes = next(filter(None, map(_positive, pools)), None)
        if m_bytes:
            m_gb = m_bytes / 1e9
            out["compile"].append(_comp("gpu", "crossover cache size",
                                        round(m_gb * b_p / b_h, 9), "GB", src,
                                        note=f"m = {m_gb:g} GB"))
        # q* is the fraction of the miss pool served via PCIe; an explicit 0
        # miss ratio must survive (or-mask made miss_ratio_m=0 fall back to
        # 1.0 and report q*=2.0).
        m = 1.0 if d.get("miss_ratio_m") is None else _share01(d["miss_ratio_m"])
        if m is None:
            out["flags"].append(f"miss_ratio_m {d['miss_ratio_m']!r} is not a share from 0 to 1; q* is not reported")
        else:
            out["compile"].append(_comp("gpu", "optimal miss split q*", round(m * b_p / b_h, 6),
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
            wall = arm.get("wall_s") if _finite(arm.get("wall_s")) else None
            if wall is None and _finite(arm.get("wall_ms")):
                wall = arm["wall_ms"] / 1000.0
            if _finite(arm.get("tokens")) and wall:
                rate = arm["tokens"] / wall
                if _finite(rate):
                    out["attribution"].append(_att(
                        "host", f"{name} wall-clock throughput",
                        round(rate, 2), "tok/s", src))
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


def _optimizer_facts(d, path):
    report = optimizer_facts.analyze(d)
    src, prov = _src(path), report["prov"]
    counts = {}
    for row in report["refusals"]:
        counts[row["pass"]] = counts.get(row["pass"], 0) + 1
    note = ", ".join(f"{k}×{v}" for k, v in sorted(counts.items())) or None
    label = f"{report['producer']} optimizer refusals"
    rows = [_att("host", label, len(report["refusals"]), "refusals", src, prov=prov, note=note)]
    compiled = []
    if ftlc := report.get("ftlc"):
        opt_note = f"FTLC -O{ftlc['opt']} ({ftlc['functions_analyzed']} user function(s))"
        for metric_label, value, unit in (
            ("inlined calls", ftlc["inlined_calls"], "calls"),
            ("call refusals", ftlc["refused_calls"], "calls"),
            ("vectorized loops", ftlc["vectorized_loops"], "loops"),
            ("loop refusals", ftlc["refused_loops"], "loops"),
            ("effect barriers", ftlc["effect_barriers"], "barriers"),
            ("spill slots", ftlc["total_spill_slots"], "slots"),
            ("code size", ftlc["total_code_bytes"], "B"),
        ):
            compiled.append({**_comp("compiler", metric_label, value, unit, src, note=opt_note), "prov": prov})
    out = {"tool": "coreglass", "kind": "optimizer-facts", "meta": {"producer": report["producer"]},
           "attribution": rows, "headroom": [],
           "flags": [line.strip() for line in optimizer_facts.describe(report).splitlines()[1:]]}
    if compiled:
        out["compile"] = compiled
    return out


def _vk_bottleneck_report(d, path):
    """Ingest a ``coreglass/vk-bottleneck/v1`` Trace-vs-Physical-Bound report into xray."""
    src = _src(path)
    axes = d.get("axes") if isinstance(d.get("axes"), dict) else {}
    pb = d.get("physical_bounds") if isinstance(d.get("physical_bounds"), dict) else None
    attribution, headroom, compiled, flags = [], [], [], []
    meta = {}
    if pb and isinstance(pb.get("name"), str) and pb["name"].strip():
        meta["device"] = pb["name"]
        if isinstance(pb.get("gpu_cores"), int):
            meta["gpu_cores"] = pb["gpu_cores"]

    dram = axes.get("dram_bandwidth") if isinstance(axes.get("dram_bandwidth"), dict) else {}
    if _finite(dram.get("achieved_gbs")):
        peak_bw = dram.get("peak_bw_gbs") if _finite(dram.get("peak_bw_gbs")) else None
        sat_txt = f"; {dram['saturation_pct']}% of {peak_bw} GB/s roof" if peak_bw and _finite(dram.get("saturation_pct")) else ""
        attribution.append(_att(
            "mem", "decode weight-read bandwidth", dram["achieved_gbs"], "GB/s", src, prov="modeled",
            at_most=dram.get("at_most_gbs") if _finite(dram.get("at_most_gbs")) else None,
            note=f"{dram.get('status', 'measured')}{sat_txt}"))
        if peak_bw and peak_bw > 0 and dram["achieved_gbs"] >= 0:
            headroom.append(_head(
                "DRAM bandwidth vs physical roof", dram["achieved_gbs"], peak_bw, "GB/s", src, prov="modeled",
                note=f"ceiling: {meta.get('device', 'calibrated GPU')} physical DRAM roof"))

    comp = axes.get("compute_throughput") if isinstance(axes.get("compute_throughput"), dict) else {}
    if _finite(comp.get("achieved_tflops")):
        peak_f = comp.get("peak_tflops") if _finite(comp.get("peak_tflops")) else None
        sat_txt = f"; {comp['saturation_pct']}% of {peak_f} TFLOP/s roof" if peak_f and _finite(comp.get("saturation_pct")) else ""
        attribution.append(_att(
            "gpu", "prefill matmul compute", comp["achieved_tflops"], "TFLOP/s", src, prov="modeled",
            at_most=comp.get("at_most_tflops") if _finite(comp.get("at_most_tflops")) else None,
            note=f"{comp.get('status', 'measured')}{sat_txt}"))
        if peak_f and peak_f > 0 and comp["achieved_tflops"] >= 0:
            headroom.append(_head(
                "compute throughput vs physical roof", comp["achieved_tflops"], peak_f, "TFLOP/s", src, prov="modeled",
                note=f"ceiling: {meta.get('device', 'calibrated GPU')} physical compute roof"))
    elif _finite(comp.get("nax_stream_share_pct")):
        headroom.append(_head(
            "NAX matrix stream share", comp["nax_stream_share_pct"], 100.0, "%", src, prov="measured",
            note="compute streams executing on the NAX matrix engine"))

    act = axes.get("gpu_activity") if isinstance(axes.get("gpu_activity"), dict) else {}
    if _finite(act.get("gpu_busy_pct")):
        headroom.append(_head(
            "GPU busy in trace window", act["gpu_busy_pct"], 100.0, "%", src, prov="modeled",
            note=f"{act.get('status', 'measured')}; {act.get('gpu_busy_ms')} / {act.get('wall_ms')} ms"))

    grid = axes.get("grid_parallelism") if isinstance(axes.get("grid_parallelism"), dict) else {}
    if _finite(grid.get("starved_time_pct")):
        attribution.append(_att(
            "gpu", "under-filled grid share", grid["starved_time_pct"], "%", src, prov="modeled",
            note=f"GPU time running fewer than {grid.get('gpu_cores')} workgroups ({grid.get('status')})"))

    sh = axes.get("shader_compiler") if isinstance(axes.get("shader_compiler"), dict) else {}
    if isinstance(sh.get("shader_count"), int) and sh["shader_count"] > 0:
        compiled.append(_comp("gpu", "profiled shaders", sh["shader_count"], "shaders", src))
        if isinstance(sh.get("spilling_shaders"), int):
            compiled.append(_comp("gpu", "spilling shaders", sh["spilling_shaders"], "shaders", src))
        if _finite(sh.get("worst_occupancy_pct")):
            compiled.append(_comp(
                "gpu", "worst shader occupancy", sh["worst_occupancy_pct"], "%", src,
                note=sh.get("worst_occupancy_shader")))
        agx3 = sh.get("agx3_totals") if isinstance(sh.get("agx3_totals"), dict) else {}
        for key, label in (("loop_cf_drains", "AGX3 loop CF drains"), ("carriers", "AGX3 wait carriers"),
                           ("staging_copies", "AGX3 staging copies")):
            if _finite(agx3.get(key)) and agx3[key] > 0:
                compiled.append(_comp("gpu", label, agx3[key], "ops", src))

    seen_b = set()
    for b in _dicts(d.get("bottlenecks")):
        kind = b.get("kind")
        if not isinstance(kind, str) or not kind.strip() or kind in seen_b:
            continue
        seen_b.add(kind)
        comp_name = "host" if b.get("axis") == "gpu_activity" else "mem" if b.get("axis") == "dram_bandwidth" else "gpu"
        val = b["headroom_factor"] if _finite(b.get("headroom_factor")) else 1.0
        unit = "x" if _finite(b.get("headroom_factor")) else "finding"
        note = " | ".join(x for x in (b.get("detail"), f"lever: {b['lever']}" if b.get("lever") else None) if x)
        attribution.append(_att(
            comp_name, f"bottleneck: {kind}", val, unit, src,
            prov=b.get("prov") if b.get("prov") in ("measured", "modeled", "replay", "demo") else "modeled",
            note=note or None))

    for f in _dicts(d.get("findings")):
        if isinstance(f.get("detail"), str) and f["detail"].strip():
            flags.append(f"{f.get('kind', 'finding')}: {f['detail']}")

    return {"tool": "coreglass", "kind": "vk-bottleneck", "attribution": attribution, "headroom": headroom,
            "compile": compiled, "flags": flags, "meta": meta}


def _physical_bounds_report(d, path):
    # The emitted report retains the input fields. Recompute rather than trust saved ratios or findings.
    r = physical_bounds.analyze({**d, "schema": physical_bounds.SCHEMA})
    src = _src(path)
    rows, roofs = [], []
    for item in r["collectives"]:
        rows.append(_att("host", f"{item['name']} trace / byte floor", item["trace_over_floor"], "x", src,
                         prov="modeled", note=item["note"]))
    for item in r["rooflines"]:
        rows.append(_att("gpu", f"{item['name']} arithmetic intensity", item["intensity_flops_per_byte"], "FLOP/B", src,
                         prov="modeled", note=f"{item['regime']}; device ridge {item['ridge_flops_per_byte']:.6g} FLOP/B"))
        if "observed_us" in item:
            roofs.append(_head(f"{item['name']} · {item['regime']} roof", item["achieved_pct"], 100.0, "% roof", src,
                               prov="modeled", note=f"{item['observed_us']:.6g} us vs {item['physical_floor_us']:.6g} us floor; {item['status']}"))
    for item in r["swizzles"]:
        rows.append(_att("gpu", f"{item['name']} K padding", item["padding_factor"], "x", src, prov="modeled",
                         note=f"TP={item['tp']}, {item['efficiency']:.2%} efficient; {item['status']}"))
    for item in r["repeat_jitter"]:
        note = item["note"]
        if n := item["host_stall_samples"]:
            note += (f" Host stall measured in {n} of {len(item['repeats'])} repeats: "
                     f"{item['host_stall_min_us']:.6g} to {item['host_stall_max_us']:.6g} us.")
        rows.extend((_att("gpu", f"{item['name']} GPU compute CV", item["gpu_compute_cv_pct"], "%", src,
                          prov="modeled", note=note),
                     _att("host", f"{item['name']} wall RPS CV", item["wall_rps_cv_pct"], "%", src,
                          prov="modeled", note=note)))
    return {"tool": "coreglass", "kind": "physical-bounds", "attribution": rows, "headroom": roofs,
            "flags": r["findings"]}


def _vk_decode_xray_report(d, path):
    """`coreglass vk-decode-xray` input manifest or emitted report (`coreglass/vk-decode-xray/v1`)."""
    src = _src(path)
    if d.get("schema") == vk_decode_xray.SCHEMA:
        r = vk_decode_xray.inspect_manifest(Path(path))
    else:
        r = d
    hw = r.get("hardware") if isinstance(r.get("hardware"), dict) else {}
    bw_roof = _positive(hw.get("bw_gbs"))
    rows, headroom, flags = [], [], []
    for arm in _dicts(r.get("arms")):
        lbl = str(arm.get("label") or arm.get("engine") or "arm")
        prov = arm.get("prov") if arm.get("prov") in ("measured", "replay", "demo") else "measured"
        if (tps := _positive(arm.get("decode_tok_s"))) is not None:
            rows.append(_att("gpu", f"{lbl} decode throughput", tps, "tok/s", src, prov=prov,
                             note=f"{arm.get('engine', '')} ({arm.get('format', '')})"))
        if (wall := _positive(arm.get("wall_ms_per_tok"))) is not None:
            rows.append(_att("gpu", f"{lbl} wall time", wall, "ms/tok", src, prov=prov))
        if (gpu := _positive(arm.get("gpu_active_ms_per_tok"))) is not None:
            rows.append(_att("gpu", f"{lbl} GPU active time", gpu, "ms/tok", src, prov=prov))
        if (host := _fnum(arm.get("host_overhead_ms_per_tok"))) is not None:
            rows.append(_att("host", f"{lbl} host/sync overhead", host, "ms/tok", src, prov="modeled",
                             note="wall minus GPU active per token"))
        pb = arm.get("physical_bounds") if isinstance(arm.get("physical_bounds"), dict) else {}
        if (eff_bw := _positive(pb.get("effective_bw_gbs"))) is not None:
            headroom.append(_head(f"{lbl} DRAM bandwidth", eff_bw, bw_roof, "GB/s", src,
                                  prov="modeled", note=pb.get("effective_bw_basis")))
        if (ratio := _positive(pb.get("trace_over_physical_floor"))) is not None:
            rows.append(_att("gpu", f"{lbl} trace / physical floor", ratio, "x", src, prov="modeled",
                             note=f"limit={pb.get('dominant_physical_limit') or 'n/a'}"))
    for cmp in _dicts(r.get("comparisons")):
        pair = f"{cmp.get('baseline')} vs {cmp.get('reference')}"
        if (delta := _fnum(cmp.get("wall_delta_ms_per_tok"))) is not None:
            rows.append(_att("gpu", f"{pair} wall delta", delta, "ms/tok", src, prov="modeled",
                             note=f"primary driver: {cmp.get('primary_gap_driver') or 'undetermined'}"))
    for f in _dicts(r.get("findings")):
        flags.append(f"[{str(f.get('severity') or 'warn').upper()}] {f.get('engine')}: {f.get('code')} — {f.get('detail')}")
    ev = r.get("evidence") if isinstance(r.get("evidence"), dict) else {}
    evidence = {k: list(ev[k]) for k in ("observations", "inferences", "unknowns", "limitations")
                if isinstance(ev.get(k), list) and ev[k]}
    out = {"tool": "coreglass", "kind": "vk-decode-xray", "attribution": rows,
           "headroom": headroom, "flags": flags,
           "meta": {"hardware": hw.get("name"), "arms": len(_dicts(r.get("arms")))}}
    if evidence:
        out["evidence"] = evidence
    return out


def _mem_cliff_report(d, path):
    # The emitted report retains the input fields. Recompute rather than trust saved ratios or findings.
    r = mem_cliff.analyze({**d, "schema": mem_cliff.SCHEMA})
    src = _src(path)
    rows = []
    for item in r["rows"]:
        note = f"{item['status']}; {r['cache']} hit {item['hit_rate']:.2%} ({item['hit_rate_prov']}). {item['note']}"
        rows.append(_att("gpu", f"{item['name']} DRAM saturation", item["saturation"], "x", src,
                         prov="modeled", note=note))
    if r["cache_capacity_est_bytes"] is not None:
        rows.append(_att("gpu", "effective cache capacity", r["cache_capacity_est_bytes"], "B", src,
                         prov="modeled", note="largest swept working set that still hit"))
    return {"tool": "coreglass", "kind": "mem-cliff", "attribution": rows, "headroom": [],
            "flags": r["findings"]}


def _rank_timeline_report(d, path):
    # The emitted report retains the trace. Recompute rather than trust saved splits or findings.
    r = rank_timeline.analyze({**d, "schema": rank_timeline.SCHEMA})
    src = _src(path)
    rows = []
    for item in r["collectives"]:
        note = f"{item['status']}; {len(item['members'])} ranks"
        if item["straggler_rank"] is not None:
            note += f", last in rank {item['straggler_rank']}"
        if item["byte_floor_us"] <= 0:
            note += "; no positive modeled byte floor"
        rows.append(_att("host", f"{item['name']} arrival spread", item["arrival_spread_us"], "us", src,
                         prov="measured", note=note))
        if item["byte_floor_us"] <= 0:
            continue  # A one-member ring has no inter-rank traffic; the ratio is undefined.
        rows.append(_att("host", f"{item['name']} window / byte floor",
                         item["window_us"] / item["byte_floor_us"], "x", src, prov="modeled",
                         note=f"{item['stagger_us']:.6g} us stagger + {item['unattributed_us']:.6g} us "
                              f"unattributed"))
    return {"tool": "coreglass", "kind": "rank-timeline", "attribution": rows, "headroom": [],
            "flags": r["findings"]}


def _roofline_report(d, path):
    # Recompute from the saved inputs. A stale or edited floor must not decide a CI gate.
    r = roofline.from_receipt(d)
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


def _model_roofline_report(d, path):
    # Recompute from the saved inputs, as for a roofline receipt.
    sides = {side: roofline.calculate(d["profile"], d[side]["flops"], d[side]["bytes"]) for side in ("decode", "prefill")}
    name, src = sides["decode"]["profile"]["name"], _src(path)
    out = {"tool": "coreglass", "kind": "model-roofline", "flags": [], "headroom": [], "attribution": [],
           "meta": {"chip": name, "model": d["model"].get("model"), "context": d["context"]}}
    for side, r in sides.items():
        tokens = d["context"] if side == "prefill" else 1
        ceiling = tokens * 1000 / r["floor_ms"] if _finite(tokens) else None
        note = f"{name}: {r['bound']} limit" + (f", {ceiling:.4g} tok/s modeled ceiling" if ceiling else "")
        out["attribution"].append(_att("gpu", f"{side} latency floor", r["floor_ms"], "ms", src, prov="modeled", note=note))
    if left := d["model"].get("unmodeled"):
        more = f"; and {len(left) - 1} more" if len(left) > 1 else ""
        out["flags"].append(f"{name}: the ceiling leaves out a part of the model, so it can be too high: {left[0]}{more}")
    return out


def _split_crossover_report(d, path):
    # The floors again from the side receipts the report embeds, as for a roofline receipt: a
    # stale or edited floor must not decide a CI gate. A floor stays modeled even when the run
    # measured a leg, and a measured leg is a row only when the receipt carries one.
    r = split_crossover.crossover(d["ane"], d["gpu"], measured=d.get("measured"))
    ane, gpu, src = r["engines"]["ane"], r["engines"]["gpu"], _src(path)
    out = {"tool": "coreglass", "kind": "split-crossover", "flags": [], "headroom": [], "attribution": [],
           "meta": {"engines": f"{ane} vs {gpu}", "prov": r["prov"]}}
    for phase in split_crossover.PHASES:
        floor = r["floors"].get(phase)
        if floor:
            component = "ane" if floor["winner"] == ane else "gpu"
            out["attribution"].append(_att(component, f"{phase} roofline floor",
                                           floor["ane_ms"] if component == "ane" else floor["gpu_ms"], "ms",
                                           src, prov="modeled",
                                           note=f"{phase} favors {floor['winner']} "
                                                f"({floor['ratio']:.2f}x the other engine's floor)"))
    measured = d.get("measured")
    if isinstance(measured, dict):
        for phase in split_crossover.PHASES:
            legs = measured.get(f"{phase}_ms")
            named = {engine: ms for engine, ms in legs.items()
                     if isinstance(ms, (int, float)) and not isinstance(ms, bool) and _finite(ms)} \
                if isinstance(legs, dict) else {}
            if named:
                best = min(named, key=named.get)
                component = "ane" if best == ane else "gpu" if best == gpu else "host"
                out["attribution"].append(_att(component, f"measured {phase}", named[best], "ms", src,
                                               note=f"{best} wins the measured {phase}"))
    out["flags"] = [f"{f['kind']}: {f['detail']}" for f in r["findings"]]
    return out


def _attunekv_report(d, path):
    """A decision of `coreglass attunekv`. Counts, bytes and norms: no row is a time or a rate, so none trips a gate."""
    if d["schema"] == attunekv.EVENT_SCHEMA:
        d = attunekv.simulate(d)
    src, prov, n = _src(path), d["prov"], d["message_positions"]
    removal, payload, cover, forwards = d["removal"], d["payload"], d["coverage"], d["token_forwards"]
    rows = [("message positions to recompute", len(d["recompute"]), "positions",
             f"of {n}, b={_g(d['recompute_fraction'])}"),
            ("message KV to keep", payload["retained_bytes"], "B",
             f"{len(d['retain'])} of {n} positions, rho={_g(d['retention_fraction'])}, score {d['retention_score']}; "
             f"{payload['transferred_bytes']} B transferred"),
            ("output change of the eviction, mean", removal["output_error_mean"], "L2 norm",
             f"max {_g(removal['output_error_max'], '.4g')}; evicted rows hold {_g(removal['evicted_attention_mean'], '.2%')} of the "
             "probe's attention")]
    if forwards:
        rows.append(("tokens forwarded before the first output", forwards["attunekv"], "tokens",
                     f"dense prefill {forwards['dense']}, direct reuse {forwards['direct_reuse']}; not a latency"))
    out = {"tool": "coreglass", "kind": "attunekv", "meta": {}, "headroom": [],
           "attribution": [_att("kv", f"handoff: {label}", value, unit, src, prov=prov, note=note)
                           for label, value, unit, note in rows],
           "flags": [f"{f['rule']}: {f['detail']}" for f in d["findings"]]}
    if cover and cover["probe"] is not None:
        out["headroom"].append(_head("later attention that the recomputed positions cover", 100 * cover["probe"],
                                     100 * cover["oracle"], "%", src, prov=prov,
                                     note=f"ceiling: the best {cover['positions']} positions in hindsight; a random "
                                          f"choice covers {_g(cover['random_expected'], '.1%')}"))
    if prov == "demo":
        out["flags"].append("attunekv: a toy cache, not a model")
    return out


def _attune_handoff(records, bad, path):
    """neuralsplice tools/attune_hf.py: measured handoffs on a real model, each against a full prefill."""
    src = _src(path)
    arms, findings = attunekv.handoff_arms(records)
    right = {a["layout"]: a["right"] for a in arms if a["arm"] == attunekv.HANDOFF_BASELINE}
    out = {"tool": "neuralsplice", "kind": "attune-handoff", "meta": {}, "headroom": [], "attribution": [],
           "flags": findings}
    for a in arms:
        if a["arm"] == attunekv.HANDOFF_BASELINE:
            continue
        full = f" ({right[a['layout']]} after a full prefill)" if a["layout"] in right else ""
        out["attribution"].append(_att(
            "kv", f"handoff {a['layout']}, {a['arm']}: KL to a full prefill", a["kl"], "nats", src,
            note=f"{_g(a['kl'], '.3g')}, mean of {a['cases']} cases; top-1 {_g(a['top1'], '.1%')}, {a['changed']} replies changed, "
                 f"{a['right']} right{full}"))
    if bad:
        out["flags"].append(f"{bad} unreadable lines skipped")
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


def _exl3_kslab_bench(d, path):
    """omarchy-mlx scripts/exl3_kslab_ab_bench.py --out: the EXL3 GEMV in a single pass and in K-slabs."""
    src, device = _src(path), str(d.get("device") or "")
    found = exl3_kernels.slab_bench(d)
    noise, peak = found["noise_pct"], exl3_kernels.bandwidth(device)
    out = {"tool": "omarchy-mlx", "kind": "exl3-kslab-bench", "attribution": [], "headroom": [], "flags": found["findings"],
           "meta": {"provenance": d.get("provenance")}}
    around = "noise not known" if noise is None else f"the controls move by up to {_g(noise, '.2f')}%"
    for s in found["shapes"]:
        if not all(_finite(s.get(k)) for k in ("bytes", "single_us", "slab_us", "change_pct")) \
                or not s["single_us"] or not s["slab_us"]:
            continue
        name = f"EXL3 GEMV, {s['inputs']} in, {s['outputs']} out, {s['bits']} bits"
        if not _finite(s["bytes"]) or not _finite(s["single_us"]) or not _finite(s["slab_us"]):
            continue  # an unmeasurable shape cannot be priced as a rate
        size = f"{s['bytes'] / 2 ** 20:.1f} MiB"
        single, slab = (float(f"{s['bytes'] / s[key] / 1e3:.4g}") for key in ("single_us", "slab_us"))
        if not (_finite(single) and _finite(slab)):
            continue
        control = "" if s["slabs"] > 1 else f"; control: one pass in both arms, {_g(s['change_pct'], '+.2f')}%"
        out["attribution"].append(_att("gpu", f"{name}, single pass", single, "GB/s", src,
                                       note=f"{size}, {_g(s['single_us'], '.1f')} us{control}"))
        if s["slabs"] > 1:
            out["attribution"].append(_att("gpu", f"{name}, K-slabs", slab, "GB/s", src, note=(
                f"{s['slabs']} slabs, {_g(s['slab_us'], '.1f')} us, {_g(s['change_pct'], '+.2f')}% time: {s['verdict']} ({around})")))
        if peak and s["bytes"] > exl3_kernels.UNCACHED:
            out["headroom"].append(_head(f"{name}: read rate of the faster arm", max(single, slab), peak[0], "GB/s", src,
                                         prov="modeled", note=f"ceiling: read bandwidth measured on an {peak[1]}"))
    if found["step"]:
        below, above = found["step"]
        rates = [s["bytes"] / s["single_us"] / 1e3 for s in (below, above)
                 if _finite(s["bytes"]) and _finite(s["single_us"]) and s["single_us"]]
        if len(rates) == 2 and rates[0] and _finite(rates[0]) and _finite(rates[1]):
            change, step = 100 * (rates[1] / rates[0] - 1), exl3_kernels.STEP
            lost = noise is not None and change < -noise
            out["attribution"].append(_att(
                "gpu", "EXL3 GEMV, single pass: change of the read rate above the slab limit", round(change, 2), "%", src, prov="modeled",
                note=f"{rates[0]:.1f} GB/s at {below['bytes'] / 2 ** 20:.1f} MiB, {rates[1]:.1f} GB/s at "
                     f"{above['bytes'] / 2 ** 20:.1f} MiB; {around}. K-slabs can only win back a loss. {step['source']}: "
                     f"{100 * (step['above'] / step['below'] - 1):.1f}%"))
            if noise is not None and not lost:
                out["flags"].append("the single pass loses no read rate above the slab limit, so K-slabs have nothing to win back here")
    return out


def _sandwich_norm_bench(d, path):
    """omarchy-mlx scripts/rms_norm_sandwich_ab_bench.py --out: separate norms and residual add against one dispatch."""
    src, device = _src(path), str(d.get("device") or "")
    rows, findings = exl3_kernels.norm_bench(d)
    out = {"tool": "omarchy-mlx", "kind": "sandwich-norm-bench", "attribution": [], "headroom": [], "flags": findings,
           "meta": {"provenance": d.get("provenance")}}
    for r in rows:
        name = f"sandwich RMSNorm, {_plural(r['rows'], 'row')} x {r['width']}"
        out["attribution"] += [
            _att("gpu", f"{name}, separate ops", round(r["separate_us"], 2), "us/boundary", src),
            _att("gpu", f"{name}, fused", round(r["fused_us"], 2), "us/boundary", src,
                 note=f"{r['change_pct']:+.2f}% time; {_grid_note(r['rows'], device)}")]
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


def _litertlm(header, path):
    """Static byte counts are not time attribution or live ANE counters."""
    info = litertlm.inspect(header)
    rows, flags = [], []

    def add(target, label, value, unit="bytes", note="", prov="measured"):
        rows.append({"target": target, "label": label, "value": value, "unit": unit,
                     "note": note, "prov": prov, "src": _src(path)})

    metadata = info["system_metadata"]
    add("LiteRT-LM", f"Bundle v{info['version']}", info["file_bytes"],
        note=json.dumps(metadata, sort_keys=True) if metadata else "")
    if info["drafter_speedup"] is not None:
        off, on = info["drafter_tok_s"]
        add("Drafter", "Decode speedup (on / off)", info["drafter_speedup"], "x",
            f"{on:g} / {off:g} tok/s", "modeled")
    else:
        flags.append("Drafter speedup not captured; supply --drafter-tok-s OFF ON.")
    for part, size in info["partition_bytes"].items():
        add("Partition", part.replace("_", " "), size, prov="modeled")
    if info["ane_payload_bytes"] is not None:
        add("Core AI", "ANE payload estimate", info["ane_payload_bytes"],
            note="prefill_decode + mtp_drafter, excluding incompatible backends", prov="modeled")
        add("Core AI", "ANE payload / file", 100 * info["ane_payload_fraction"], "%", prov="modeled")
        flags.append("ANE payload assumes the Core AI decoder/drafter layout; not runtime ANE residency.")
    else:
        flags.append("Core AI ANE payload not identified.")
    if info["ane_resident_bytes"] is not None:
        add("ANE", "Resident footprint", info["ane_resident_bytes"])
        add("ANE", "Resident / file", 100 * info["ane_resident_to_file"], "%", prov="modeled")
    else:
        flags.append("ANE residency not captured; supply --ane-resident-bytes N.")
    add("LiteRT-LM", "Header", info["header_bytes"])
    add("LiteRT-LM", "Padding", info["padding_bytes"], prov="modeled")
    for i, s in enumerate(info["sections"]):
        model = s["items"].get("model_type", "")
        label = f"{i}: {s['data_type']} {model}".strip()
        add("Section", "".join(c if c.isprintable() else "?" for c in label), s["bytes"],
            note=f"{s['partition']} [{s['begin_offset']}, {s['end_offset']})")
    return {"tool": "litertlm", "kind": "litertlm-bundle", "attribution": [], "headroom": [],
            "compile": rows, "flags": flags, "litertlm": {"src": _src(path), **info},
            "meta": info["system_metadata"]}


def _detect_json(d):
    if not isinstance(d, dict):
        return None
    schema = d.get("schema")
    if schema == litertlm.SCHEMA:
        return "litertlm-bundle"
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
    if schema == "mil-hwxc.h18g-anep-package.v1":
        return "anep-package"
    if "slab_mb" in d and "rows" in d:
        return "exl3-kslab-bench"
    if "chain" in d and isinstance(d.get("rows"), list) and any(isinstance(r, dict) and "fused_us" in r for r in d["rows"]):
        return "sandwich-norm-bench"
    if schema == "vulkan-trace/1":
        return "vulkan-trace"
    if schema == "coreglass/vulkan-decode-compare/v1":
        return "vulkan-decode-compare"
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
    if schema == shader_profile.SCHEMA:
        return "shader-profile-ab"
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
    if schema == looped_moe.ROUTING_SCHEMA:
        return "looped-moe"
    if schema == optimizer_facts.SCHEMA or optimizer_facts.is_ftlc_facts(d):
        return "optimizer-facts"
    if schema in (physical_bounds.SCHEMA, physical_bounds.REPORT_SCHEMA):
        return "physical-bounds"
    if schema in (vk_decode_xray.SCHEMA, vk_decode_xray.REPORT_SCHEMA):
        return "vk-decode-xray"
    if schema == "coreglass/vk-bottleneck/v1":
        return "vk-bottleneck"
    if schema in (mem_cliff.SCHEMA, mem_cliff.REPORT_SCHEMA):
        return "mem-cliff"
    if schema in (rank_timeline.SCHEMA, rank_timeline.REPORT_SCHEMA):
        return "rank-timeline"
    if schema == roofline.SCHEMA:
        return "roofline"
    if schema == roofline.MODEL_SCHEMA:
        return "model-roofline"
    if schema == split_crossover.SCHEMA:
        return "split-crossover"
    if schema == locate_error.SCHEMA:
        return "locate-error"
    if schema in (kernel_roofline.SCHEMA, kernel_roofline.REPORT_SCHEMA):
        return "kernel-roofline"
    if schema == gate.SCHEMA:
        return "gate-report"
    if schema in (attunekv.SCHEMA, attunekv.EVENT_SCHEMA):
        return "attunekv"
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
    if metal_counters.is_gpudebug(d):
        return "gpudebug-counters"
    profiles = d.get("profiles")
    if isinstance(profiles, dict) and any(name and isinstance(p, dict) and metal_counters.is_gpudebug(p)
                                          for name, p in profiles.items()):
        return "gpudebug-profiles"
    return None


def _cuda_wall(d, path):
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "app-wall-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    # cuda-xray writes external_wall_ms and child_internal_wall_ms; the other names are from older receipts
    wall_ms = next((d[k] for k in ("external_wall_ms", "wall_ms", "app_wall_ms") if d.get(k) is not None), None)
    workload, iters = d.get("child_workload"), d.get("child_iters")
    out["attribution"].append(_att("host", "verified app wall", wall_ms, "ms", src,
                                   note=f"{workload}, iterations: {iters}" if workload else None))
    if d.get("child_internal_wall_ms") is not None:
        out["attribution"].append(_att("host", "app wall inside the process", d["child_internal_wall_ms"], "ms", src))
    if d.get("ok") is False:
        out["flags"].append(f"wall receipt of a failed run: exit code {d.get('child_returncode')}")
    for k in ("gpu_busy_ms", "gpu_span_ms", "kernel_ms"):
        if isinstance(d.get(k), (int, float)):
            out["attribution"].append(_att("gpu", k, d[k], "ms", src))
    return out


def parse(path):
    """Parse one receipt file into a normalized xray record, or None if unrecognized.

    A row whose value is missing or not finite measured nothing. It is taken out and named under `evidence.unknowns`."""
    rec = _parse(path)
    lost = []
    for key in ("attribution", "headroom", "compile") if rec else ():
        rows = rec.get(key) or []
        empty = [r for r in rows if r["value"] is None or isinstance(r["value"], float) and not _finite(r["value"])]
        if empty:
            lost += [r["label"] for r in empty]
            rec[key] = [r for r in rows if r not in empty]
    if lost:
        evidence = rec.setdefault("evidence", {})
        evidence["unknowns"] = [*evidence.get("unknowns", []), {"what": "no value in the receipt", "values": lost}]
    return rec


def _scrub_huge(node):
    """A JSON integer has no size limit: a whole number past the float range
    parses fine but raises OverflowError at the first isfinite, division or
    format downstream. Refuse it where it enters, like NaN."""
    if isinstance(node, dict):
        return {k: _scrub_huge(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_scrub_huge(v) for v in node]
    if isinstance(node, bool) or not isinstance(node, int):
        return node
    try:
        float(node)
    except OverflowError:
        return None
    return node


def _parse(path):
    path = Path(path)
    if litertlm.is_bundle(path):
        return _litertlm(litertlm.read_header(path), path)
    if metal_counters.is_xctrace_export(path):  # streamed: a few seconds of samples can be gigabytes
        found = metal_counters.parse_xctrace(path)
        return _metal_counters(found, path) if found else None
    text = path.read_text(errors="replace")
    if metal_counters.is_xcode_csv(text):
        return _metal_counters(metal_counters.parse_xcode_csv(text), path)
    if "cme_cycles_per_load" in text and (cme := _cme_latency(text, path)):
        return cme
    if "Metric Name" in text and "Metric Value" in text and (found := _ncu_csv(text, path)):
        return found
    if "Address" in text and "Source" in text and (found := _ncu_source_csv(text, path)):
        return found
    stripped = text.lstrip()
    if stripped.startswith(("{", "[", "#")):
        nonfinite = []  # Python producers write NaN and Infinity; append returns None, so they read as not captured
        try:
            d = json.loads(text, parse_constant=nonfinite.append)
        except json.JSONDecodeError:
            d = None
        if d is not None:
            # a cuda-xray profile row renders a whole number past the float range
            # as its digits, so that parser must see the receipt's own value:
            # a scrubbed None would claim the counter was never captured
            if not (isinstance(d, dict) and _detect_json(d) == "cuda-profile"):
                d = _scrub_huge(d)
        if isinstance(d, dict) and isinstance(d.get("traceEvents"), list):
            return _chrome_trace(d["traceEvents"], path)
        if isinstance(d, dict) and _is_mlx_wave(d):
            return _mlx_waves([d], 0, path)
        if isinstance(d, dict) and "counter-value" in d and isinstance(d.get("event"), str):
            return _perf_stat(_perf_json_rows([d]), path)
        if isinstance(d, dict):
            kind = _detect_json(d)
            if kind:
                fn = {"cuda-analyze": _cuda_analyze, "cuda-dossier": _cuda_dossier,
                      "cuda-verify-sync": _cuda_verify_sync, "cuda-dev-check": _cuda_dev_check,
                      "cuda-world": _cuda_world, "cuda-wall": _cuda_wall,
                      "cuda-profile": _cuda_profile, "cuda-trace": _cuda_trace,
                      "hwxc-benchmark": _hwxc_benchmark, "hwxc-plan": _hwxc_plan,
                      "anec-package": _anec_package, "anep-package": _anep_package,
                      "litertlm-bundle": _litertlm,
                      "metal-analyze": _metal_analyze, "cpu-xray": _cpu_xray,
                      "omarchy-census": _omarchy_census,
                      "vulkan-trace": _vulkan_trace, "vulkan-compile": _vulkan_compile,
                      "vulkan-decode-compare": _vulkan_decode_compare,
                      "ane-islands": _ane_islands,
                      "hawkeye-check": _hawkeye_check,
                      "cuda-llmprobe": _cuda_llmprobe, "cuda-pick": _cuda_pick,
                      "cuda-pick-cache": _cuda_pick_cache,
                      "cuda-diff-receipt": _cuda_diff_receipt,
                      "cuda-tile-ir": _cuda_tile_ir,
                      "cuda-safe-kernel": _cuda_safe_kernel,
                      "metal-shader-profile": _metal_shader_profile,
                      "shader-profile-ab": _shader_profile_ab,
                      "metal-stream-xray": _metal_stream_xray,
                      "metal-dispatch-profile": _metal_dispatch_profile,
                      "gpudebug-counters": lambda doc, src: _metal_counters(metal_counters.parse_gpudebug(doc), src),
                      "gpudebug-profiles": _gpudebug_profiles,
                      "odr-elfmap": _odr_elfmap, "spill-cliff": _spill_cliff,
                      "cp-kv": _cp_kv, "bw": _bw_profile,
                      "exl3-kslab-bench": _exl3_kslab_bench,
                      "sandwich-norm-bench": _sandwich_norm_bench,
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
                      "optimizer-facts": _optimizer_facts,
                      "physical-bounds": _physical_bounds_report,
                      "vk-decode-xray": _vk_decode_xray_report,
                      "vk-bottleneck": _vk_bottleneck_report,
                      "mem-cliff": _mem_cliff_report,
                      "rank-timeline": _rank_timeline_report,
                      "roofline": _roofline_report,
                      "model-roofline": _model_roofline_report,
                      "split-crossover": _split_crossover_report,
                      "locate-error": _locate_report,
                      "kernel-roofline": _kernel_roofline_report,
                      "gate-report": _gate_report,
                      "attunekv": _attunekv_report}[kind]
                rec = fn(d, path)
                if nonfinite and rec:
                    rec["flags"].append(f"{len(nonfinite)} NaN or infinite values in the receipt read as not captured")
                return rec
        if isinstance(d, list):
            return _chrome_trace(d, path) if any(isinstance(e, dict) and "ph" in e for e in d) else None
        if d is None:  # not one JSON value: a JSON-lines trace
            records, bad = _jsonl(text)
            if any(_is_optbench_row(r) for r in records[:50]):
                return _optbench_eval(records, bad, path)
            if _is_mlx_gpu_profile(records):
                return _mlx_gpu_profile(records, bad, path)
            if any(_is_mlx_wave(r) for r in records[:50]):
                return _mlx_waves(records, bad, path)
            if any("lane" in r and "ts_ns" in r and "event" in r for r in records[:50]):
                return _sushi_timeline(records, bad, path)
            if records and all(attunekv.HANDOFF_KEYS <= r.keys() for r in records):
                return _attune_handoff(records, bad, path)
            if any("counter-value" in r and "event" in r for r in records[:50]):
                return _perf_stat(_perf_json_rows(records), path)
    pipelines = pipeline_stats.parse(text)
    timings = ggml_timings.parse(text)
    if timings:
        return _ggml_timings(path, timings, _pipeline_stats(path, pipelines) if pipelines else None)
    if pipelines:
        return _pipeline_stats(path, pipelines)
    decode = token_ab.parse(text)
    if decode:
        return _decode_ab(path, decode)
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
    probe = text.split(None, 8)
    if len(probe) > 1 and all(t.isdigit() for t in probe[:8]):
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


def _tok_s_rate(row):
    """The rate a TCO multiplier can price: a finite positive tok/s attribution
    row, else None (zero or absent rates stay unpriced, never fabricated)."""
    if row.get("unit") != "tok/s":
        return None
    value = row.get("value")
    if not _finite(value):
        return None
    return value if value > 0 else None


def _part_name(value):
    """A device or chip field as text, or None. Some receipts carry an object there."""
    if isinstance(value, dict):
        value = value.get("display_name") or value.get("name") or value.get("chip_id")
    return value if isinstance(value, str) else None


def _workload_meta(meta):
    """Canonical model/context/device identity for a decode-roofline join; malformed pieces stay absent."""
    workload = {}
    model = meta.get("model")
    if isinstance(model, str) and model.strip():
        workload["model"] = model.strip()
    context = meta.get("context")
    if _finite(context) and context > 0:
        workload["context"] = context
    device = _part_name(meta.get("device")) or _part_name(meta.get("chip"))
    if isinstance(device, str) and device.strip():
        workload["device"] = device.strip()
    return workload


def _record_device(rec):
    """The TCO device key a record's own metadata names (device/chip fields a
    receipt carries), or None when nothing in it resolves to a known part.
    `host` is deliberately not read: a host name is where a run happened, not
    which device it measured."""
    meta = rec.get("meta") or {}
    for key in ("device", "device_name", "gpu", "chip", "chip_id"):
        value = _part_name(meta.get(key))
        device = tco.device_for_profile(value) if value else None
        if device:
            return device
    return None


def ingest(paths, device=None, refs=None, tco_kw=None, bounds_gap=None, *, litertlm_metrics=None):
    """Parse every receipt; returns the xray report dict. `device` names the
    hardware profile or TCO device to price measured tok/s rows against; when
    omitted, a receipt's own device metadata is used when it resolves."""
    records, skipped = [], []
    if litertlm_metrics and len(paths) != 1:
        raise ValueError("ANE residency and drafter rates require one .litertlm file")
    for p in paths:
        try:
            if litertlm_metrics:
                rec = _litertlm({**litertlm.read_header(Path(p)), **litertlm_metrics}, p)
            else:
                rec = parse(p)
        except Exception as exc:  # noqa: BLE001 — one bad receipt never sinks the report
            skipped.append({"src": str(p), "error": f"parser failed: {exc}"})
            continue
        if rec is None:
            skipped.append({"src": str(p), "error": "unrecognized receipt format"})
        else:
            records.append(rec)
    return build_report(records, skipped, device=device, refs=refs, tco_kw=tco_kw, bounds_gap=bounds_gap)


def build_report(records, skipped, device=None, refs=None, tco_kw=None, bounds_gap=None):
    resolved_device = None
    if device is not None:
        resolved_device = tco.device_for_profile(device)
        if resolved_device is None:
            raise ValueError(
                f"unknown TCO device or hardware profile {device!r}; known devices: "
                f"{', '.join(tco.device_names())}")
    ref_list = list(refs or tco.DEFAULT_REFS)
    kw = dict(tco_kw or {})
    attribution, headroom, flags, sources = [], [], [], []
    tools, timeline, compiled, waterfall, devices, kernels = [], [], [], [], [], []
    tco_rows = []
    workloads = {}
    for rec in records:
        tool_kind = f"{rec['tool']}:{rec['kind']}"
        meta = rec.get("meta") or {}
        if device_name := _part_name(meta.get("device")) or _part_name(meta.get("chip")):
            cores = meta.get("gpu_cores")
            devices.append(f"{device_name}, {cores} GPU cores" if isinstance(cores, int) else device_name)
        rec_device = resolved_device or _record_device(rec)
        tools.append(tool_kind)
        for row in rec["attribution"]:
            row.setdefault("prov", "measured")
            row.setdefault("tool", tool_kind)          # v2 value, unchanged
            row.setdefault("tool_name", rec["tool"])   # bare name, for grouping
            row.setdefault("tool_kind", tool_kind)     # flavor key, for filtering
            row.pop("tco", None)                       # a prior build never leaks in
            rate = _tok_s_rate(row)
            if rate is not None and rec_device is not None:
                modeled = tco.tco_row(rate, rec_device, refs=ref_list, **kw)
                row["tco"] = modeled
                tco_rows.append({"label": row.get("label"), "component": row.get("component"),
                                 "tool_kind": tool_kind, "src": row.get("src"), **modeled})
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
        waterfall.extend({"tool_kind": tool_kind, **row} for row in rec.get("waterfall", []))
        kernels.extend({"tool_kind": tool_kind, **row} for row in rec.get("kernels", []))
        flags.extend(f"[{rec['kind']}] {f}" for f in rec["flags"])
        srcs = {r["src"] for key in ("attribution", "headroom", "timeline", "compile") for r in rec.get(key, [])}
        sources.extend(sorted(srcs))
        joins_decode = (tool_kind == "coreglass:model-roofline"
                        or any(map(physical_bounds.is_measured_decode_row, rec["attribution"])))
        workload = _workload_meta(meta) if joins_decode else {}
        if workload:
            for src in srcs:
                workloads.setdefault(src, workload)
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
    report = {"schema": REPORT_SCHEMA, "tools": tools, "sources": sorted(set(sources)),
              "attribution": attribution, "headroom": headroom, "timeline": timeline, "compile": compiled,
              "flags": flags_u, "skipped": skipped, "evidence": evidence}
    bundles = [rec["litertlm"] for rec in records if "litertlm" in rec]
    if bundles:
        report["litertlm"] = bundles
    if workloads:
        report["workloads"] = workloads
    if waterfall:
        report["waterfall"] = waterfall
    if kernels:
        report["kernels"] = kernels
    if devices:
        report["devices"] = list(dict.fromkeys(devices))
    if resolved_device is not None or tco_rows:
        report["tco"] = tco.tco_receipt(tco_rows, refs=ref_list, **kw)
        if resolved_device is not None and not tco_rows:
            report["flags"].append(
                "--device given but no measured tok/s attribution rows: tco block is empty")
    gap = physical_bounds.TRACE_GAP if bounds_gap is None else bounds_gap
    bg = physical_bounds.gate_report(report, gap_threshold=gap)
    if bg["checks_evaluated"] > 0:
        report["bounds_gate"] = bg
        for anomaly in bg["anomalies"]:
            line = f"[bounds-gate] {anomaly['kind']}: {anomaly['label']} — {anomaly['detail']}"
            if line not in seen:
                seen.add(line)
                report["flags"].append(line)
    return report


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
    summary = {"schema": SUMMARY_SCHEMA, "tools": report["tools"], "sources": report["sources"],
               "counts": {"receipts": len(report["tools"]), "attribution": len(report["attribution"]),
                          "headroom": len(report["headroom"]), "timeline": len(report["timeline"]),
                          "compile": len(report["compile"]), "skipped": len(report["skipped"])},
               "bottlenecks": [{"rank": i + 1, **b} for i, b in enumerate(bottlenecks)],
               "headroom": [{"rank": i + 1, **h} for i, h in enumerate(headroom)],
               "tracks": [{"rank": i + 1, **t} for i, t in enumerate(tracks)],
               "caveats": report["flags"], "skipped": report["skipped"]}
    if isinstance(report.get("tco"), dict):
        summary["tco"] = report["tco"]
    if isinstance(report.get("bounds_gate"), dict):
        summary["bounds_gate"] = report["bounds_gate"]
    return summary


DIFF_SCHEMA = "coreglass/xray-diff/v1"


CACHE_SCHEMA = "coreglass/xray-report-cache/v1"
CACHE_MAX_ENTRIES = 32  # each entry is a whole parsed report; a small working set is enough

_PARSER_STAMP = None


def _parser_stamp():
    """Fingerprint of the parser's code, folded into the cache key so a code
    change that alters parsed output never resurrects an old report. The
    package version stays fixed between commits; the loaded coreglass module
    sources do not."""
    global _PARSER_STAMP
    if _PARSER_STAMP is None:
        digest = hashlib.blake2b(digest_size=8)
        for name in sorted(sys.modules):
            mod = sys.modules.get(name)
            if mod is None or not name.startswith("coreglass."):
                continue
            src_file = getattr(mod, "__file__", None)
            digest.update(name.encode())
            digest.update(b"\0")
            try:
                digest.update(Path(src_file).read_bytes() if src_file else b"")
            except OSError:
                digest.update(b"unreadable")
            digest.update(b"\0")
        _PARSER_STAMP = digest.hexdigest()
    return _PARSER_STAMP


def _prune_cache(cache_dir):
    """Keep the newest CACHE_MAX_ENTRIES; older reports are dead weight
    (stale parser stamps, edited receipts) and each holds a full report."""
    try:
        entries = sorted(cache_dir.glob("*.json"), key=lambda f: f.stat().st_mtime_ns)
    except OSError:
        return
    for stale in entries[:-CACHE_MAX_ENTRIES]:
        try:
            stale.unlink()
        except OSError:
            pass


def load_report(path, *, cache_dir=None):
    """One receipt, or a previously written xray-report/v2 JSON, -> a report
    dict; anything else goes through the normal ingest path.

    `cache_dir` opts into the parse cache: after the saved-report check, a
    key derived from the input path and bytes identifies the cached report.
    A hit skips the ingest chain. Cache files are replaced atomically, and
    unreadable, corrupt or foreign entries fall back to a parse. The cache
    lives in its own directory, outside the receipt listing."""
    p = Path(path)
    try:
        if litertlm.is_bundle(p):  # neither text decoding nor the whole-file cache is safe here
            return ingest([p])
        d = None if metal_counters.is_xctrace_export(p) else json.loads(p.read_text())
    except (OSError, ValueError):  # ValueError: no JSON, or bytes that are no text. `ingest` names such a file as skipped
        d = None
    if isinstance(d, dict) and d.get("schema") == REPORT_SCHEMA:
        if not isinstance(d.get("attribution"), list):  # cut or edited: say so here, not as a KeyError where it is read
            raise SystemExit(f"{p}: a saved xray report without its attribution rows "
                             f"(`coreglass xray --validate {p}` checks it)")
        return d
    if cache_dir is None:
        return ingest([p])
    return _cached_load(p, Path(cache_dir))


def _cached_load(p, cache_dir):
    try:
        raw = p.read_bytes()
    except OSError:
        return ingest([p])  # an unreadable receipt takes the normal skipped path
    # Use the same path spelling the report embeds, not the resolved path.
    # A filesystem path cannot contain NUL, which separates it from the receipt bytes.
    digest = hashlib.blake2b(os.fsencode(p) + b"\0", digest_size=16)
    digest.update(_parser_stamp().encode())
    digest.update(raw)
    key = digest.hexdigest()
    cache_path = cache_dir / f"{key}.json"
    hit = None
    try:
        hit = json.loads(cache_path.read_text())
    except (OSError, ValueError):
        hit = None
    if isinstance(hit, dict) and hit.get("schema") == CACHE_SCHEMA \
            and hit.get("receipt_key") == key:
        report = hit.get("report")
        if isinstance(report, dict) and report.get("schema") == REPORT_SCHEMA \
                and isinstance(report.get("attribution"), list):
            return report
    report = ingest([p])
    if report.get("skipped"):
        return report  # a failed or partial parse is not worth pinning; a later parser may read it
    payload = {"schema": CACHE_SCHEMA, "receipt_key": key, "report": report}
    staged = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=cache_dir, suffix=".tmp", delete=False,
        ) as fh:
            staged = Path(fh.name)
            json.dump(payload, fh)
        os.replace(staged, cache_path)  # a reader sees either nothing or a whole cache file
        staged = None
        _prune_cache(cache_dir)
    except OSError:
        pass  # a full disk or a read-only dir never breaks the report itself
    finally:
        if staged is not None:
            with contextlib.suppress(OSError):
                staged.unlink(missing_ok=True)
    return report


@contextlib.contextmanager
def reading(*paths):
    """Around the code that reads the reports that `load_report` made of `paths`.

    A reader takes a report as `build_report` makes it. A saved report can be cut or edited, and then the reader fails at
    the row that is not so, with a KeyError, a TypeError or the like. Such a failure ends here with the reason, when
    `--validate` finds an error in the saved report. When it finds none, the failure is an error of the reader and stays
    one, with its traceback."""
    try:
        yield
    except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as exc:
        from coreglass import xray_schema  # it imports this module
        for path in dict.fromkeys(map(str, paths)):
            try:
                if litertlm.is_bundle(Path(path)):
                    continue
                saved = json.loads(Path(path).read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(saved, dict) or saved.get("schema") != REPORT_SCHEMA:
                continue
            errors = [f for f in xray_schema.report_findings(saved) if f["severity"] == xray_schema.ERROR]
            if errors:
                count = "1 error" if len(errors) == 1 else f"{len(errors)} errors"
                raise SystemExit(f"{path}: this saved xray report could not be read ({type(exc).__name__}: {exc}). "
                                 f"`coreglass xray --validate {path}` finds {count} in it, the first at "
                                 f"{errors[0]['path']}: {errors[0]['message']}") from exc
        raise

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


def _diff_direction(unit, delta, monotonic=False, counter=None):
    if monotonic or counter is not None:
        # A since-boot counter only grows, so "up" is not a regression; the
        # delta is informational (see _att monotonic). A metal counter row is
        # diagnostic too: metal_counters.compare decides better/worse, so an
        # L1 bandwidth drop is a workload change, not a rate regression, and
        # never trips --ci-gate.
        return "changed"
    if _is_time_unit(unit):
        return "regression" if delta > 0 else "improvement"
    if _is_rate_unit(unit):
        return "improvement" if delta > 0 else "regression"
    return "changed"


def _range_direction(before, after, direction):
    """`direction` of two rows, unless one is a range that explains the change: its low end also moves when a receipt
    tells more or less about the shape. Ranges of one relative width know the same, so their low ends compare."""
    if "at_most" not in before and "at_most" not in after:
        return direction
    (b, b_hi), (a, a_hi) = ((r["value"], r.get("at_most", r["value"])) for r in (before, after))
    alike = abs(b_hi * a - a_hi * b) <= 0.002 * abs(b * a)
    return direction if alike or a > b_hi or a_hi < b else "changed"


def _diff_key(row, label=None):
    # The unit is part of the key: a row can show registers in one run and spills in the
    # next, and the difference of the two is not a number of anything.
    kernel = row.get("kernel") if _metal_shape_row(row) else None
    return (str(row.get("component")), str(label or row.get("label")),
            str(row.get("tool_kind") or row.get("tool")), str(row.get("unit")),
            kernel if isinstance(kernel, str) and kernel.strip() else None)


def _diff_groups(before, after):
    """The rows of both reports by match key. `pair_as` names a row without the numbers in its label. It counts when each
    side has it once: two files can hold a shader of one name, and their sum is no shader."""
    sides = [report.get("attribution", []) for report in (before, after)]
    once = [Counter(_diff_key(r, r["pair_as"]) for r in rows if r.get("pair_as")) for rows in sides]
    groups = {}, {}
    for rows, group in zip(sides, groups, strict=True):
        for r in rows:
            key = _diff_key(r, r.get("pair_as"))
            group.setdefault(key if once[0][key] == once[1][key] == 1 else _diff_key(r), []).append(r)
    return groups


def _diff_row(row, prefix):
    return {"component": row.get("component"), "label": row.get("label"),
            "tool": row.get("tool"), "tool_name": row.get("tool_name"),
            "tool_kind": row.get("tool_kind"),
            "unit": row.get("unit"),
            **({"kernel": row["kernel"]} if row.get("kernel") else {}),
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
    if any("at_most" in r for r in rows):
        row["at_most"] = sum(r.get("at_most", r.get("value")) or 0 for r in rows)
    shares = [r.get("share") for r in rows]
    row["share"] = sum(shares) if all(isinstance(s, (int, float)) for s in shares) else None
    note = row.get("note")
    row["note"] = (note + "; " if note else "") + f"{len(rows)} same-key rows summed"
    return row


def _diff_tco(bmap, amap, devices, tco_kw, top):
    """Matched tok/s rows with tokens per dollar on both sides, or None when neither
    side names a device. Always priced afresh, so both sides share one set of
    assumptions even when a saved report was written with others."""
    named = [tco.device_for_profile(d) for d in devices or ()]
    if None in named:
        raise ValueError(f"unknown TCO device or hardware profile {devices[named.index(None)]!r}; "
                         f"known devices: {', '.join(tco.device_names())}")

    def device(row, side):
        return named[side] if named else tco.device_for_profile((row.get("tco") or {}).get("device"))

    rows, unpriced, seen = [], 0, bool(named)
    for key, b_rows in bmap.items():
        a_rows = amap.get(key) or []
        if not a_rows or not any(r.get("unit") == "tok/s" for r in b_rows + a_rows):
            continue
        b, a = b_rows[0], a_rows[0]
        b_dev, a_dev = device(b, 0), device(a, 1)
        seen = seen or bool(b_dev or a_dev)
        b_rate, a_rate = _tok_s_rate(b), _tok_s_rate(a)
        # repeated rows would have to be summed or picked from: neither is a measured rate
        if len(b_rows) > 1 or len(a_rows) > 1 or None in (b_dev, a_dev, b_rate, a_rate):
            unpriced += 1
            continue
        rows.append({"label": a.get("label"), "component": a.get("component"),
                     "tool_kind": a.get("tool_kind") or a.get("tool"),
                     **tco.compare(b_rate, b_dev, a_rate, a_dev, **tco_kw)})
    if not seen:
        return None
    rows.sort(key=lambda r: (-abs(math.log(r["multiplier"])) if r["multiplier"] > 0 else -math.inf,
                             str(r["label"])))
    assumptions = tco.tco_receipt([s for r in rows for s in (r["before"], r["after"])], refs=(),
                                  **tco_kw)["assumptions"]
    assumptions["multiplier"] = "tokens_per_dollar(after) / tokens_per_dollar(before), both rates measured"
    return {"prov": "modeled", "assumptions": assumptions, "matched": len(rows), "unpriced": unpriced,
            "rows": rows[:top]}


def _diff_tco_markdown(block):
    if not block:
        return []
    lines = ["", "## Throughput per dollar (modeled)", ""]
    if block["rows"]:
        a = block["assumptions"]
        lines += [(f"tok/s is measured on both sides; $ is modeled ({a['amortization_hours']} h write-off, "
                   f"${_g(a['usd_per_kwh'])}/kWh)."), "",
                  "| label | device | tok/s | change | tokens/$ | change | multiplier | reading |",
                  "|---|---|---|---|---|---|---|---|"]
    for r in block["rows"]:
        b, a = r["before"], r["after"]
        device = b["device"] if b["device"] == a["device"] else f"{b['device']} -> {a['device']}"
        lines.append(f"| {_cell(r['label'])} | {device} | {b['tok_s']:g} -> {a['tok_s']:g} | {r['tok_s_pct']:+g}% | "
                     f"{b['tokens_per_dollar']:,.0f} -> {a['tokens_per_dollar']:,.0f} | "
                     f"{r['tokens_per_dollar_pct']:+g}% | x{r['multiplier']:g} | {r['reading']} |")
    if note := tco.price_note(s["device"] for r in block["rows"] for s in (r["before"], r["after"])):
        lines += ["", note]
    if block["matched"] > len(block["rows"]):
        lines += ["", f"{block['matched'] - len(block['rows'])} more rows not shown (--top)."]
    if block["unpriced"]:
        lines += ["", (f"{block['unpriced']} matched tok/s rows are not priced: a side has no known device, "
                       "no positive rate, or repeats the row. Name the devices with --device BEFORE --device AFTER.")]
    elif not block["rows"]:
        lines.append("No tok/s row appears on both sides, so there is nothing to price.")
    return lines


# --- Workbook #359 (DeeStiz/quench): metal compile-shape cliff alarms ---
# metal-xray's own diff-test calls a PSO maxThreadsPerThreadgroup drop the
# "register-spill occupancy cliff"; a threadgroup-SRAM growth that crosses one
# of the Apple7/8 fixed-partition residency tiers (8,192/10,922/16,384/32,768 B
# -> 4/3/2/1 TGs/core) is the TG cliff; an explicit spill counter growing (or
# appearing) is the spill alarm; and a shader that balloons is the code-size
# cliff. Quench banked the mirror-image win: one kernel went 217 KB code /
# 2,928 B spill -> 6.6 KB / 0 spill when its fix landed, and the cliff is how
# they caught it. Alarms are diff regressions with a named cause, so a CI gate
# trips on the shape, not just the milliseconds.

METAL_TOOL = "metal-xray"
SPILL_LABEL = "register spill"
CODE_SIZE_LABEL = "shader code size"
PSO_THREADS_LABEL = "PSO max threads/TG"
TG_LABELS = ("static threadgroup", "PSO static threadgroup")
METAL_SHAPE_LABELS = (*TG_LABELS, SPILL_LABEL, PSO_THREADS_LABEL, CODE_SIZE_LABEL)
TG_RESIDENCY_TIERS = ((8192.0, 4), (10922.0, 3), (16384.0, 2), (32768.0, 1))
CODE_SIZE_CLIFF_RATIO = 4.0     # after/before at which a growth is a cliff...
CODE_SIZE_CLIFF_FLOOR_BYTES = 32768.0  # ...and the growth it must exceed (a
# 2x on a 20 KB shader is an edit, not a cliff; 6.6 KB -> 217 KB is both)


def _metal_shape_row(row):
    return row.get("label") in METAL_SHAPE_LABELS and (
        row.get("tool_name") == METAL_TOOL
        or any(str(row.get(key) or "").startswith(METAL_TOOL + ":") for key in ("tool_kind", "tool"))
    )


def _tg_residency_tier(static_tg_bytes):
    """Threadgroups per core at this static TG size on the Apple7/8 fixed
    partitions (metal-xray's own 4/3/2/1 thresholds); None for invalid counts."""
    b = _metal_byte_count(static_tg_bytes)
    if b is None:
        return None
    for cap, tier in TG_RESIDENCY_TIERS:
        if b <= cap:
            return tier
    return 0  # above 32 KiB: no fixed-partition residency left at all


def _metal_alarm(kind, a, b, note, *, direction="regression"):
    """One alarm row, shaped like a diff delta row so tables can render it."""
    return {"alarm": kind, "direction": direction,
            "component": a.get("component"), "label": a.get("label"),
            "tool": a.get("tool"), "tool_name": a.get("tool_name") or METAL_TOOL,
            "tool_kind": a.get("tool_kind") or a.get("tool"),
            "kernel": a["kernel"], "unit": a.get("unit"), "before": (b or {}).get("value"),
            "after": a.get("value"),
            "delta": (None if not isinstance(a.get("value"), (int, float))
                      or not isinstance((b or {}).get("value"), (int, float))
                      else round(a["value"] - b["value"], 6)),
            "src_before": (b or {}).get("src"), "src_after": a.get("src"),
            "prov": a.get("prov") or (b or {}).get("prov"), "note": note}


def _diff_alarms(before_groups, after_groups):
    """Metal compile-shape alarms over individual observations, before --top.

    Rows are grouped by kernel name, but two captures of the same metric
    for one kernel still cannot be paired from the name alone. Keep their
    aggregate delta descriptive and report the missing comparison.
    """
    alarms, flags = [], []
    for key in dict.fromkeys((*before_groups, *after_groups)):
        before_rows, after_rows = before_groups.get(key, ()), after_groups.get(key, ())
        row = (after_rows or before_rows)[0]
        if not _metal_shape_row(row):
            continue
        label, kernel = row["label"], key[-1]
        if kernel is None:
            flags.append(f"Metal compile shape not checked: {label} — missing kernel name "
                         "(re-ingest receipts if using an older saved report)")
        elif len(before_rows) > 1 or len(after_rows) > 1:
            flags.append(f"Metal compile shape not checked: {label} [{kernel}] — "
                         f"ambiguous captures ({len(before_rows)} before, {len(after_rows)} after)")
        if kernel is None or len(after_rows) != 1 or len(before_rows) > 1:
            continue
        a = after_rows[0]
        b = before_rows[0] if before_rows else None
        av, bv = a.get("value"), (b or {}).get("value")
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
        if label == SPILL_LABEL:
            av, bv = _metal_byte_count(av), _metal_byte_count(bv)
            if av is None or av == 0:
                continue
            if bv is None:
                alarms.append(_metal_alarm("register_spill", a, None,
                                           "register spills reported; baseline not captured",
                                           direction="new"))
            elif av > bv:
                note = ("register spills grew" if bv else "register spills appeared (baseline measured zero)")
                alarms.append(_metal_alarm("register_spill", a, b, note))
        elif label == PSO_THREADS_LABEL and b is not None and num(av) and num(bv) and av < bv:
            alarms.append(_metal_alarm("register_spill", a, b,
                                       "PSO maxThreadsPerThreadgroup dropped — "
                                       "metal-xray's register-spill occupancy cliff: "
                                       "trim live accumulators or control unrolling"))
        elif label in TG_LABELS and b is not None:
            bt, at = _tg_residency_tier(bv), _tg_residency_tier(av)
            if bt is not None and at is not None and at < bt:
                alarms.append(_metal_alarm("tg_residency_cliff", a, b,
                                           f"threadgroup SRAM growth drops Apple7/8 "
                                           f"residency {bt} -> {at} TGs/core (and "
                                           "consumes unified SRAM on Apple9/10)"))
        elif label == CODE_SIZE_LABEL and b is not None and _finite(av) and _finite(bv) \
                and bv > 0 and av - bv >= CODE_SIZE_CLIFF_FLOOR_BYTES \
                and av >= CODE_SIZE_CLIFF_RATIO * bv:
            alarms.append(_metal_alarm("code_size_cliff", a, b,
                                       f"code size grew {bv:g} -> {av:g} B "
                                       f"(x{av / bv:.1f}) — a compile-shape cliff; "
                                       "check what inlined or unrolled"))
    return alarms, flags


def diff(before, after, top=10, devices=None, tco_kw=None):
    """Before/after view of two xray reports (`coreglass/xray-diff/v1`): matched
    attribution rows ranked by absolute value delta with a direction tag
    (regression for time going up, improvement for rates going up), rows only
    in `after` as `new`, rows only in `before` as `removed`, and per-unit value
    totals. Rows whose value did not move count under `unchanged` and stay out
    of the ranked list; `top` bounds each emitted list.

    Per-kernel compiler counters (registers, spills, occupancy) are compared kernel by
    kernel in `kernel_counters`; `counter_gate` judges them, `diff_gate` does not.

    `devices` is the (before, after) pair of TCO devices or hardware profiles;
    without it each side's own device metadata is used. A priced diff gains a
    `tco` block. It never feeds the CI gate, which judges measured values only."""
    top = 10 if top is None else max(int(top), 1)

    def _num(v):
        return v if isinstance(v, (int, float)) else None

    bmap, amap = _diff_groups(before, after)
    tco_block = _diff_tco(bmap, amap, devices, tco_kw or {}, top)
    alarms, flags = _diff_alarms(bmap, amap)
    alarm_by_key = {_diff_key(al): al for al in alarms}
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
               "direction": _range_direction(b, a, _diff_direction(a.get("unit") or b.get("unit"), av - bv,
                                                                  bool(a.get("monotonic")),
                                                                  a.get("counter") or b.get("counter"))),
               "src_before": b.get("src"), "src_after": a.get("src"),
               "prov": a.get("prov") or b.get("prov"), "note": a.get("note") or b.get("note")}
        if a.get("kernel"):
            row["kernel"] = a["kernel"]
        if (al := alarm_by_key.get(key)) and al["direction"] == "regression":
            row["alarm"] = al["alarm"]
            row["direction"] = "regression"
            row["note"] = (row.get("note") + " — " if row.get("note") else "") + al["note"]
        if a.get("counter") or b.get("counter"):
            row["counter"] = a.get("counter") or b.get("counter")
        bs, a_s = _num(b.get("share")), _num(a.get("share"))
        if bs is not None and a_s is not None:
            row["share_before"], row["share_after"] = bs, a_s
            row["share_delta"] = round(a_s - bs, 6)
        deltas.append(row)
    for key, a in amap.items():
        if key not in bmap:
            row = _diff_row(a, "after")
            if al := alarm_by_key.get(key):
                row["alarm"] = al["alarm"]
            new_rows.append(row)
    # Matched Metal cliff alarms are tagged before sorting so the gate sees
    # them even outside --top. A new spill advisory never trips the gate.
    deltas.sort(key=lambda r: (-abs(r["delta"]), str(r.get("label")), r.get("kernel") or ""))

    totals = {}
    # GPU counters (rows with a `counter` key) are percentages of different units: a sum means nothing
    b_rows, a_rows = ([r for r in side.get("attribution", []) if not r.get("counter")] for side in (before, after))
    for unit in {r.get("unit") for r in [*b_rows, *a_rows] if not _is_rate_unit(r.get("unit"))}:  # nor of rates
        bt = sum(_num(r.get("value")) or 0 for r in b_rows if r.get("unit") == unit)
        at = sum(_num(r.get("value")) or 0 for r in a_rows if r.get("unit") == unit)
        totals[str(unit)] = {"before": round(bt, 6), "after": round(at, 6),
                             "delta": round(at - bt, 6)}

    # The gate verdict is computed over the FULL row sets, before --top
    # truncates the emitted lists: a regression must trip the gate even when
    # it does not rank into the top N printed rows.
    worst = _gate_worst(deltas)
    counters = metal_counters.compare(before, after)
    compiled = kernel_counters.compare(before, after, top)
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
            **({"alarms": alarms} if alarms else {}),
            **({"flags": flags} if flags else {}),
            "value_totals": totals,
            **({"metal_counters": counters} if counters else {}),
            **({"kernel_counters": compiled} if compiled else {}),
            **({"tco": tco_block} if tco_block else {})}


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
        b, a = _fnum(r.get("before")), _fnum(r.get("after"))
        if b is None or a is None:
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


def counter_gate(d):
    """(counters compared at all, the worst `worse` counter as (how far, row) or None) of a diff, over
    the per-kernel compiler counters and the measured Metal ones. See `kernel_counters.worse_by`."""
    compiled, measured = d.get("kernel_counters") or {}, d.get("metal_counters") or []
    rows = [compiled["gate_worst"]] if compiled.get("gate_worst") else []
    rows += [{"kernel": s["scope"] or s["tool_kind"], **r} for s in measured for r in s["rows"]
             if r["change"] == "worse"]
    worst = max(rows, key=kernel_counters.worse_by, default=None)
    return (bool(compiled.get("compared") or measured),
            None if worst is None else (kernel_counters.worse_by(worst), worst))


def counter_gate_failure(d, threshold):
    """Why a diff fails the counter gate at `threshold` percent, or None when it passes. The CLI,
    the app and the exported image all say it with this sentence."""
    compared, worst = counter_gate(d)
    if not compared:
        if (d.get("kernel_counters") or {}).get("no_shared_counters"):
            return "matched kernels have no shared numeric counters, so the gate checked nothing"
        return ("no kernel has counters on both sides, so the gate checked nothing "
                "(a report saved by an older coreglass has none: pass the original receipt)")
    if worst and worst[0] > threshold:
        how, row = worst
        far = ("up from zero" if how == math.inf
               else f"worse by {_g(how, '.1f')}{' points' if row['unit'] == '%' else '%'}")
        return (f"'{row['kernel']}' {row['label'].lower()} {_g(row['before'])} -> "
                f"{_g(row['after'])} {row['unit']}, {far} (threshold {_g(threshold)})")
    return None


def diff_label(row):
    label = row.get("label") or ""
    return f"{label} [{row['kernel']}]" if row.get("kernel") else label


def diff_markdown(d, title="xray diff"):
    """The before/after diff as a markdown table: ranked value deltas with
    their direction tag, then the new and removed rows and the per-unit totals."""
    lines = [f"# {title}", ""]
    tools_b = ", ".join(d["before"].get("tools") or []) or "?"
    tools_a = ", ".join(d["after"].get("tools") or []) or "?"
    lines.append(f"before: {tools_b}  |  after: {tools_a}")
    lines += metal_counters.compare_markdown(d.get("metal_counters") or [])
    lines += kernel_counters.compare_markdown(d.get("kernel_counters"))
    lines += _diff_tco_markdown(d.get("tco"))
    if d.get("flags"):
        lines += ["", "## Comparison caveats", "", *(f"- {flag}" for flag in d["flags"])]
    lines.append("")
    lines.append("| delta | direction | unit | component | label | before | after | share delta |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in d.get("deltas", []):
        share = r.get("share_delta")
        lines.append("| {delta} | {direction} | {unit} | {component} | {label} | {before} | {after} | {share} |"
                     .format(delta=_fmt(r.get("delta"), r.get("unit")), direction=r.get("direction", ""),
                             unit=r.get("unit") or "", component=r.get("component") or "",
                             label=_cell(diff_label(r)), before=r.get("before"), after=r.get("after"),
                             share=f"{share:+.4f}" if isinstance(share, (int, float)) else "–"))
    if not d.get("deltas"):
        lines.append("| – | – | – | – | no matched rows moved | – | – | – |")
    if d.get("alarms"):
        lines += ["", "## Alarms", "", "| alarm | label | before | after | unit | note |", "|---|---|---|---|---|---|"]
        for al in d["alarms"]:
            lines.append("| {alarm} | {label} | {before} | {after} | {unit} | {note} |".format(
                alarm=al.get("alarm"), label=_cell(diff_label(al)),
                before=al.get("before"), after=al.get("after"),
                unit=al.get("unit") or "", note=_cell(al.get("note"))))
    for key, heading in (("new", "New in after"), ("removed", "Removed from after")):
        rows = d.get(key) or []
        if not rows:
            continue
        lines += ["", f"## {heading}", "", "| label | unit | value |", "|---|---|---|"]
        for r in rows:
            lines.append("| {label} | {unit} | {value} |".format(
                label=_cell(diff_label(r)), unit=r.get("unit") or "", value=r.get("after", r.get("before"))))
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


def _compile_value(row):
    value, unit = row["value"], row["unit"]
    if row.get("tool") == "litertlm":
        if unit in ("%", "x"):
            return f"{value:.4g}{unit}"
        if unit == "bytes":
            for power, suffix in ((30, "GiB"), (20, "MiB"), (10, "KiB")):
                if value >= 1 << power:
                    return f"{value / (1 << power):.4g} {suffix}"
    return _fmt(value, unit)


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
    bg = report.get("bounds_gate")
    if isinstance(bg, dict) and bg.get("anomalies"):
        lines.append("## Physical-bounds anomaly gate")
        lines.append("| kind | ratio | label | detail | src |")
        lines.append("|---|---|---|---|---|")
        for a in bg["anomalies"]:
            ratio = f"{a['ratio']:.4g}x" if isinstance(a.get("ratio"), (int, float)) else "–"
            lines.append(f"| {_cell(a['kind'])} | {ratio} | {_cell(a['label'])} | "
                         f"{_cell(a['detail'])} | `{a['src']}` |")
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
            share = f"{_g(a['share'] * 100, '.1f')}%" if a.get("share") is not None else "–"
            note = _cell(a.get("note"))
            lines.append(f"| {share} | {_fmt(a['value'], a['unit'])} | {_cell(a['component'])} | "
                         f"{_cell(a['label'])} | {note} | `{a['src']}` |")
        lines.append("")
    tco_block = report.get("tco")
    if isinstance(tco_block, dict) and tco_block.get("rows"):
        refs = list(tco_block.get("refs") or [])
        lines.append("## Throughput per dollar (modeled)")
        lines.append("tok/s is measured; $/hr, tokens/$ and the multipliers are modeled against "
                     + ", ".join(refs) + " at the same tok/s, so a multiplier is a cost-per-hour ratio.")
        lines.append("| tok/s | device | $/hr | tokens/$ | " + " | ".join(f"vs {r}" for r in refs)
                     + " | label | src |")
        lines.append("|" + "---|" * (6 + len(refs)))
        for r in tco_block["rows"]:
            vs = r.get("vs") or {}
            mults = []
            for ref in refs:
                m = (vs.get(ref) or {}).get("effective_cluster_cost_multiplier")
                mults.append(f"x{_g(m)}" if isinstance(m, (int, float)) and not isinstance(m, bool) else "–")
            tpd = r.get("tokens_per_dollar")
            tpd_s = _g(tpd, ",.0f") if isinstance(tpd, (int, float)) and not isinstance(tpd, bool) else "–"
            lines.append(f"| {_fmt(r.get('tok_s'), 'tok/s')} | {_cell(r.get('device'))} | "
                         f"${r.get('cost_per_hour_usd')}/hr | {tpd_s} | " + " | ".join(mults) +
                         f" | {_cell(r.get('label'))} | `{r.get('src')}` |")
        lines.append("")
        if note := tco.price_note(r.get("device") for r in tco_block["rows"]):
            lines += [note, ""]
    if report["timeline"]:
        show = lambda v, unit="": "–" if v is None else _g(v) + unit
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
            lines.append(f"| {c['target']} | {_compile_value(c)} | {_cell(c['label'])} | "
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
