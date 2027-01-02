"""Receipt sniffing and parsing for `coreglass xray`: one file in, one normalized record out.

This module decides which analyzer reads a file; the analyzers are in `xray_<vendor>.py`.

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
  metal-nax            `metal-nax --emit` static AIR module counts, including
                       matmul2d with one or two FP8 inputs (not GPU dispatches)
  Metal AIR text       `metal -S -emit-llvm`: static instruction mix per kernel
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
                       with pipeline-cache hit share and optional inline `spirv`
  SPIR-V compute       spirv-dis assembly or .spv with spirv-dis on PATH:
                       subgroup lane fill, barriers and live SSA pressure
  Vulkan coopmat       SPIR-V binary (.spv) or spirv-dis text: static KHR
                       cooperative matrix sites and MxNxK tiles per compute entry
  shaderdb             the AGX/Xe lines above, summarized per file

Every row keeps `prov`/`src` per docs/DESIGN.md. Derived numbers (headroom
percentages, regime shares) are `modeled` with the rule stated; raw counters
are `measured`.
"""

import json
import re
from pathlib import Path

from coreglass import (
    attunekv, gate, ggml_timings, kernel_roofline, litertlm, locate_error, looped_moe, mem_cliff, metal_counters,
    metal_nax, optimizer_facts, physical_bounds, pipeline_stats, rank_timeline, roofline, shader_profile,
    spirv, split_crossover, token_ab, vk_decode_xray, xray_coopmat,
)
from coreglass.xray_air import _metal_air_mix, _metal_nax
from coreglass.xray_ane import _ane_calls, _ane_islands, _ane_raw, _ane_text, _hwxc_benchmark
from coreglass.xray_ane_mil import _ANEC_SCHEMA, _anec_package, _anep_package, _hwxc_plan
from coreglass.xray_apple import SCHEMA as _APPLE_LAYERS_SCHEMA
from coreglass.xray_apple import analyze as _apple_layers
from coreglass.xray_common import _finite, _jsonl, _record_has_content
from coreglass.xray_cpu import (
    _cme_latency, _cpu_xray, _cpuxray_pprof_text, _engine_stats, _onedisp_text, _perf_json_rows, _perf_stat,
    _perf_stat_text, _ring_timeline,
)
from coreglass.xray_cuda import (
    _coda_dma, _coda_smcopy, _cuda_analyze, _cuda_dev_check, _cuda_diff_receipt, _cuda_dossier, _cuda_llmprobe,
    _cuda_pick, _cuda_pick_cache, _cuda_profile, _cuda_ptxas_sass_text, _cuda_safe_kernel, _cuda_tile_ir,
    _cuda_trace, _cuda_verify_sync, _cuda_wall, _cuda_world, _cuverflo_scan, _dally_tax_receipt, _ncu_csv,
    _ncu_source_csv, _ptx_gate_report, _splitk_trace,
)
from coreglass.xray_hk_anatomy import _hk_anatomy
from coreglass.xray_metal import (
    _gpudebug_profiles, _metal_analyze, _metal_counters, _metal_dispatch_profile,
    _metal_shader_profile, _metal_stream_xray, _shader_profile_ab,
)
from coreglass.xray_mlx import (
    _is_mlx_gpu_profile, _is_mlx_wave, _is_optbench_row, _mlx_gpu_profile, _mlx_waves, _omarchy_census,
    _optbench_eval, _sushi_timeline,
)
from coreglass.xray_reports import (
    _attune_handoff, _attunekv_report, _bw_profile, _cp_kv, _exl3_kslab_bench, _gate_report, _ggml_timings,
    _hawkeye_check, _iso_claim, _litertlm, _locate_report, _looped_moe, _mem_cliff_report, _odr_elfmap,
    _optimizer_facts, _physical_bounds_report, _quant_manifest, _rank_timeline_report, _sandwich_norm_bench,
    _spill_cliff, _torch_compile_report, _twincore_parity, _vk_bottleneck_report, _vk_decode_xray_report,
)
from coreglass.xray_roofline import (
    _kernel_roofline_report, _model_roofline_report, _roofline_report, _split_crossover_report,
)
from coreglass.xray_spirv import _spirv
from coreglass.xray_vulkan import (
    _chrome_trace, _decode_ab, _pipeline_stats, _shaderdb, _vulkan_compile, _vulkan_decode_compare, _vulkan_trace,
    parse_shaderdb_text,
)


class XrayEmptyReceiptError(ValueError):
    """A recognized xray analyzer returned a receipt shell with nothing to judge.

    A zero-row record is not a measurement. When it carries no diagnostic either, accepting it would put a
    plausible tool name in a report while the analyzer said nothing at all. A flags- or evidence-only record is
    different: the analyzer did speak, as a header-only cuobjdump capture does when it cannot certify LOCAL:0.
    """


def _raise_if_empty(rec, path):
    """Fail a recognized analyzer whose normalized record has neither rows nor a diagnostic."""
    if rec is None or _record_has_content(rec):
        return
    tool = rec.get("tool", "unknown-tool")
    kind = rec.get("kind", "unknown-kind")
    raise XrayEmptyReceiptError(
        f"{path}: xray analyzer {tool}:{kind} silently returned an empty receipt: zero rows and no diagnostic")


def _detect_json(d):
    if not isinstance(d, dict):
        return None
    schema = d.get("schema")
    if schema == litertlm.SCHEMA:
        return "litertlm-bundle"
    if schema == metal_nax.SCHEMA:
        return "metal-nax"
    if schema == _APPLE_LAYERS_SCHEMA:
        return "apple-layers"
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
    if rec is not None:
        _raise_if_empty(rec, path)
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


def _coopmat(data, path):
    """The op mix of a compute shader with KHR cooperative matrices, or None. It reads a binary without spirv-dis."""
    if isinstance(data, bytes):
        found = data.startswith((b"\x03\x02\x23\x07", b"\x07\x23\x02\x03"))
    else:
        found = "OpTypeCooperativeMatrixKHR" in data and re.search(r"(?m)^[ \t]*OpEntryPoint\s+GLCompute\b", data)
    return xray_coopmat.parse(data, path) if found else None


def _parse(path):
    path = Path(path)
    if litertlm.is_bundle(path):
        return _litertlm(litertlm.read_header(path), path)
    if metal_counters.is_xctrace_export(path):  # streamed: a few seconds of samples can be gigabytes
        found = metal_counters.parse_xctrace(path)
        return _metal_counters(found, path) if found else None
    if path.suffix.lower() == ".spv":
        if coopmat := _coopmat(path.read_bytes(), path):
            return coopmat
        if (assembly := spirv.disassemble(path)) is not None:
            return _spirv(assembly, path)
    text = path.read_text(errors="replace")
    if coopmat := _coopmat(text, path):
        return coopmat
    if "OpEntryPoint" in text and (shader := _spirv(text, path)):
        return shader
    if metal_counters.is_xcode_csv(text):
        return _metal_counters(metal_counters.parse_xcode_csv(text), path)
    if "!air.kernel" in text and (mix := _metal_air_mix(text, path)):
        return mix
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
                      "apple-layers": _apple_layers,
                      "metal-nax": _metal_nax,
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
