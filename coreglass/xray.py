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
  metal-nax            `metal-nax --emit` static AIR module counts, including
                       matmul2d with one or two FP8 inputs (not GPU dispatches)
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
  Vulkan coopmat       SPIR-V binary (.spv) or spirv-dis text: static KHR
                       cooperative matrix sites and MxNxK tiles per compute entry
  shaderdb             the AGX/Xe lines above, summarized per file

Every row keeps `prov`/`src` per docs/DESIGN.md. Derived numbers (headroom
percentages, regime shares) are `modeled` with the rule stated; raw counters
are `measured`.
"""

import contextlib
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from coreglass import (
    attunekv,
    gate,
    ggml_timings,
    kernel_counters,
    kernel_roofline,
    litertlm,
    locate_error,
    looped_moe,
    mem_cliff,
    metal_counters,
    metal_nax,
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
    xray_coopmat,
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

# ---------------------------------------------------------------------------
# Vendor analyzers live in focused modules (G14); re-exported here so
# `from coreglass import xray` keeps working for every existing caller.
# ---------------------------------------------------------------------------
from coreglass.xray_ane import (  # noqa: F401 - re-exported for existing callers
    _ANE_CALL,
    _ANE_EXEC,
    _ANE_WALL,
    _ANEC_SCHEMA,
    _HWXC,
    _ane_call_rows,
    _ane_calls,
    _ane_islands,
    _ane_raw,
    _ane_text,
    _anec_package,
    _anep_package,
    _hwxc_benchmark,
    _hwxc_plan,
    _latency_rows,
)
from coreglass.xray_common import (  # noqa: F401 - re-exported for existing callers
    _DEVICE,
    WATERFALL_BINS,
    _at_least,
    _att,
    _comp,
    _component,
    _counter,
    _dicts,
    _finite,
    _fnum,
    _g,
    _gpu_waits,
    _head,
    _jsonl,
    _latency,
    _merged,
    _num,
    _outside,
    _plural,
    _positive,
    _quantile,
    _share01,
    _spans_record,
    _split_passes,
    _src,
    _track_row,
    _union,
    _us_to_ms,
    _waterfall_rows,
)
from coreglass.xray_cpu import (  # noqa: F401 - re-exported for existing callers
    _CME_LOAD,
    _KV_INT,
    _ONEDISP_FIELD,
    _ONEDISP_ROW,
    _PERF_BAD,
    _PERF_CLUSTER,
    _PERF_CSV,
    _PERF_CSV_FIRST,
    _PERF_ELAPSED,
    _PERF_TEXT,
    _PPROF_ROW,
    _RING_ROW,
    _SME_EVENTS,
    _STATS_KEYS,
    _cme_latency,
    _cme_samples,
    _cpu_xray,
    _cpuxray_pprof_text,
    _engine_stats,
    _onedisp_text,
    _perf_csv_rows,
    _perf_json_rows,
    _perf_num,
    _perf_row,
    _perf_split,
    _perf_stat,
    _perf_stat_text,
    _perf_text_rows,
    _ring_clock_levels,
    _ring_timeline,
    _sme_event,
    _sme_key,
)
from coreglass.xray_cuda import (  # noqa: F401 - re-exported for existing callers
    _CU_BARRIERS,
    _CU_BYTES,
    _CU_CMEM,
    _CU_COMPILING,
    _CU_CTIME,
    _CU_PROPS,
    _CU_REGS,
    _CU_SASS_ARCH,
    _CU_SASS_FN,
    _CU_SASS_LINE,
    _CUDA_TEXT_TOKENS,
    _GEMM_NAME,
    _MEMSET_NAME,
    _SPLITK_NAME,
    _STALL_HINT,
    _apply_verify_sync_gate,
    _attach_dally_tax,
    _bytes_note,
    _coda_dma,
    _coda_smcopy,
    _cuda_analyze,
    _cuda_dev_check,
    _cuda_diff_receipt,
    _cuda_dossier,
    _cuda_inst_count,
    _cuda_llmprobe,
    _cuda_pick,
    _cuda_pick_cache,
    _cuda_profile,
    _cuda_ptxas_sass_text,
    _cuda_safe_kernel,
    _cuda_tile_ir,
    _cuda_trace,
    _cuda_verify_sync,
    _cuda_wall,
    _cuda_width_total,
    _cuda_world,
    _cuverflo_scan,
    _dally_tax_receipt,
    _gemm_split_k,
    _is_memset_launch,
    _kernel_roofline_report,
    _lachesis_verify_flags,
    _llmprobe_completions,
    _ncu_csv,
    _ncu_source_csv,
    _pick_speedup,
    _ptx_gate_report,
    _splitk_trace,
    _stall_rows,
    cuda_resources,
    splitk_injections,
)
from coreglass.xray_metal import (  # noqa: F401 - re-exported for existing callers
    _HKFA_COMPUTE,
    _HKFA_END,
    _HKFA_HEADER,
    _HKFA_PRE,
    _HKFA_PROG,
    _HKFA_RENDER,
    _HKFA_SUBMIT,
    _HKFA_TSNS,
    _HKFA_UNMODELED,
    _HKFA_US,
    _TG_PER_CORE,
    CODE_SIZE_CLIFF_FLOOR_BYTES,
    CODE_SIZE_CLIFF_RATIO,
    CODE_SIZE_LABEL,
    METAL_SHAPE_LABELS,
    METAL_TOOL,
    PSO_THREADS_LABEL,
    SPILL_LABEL,
    TG_LABELS,
    TG_RESIDENCY_TIERS,
    _gpudebug_profiles,
    _hk_anatomy,
    _metal_alarm,
    _metal_analyze,
    _metal_byte_count,
    _metal_counters,
    _metal_dispatch_profile,
    _metal_group_note,
    _metal_groups,
    _metal_nax,
    _metal_occupancy,
    _metal_shader_profile,
    _metal_shape_row,
    _metal_spill_total,
    _metal_stream_xray,
    _shader_profile_ab,
    _tg_residency_tier,
)
from coreglass.xray_mlx import (  # noqa: F401 - re-exported for existing callers
    _MLX_HOST,
    _MLX_PHASE_MARKS,
    _gpu_clock,
    _grid_note,
    _host_bounds,
    _is_mlx_gpu_profile,
    _is_mlx_wave,
    _is_optbench_row,
    _mlx_dispatches,
    _mlx_exl3,
    _mlx_gpu_profile,
    _mlx_gpu_spans,
    _mlx_grids,
    _mlx_matmul_rates,
    _mlx_memory_rows,
    _mlx_phase_at,
    _mlx_phase_bounds,
    _mlx_phase_cost_rows,
    _mlx_phase_costs,
    _mlx_phase_rows,
    _mlx_untimed,
    _mlx_wave_decode,
    _mlx_wave_memory,
    _mlx_wave_timing,
    _mlx_waves,
    _omarchy_census,
    _optbench_eval,
    _period,
    _sushi_timeline,
    _tick_flags,
    _unwrap,
    _valid_mlx_wave,
    ingest_mlx_phases,
)
from coreglass.xray_reports import (  # noqa: F401 - re-exported for existing callers
    _attune_handoff,
    _attunekv_report,
    _bw_profile,
    _cp_kv,
    _dump_num,
    _exl3_kslab_bench,
    _gate_report,
    _ggml_matmuls,
    _ggml_timings,
    _hawkeye_check,
    _iso_claim,
    _litertlm,
    _locate_report,
    _looped_moe,
    _mem_cliff_report,
    _model_roofline_report,
    _odr_elfmap,
    _optimizer_facts,
    _physical_bounds_report,
    _quant_manifest,
    _rank_timeline_report,
    _roofline_report,
    _sandwich_norm_bench,
    _spill_cliff,
    _split_crossover_report,
    _torch_compile_report,
    _twincore_parity,
    _vk_bottleneck_report,
    _vk_decode_xray_report,
)
from coreglass.xray_vulkan import (  # noqa: F401 - re-exported for existing callers
    _BRW_COMPACT,
    _BRW_GRF,
    _BRW_PROMOTED,
    _DECODE_WORK,
    _DISPATCH_COUNTERS,
    _NUM_LABEL,
    _RADV_CLOSE,
    _RADV_FIELD,
    _RADV_HEADER_NUM,
    _RADV_KEY,
    _RADV_NAME,
    _RADV_OPEN,
    _SHADER_LINE,
    _SHADER_NAME,
    _SHADER_NOTES,
    _SPILLS_FILLS,
    _brw_fields,
    _chrome_trace,
    _count_dispatch,
    _decode_ab,
    _decode_dispatch_bounds,
    _decode_dispatch_ns,
    _decode_rank,
    _decode_rate,
    _decode_uint,
    _decode_window,
    _decode_work_mismatches,
    _pipeline_stats,
    _radv_stage,
    _shader_view,
    _shaderdb,
    _vulkan_compile,
    _vulkan_decode_arm,
    _vulkan_decode_compare,
    _vulkan_trace,
    occupancy_agx,
    occupancy_amd,
    occupancy_xe,
    parse_shaderdb_text,
)


def _detect_json(d):
    if not isinstance(d, dict):
        return None
    schema = d.get("schema")
    if schema == litertlm.SCHEMA:
        return "litertlm-bundle"
    if schema == metal_nax.SCHEMA:
        return "metal-nax"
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
    if path.suffix.lower() == ".spv":
        return xray_coopmat.parse(path.read_bytes(), path)
    text = path.read_text(errors="replace")
    if "OpTypeCooperativeMatrixKHR" in text and re.search(r"(?m)^[ \t]*OpEntryPoint\s+GLCompute\b", text):
        return xray_coopmat.parse(text, path)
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

_NO_TCO_ROWS = "--device given but no measured tok/s attribution rows: tco block is empty"

def judges_to_a_row(report):
    """True when a parsed report has at least one row a gate can judge.
    This is the row set `App.xray_ingest` accepts; keep both ends of the
    xray receipt ingest (shell subcommand and app endpoint) on it."""
    # The --device advisory is generated by the option, not by the receipt.
    return (any(report.get(rows) for rows in ("attribution", "headroom", "compile", "kernels", "timeline"))
            or any(flag != _NO_TCO_ROWS for flag in report.get("flags", ())))

def ingest(paths, device=None, refs=None, tco_kw=None, bounds_gap=None, *, litertlm_metrics=None, matrix_shape=None):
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
    if matrix_shape is not None:
        if skipped or len(records) != 1 or records[0]["kind"] != "spirv-coopmat":
            raise ValueError("--matrix-shape requires one cooperative matrix SPIR-V shader")
        xray_coopmat.add_utilization(records[0], matrix_shape)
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
            report["flags"].append(_NO_TCO_ROWS)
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
    # Phase durations measure latency, unlike hardware utilization or event counts.
    phase_time = counter in ("ttft_ms", "prefill_ms") or (
        isinstance(counter, str) and counter.startswith("vk_") and counter.endswith("_ms"))
    if monotonic or (counter is not None and not phase_time):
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
