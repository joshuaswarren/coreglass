"""Unified cross-vendor x-ray ingestion (JOSHUA #12799).

One `coreglass xray` command reads the receipts the fleet's profiler tools
already emit and prints bottleneck attribution plus roofline headroom, so a
kernel lane sees where the time goes before it patches anything.

This module is the entry point: `ingest` reads receipts into one report and `load_report` caches the parse.
Each other part has its own module, and its names are re-exported here for the callers of `coreglass.xray`:

  xray_parse     the supported receipts, and which analyzer reads a file
  xray_build     records to report, and the ranked summary
  xray_diff      before/after comparison and its CI gates
  xray_render    markdown, and the bundle for `coreglass build`
  xray_<vendor>  the analyzers: ane, ane_mil, cpu, cuda, cuda_l2, hk_anatomy, metal, mlx, roofline, spirv, vulkan
  xray_reports   the analyzers of coreglass's own schemas
  xray_common    the row builders that all of them share

Every row keeps `prov`/`src` per docs/DESIGN.md. Derived numbers (headroom
percentages, regime shares) are `modeled` with the rule stated; raw counters
are `measured`.
"""

import contextlib
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from coreglass import litertlm, metal_counters, xray_coopmat
from coreglass.xray_air import (  # noqa: F401 - re-exported for existing callers
    _air_mix, _air_profile_metrics, _matrix_densities, _metal_air_mix, _metal_nax,
)
from coreglass.xray_ane import (  # noqa: F401 - re-exported for existing callers
    _ANE_CALL, _ANE_EXEC, _ANE_WALL, _HWXC, _ane_call_rows, _ane_calls, _ane_islands, _ane_raw, _ane_text,
    _hwxc_benchmark, _latency_rows,
)
from coreglass.xray_ane_mil import (  # noqa: F401 - re-exported for existing callers
    _ANEC_SCHEMA, _anec_package, _anep_package, _hwxc_plan,
)
from coreglass.xray_apple import (  # noqa: F401 - re-exported for existing callers
    SCHEMA as APPLE_LAYERS_SCHEMA, analyze as apple_layers,
)
from coreglass.xray_build import (  # noqa: F401 - re-exported for existing callers
    REPORT_SCHEMA, SUMMARY_SCHEMA, _NO_TCO_ROWS, _part_name, _record_device, _tok_s_rate, _workload_meta,
    build_report, judges_to_a_row, summarize,
)
from coreglass.xray_common import (  # noqa: F401 - re-exported for existing callers
    WATERFALL_BINS, _DEVICE, _at_least, _att, _comp, _component, _counter, _dicts, _finite, _fnum, _g, _gpu_waits,
    _head, _jsonl, _latency, _merged, _num, _outside, _plural, _positive, _quantile, _share01, _spans_record,
    _split_passes, _src, _track_row, _union, _us_to_ms, _waterfall_rows,
)
from coreglass.xray_cpu import (  # noqa: F401 - re-exported for existing callers
    _CME_LOAD, _KV_INT, _ONEDISP_FIELD, _ONEDISP_ROW, _PERF_BAD, _PERF_CLUSTER, _PERF_CSV, _PERF_CSV_FIRST,
    _PERF_ELAPSED, _PERF_TEXT, _PPROF_ROW, _RING_ROW, _SME_EVENTS, _STATS_KEYS, _cme_latency, _cme_samples,
    _cpu_xray, _cpuxray_pprof_text, _engine_stats, _onedisp_text, _perf_csv_rows, _perf_json_rows, _perf_num,
    _perf_row, _perf_split, _perf_stat, _perf_stat_text, _perf_text_rows, _ring_clock_levels, _ring_timeline,
    _sme_event, _sme_key,
)
from coreglass.xray_cuda import (  # noqa: F401 - re-exported for existing callers
    _apply_verify_sync_gate, _attach_dally_tax, _bytes_note, _coda_dma, _coda_smcopy, _cuda_analyze, _cuda_dev_check,
    _cuda_diff_receipt, _cuda_dossier, _cuda_inst_count, _cuda_llmprobe, _cuda_pick, _cuda_pick_cache, _cuda_profile,
    _cuda_ptxas_sass_text, _cuda_safe_kernel, _cuda_tile_ir, _cuda_trace, _cuda_verify_sync, _cuda_wall,
    _cuda_width_total, _cuda_world, _cuverflo_scan, _dally_tax_receipt, _gemm_split_k, _is_memset_launch,
    _lachesis_verify_flags, _llmprobe_completions, _ncu_csv, _ncu_source_csv, _pick_speedup, _ptx_gate_report,
    _splitk_trace, _stall_rows, cuda_resources, splitk_injections,
)
from coreglass.xray_cuda_l2 import _sector_counter, _sector_flag, _sector_metric, _sector_row  # noqa: F401 - re-exported
from coreglass.xray_diff import (  # noqa: F401 - re-exported for existing callers
    DIFF_SCHEMA, _TIME_DIFF_UNITS, _diff_alarms, _diff_direction, _diff_fold, _diff_groups, _diff_key, _diff_row,
    _diff_tco, _diff_tco_markdown, _gate_worst, _is_rate_unit, _is_time_unit, _range_direction, counter_gate,
    counter_gate_failure, diff, diff_gate, diff_label, diff_markdown,
)
from coreglass.xray_hk_anatomy import (  # noqa: F401 - re-exported for existing callers
    _HKFA_COMPUTE, _HKFA_END, _HKFA_HEADER, _HKFA_PRE, _HKFA_PROG, _HKFA_RENDER, _HKFA_SUBMIT, _HKFA_TSNS,
    _HKFA_UNMODELED, _HKFA_US, _hk_anatomy,
)
from coreglass.xray_metal import (  # noqa: F401 - re-exported for existing callers
    CODE_SIZE_CLIFF_FLOOR_BYTES, CODE_SIZE_CLIFF_RATIO, CODE_SIZE_LABEL, METAL_SHAPE_LABELS, METAL_TOOL,
    PSO_THREADS_LABEL, SPILL_LABEL, TG_LABELS, TG_RESIDENCY_TIERS, _TG_PER_CORE,
    _gpudebug_profiles, _metal_alarm, _metal_analyze, _metal_byte_count, _metal_counters, _metal_dispatch_profile,
    _metal_group_note, _metal_groups, _metal_occupancy, _metal_shader_profile, _metal_shape_row,
    _metal_spill_total, _metal_stream_xray, _shader_profile_ab, _tg_residency_tier,
)
from coreglass.xray_mlx import (  # noqa: F401 - re-exported for existing callers
    _MLX_HOST, _MLX_PHASE_MARKS, _gpu_clock, _grid_note, _host_bounds, _is_mlx_gpu_profile, _is_mlx_wave,
    _is_optbench_row, _mlx_dispatches, _mlx_exl3, _mlx_gpu_profile, _mlx_gpu_spans, _mlx_grids, _mlx_matmul_rates,
    _mlx_memory_rows, _mlx_phase_at, _mlx_phase_bounds, _mlx_phase_cost_rows, _mlx_phase_costs, _mlx_phase_rows,
    _mlx_untimed, _mlx_wave_decode, _mlx_wave_memory, _mlx_wave_timing, _mlx_waves, _omarchy_census, _optbench_eval,
    _period, _sushi_timeline, _tick_flags, _unwrap, _valid_mlx_wave, ingest_mlx_phases,
)
from coreglass.xray_parse import (  # noqa: F401 - re-exported for existing callers
    XrayEmptyReceiptError, _detect_json, _parse, _raise_if_empty, _scrub_huge, parse,
)
from coreglass.xray_render import (  # noqa: F401 - re-exported for existing callers
    BUNDLE_SCHEMA, _cell, _compile_value, _fmt, markdown, to_bundle,
)
from coreglass.xray_reports import (  # noqa: F401 - re-exported for existing callers
    _attune_handoff, _attunekv_report, _bw_profile, _cp_kv, _dump_num, _exl3_kslab_bench, _gate_report,
    _ggml_matmuls, _ggml_timings, _hawkeye_check, _iso_claim, _litertlm, _locate_report, _looped_moe,
    _mem_cliff_report, _odr_elfmap, _optimizer_facts, _physical_bounds_report, _quant_manifest,
    _rank_timeline_report, _sandwich_norm_bench, _spill_cliff, _torch_compile_report, _twincore_parity,
    _vk_bottleneck_report, _vk_decode_xray_report,
)
from coreglass.xray_roofline import (  # noqa: F401 - re-exported for existing callers
    _kernel_roofline_report, _model_roofline_report, _roofline_report, _split_crossover_report,
)
from coreglass.xray_spirv import (  # noqa: F401 - re-exported for existing callers
    _pipeline_shaders, _spirv, _spirv_rows, _spirv_sites,
)
from coreglass.xray_vulkan import (  # noqa: F401 - re-exported for existing callers
    _BRW_COMPACT, _BRW_GRF, _BRW_PROMOTED, _DECODE_WORK, _DISPATCH_COUNTERS, _NUM_LABEL, _RADV_CLOSE, _RADV_FIELD,
    _RADV_HEADER_NUM, _RADV_KEY, _RADV_NAME, _RADV_OPEN, _SHADER_LINE, _SHADER_NAME, _SHADER_NOTES, _SPILLS_FILLS,
    _brw_fields, _chrome_trace, _count_dispatch, _decode_ab, _decode_dispatch_bounds, _decode_dispatch_ns,
    _decode_rank, _decode_rate, _decode_uint, _decode_window, _decode_work_mismatches, _pipeline_stats, _radv_stage,
    _shader_view, _shaderdb, _vulkan_compile, _vulkan_decode_arm, _vulkan_decode_compare, _vulkan_trace,
    occupancy_agx, occupancy_amd, occupancy_xe, parse_shaderdb_text,
)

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
                _raise_if_empty(rec, p)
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
