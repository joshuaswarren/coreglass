"""The Hawkeye unit-test matrix: 10 optimization strategies x target chips.

Grounding for hardware-aware kernel work, after Tschand et al., "Hawkeye:
Hardware-Aware GPU Kernel Optimization with Minimal Supervision" (NeurIPS 2026).
Each cell pairs a naive kernel (the strategy's floor) with an expert reference
kernel that engages the strategy, a `config.json` naming the profiler metric
that proves engagement plus the expected gain, and a `guide.md` on the
protocol. `coreglass hawkeye check` scores a profiler receipt against the cell;
`coreglass xray` ingests the same receipt as a `hawkeye-check` record.

Cells live under `coreglass/hawkeye/matrix/<chip>/<strategy>/`. Kernel sources
are reference material for agents and reviewers: `verification` in each
config.json says how far they were taken ("unverified", "compile-checked" or
"run-verified") — the matrix never claims a run it did not have.
"""

import json
import math
from pathlib import Path

MATRIX = Path(__file__).parent / "hawkeye" / "matrix"
CELL_SCHEMA = "coreglass/hawkeye-cell/v1"
CHECK_SCHEMA = "coreglass/hawkeye-check/v1"

STRATEGIES = [
    {"id": "mma-unit", "title": "Matrix-multiply-accumulate unit",
     "summary": "route the hot multiply through the chip's tensor/matrix path "
                "(NVIDIA mma.sync/tcgen05, AMD WMMA, Intel XMX joint_matrix, "
                "Apple cooperative matrix) instead of scalar FMA"},
    {"id": "quantized-precision", "title": "Quantized precision",
     "summary": "store and fetch operands in the narrow format the hardware "
                "consumes natively (FP8/NVFP4, INT8 dot, FP16/BF16) and widen "
                "only inside the accumulate"},
    {"id": "shared-memory-layout", "title": "Shared-memory layout",
     "summary": "stage tiles through on-chip scratch with a layout that avoids "
                "bank/shared-memory conflicts (padding, swizzle, XOR mapping)"},
    {"id": "vectorized-memory", "title": "Vectorized memory",
     "summary": "move data in the widest per-thread transaction the ISA offers "
                "(float4/int4, 16-byte global loads, packed stores)"},
    {"id": "async-pipelines", "title": "Asynchronous pipelines",
     "summary": "prefetch the next tile while the current one computes "
                "(cp.async stages on NVIDIA, LDS double-buffer + scoreboard on "
                "AMD, joint_matrix load overlap on Intel, barrier pipelines on "
                "Apple)"},
    {"id": "producer-consumer", "title": "Producer/consumer",
     "summary": "decouple data production from consumption so copies and math "
                "overlap instead of alternating under one barrier"},
    {"id": "epilogue-pipeline", "title": "Epilogue pipeline",
     "summary": "fuse the store-side tail — bias, activation, type convert, "
                "vectorized writeback — into the kernel instead of a second pass"},
    {"id": "warp-wave-reduction", "title": "Warp/wave reduction",
     "summary": "reduce inside the warp/wave with shuffle/tree ops before "
                "touching shared memory or global atomics"},
    {"id": "multi-unit-coordination", "title": "Multi-unit coordination",
     "summary": "keep several independent accumulators or dual-issue streams "
                "busy so one dependency chain never idles the execution units"},
    {"id": "persistent-scheduling", "title": "Persistent scheduling",
     "summary": "launch a fixed grid that grid-strides over tiles, removing "
                "per-tile launch and prologue cost"},
]

CHIPS = {
    "nvidia-sm120": {
        "name": "NVIDIA Blackwell SM120 (RTX 50 consumer)",
        "vendor": "nvidia", "language": "cuda", "ext": "cu",
        "backend": "ncu", "tool": "cuda-xray profile / ncu",
        "notes": "Consumer Blackwell: mma.sync + cp.async + TMA-class paths; "
                 "tcgen05/TMEM availability is SKU-dependent — check "
                 "compute capability before citing tcgen05 cells.",
    },
    "amd-rx9070-rdna4": {
        "name": "AMD Radeon RX 9070 (RDNA4, gfx1201)",
        "vendor": "amd", "language": "hip", "ext": "hip",
        "backend": "rocprof", "tool": "rocprof / RADV_DEBUG=shaderstats",
        "notes": "RDNA4 runs wave32/64 SIMT plus WMMA and LDS scratch; there is "
                 "no cp.async — scoreboarded LDS double-buffering is the "
                 "pipeline primitive.",
    },
    "intel-arc-b60-xe2": {
        "name": "Intel Arc Pro B60 (Xe2, Battlemage)",
        "vendor": "intel", "language": "sycl", "ext": "cpp",
        "backend": "ze-metrics", "tool": "Level Zero metrics / INTEL_DEBUG=cs",
        "notes": "Xe2 pairs XMX matrix engines with SIMD; the public kernel "
                 "surface is oneAPI SYCL joint_matrix plus local memory.",
    },
    "apple-borealis-g17c": {
        "name": "Apple Borealis G17C (Asahi/Linux)",
        "vendor": "apple", "language": "glsl", "ext": "comp",
        "backend": "shaderdb", "tool": "AGX_MESA_DEBUG=shaderdb / agx_stats",
        "notes": "On Omarchy the Apple GPU is a Vulkan device behind the "
                 "Honeykrisp/Borealis Mesa driver; cells are GLSL compute. "
                 "Metal equivalents live in the same strategy's guide.",
    },
    "apple-borealis-g18g": {
        "name": "Apple Borealis G18G (Asahi/Linux)",
        "vendor": "apple", "language": "glsl", "ext": "comp",
        "backend": "shaderdb", "tool": "AGX_MESA_DEBUG=shaderdb / agx_stats",
        "notes": "Second Borealis SKU column: same Vulkan backend, different "
                 "shaderdb occupancy/register envelope — keep cells separate "
                 "so per-SKU counter drift stays visible.",
    },
}

# Profiler counters each backend can honestly report for a cell check.
# `shaderdb` covers AGX_MESA_DEBUG=shaderdb, INTEL_DEBUG=cs and RADV
# shaderstats fields; the *_stats entries cover runtime counters.
KNOWN_METRICS = {
    "ncu": {
        "sm__inst_executed_pipe_tensor", "sm__inst_executed_pipe_alu",
        "sm__inst_executed_pipe_fma", "sm__inst_executed_pipe_lsu",
        "sm__inst_executed_pipe_xu", "sm__warps_active.avg.pct_of_peak_sustained_active",
        "smsp__inst_executed.sum", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "launch__registers_per_thread", "launch__occupancy_limit_registers",
        "smsp__sass_thread_inst_executed_op_shared_ld.sum",
        "smsp__sass_thread_inst_executed_op_shared_st.sum",
        "smsp__inst_executed_op_shared_ld.sum",
        "smsp__inst_executed_op_shared_st.sum",
        "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    },
    "rocprof": {
        "SQ_WAVES", "SQ_INSTS", "VALU_INSTS", "SALU_INSTS", "VMEM_INSTS",
        "LDS_INSTS", "LDS_BANK_CONFLICT", "K_CACHE", "K_WAIT",
        "GRBM_STATUS_SE0", "SPI_WAVE_COUNT", "SHADER_CYCLES",
    },
    "ze-metrics": {
        "gpu_engines_xe_active", "gpu_engines_xe_busy", "xmx_pipe_active",
        "sampler_active", "l3_miss", "eu_active", "threads_in_flight",
        "compute_units_active", "gpu_frequency",
    },
    "shaderdb": {
        "gprs", "registers", "grf", "vgprs", "sgprs", "spills", "fills",
        "sends", "recv", "alu", "valu", "salu", "vmem", "smem", "lds",
        "cycles", "latency", "inv_throughput", "uniforms", "threads",
        "preamble_inst", "max_waves", "code_size", "promoted_constants",
        "spilled_vgprs", "spilled_sgprs",
    },
    "agx-stats": {"gpu_busy_ns", "gpu_total_ns", "submit_count", "kick_count"},
    "gpu-profile": {"dispatches", "submissions", "busy_ns", "wall_ns"},
}

OPS = (">=", "<=", ">", "<", "==")
VERIFICATION = ("unverified", "compile-checked", "run-verified")
STATUS = ("reference", "scaffold")

MATRIX_ROOT = MATRIX


def strategy_ids():
    return [s["id"] for s in STRATEGIES]


def chip_ids():
    return list(CHIPS)


def cell_dir(chip, strategy, root=MATRIX_ROOT):
    return Path(root) / chip / strategy


def _num(v):
    """A real finite number; bool and non-finite values do not count."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _load_cell(chip, strategy, root=MATRIX_ROOT):
    if not isinstance(chip, str) or not isinstance(strategy, str):
        return Path(root), None, ["chip and strategy must be strings"]
    d = cell_dir(chip, strategy, root)
    cfg_path = d / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError) as exc:
        return d, None, [f"config.json unreadable: {exc}"]
    problems = validate_cell(chip, strategy, cfg, d)
    return d, cfg, problems


def validate_cell(chip, strategy, cfg, d=None):
    """Structural problems with one cell config; [] when clean."""
    problems = []
    if not isinstance(cfg, dict):
        return ["config.json is not an object"]
    if cfg.get("schema") != CELL_SCHEMA:
        problems.append(f"schema must be {CELL_SCHEMA!r}")
    if cfg.get("chip") != chip:
        problems.append(f"chip {cfg.get('chip')!r} != directory {chip!r}")
    if cfg.get("strategy") != strategy:
        problems.append(f"strategy {cfg.get('strategy')!r} != directory {strategy!r}")
    if cfg.get("status") not in STATUS:
        problems.append(f"status must be one of {STATUS}")
    if cfg.get("verification") not in VERIFICATION:
        problems.append(f"verification must be one of {VERIFICATION}")
    base = Path(d) if d else cell_dir(chip, strategy)
    for side in ("naive", "optimized"):
        spec = cfg.get(side)
        if not isinstance(spec, dict) or not spec.get("file"):
            problems.append(f"{side}: missing file")
            continue
        if not (base / spec["file"]).is_file():
            problems.append(f"{side}: {spec['file']} not found")
    if not (base / "guide.md").is_file():
        problems.append("guide.md not found")
    check = cfg.get("check") or {}
    metrics = check.get("metrics") or []
    if not metrics:
        problems.append("check.metrics is empty: a cell with no profiler check "
                        "cannot show its strategy engaged")
    for m in metrics:
        backend = m.get("backend", check.get("backend"))
        known = KNOWN_METRICS.get(backend)
        if known is None:
            problems.append(f"check backend {backend!r} unknown")
        elif m.get("name") not in known:
            problems.append(f"metric {m.get('name')!r} not reported by {backend}")
        if m.get("op") not in OPS:
            problems.append(f"metric {m.get('name')!r}: op must be one of {OPS}")
        if not isinstance(m.get("value"), (int, float)):
            problems.append(f"metric {m.get('name')!r}: value must be a number")
    gain = (check.get("expected_gain") or {})
    if not isinstance(gain.get("min"), (int, float)) or gain["min"] <= 0:
        problems.append("check.expected_gain.min must be a positive number")
    return problems


def iter_cells(root=MATRIX_ROOT):
    """(chip, strategy, dir, cfg-or-None, problems) for every cell present."""
    root = Path(root)
    for chip in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        for strat in sorted(p for p in chip.iterdir() if p.is_dir()):
            d, cfg, problems = _load_cell(chip.name, strat.name, root)
            yield chip.name, strat.name, d, cfg, problems


def matrix_summary(root=MATRIX_ROOT):
    """Chips x strategies coverage for the CLI table and the GUI grid."""
    cells = {}
    problems = []
    for chip, strat, _d, cfg, probs in iter_cells(root):
        cells.setdefault(chip, {})[strat] = {
            "status": (cfg or {}).get("status", "?"),
            "verification": (cfg or {}).get("verification", "?"),
            "problems": probs,
        }
        problems += [f"{chip}/{strat}: {p}" for p in probs]
    return {"chips": CHIPS, "strategies": STRATEGIES, "cells": cells,
            "problems": problems}


def cell_detail(chip, strategy, root=MATRIX_ROOT):
    d, cfg, problems = _load_cell(chip, strategy, root)
    if cfg is None:
        raise SystemExit(f"{chip}/{strategy}: {problems[0]}")
    return {"dir": str(d), "config": cfg, "problems": problems}


# ------------------------------------------------------------- check receipt ---

def _metric_value(receipt, name):
    """The optimized run's value for a metric; naive side under naive_metrics."""
    metrics = receipt.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    naive = receipt.get("naive_metrics")
    if not isinstance(naive, dict):
        naive = {}
    for table in (metrics, naive):
        if name in table:
            return table[name]
    return None


def evaluate_check(cfg, receipt):
    """Recompute a cell check from a hawkeye-check receipt; never trust its flags.

    Returns {"verdict", "speedup", "checks": [{metric, op, want, got, ok}],
    "problems": [...]}. The receipt must name the same chip/strategy/workload.
    """
    if not isinstance(cfg, dict) or not isinstance(receipt, dict):
        return {"verdict": "fail", "speedup": None, "checks": [],
                "expected_gain_min": None,
                "problems": ["cell config and receipt must both be objects"]}
    problems = []
    if receipt.get("schema") != CHECK_SCHEMA:
        problems.append(f"schema must be {CHECK_SCHEMA!r}")
    for key in ("chip", "strategy", "workload"):
        if receipt.get(key) != cfg.get(key):
            problems.append(f"{key} {receipt.get(key)!r} != cell {cfg.get(key)!r}")
    naive_us = receipt.get("naive_us")
    opt_us = receipt.get("optimized_us")
    if not (_num(naive_us) and naive_us > 0):
        problems.append("naive_us must be a positive finite number")
    if not (_num(opt_us) and opt_us > 0):
        problems.append("optimized_us must be a positive finite number")
    speedup = naive_us / opt_us if _num(naive_us) and _num(opt_us) \
        and opt_us > 0 and math.isfinite(naive_us / opt_us) else None

    check_cfg = cfg.get("check")
    if not isinstance(check_cfg, dict):
        check_cfg = {}
    checks = []
    for m in check_cfg.get("metrics") or []:
        if not isinstance(m, dict):
            problems.append(f"check metric entry {m!r} is not an object")
            continue
        name = m.get("name")
        got = _metric_value(receipt, name)
        want, op = m.get("value"), m.get("op")
        numeric = _num(got)
        ok = numeric and _num(want) and (
            got >= want if op == ">=" else got <= want if op == "<=" else
            got > want if op == ">" else got < want if op == "<" else got == want)
        checks.append({"metric": name, "backend": m.get("backend",
                     check_cfg.get("backend")),
                       "op": op, "want": want, "got": got, "ok": ok})
        if got is None:
            problems.append(f"metric {name!r} absent from the receipt")
        elif not numeric:
            problems.append(f"metric {name!r} value {got!r} is not a "
                            "finite number")

    gain = check_cfg.get("expected_gain")
    gain_min = gain.get("min") if isinstance(gain, dict) else None
    gain_ok = speedup is not None and _num(gain_min) and speedup >= gain_min
    if speedup is not None and _num(gain_min) and not gain_ok:
        problems.append(f"speedup {speedup:.3f}x below expected {gain_min}x")
    verdict = "pass" if not problems and all(c["ok"] for c in checks) else "fail"
    return {"verdict": verdict, "speedup": speedup, "checks": checks,
            "expected_gain_min": gain_min, "problems": problems}


def check_cell(chip, strategy, receipt_path, root=MATRIX_ROOT):
    """Score one profiler receipt against one cell."""
    _d, cfg, problems = _load_cell(chip, strategy, root)
    if cfg is None:
        raise SystemExit(f"{chip}/{strategy}: {problems[0]}")
    try:
        receipt = json.loads(Path(receipt_path).read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"receipt unreadable: {exc}") from exc
    if not isinstance(receipt, dict):
        raise SystemExit("receipt is not a JSON object")
    if receipt.get("schema") != CHECK_SCHEMA:
        raise SystemExit(f"{receipt_path}: no {CHECK_SCHEMA} receipt, its schema is {receipt.get('schema')!r}")
    return evaluate_check(cfg, receipt)


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def _mark(problems):
    return "PROBLEM" if problems else "ok"


def list_cmd(root=MATRIX_ROOT):
    """Print the chips x strategies coverage table."""
    ms = matrix_summary(root)
    ids = strategy_ids()
    print(f"{'chip':<24} " + " ".join(f"{s[:12]:<13}" for s in ids))
    for chip in ms["chips"]:
        row = ms["cells"].get(chip, {})
        cells = []
        for s in ids:
            c = row.get(s)
            if c is None:
                cells.append(f"{'-':<13}")
            elif c["problems"]:
                cells.append(f"{'!':<13}")
            else:
                cells.append(f"{c['status'][:12]:<13}")
        print(f"{chip:<24} " + " ".join(cells))
    print()
    total = sum(len(v) for v in ms["cells"].values())
    print(f"{total} cells across {len(ms['chips'])} chips x {len(ids)} strategies")
    for p in ms["problems"]:
        print(f"  problem: {p}")
    return 1 if ms["problems"] else 0


def show_cmd(chip, strategy, root=MATRIX_ROOT):
    """Print one cell's config, check contract, and guide pointer."""
    detail = cell_detail(chip, strategy, root)
    cfg = detail["config"]
    print(f"{chip}/{strategy}")
    print(f"  workload:    {cfg.get('workload')}")
    print(f"  language:    {cfg.get('language')}  status: {cfg.get('status')}  "
          f"verification: {cfg.get('verification')}")
    for side in ("naive", "optimized"):
        spec = cfg.get(side) or {}
        print(f"  {side:<11} {spec.get('file')}::{spec.get('entry')}")
    check = cfg.get("check") or {}
    print(f"  backend:     {check.get('backend')}  tool: {check.get('tool')}")
    gain = check.get("expected_gain") or {}
    print(f"  expected:    speedup >= {gain.get('min')}x")
    for m in check.get("metrics") or []:
        print(f"    metric {m['name']} {m['op']} {m['value']} "
              f"[{m.get('backend', check.get('backend'))}]")
    if cfg.get("notes"):
        print(f"  notes:       {cfg['notes']}")
    print(f"  guide:       {detail['dir']}/guide.md")
    return 1 if detail["problems"] else 0


def validate_cmd(root=MATRIX_ROOT):
    """Validate every cell; exit nonzero on any problem."""
    ms = matrix_summary(root)
    bad = 0
    for chip, strat, _d, cfg, probs in iter_cells(root):
        if probs:
            bad += 1
            for p in probs:
                print(f"{chip}/{strat}: {p}")
        elif cfg is None:
            bad += 1
            print(f"{chip}/{strat}: config.json unreadable")
    cells = sum(len(v) for v in ms["cells"].values())
    print(f"{cells} cells checked, {bad} with problems")
    return 1 if bad else 0


def check_cmd(chip, strategy, receipt, root=MATRIX_ROOT):
    """Score a hawkeye-check receipt against a cell; print the verdict."""
    result = check_cell(chip, strategy, receipt, root)
    print(f"{chip}/{strategy}: {result['verdict'].upper()}")
    if result["speedup"] is not None:
        print(f"  speedup {result['speedup']:.3f}x "
              f"(expected >= {result['expected_gain_min']}x)")
    for c in result["checks"]:
        got = c["got"]
        print(f"  {'ok ' if c['ok'] else 'FAIL'} {c['metric']} "
              f"{c['op']} {c['want']}  got={got}  [{c['backend']}]")
    for p in result["problems"]:
        print(f"  problem: {p}")
    return 0 if result["verdict"] == "pass" else 1
