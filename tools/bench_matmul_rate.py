#!/usr/bin/env python3
"""Matched ABBA timings for coreglass.matmul_rate (prefill, decode, untimed).

  git worktree add --detach /tmp/coreglass-base HEAD^
  python3 tools/bench_matmul_rate.py --baseline /tmp/coreglass-base

Or benchmark against a real MLX_OMARCHY_GPU_PROFILE NDJSON trace:

  python3 tools/bench_matmul_rate.py --baseline /tmp/coreglass-base --trace path/to/gpu-profile.ndjson

Each palindromic ABBA block evaluates `prefill`, `decode`, and `untimed` on the
same dispatch list through both implementations and asserts bit-exact output
equality on every run. Measures pure matmul_rate analysis (not disk I/O or
JSON parsing).
"""

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import matmul_rate, xray
from coreglass.matmul_rate import Dispatch

FULL_N = "QmmPrefillCoopmatBF16Xbf16FullN"
M16 = "QmmPrefillCoopmatM16BF16Xbf16FullN"
DECODE_KERNELS = (
    "QmmVecQ4ResNormVec4BF16R2S32W2FastD2048",
    "QmmVecQ4SwigluBF16R2S32W2Fast",
    "QmmVecQ4WordSubgroupBF16R2S32W2",
)
AUX_KERNELS = ("RmsNormBF16", "RopeBF16", "SdpaDecodeBF16", "SiluMulBF16", "CopyBF16")
SHAPES = (
    (2560, 2560),
    (2560, 1024),
    (2560, 1024),
    (2560, 2560),
    (2560, 9728),
    (2560, 9728),
    (9728, 2560),
)


def _round_size(size):
    if size <= 4096:
        return 4096
    if size > 1 << 20:
        step = (1 << size.bit_length() - 1) // 8
        return step * ((size + step - 1) // step)
    return 4096 * ((size + 4095) // 4096)


def _load_baseline(checkout):
    spec = importlib.util.spec_from_file_location(
        "baseline_matmul_rate", checkout / "coreglass" / "matmul_rate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_mixed_workload(layers=36, prefill_chunks=40, decode_steps=100):
    """36-layer transformer prefill + decode + auxiliary + untimed dispatch profile."""
    out = []
    for chunk in range(prefill_chunks):
        rows = 63 if chunk % 2 == 0 else 64
        for layer in range(layers):
            for j, (inputs, outputs) in enumerate(SHAPES):
                w = layer * 10 + j + 1
                kernel = FULL_N if j != 6 else M16
                tile_n, tile_m = (32, 32) if j != 6 else (32, 16)
                scales = _round_size(2 * inputs * outputs // 64)
                binds = [
                    [w * 10, 0, _round_size(2 * rows * inputs)],
                    [w * 10 + 1, 0, _round_size(inputs * outputs // 2)],
                    [w * 10 + 2, 0, scales],
                    [w * 10 + 3, 0, scales],
                    [w * 10 + 4, 0, _round_size(2 * rows * outputs)],
                ]
                out.append(Dispatch(kernel, rows * outputs, (-(-outputs // tile_n), -(-rows // tile_m), 1),
                                    binds, 50_000, None))
    for step in range(decode_steps):
        for layer in range(layers):
            for j, (inputs, outputs) in enumerate(SHAPES):
                w = layer * 10 + j + 1
                kernel = DECODE_KERNELS[j % len(DECODE_KERNELS)]
                w_sz = _round_size(inputs * outputs // 2)
                sc_sz = _round_size(2 * inputs * outputs // 64)
                out_sz = w_sz if "Swiglu" in kernel else _round_size(2 * outputs)
                binds = [
                    [w * 10, 0, _round_size(2 * inputs)],
                    [w * 10 + 1, 0, w_sz],
                    [w * 10 + 2, 0, sc_sz],
                    [w * 10 + 3, 0, sc_sz],
                    [w * 10 + 4, 0, out_sz],
                ]
                first_of_sub = (step % 25 == 0 and layer == 0 and j == 0)
                out.append(Dispatch(kernel, outputs, (-(-outputs // 64), 1, 1), binds,
                                    0 if first_of_sub else 20_000, 5_000 if first_of_sub else None))
            aux = AUX_KERNELS[layer % len(AUX_KERNELS)]
            out.append(Dispatch(aux, 2560, (32, 1, 1), [[1, 0, 8192], [2, 0, 8192]], 4_000, None))
    return out


def build_decode_workload(layers=36, decode_steps=120, with_untimed=True):
    """Decode-only profile resembling Honeykrisp token generation."""
    out = []
    for step in range(decode_steps):
        for layer in range(layers):
            for j, (inputs, outputs) in enumerate(SHAPES):
                w = layer * 10 + j + 1
                kernel = DECODE_KERNELS[j % len(DECODE_KERNELS)]
                w_sz = _round_size(inputs * outputs // 2)
                sc_sz = _round_size(2 * inputs * outputs // 64)
                out_sz = w_sz if "Swiglu" in kernel else _round_size(2 * outputs)
                binds = [
                    [w * 10, 0, _round_size(2 * inputs)],
                    [w * 10 + 1, 0, w_sz],
                    [w * 10 + 2, 0, sc_sz],
                    [w * 10 + 3, 0, sc_sz],
                    [w * 10 + 4, 0, out_sz],
                ]
                first_of_sub = with_untimed and (step % 4 == 0 and layer == 0 and j == 0)
                out.append(Dispatch(kernel, outputs, (-(-outputs // 64), 1, 1), binds,
                                    0 if first_of_sub else 18_000, 4_500 if first_of_sub else None))
            for k_idx in range(3):
                aux = AUX_KERNELS[(layer + k_idx) % len(AUX_KERNELS)]
                out.append(Dispatch(aux, 2560, (32, 1, 1), [[1, 0, 8192], [2, 0, 8192]], 3_500, None))
    return out


def load_trace_dispatches(path):
    records, _ = xray._jsonl(path.read_text(encoding="utf-8", errors="replace"))
    meta = next((r for r in records if r.get("k") == "meta"), {})
    names = next((r.get("names") for r in records if r.get("k") == "kn"), None) or []
    period = xray._period(meta)
    if not period:
        raise SystemExit(f"{path}: missing positive meta.period_ns")
    spans, timed, _ = xray._mlx_gpu_spans(records, meta, names, period)
    tickless = [r for r in records if r.get("k") == "d" and not (xray._finite(r.get("t0")) and xray._finite(r.get("t1")))]
    return xray._mlx_dispatches(spans, timed, names, tickless)


def _run_suite(mod, dispatches):
    return mod.prefill(dispatches), mod.decode(dispatches), mod.untimed(dispatches)


def measure(label, before, dispatches, blocks):
    expected = _run_suite(before, dispatches)
    if _run_suite(matmul_rate, dispatches) != expected:
        raise SystemExit(f"{label}: warm-up parity failed")

    arms = (("baseline", before), ("candidate", matmul_rate))
    wall_samples = {name: [] for name, _ in arms}
    cpu_samples = {name: [] for name, _ in arms}
    wall_ratios, cpu_ratios = [], []
    for block in range(1, blocks + 1):
        b_wall = {name: 0 for name, _ in arms}
        b_cpu = {name: 0 for name, _ in arms}
        for name, mod in (*arms, *reversed(arms)):
            w0, c0 = perf_counter_ns(), process_time_ns()
            result = _run_suite(mod, dispatches)
            w1, c1 = perf_counter_ns(), process_time_ns()
            if result != expected:
                raise SystemExit(f"{label}, block {block}, {name}: parity failed")
            b_wall[name] += w1 - w0
            b_cpu[name] += c1 - c0
            wall_samples[name].append(w1 - w0)
            cpu_samples[name].append(c1 - c0)
        wall_ratios.append(b_wall["baseline"] / b_wall["candidate"])
        cpu_ratios.append(b_cpu["baseline"] / b_cpu["candidate"])

    parts = []
    for fn in ("prefill", "decode", "untimed"):
        c0 = process_time_ns()
        getattr(before, fn)(dispatches)
        c1 = process_time_ns()
        getattr(matmul_rate, fn)(dispatches)
        c2 = process_time_ns()
        parts.append(f"{fn}: {(c1 - c0) / 1e6:.2f} -> {(c2 - c1) / 1e6:.2f} ms ({(c1 - c0) / max(1, c2 - c1):.2f}x)")

    print(f"=== {label} ({len(dispatches):,} dispatches, {blocks} ABBA blocks) ===")
    print(f"  CPU:  baseline {statistics.median(cpu_samples['baseline']) / 1e6:.2f} ms -> "
          f"candidate {statistics.median(cpu_samples['candidate']) / 1e6:.2f} ms | "
          f"median speedup {statistics.median(cpu_ratios):.2f}x")
    print(f"  wall: baseline {statistics.median(wall_samples['baseline']) / 1e6:.2f} ms -> "
          f"candidate {statistics.median(wall_samples['candidate']) / 1e6:.2f} ms | "
          f"median speedup {statistics.median(wall_ratios):.2f}x")
    print("  CPU block ratios: " + ", ".join(f"{r:.2f}x" for r in cpu_ratios))
    print("  per-function CPU: " + " | ".join(parts))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, required=True, help="checkout of unoptimized coreglass")
    cli.add_argument("--trace", type=Path, help="optional real MLX_OMARCHY_GPU_PROFILE NDJSON trace")
    cli.add_argument("--blocks", type=int, default=7, help="matched ABBA blocks per workload")
    args = cli.parse_args()
    if args.blocks < 1:
        cli.error("blocks must be positive")
    before = _load_baseline(args.baseline)
    if args.trace:
        measure(f"trace {args.trace.name}", before, load_trace_dispatches(args.trace), args.blocks)
    else:
        measure("mixed 36-layer prefill+decode", before, build_mixed_workload(), args.blocks)
        measure("decode-only with untimed dispatches", before, build_decode_workload(with_untimed=True), args.blocks)
        measure("decode-only timed", before, build_decode_workload(with_untimed=False), args.blocks)
    print("identical results across prefill, decode, and untimed on every run")


if __name__ == "__main__":
    main()
