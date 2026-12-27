#!/usr/bin/env python3
"""Matched ABBA timings for the Metal and gfx1201 static ISA census.

  git worktree add --detach /tmp/coreglass-base HEAD^
  python tools/bench_shader_profile.py --baseline /tmp/coreglass-base

Each pair analyzes the same generated native-format listing, including wait
and scratch sites. Measures census/report construction, not GPU execution,
profiler collection, input generation, disk I/O, or the full shader A/B CLI.
"""

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass.shader_profile import disassembly

METAL = (
    "device_load r6, u0_u1, r8, unsigned", "threadgroup_store r6, u0, r8, unsigned",
    "threadgroup_load r4, u0, r8", "fmadd32 r1, r7, r6, r1", "fadd32 r1, r1, r6",
    "simdgroup_matrix_multiply r0, r8, r16", "iadd r9, r9, 4", "device_store r1, u0_u1, r8",
    "wait 0", "stack_load r2, 0", "ret",
)
RADEON = (
    "global_load_b128 v[4:7], v[0:1], off", "ds_write_b32 v0, v1", "ds_read_b32 v1, v0",
    "v_fmac_f32 v0, v1, v2", "v_add_f32 v0, v1, v2", "v_wmma_f32_16x16x16_f16 v0, v1, v2",
    "v_dual_add_f32 v0, v1, v2 :: v_dual_mul_f32 v4, v5, v6", "global_store_b32 v[0:1], v2, off",
    "s_wait_loadcnt 0x0", "scratch_load_b32 v0, off", "s_endpgm",
)


def baseline_census(checkout):
    spec = importlib.util.spec_from_file_location(
        "coreglass._shader_profile_baseline", checkout / "coreglass/shader_profile.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.disassembly


def listing(instructions, apple):
    ops = METAL if apple else RADEON
    if apple:
        return "\n".join(f"  {8 * i:x}: {ops[i % len(ops)]}" for i in range(instructions))
    return "0000000000000000 <gemm>:\n" + "\n".join(
        f"  {ops[i % len(ops)]} // {8 * i:012X}: 00000000" for i in range(instructions)
    )


def measure(before, text, apple, blocks):
    options = {"apple": apple, "symbol": None if apple else "gemm"}
    expected = before(text, **options)
    if disassembly(text, **options) != expected:
        raise SystemExit("warm-up parity failed")
    arms = (("baseline", before), ("candidate", disassembly))
    samples = {name: [] for name, _ in arms}
    ratios = []
    for block in range(1, blocks + 1):
        times = {name: [] for name, _ in arms}
        for name, census in (*arms, *reversed(arms)):
            start = perf_counter_ns()
            result = census(text, **options)
            elapsed = perf_counter_ns() - start
            if result != expected:
                raise SystemExit(f"block {block}, {name}: census/site parity failed")
            del result
            times[name].append(elapsed)
            samples[name].append(elapsed)
        ratios.append(sum(times["baseline"]) / sum(times["candidate"]))
    return statistics.median(samples["baseline"]) / 1e6, statistics.median(samples["candidate"]) / 1e6, ratios


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, required=True, help="checkout of the unoptimized census")
    cli.add_argument("--instructions", type=int, default=100_000, help="instructions per native-format listing")
    cli.add_argument("--blocks", type=int, default=7, help="matched ABBA blocks per listing")
    args = cli.parse_args()
    if min(args.instructions, args.blocks) < 1:
        cli.error("instructions and blocks must be positive")
    before = baseline_census(args.baseline)
    for name, apple in (("Metal", True), ("gfx1201", False)):
        text = listing(args.instructions, apple)
        a, b, ratios = measure(before, text, apple, args.blocks)
        print(f"{name}: {args.instructions:,} instructions, {len(text.encode()):,} bytes, {args.blocks} ABBA blocks")
        print(f"baseline {a:.2f} ms, candidate {b:.2f} ms, matched speedup {statistics.median(ratios):.2f}x")
        print("block ratios: " + ", ".join(f"{ratio:.2f}x" for ratio in ratios))
        print("exact instruction counts and ordered site parity on every run")


if __name__ == "__main__":
    main()
