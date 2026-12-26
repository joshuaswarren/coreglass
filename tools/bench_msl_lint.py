#!/usr/bin/env python3
"""Matched ABBA benchmark for coreglass/msl_lint.py on realistic Metal kernels."""

import argparse
import importlib.util
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coreglass import msl_lint

REALISTIC_SHADERS = {
    "gemv_q4_tiled_1024": """
#include <metal_stdlib>
using namespace metal;
struct Params { uint n_rows; uint k_blocks; uint mode; };

kernel void gemv_q4_tiled(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant Params &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float xs[1024];
    threadgroup float partial[32][32];
    xs[tid] = x[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint b = 0u; b < 32u; ++b) {
        for (uint j = 0u; j < 4u; ++j) {
            acc += xs[(b * 32u + lane + j) & 1023u];
        }
    }
    partial[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = 0.0f;
        for (uint g = 0u; g < 32u; ++g) {
            s += partial[g][lane];
        }
        partial[0][lane] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    y[tid] = partial[0][lane] + xs[0];
}
""",
    "reduction_broadcast_war_512": """
#include <metal_stdlib>
using namespace metal;
struct Args { uint rows; uint groups; };

kernel void rmsnorm_reduce(
    device float *x [[buffer(0)]],
    constant Args &a [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[512];
    threadgroup float sums[16];
    for (uint r = 0u; r < a.rows; ++r) {
        buf[tid] = x[r * 512u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 256u; d > 0u; d >>= 1u) {
            if (tid < d) {
                buf[tid] += buf[tid + d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = rsqrt(buf[0] + 1e-6f);
        if (lane == 0u) {
            sums[sg] = buf[tid] * inv;
        }
        buf[tid] = x[r * 512u + tid] * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x[r * 512u + tid] = buf[tid] + sums[0];
    }
}
""",
    "private_loop_tile_256": """
#include <metal_stdlib>
using namespace metal;
struct Cfg { uint heads; uint stride; };

kernel void sdpa_tile_mix(
    device float *q [[buffer(0)]],
    constant Cfg &c [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float kt[8][64];
    threadgroup float scores[256];
    if (tid < 256u) {
        for (uint r = 0u; r < 8u; ++r) {
            for (uint col = 0u; col < 8u; ++col) {
                kt[r][(lane + col) & 63u] = q[tid];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
        for (uint col = 0u; col < 8u; ++col) {
            total += kt[r][(tid + col) & 63u];
        }
    }
    scores[tid] = total;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q[tid] = scores[sg * 32u + ((lane + 1u) & 31u)] + kt[0][0];
}
""",
}


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("msl_lint_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def abba(before, after, rounds: int) -> dict:
    calls, samples = (before, after), [[], []]
    for call in calls:
        call()
    for _ in range(rounds):
        for idx in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[idx]()
            samples[idx].append((perf_counter_ns() - start) / 1e6)
    b_med, a_med = map(statistics.median, samples)
    return {
        "before_ms": b_med,
        "after_ms": a_med,
        "speedup": b_med / a_med,
        "before_samples_ms": samples[0],
        "after_samples_ms": samples[1],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA coreglass/msl_lint.py")
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()

    base = load_baseline(args.baseline)
    cases = {}
    for name, src in REALISTIC_SHADERS.items():
        # Verify exact JSON parity on every shader before timing.
        rep_base = base.lint_source(src, name=f"{name}.metal")
        rep_new = msl_lint.lint_source(src, name=f"{name}.metal")
        assert rep_base == rep_new, f"Mismatch on {name}: base != new"
        cases[name] = abba(
            lambda s=src, n=name: base.lint_source(s, name=f"{n}.metal"),
            lambda s=src, n=name: msl_lint.lint_source(s, name=f"{n}.metal"),
            args.rounds,
        )

    def run_all(mod):
        for name, src in REALISTIC_SHADERS.items():
            mod.lint_source(src, name=f"{name}.metal")

    out = {
        "scope": "coreglass/msl_lint.py static threadgroup-race & memory linting",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "order": "ABBA",
        "rounds": args.rounds,
        "exact_json_parity": True,
        "suite_total": abba(lambda: run_all(base), lambda: run_all(msl_lint), args.rounds),
        "cases": cases,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
