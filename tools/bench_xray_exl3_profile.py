#!/usr/bin/env python3
"""ABBA for xray.parse on generated omarchy-mlx GPU profiler streams.

Usage: python3 tools/bench_xray_exl3_profile.py /path/to/baseline-checkout
Input generation and fresh interpreter startup are outside the timings.
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NAMES = ["Exl3GemvMrKslabF32", "RmsNormSandwichBF16", "AddF32", "CopyF32"]
# Two slabs bind the same 640 MiB allocation for a 2560 x 248320 trellis.
BINDS = [[5, 0, 12288], [100, 0, 640 << 20], [6, 0, 8192], [7, 0, 499712], [9, 0, 995328]]


def write_capture(path, steps):
    ts, count = 1000, 0
    pattern = [(1, 19_000), (2, 4_000), (3, 8_000), (0, 600_000), (0, 500_000),
               (2, 4_000), (1, 22_000), (3, 9_000)]
    with path.open("w", encoding="utf-8") as stream:
        def row(**r):
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")

        row(k="meta", device="AMD Radeon RX 9070 (RADV GFX1201)", period_ns=1.0, valid_bits=64)
        row(k="kn", names=NAMES)
        for step in range(1, steps + 1):
            for pos, (kernel, ns) in enumerate(pattern):
                # Include occasional equal-stamp dispatches, which have no measured duration.
                measured = 0 if pos == 4 and step % 97 == 0 else ns
                gx = (1940, 1, 64, 128)[kernel]
                row(k="d", s=step, e=kernel, n=1940 if kernel == 0 else gx * 128, gx=gx, gy=1, gz=1,
                    t0=ts, t1=ts + measured, b=BINDS if kernel == 0 else [])
                count += 1
                ts += ns
        row(k="end", t=ts, dispatches=count, submissions=steps)
    return count


WORKER = """
import hashlib, json, sys, time
from coreglass import xray
wall, cpu = time.perf_counter_ns(), time.process_time_ns()
report = xray.parse(sys.argv[1])
wall, cpu = time.perf_counter_ns() - wall, time.process_time_ns() - cpu
assert report['kind'] == 'gpu-profile'
assert any(row['label'].startswith('EXL3 GEMV') for row in report['attribution'])
print(json.dumps([wall, cpu, hashlib.sha256(json.dumps(report).encode()).hexdigest()]))
"""


def run(repo, path):
    return json.loads(subprocess.check_output([sys.executable, "-c", WORKER, str(path)], cwd=repo))


def bench(base, path, rounds):
    expected = run(base, path)[2]
    assert run(REPO, path)[2] == expected, "candidate report differs from baseline"
    times = {"A": [], "B": []}
    for i in range(rounds):
        for arm in "ABBA":
            wall, cpu, digest = run(base if arm == "A" else REPO, path)
            assert digest == expected, f"round {i + 1}, {arm}: report differs from baseline"
            times[arm].append((wall, cpu))
            print(f"round {i + 1} {arm}: wall {wall / 1e6:.3f} ms, CPU {cpu / 1e6:.3f} ms", flush=True)
    for j, unit in enumerate(("wall", "CPU")):
        a, b = (statistics.median(row[j] for row in times[arm]) / 1e6 for arm in "AB")
        print(f"{unit} median: {a:.3f} -> {b:.3f} ms ({a / b:.2f}x)")
    print(f"matching report digest: {expected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="unmodified coreglass checkout")
    parser.add_argument("--steps", type=int, nargs="+", default=[256, 4096])
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 1 or any(n < 1 for n in args.steps):
        parser.error("give at least one step and one round")
    print(f"Python {platform.python_version()}, {platform.machine()}, {args.rounds} ABBA rounds", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gpu-profile.ndjson"
        for steps in args.steps:
            count = write_capture(path, steps)
            print(f"\n{steps:,} steps, {count:,} dispatches, {path.stat().st_size:,} input bytes", flush=True)
            bench(args.baseline.resolve(), path, args.rounds)


if __name__ == "__main__":
    main()
