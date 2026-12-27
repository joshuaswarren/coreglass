#!/usr/bin/env python3
"""Matched ABBA benchmark of the production kernel-counter comparison.

Usage: python3 tools/bench_kernel_counter_diff.py [--kernels 12000] [--rounds 5]
       python3 tools/bench_kernel_counter_diff.py --dense

A is the production comparison loaded from --baseline-ref; B is the working
copy. Both see the same in-memory reports, scaled from checked-in compiler
captures, with one in four kernels changed. Parsing and parity checks are
outside the timer. --dense fills the vocabulary as a stress case; the default
retains only the fields producers recorded.
"""

import argparse
import json
import runpy
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import kernel_counters, xray

BASELINE = "925076a97b8f42b8019b772c41d3d4adac9e3142"
FIXTURES = ("cuda-ptxas.log", "cuda-sass.log", "metal-analyze.json", "shaderdb-agx.log",
            "pipeline-stats-llama.log")


def _baseline(ref):
    source = subprocess.check_output(
        ["git", "show", f"{ref}:coreglass/kernel_counters.py"], cwd=ROOT,
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel_counters.py"
        path.write_bytes(source)
        return runpy.run_path(str(path))["compare"]


def _reports(count, dense):
    root = ROOT / "tests" / "fixtures" / "xray"
    templates = [row for name in FIXTURES for row in xray.load_report(root / name).get("kernels", [])]
    before, after = [], []
    for i in range(count):
        template = templates[i % len(templates)]
        old = template["counters"]
        if dense:
            old = {key: old.get(key, 10) for key in kernel_counters.COUNTERS}
        new = dict(reversed(list(old.items())))
        if i % 4 == 0:
            key = next(iter(old))
            new[key] += 4
        common = {**template, "kernel": f"{template['kernel']}/{i}", "ident": f"entry-{i}"}
        before.append({**common, "counters": old})
        after.append({**common, "counters": new})
    return {"kernels": before}, {"kernels": after[::-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=int, default=12000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    reports = _reports(args.kernels, args.dense)
    compare = (_baseline(args.baseline_ref), kernel_counters.compare)
    expected = json.dumps(compare[0](*reports))
    if json.dumps(compare[1](*reports)) != expected:
        raise SystemExit("comparison diverged on warmup")

    samples = [[], []]
    ratios = []
    for _ in range(args.rounds):
        for arm in (0, 1, 1, 0):
            start = time.perf_counter()
            result = compare[arm](*reports)
            samples[arm].append(time.perf_counter() - start)
            if json.dumps(result) != expected:
                raise SystemExit(f"comparison diverged on arm {'AB'[arm]}")
        ratios.append(statistics.mean(samples[0][-2:]) / statistics.mean(samples[1][-2:]))

    print(f"{args.kernels:,} pairs; {'dense' if args.dense else 'fixture-scaled'} counters; "
          f"{args.rounds} ABBA blocks; exact serialized report parity")
    for arm, values in zip("AB", samples):
        print(f"{arm} median: {1e3 * statistics.median(values):.2f} ms")
    print("block speedups: " + ", ".join(f"{ratio:.2f}x" for ratio in ratios))
    print(f"median paired speedup: {statistics.median(ratios):.2f}x")


if __name__ == "__main__":
    main()
