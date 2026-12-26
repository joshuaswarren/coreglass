#!/usr/bin/env python3
"""Run matched ABBA on the Vulkan compiler-statistics parser (no GPU or file I/O timed).

Both workloads scale the same RADV compiler fixture. Mixed adds synthetic loader
noise and a pair of interleaved pipelines using the fixture's actual counters.
Run from the checkout with: PYTHONHASHSEED=0 python3 tools/bench_pipeline_stats.py
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
BASE = "3bea7a0d641e6df342a25690ccc8e8907e968e0c"
SOURCE = "coreglass/pipeline_stats.py"
FIXTURE = ROOT / "tests/fixtures/xray/pipeline-stats-llama.log"
sys.path.insert(0, str(ROOT))
from coreglass import pipeline_stats


def baseline(ref):
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=ROOT, text=True,
    ).strip()
    spec = f"{revision}:{SOURCE}"
    source = subprocess.check_output(["git", "show", spec], cwd=ROOT)
    module = ModuleType("coreglass._baseline_pipeline_stats")
    exec(compile(source, spec, "exec"), vars(module))  # noqa: S102 - run the explicitly selected local Git source
    return revision, module.parse


def mixed_fixture(fixture):
    prefix = "ggml_vulkan: pipeline stats for "
    _, first, *_ = fixture.split(prefix)
    _, *stats = first.splitlines(keepends=True)
    noise = (
        "llama_model_loader: loaded model metadata\n"
        "llama_model_loader: printing metadata keys/values\n"
        "llama_context: initializing context\n"
        "ggml_vulkan: Found 1 Vulkan devices:\n"
    )
    interleaved = f"{prefix}thread_a:\n{prefix}thread_b:\n" + "".join(line * 2 for line in stats)
    return fixture + noise * 30 + interleaved


def report_bytes(report):
    return json.dumps(report, separators=(",", ":"), allow_nan=False).encode()


def require_parity(expected, report, label):
    if report_bytes(report) != expected:
        raise ValueError(f"{label}: JSON report differs from baseline")


def check_control(parse_a, parse_b, fixture):
    expected = report_bytes(parse_a(fixture))
    good = parse_b(fixture)
    require_parity(expected, good, "fixture positive control")
    bad = {**good, "rows": good["rows"][:-1]}
    try:
        require_parity(expected, bad, "fixture negative control")
    except ValueError:
        print("parity control: gate_caught=true (removed a real pipeline row)")
    else:
        raise SystemExit("parity control: gate_caught=false")


def measure(label, text, parsers, blocks, expected_rows):
    reference = parsers[0](text)
    if len(reference["rows"]) != expected_rows:
        raise SystemExit(f"{label}: unexpected pipeline count in baseline")
    expected = report_bytes(reference)
    del reference
    require_parity(expected, parsers[1](text), f"{label} warmup")
    print(f"{label}: {len(text.encode()):,} bytes, {len(text.splitlines()):,} lines, {expected_rows:,} rows")
    print("ABBA block | wall per leg (ms) | CPU per leg (ms) | wall A/B | CPU A/B")
    ratios = []
    for block in range(1, blocks + 1):
        wall, cpu = [], []
        for arm in (0, 1, 1, 0):
            parse = parsers[arm]
            start_wall, start_cpu = time.perf_counter_ns(), time.process_time_ns()
            report = parse(text)
            end_cpu, end_wall = time.process_time_ns(), time.perf_counter_ns()
            wall.append((end_wall - start_wall) / 1e6)
            cpu.append((end_cpu - start_cpu) / 1e6)
            require_parity(expected, report, f"{label}, block {block}, arm {'AB'[arm]}")
            del report
        speedup = tuple((legs[0] + legs[3]) / (legs[1] + legs[2]) for legs in (wall, cpu))
        ratios.append(speedup)
        print(f"{block:>10} | {' '.join(f'{x:7.3f}' for x in wall)} | "
              f"{' '.join(f'{x:7.3f}' for x in cpu)} | {speedup[0]:.3f}x | {speedup[1]:.3f}x")
    wall_ratio, cpu_ratio = map(statistics.median, zip(*ratios))
    print(f"median paired A/B: wall {wall_ratio:.3f}x, CPU {cpu_ratio:.3f}x; exact JSON on all legs")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", default=BASE, help="Git revision for arm A; arm B is the working parser")
    cli.add_argument("--copies", type=int, default=600, help="Fixture copies per workload (default: 600)")
    cli.add_argument("--blocks", type=int, default=6, help="ABBA blocks per workload (default: 6, minimum: 5)")
    args = cli.parse_args()
    if args.copies < 1 or args.blocks < 5:
        cli.error("use at least one fixture copy and five ABBA blocks")
    revision, parse_a = baseline(args.base)
    parse_b = pipeline_stats.parse
    fixture = FIXTURE.read_text(encoding="utf-8")
    print(f"A={revision}, B=working tree, Python {sys.version.split()[0]}")
    check_control(parse_a, parse_b, fixture)
    for label, unit in (("dense (scaled RADV fixture)", fixture),
                        ("mixed (scaled RADV fixture with synthetic noise/interleaving)", mixed_fixture(fixture))):
        measure(label, unit * args.copies, (parse_a, parse_b), args.blocks, 3 * args.copies)


if __name__ == "__main__":
    main()
