#!/usr/bin/env python3
"""ABBA timings for the full in-memory budget-cdf report.

Run `python3 tools/bench_budget_cdf.py` for mixed grading coverage or add
`--complete` to grade both arms on every task. The deterministic input models
repeated evals with two arms, three settings and three attempts per task.
Serialization parity is checked after every timed call.
"""

import argparse
import importlib.util
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import budget_cdf

BASELINE = "301e00c38851cac898acc6d1700cba4b87c6f467"


def _baseline(ref):
    source = subprocess.check_output(["git", "show", f"{ref}:coreglass/budget_cdf.py"], cwd=ROOT)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "budget_cdf.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("coreglass._bench_budget_baseline", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.analyze


def _input(count, complete):
    rng = random.Random(331)
    arms = ["baseline", "adapter"]
    tasks = [f"task-{i:05d}" for i in range(count)]
    attempts = []
    for setting in range(3):
        for i, task in enumerate(tasks):
            if not complete and setting == 2 and i % 41 == 0:
                continue  # task absent from a setting
            for arm_idx, arm in enumerate(arms):
                for attempt in range(3):
                    if not complete and (i % 29 == 0 and arm_idx == setting % 2
                                         or i % 17 == 0 and attempt == setting):
                        solved = None
                    else:
                        solved = rng.random() < 0.62 + arm_idx * 0.03
                    attempts.append({"setting": f"setting-{setting}", "task": task, "arm": arm,
                                     "solved": solved, "tokens": rng.randrange(500, 3000)})
    return {"arms": arms, "attempts": attempts, "attempts_per_task": 3,
            "budgets": [1000, 2000], "subsets": {"hard": tasks[1::5]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=2500)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--baseline-ref", default=BASELINE)
    args = parser.parse_args()
    doc = _input(args.tasks, args.complete)
    run = (_baseline(args.baseline_ref), budget_cdf.analyze)
    expected = json.dumps(run[0](doc))
    if json.dumps(run[1](doc)) != expected:
        raise SystemExit("report diverged on warmup")
    wall, cpu = [[], []], [[], []]
    for _ in range(args.rounds):
        for arm in (0, 1, 1, 0):
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            report = run[arm](doc)
            cpu[arm].append(time.process_time() - start_cpu)
            wall[arm].append(time.perf_counter() - start_wall)
            if json.dumps(report) != expected:
                raise SystemExit(f"report diverged on arm {'AB'[arm]}")
            del report
    print(f"{args.tasks:,} tasks, {len(doc['attempts']):,} attempts, "
          f"{'complete' if args.complete else 'mixed'} grading; {args.rounds} ABBA blocks; exact report parity")
    for label, (a, b) in (("CPU", cpu), ("wall", wall)):
        ratios = [statistics.mean(a[i:i + 2]) / statistics.mean(b[i:i + 2]) for i in range(0, len(a), 2)]
        print(f"{label}: A median={1e3 * statistics.median(a):.2f} ms, B median={1e3 * statistics.median(b):.2f} ms")
        print(f"{label} median paired speedup: {statistics.median(ratios):.2f}x "
              f"({', '.join(f'{r:.2f}x' for r in ratios)})")


if __name__ == "__main__":
    main()
