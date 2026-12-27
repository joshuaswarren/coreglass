#!/usr/bin/env python3
"""Compare the production Nsight CSV parser with the previous revision.

Usage: python3 tools/bench_ncu_counters.py [--launches 2500] [--rounds 5]
       python3 tools/bench_ncu_counters.py --minimal

The input scales the checked-in RTX 5070 CSV excerpts to distinct launch IDs.
Both arms parse the same text; exact launch/report input parity is checked on
all legs outside the timers. Both wall time and process CPU time are reported.
--minimal retains just the required five columns
as a stress case for exports without launch metadata.
"""

import argparse
import csv
import io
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
from coreglass import ncu_counters

BASELINE = "eb1f53277754d97dee6c68f35550b8021ba8bed0"
FIXTURES = ("ncu-rtx5070-naive.csv", "ncu-rtx5070-register-blocked.csv")


def _baseline(ref):
    source = subprocess.check_output(["git", "show", f"{ref}:coreglass/ncu_counters.py"], cwd=ROOT)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "ncu_counters.py"
        path.write_bytes(source)
        return runpy.run_path(str(path))["parse"]


def _input(launches, minimal):
    root = ROOT / "tests" / "fixtures" / "receipts"
    templates = []
    for fixture in FIXTURES:
        with (root / fixture).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames
            templates.append(list(reader))
    if minimal:
        header = ["ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"]
    text = io.StringIO()
    writer = csv.DictWriter(text, header, extrasaction="ignore", quoting=csv.QUOTE_ALL)
    writer.writeheader()
    count = 0
    for i in range(launches):
        rows = templates[i % len(templates)]
        writer.writerows({**row, "ID": str(i)} for row in rows)
        count += len(rows)
    return text.getvalue(), count, len(header)


def _serialized(launches):
    return json.dumps([vars(launch) for launch in launches])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--launches", type=int, default=2500)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--minimal", action="store_true")
    args = parser.parse_args()
    text, count, width = _input(args.launches, args.minimal)
    parse = (_baseline(args.baseline_ref), ncu_counters.parse)
    warm = parse[0](text)
    if len(warm) != args.launches:
        raise SystemExit("benchmark did not generate the requested launches")
    expected = _serialized(warm)
    if _serialized(parse[1](text)) != expected:
        raise SystemExit("parse diverged on warmup")
    del warm

    wall, cpu = [[], []], [[], []]
    for _ in range(args.rounds):
        for arm in (0, 1, 1, 0):
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            result = parse[arm](text)
            cpu[arm].append(time.process_time() - start_cpu)
            wall[arm].append(time.perf_counter() - start_wall)
            if _serialized(result) != expected:
                raise SystemExit(f"parse diverged on arm {'AB'[arm]}")
            del result

    print(f"{count:,} metric rows, {args.launches:,} launches, {width} columns; "
          f"{args.rounds} ABBA blocks; exact launch parity")
    for label, (a, b) in (("CPU", cpu), ("wall", wall)):
        ratios = [statistics.mean(a[i:i + 2]) / statistics.mean(b[i:i + 2])
                  for i in range(0, len(a), 2)]
        print(f"{label} medians: A={1e3 * statistics.median(a):.2f} ms, "
              f"B={1e3 * statistics.median(b):.2f} ms")
        print(f"{label} median paired speedup: {statistics.median(ratios):.2f}x "
              f"(blocks: {', '.join(f'{ratio:.2f}x' for ratio in ratios)})")


if __name__ == "__main__":
    main()
