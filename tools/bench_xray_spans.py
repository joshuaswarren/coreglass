#!/usr/bin/env python3
"""Matched ABBA timings for the xray span-record path.

  git worktree add --detach /tmp/coreglass-base HEAD^
  python tools/bench_xray_spans.py --baseline /tmp/coreglass-base

Each pair parses the same generated timeline receipt through both
`xray.parse` implementations. The plain fixture is a Chrome trace with no
`gpu.pass` spans (every vulkan-trace, sushi and plain Chrome receipt takes
that path); the pass fixture is a Metal 4 trace whose passes enclose
dispatches. Measures receipt ingestion, not profiler collection, input
generation, disk I/O, or rendering.
"""

import argparse
import importlib.util
import json
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import xray


def baseline_parse(checkout):
    """Baseline xray bound to the live package: only xray.py changed, so its
    absolute `from coreglass import ...` resolves through it unchanged."""
    spec = importlib.util.spec_from_file_location(
        "coreglass.xray", checkout / "coreglass" / "xray.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse


def plain(events):
    """A Chrome trace of plain X events: no `gpu.pass`, the common case."""
    return json.dumps({"traceEvents": [
        {"ph": "X", "pid": 1, "tid": 2, "cat": "gpu",
         "name": f"kernel_{i % 40}", "ts": i * 10.0, "dur": 5.0 + i % 9}
        for i in range(events)]})


def passes(events):
    """A Metal 4 trace: every twentieth span a `gpu.pass` encloses dispatches."""
    return json.dumps({"traceEvents": [
        {"ph": "X", "pid": 1, "tid": 2, "cat": "gpu",
         "name": "gpu.pass" if i % 20 == 0 else f"kernel_{i % 40}",
         "ts": i * 10.0, "dur": 190.0 if i % 20 == 0 else 5.0 + i % 9}
        for i in range(events)]})


def measure(before, path, blocks):
    expected = before(path)
    if xray.parse(path) != expected:
        raise SystemExit("warm-up parity failed")
    arms = (("baseline", before), ("candidate", xray.parse))
    samples = {name: [] for name, _ in arms}
    ratios = []
    for block in range(1, blocks + 1):
        times = {name: [] for name, _ in arms}
        for name, parse in (*arms, *reversed(arms)):
            start = perf_counter_ns()
            result = parse(path)
            elapsed = perf_counter_ns() - start
            if result != expected:
                raise SystemExit(f"block {block}, {name}: parse parity failed")
            times[name].append(elapsed)
            samples[name].append(elapsed)
        ratios.append(sum(times["baseline"]) / sum(times["candidate"]))
    return statistics.median(samples["baseline"]) / 1e6, \
        statistics.median(samples["candidate"]) / 1e6, ratios


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, required=True, help="checkout of the unoptimized ingest")
    cli.add_argument("--events", type=int, default=50_000, help="span events per generated receipt")
    cli.add_argument("--blocks", type=int, default=7, help="matched ABBA blocks")
    args = cli.parse_args()
    if min(args.events, args.blocks) < 1:
        cli.error("events and blocks must be positive")
    before = baseline_parse(args.baseline)
    for label, text in (("plain", plain(args.events)), ("passes", passes(args.events))):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write(text)
            path = Path(f.name)
        a, b, ratios = measure(before, path, args.blocks)
        print(f"{label} receipt: {args.events:,} events, {len(text.encode()):,} bytes, "
              f"{args.blocks} ABBA blocks")
        print(f"baseline {a:.2f} ms, candidate {b:.2f} ms, matched speedup {statistics.median(ratios):.2f}x")
        print("block ratios: " + ", ".join(f"{ratio:.2f}x" for ratio in ratios))
    print("identical parse result on every run")


if __name__ == "__main__":
    main()
