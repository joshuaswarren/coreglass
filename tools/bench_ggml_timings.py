#!/usr/bin/env python3
"""Matched ABBA for llama.cpp Vulkan timing intake and the complete X-Ray report.

Default input is the checked-in Arc B60 capture, replayed to model a longer
log. Replay changes the number of reports, not the recorded timings. Output
parity is checked outside the timed intervals on all four arms of every block.
"""

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import ggml_timings, xray, xray_parse

BASE = "3bea7a0d641e6df342a25690ccc8e8907e968e0c"
CAPTURE = ROOT / "tests/fixtures/ggml-vulkan/arc-b60-qwen4-35b-a3b.txt"


def baseline(ref, directory):
    source = subprocess.check_output(["git", "show", f"{ref}:coreglass/ggml_timings.py"], cwd=ROOT)
    path = directory / "baseline.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("coreglass._baseline_ggml_timings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def abba(run, modules, blocks, loops):
    def serialized(result):
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

    expected = serialized(run(modules[0]))  # warm both code paths before timing
    if serialized(run(modules[1])) != expected:
        raise SystemExit("output diverged on warmup")
    block_times = []
    for _ in range(blocks):
        arms = []
        for arm in (0, 1, 1, 0):
            cpu, wall = time.process_time(), time.perf_counter()
            for _ in range(loops):
                result = run(modules[arm])
            arms.append(((time.process_time() - cpu) / loops, (time.perf_counter() - wall) / loops))
            if serialized(result) != expected:
                raise SystemExit(f"output diverged on arm {'AB'[arm]}")
            del result
        block_times.append(arms)
    for i, clock in enumerate(("CPU", "wall")):
        a = [statistics.mean((row[0][i], row[3][i])) for row in block_times]
        b = [statistics.mean((row[1][i], row[2][i])) for row in block_times]
        ratios = [before / after for before, after in zip(a, b, strict=True)]
        print(f"  {clock}: A={statistics.median(a) * 1000:.3f} ms, B={statistics.median(b) * 1000:.3f} ms; "
              f"paired median {statistics.median(ratios):.3f}x "
              f"(blocks: {', '.join(f'{ratio:.3f}x' for ratio in ratios)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=CAPTURE)
    ap.add_argument("--baseline-ref", default=BASE)
    ap.add_argument("--repeats", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=7)
    ap.add_argument("--loops", type=int, default=2)
    args = ap.parse_args()
    text = (args.input.read_text().rstrip("\n") + "\n") * args.repeats
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        modules = (baseline(args.baseline_ref, directory), ggml_timings)
        parsed = ggml_timings.parse(text)
        reports = len(parsed["reports"])
        nrows = sum(len(ops) for ops, _ in parsed["reports"])
        del parsed
        print(f"{args.input.name}: {reports:,} report(s), {nrows:,} timing rows, "
              f"{len(text.encode()):,} bytes; {args.blocks} ABBA blocks, {args.loops} calls per arm", flush=True)
        print("Timing parser (in memory)", flush=True)
        abba(lambda module: module.parse(text), modules, args.blocks, args.loops)

        path = directory / args.input.name
        path.write_text(text)

        def report(module):
            xray_parse.ggml_timings = module
            return xray.ingest([path])

        print("X-Ray ingest (file to report)", flush=True)
        try:
            abba(report, modules, args.blocks, args.loops)
        finally:
            xray_parse.ggml_timings = ggml_timings
    print("Exact serialized parser and report parity on all arms")


if __name__ == "__main__":
    main()
