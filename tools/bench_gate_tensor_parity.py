#!/usr/bin/env python3
"""Matched ABBA timings for Coreglass kernel parity checks over parsed tensors.

  git worktree add --detach /tmp/coreglass-gate-base HEAD^
  python tools/bench_gate_tensor_parity.py --baseline /tmp/coreglass-gate-base

Both arms run gate() on the same generated receipt. CPU time includes tensor
validation and report construction, not JSON I/O, fixture generation, or GPU
work. Exact serialized reports are compared after every timed invocation.
"""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from time import process_time_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass.gate import CASE_SCHEMA, gate


def baseline_gate(checkout):
    path = checkout / "coreglass/gate.py"
    spec = importlib.util.spec_from_file_location("coreglass._gate_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.gate


def case_for(n, dtype, workload):
    source = [1.0 + (i % 256) / 256 for i in range(n)]
    candidate = source.copy()
    step = {"f32": 2**-23, "f16": 2**-10, "bf16": 2**-7}[dtype]
    if workload == "sparse":
        for i in range(0, n, 8192):
            candidate[i] += step
    elif workload == "dense":
        candidate = [value + step for value in source]
    ref = {"dtype": dtype, "shape": [n], "data": source}
    cand = {**ref, "data": candidate}
    case = {"schema": CASE_SCHEMA, "name": f"{dtype}-{workload}",
            "checks": ["accuracy"], "accuracy": {"candidate": cand, "reference": ref}}
    # Report the worst case separately: in a dense accuracy receipt, no block
    # can bypass scalar evaluation. Don't dilute it with an identical run.
    if workload != "dense":
        case["checks"] += ["determinism", "batch"]
        case["determinism"] = [ref, ref, cand]
        case["batch"] = {"single": ref, "row": 1,
                         "batched": {"dtype": dtype, "shape": [2, n], "data": source + candidate}}
    return case


def measure(before, case, blocks):
    expected = json.dumps(before(case))
    if json.dumps(gate(case)) != expected:
        raise SystemExit("warm-up report parity failed")
    arms = (("baseline", before), ("candidate", gate))
    times = {name: [] for name, _ in arms}
    ratios = []
    for block in range(1, blocks + 1):
        pair = {name: [] for name, _ in arms}
        for name, run in (*arms, *reversed(arms)):
            start = process_time_ns()
            report = run(case)
            elapsed = process_time_ns() - start
            if json.dumps(report) != expected:
                raise SystemExit(f"block {block}, {name}: gate report parity failed")
            times[name].append(elapsed)
            pair[name].append(elapsed)
        ratios.append(sum(pair["baseline"]) / sum(pair["candidate"]))
    a, b = (statistics.median(times[name]) / 1e6 for name, _ in arms)
    print(f"{case['name']}: baseline {a:.2f} ms, candidate {b:.2f} ms, "
          f"matched speedup {statistics.median(ratios):.2f}x")
    print("block ratios: " + ", ".join(f"{ratio:.2f}x" for ratio in ratios))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", required=True, type=Path, help="checkout of the unoptimized kernel gate")
    cli.add_argument("--elements", type=int, default=65_536)
    cli.add_argument("--blocks", type=int, default=7)
    args = cli.parse_args()
    if min(args.elements, args.blocks) < 1:
        cli.error("elements and blocks must be positive")
    before = baseline_gate(args.baseline)
    print(f"{args.elements:,} values per tensor; {args.blocks} matched ABBA blocks per workload; CPU time")
    for dtype, workload in (("f32", "identical"), ("f16", "sparse"), ("bf16", "sparse"), ("f32", "dense")):
        measure(before, case_for(args.elements, dtype, workload), args.blocks)
    print("exact serialized gate-report parity on every run")


if __name__ == "__main__":
    main()
