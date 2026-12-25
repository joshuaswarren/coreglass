"""WB #361: NVIDIA Async RL balance-point and staleness profiler.

Reference: @rosinality, "NVIDIA Async RL", arXiv:2612.39594.  The pipeline
steps an environment, runs the trainer, and ships weights asynchronously; a
12-step schedule is the paper's balance case study.  Two quantities decide
whether the schedule holds:

1. **C/B balance point** - the first step where accumulated compute (C)
   exceeds accumulated bytes-in-flight (B).  Before the balance point the
   pipeline is transport-bound; after it, compute-bound.  A schedule whose
   balance point lands at step 1 ships weights nobody has consumed yet; one
   that never balances backlogs the transport.
2. **Staleness (Little's law)** - the long-run number of in-flight steps is
   L = lambda * W, with arrival rate lambda = 1/step_time and W the weight
   shipping wait.  A trainer consuming policy k while k+staleness is being
   produced is off-policy by that many steps; the profiler reports
   ``staleness_steps`` (rounded down) and ``staleness_seconds``.

Schema ``coreglass/async-rl-balance/v1``; exit 1 when the profile finds the
schedule over-stale (``--max-staleness``) or never balancing.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "coreglass/async-rl-balance/v1"
DEFAULT_STEPS = 12

RULE_NEVER_BALANCES = "async-rl-never-balances"
RULE_OVER_STALE = "async-rl-over-stale"


class BalanceError(ValueError):
    """Malformed Async RL balance profile."""


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            isinstance(value, float) and not math.isfinite(value)) or value <= 0:
        raise BalanceError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def profile(steps: list[dict[str, Any]], *,
            shipping_wait: float,
            max_staleness: int = DEFAULT_STEPS,
            schedule_depth: int = DEFAULT_STEPS) -> dict[str, Any]:
    """Profile a 12-step (default) Async RL schedule.

    ``steps``: per-step objects with ``compute`` (trainer step seconds) and
    ``bytes`` (weight transport, normalized to the same time unit via the
    link rate).  ``shipping_wait``: seconds from production to consumption
    of a policy update (the W in Little's law).
    """
    if not isinstance(steps, list) or not steps:
        raise BalanceError("steps must be a non-empty list")
    shipping_wait = _positive(shipping_wait, "shipping_wait")
    max_staleness = int(max_staleness)
    if max_staleness < 1:
        raise BalanceError("max_staleness must be >= 1")
    schedule_depth = int(schedule_depth)
    if schedule_depth < 1:
        raise BalanceError("schedule_depth must be >= 1")

    acc_c = 0.0
    acc_b = 0.0
    balance_step = None
    per_step: list[dict[str, Any]] = []
    for index, step in enumerate(steps, start=1):
        c = _positive(step.get("compute"), f"steps[{index - 1}].compute")
        b = _positive(step.get("bytes"), f"steps[{index - 1}].bytes")
        acc_c += c
        acc_b += b
        crossed = acc_c > acc_b
        if crossed and balance_step is None:
            balance_step = index
        per_step.append({"step": index, "compute": c, "bytes": b,
                         "cum_compute": acc_c, "cum_bytes": acc_b,
                         "compute_bound": crossed})

    step_time = acc_c / len(steps)
    lam = 1.0 / step_time
    staleness_seconds = lam * shipping_wait
    staleness_steps = int(staleness_seconds)

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "steps": len(steps),
        "schedule_depth": schedule_depth,
        "balance_step": balance_step,
        "balance_point": f"step {balance_step}" if balance_step else None,
        "cum_compute": acc_c,
        "cum_bytes": acc_b,
        "step_time": step_time,
        "lambdas": lam,
        "shipping_wait": shipping_wait,
        "staleness_seconds": staleness_seconds,
        "staleness_steps": staleness_steps,
        "per_step": per_step,
        "findings": [],
    }
    if balance_step is None:
        report["findings"].append({
            "rule": RULE_NEVER_BALANCES,
            "detail": f"cumulative compute never exceeds cumulative bytes in "
                      f"{len(steps)} steps - the schedule is transport-bound "
                      f"end to end",
        })
    if staleness_steps > max_staleness:
        report["findings"].append({
            "rule": RULE_OVER_STALE,
            "detail": f"Little's law staleness {staleness_steps} steps "
                      f"({staleness_seconds:.3g}s in flight) exceeds the "
                      f"admitted maximum {max_staleness}",
            "staleness_steps": staleness_steps,
            "max_staleness": max_staleness,
        })
    return report


def describe(report: dict[str, Any]) -> str:
    head = (f"{SCHEMA}: {report['steps']} steps, balance at "
            f"{report['balance_point'] or 'never'}, staleness "
            f"{report['staleness_steps']} steps")
    if not report["findings"]:
        return head + " - clean"
    lines = [head + f", {len(report['findings'])} finding(s)"]
    for finding in report["findings"]:
        lines.append(f"  [{finding['rule']}] {finding['detail']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Async RL balance-point and Little's-law staleness profiler")
    parser.add_argument("profile", help="JSON profile: {'steps': [{'compute': s, 'bytes': s}...]}")
    parser.add_argument("--shipping-wait", type=float, required=True,
                        help="seconds from update production to consumption (W)")
    parser.add_argument("--max-staleness", type=int, default=DEFAULT_STEPS,
                        help="admitted staleness ceiling in steps (default 12)")
    parser.add_argument("--schedule-depth", type=int, default=DEFAULT_STEPS,
                        help="schedule depth for the report (default 12)")
    args = parser.parse_args(argv)
    receipt = json.loads(Path(args.profile).read_text())
    report = profile(receipt["steps"], shipping_wait=args.shipping_wait,
                     max_staleness=args.max_staleness,
                     schedule_depth=args.schedule_depth)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(describe(report), file=sys.stderr)
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
