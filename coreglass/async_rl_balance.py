"""WB #361: NVIDIA Async RL balance-point and staleness profiler.

Reference: @rosinality, "NVIDIA Async RL", arXiv:2612.39594.  In that paper
``C`` is the **rollout concurrency** (rollout node count in flight) and ``B``
the **batch group count** - NOT compute and bytes.  The schedule's balance
point is the train-vs-rollout node ratio: each pipeline step advances at
``max(train_step, rollout_step)`` seconds (whichever node group is the
bottleneck); the C/B knob the paper tunes is the ratio
``rollout_concurrency / batch_groups``.

Staleness is Eq. 3 of the paper: a consumed policy lags production by

    h + C/lambda + Q/lambda     (steps)

with ``h`` the per-update hook overhead (in steps), ``C`` the rollout
concurrency, ``Q`` the update queue depth, and ``lambda`` the group
admission rate **in groups per step** - the pipeline admits one batch
group per step, so ``lambda = 1 group/step`` and ``C/lambda`` and
``Q/lambda`` come out as step counts.  (Taking ``lambda`` as
``1/step_time`` steps/second instead puts the C and Q terms in seconds,
which cannot be added to ``h``'s step count: step_time=2s, C=4, Q=6, h=1
must be 11 steps, not 21.)  The exact float is compared against
``max_staleness``; it is floored only for reporting, never before the
threshold comparison (12.97 must fail a ceiling of 12).  Wall-clock lag
is ``staleness_exact * step_time`` seconds, reported separately as an
estimate.

Schema ``coreglass/async-rl-balance/v1``; exit 1 on findings, exit 2 on a
malformed profile.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean
from typing import Any

SCHEMA = "coreglass/async-rl-balance/v1"
DEFAULT_STEPS = 12

RULE_OVER_STALE = "async-rl-over-stale"


class BalanceError(ValueError):
    """Malformed Async RL balance profile."""


def _number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    sign = "nonnegative" if allow_zero else "positive"
    message = f"{name} must be a finite {sign} number"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BalanceError(f"{message}, got {value!r}")
    try:
        number = float(value)
    except OverflowError as error:
        raise BalanceError(f"{message} representable as a float") from error
    if not math.isfinite(number) or number < 0 or (not allow_zero and number == 0):
        raise BalanceError(f"{message}, got {value!r}")
    return number


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise BalanceError(f"{name} is not finite; inputs exceed the numeric range")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise BalanceError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def _field(obj: dict[str, Any], key: str, where: str) -> Any:
    if not isinstance(obj, dict):
        raise BalanceError(f"{where} must be a JSON object, got {type(obj).__name__}")
    if key not in obj:
        raise BalanceError(f"{where} missing required key {key!r}")
    return obj[key]


def profile(steps: list[dict[str, Any]], *, rollout_concurrency: float,
            batch_groups: float, queue_depth: float,
            hook_overhead: float = 0.0,
            max_staleness: int = DEFAULT_STEPS) -> dict[str, Any]:
    """Profile the paper's train-vs-rollout balance and Eq. 3 staleness.

    ``steps``: per-step objects with ``train_step`` and ``rollout_step``
    (seconds for that step on the training and rollout node groups).  ``C``
    = ``rollout_concurrency``, ``B`` = ``batch_groups``, ``Q`` =
    ``queue_depth``, ``h`` = ``hook_overhead`` (steps).
    """
    if isinstance(steps, dict):
        raise BalanceError("profile missing required key 'steps' - pass the "
                           "steps list, not the whole receipt")
    if not isinstance(steps, list) or not steps:
        raise BalanceError("steps must be a non-empty list")
    c = _number(rollout_concurrency, "rollout_concurrency")
    b = _number(batch_groups, "batch_groups")
    q = _number(queue_depth, "queue_depth", allow_zero=True)
    h = _number(hook_overhead, "hook_overhead", allow_zero=True)
    max_staleness = _positive_int(max_staleness, "max_staleness")

    per_step: list[dict[str, Any]] = []
    for index, step in enumerate(steps, start=1):
        where = f"steps[{index - 1}]"
        train = _number(_field(step, "train_step", where), f"{where}.train_step")
        rollout = _number(_field(step, "rollout_step", where), f"{where}.rollout_step")
        step_time = max(train, rollout)
        bottleneck = "train" if train >= rollout else "rollout"
        per_step.append({"step": index, "train_step": train,
                         "rollout_step": rollout, "step_time": step_time,
                         "bottleneck": bottleneck})

    # The mean of finite times fits even when the intermediate sum does not.
    step_time = mean(row["step_time"] for row in per_step)
    # Eq. 3: h + C/lambda + Q/lambda.  lambda is the group admission rate
    # in groups per step: one batch group is admitted per pipeline step,
    # so lambda = 1 group/step and the C and Q terms are step counts.
    # (lambda = 1/step_time would make them seconds, which is the
    # dimensional bug w7W caught: 2s steps, C=4, Q=6, h=1 -> 11 steps.)
    lam = 1.0
    staleness_exact = _finite_result(h + c / lam + q / lam, "staleness_exact")
    staleness_steps = math.floor(staleness_exact)

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "steps": len(steps),
        "cb_ratio": _finite_result(c / b, "cb_ratio"),
        "rollout_concurrency": c,
        "batch_groups": b,
        "queue_depth": q,
        "hook_overhead": h,
        "step_time": step_time,
        "lambdas": lam,
        "balance_point": step_time,
        "balance_note": "train-vs-rollout node ratio: max(train_step, rollout_step)",
        "staleness_formula": "h + C/lambda + Q/lambda, lambda in groups/step "
                             "(arXiv:2612.39594 Eq. 3)",
        "staleness_exact": staleness_exact,
        "staleness_steps": staleness_steps,
        "wall_clock_estimate": _finite_result(staleness_exact * step_time, "wall_clock_estimate"),
        "per_step": per_step,
        "findings": [],
    }
    # Compare the exact float; flooring before the comparison would hide
    # staleness of 12.97 under a ceiling of 12.
    if staleness_exact > max_staleness:
        report["findings"].append({
            "rule": RULE_OVER_STALE,
            "detail": f"Eq. 3 staleness {staleness_exact:.6g} steps exceeds "
                      f"the admitted maximum {max_staleness}",
            "staleness_exact": staleness_exact,
            "max_staleness": max_staleness,
        })
    return report


def describe(report: dict[str, Any]) -> str:
    head = (f"{SCHEMA}: {report['steps']} steps, C/B {report['cb_ratio']:.6g}, "
            f"balance point {report['balance_point']:.6g}s/step, Eq. 3 staleness "
            f"{report['staleness_exact']:.6g} steps")
    if not report["findings"]:
        return head + " - clean"
    lines = [head + f", {len(report['findings'])} finding(s)"]
    for finding in report["findings"]:
        lines.append(f"  [{finding['rule']}] {finding['detail']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Async RL balance-point and Eq. 3 staleness profiler")
    parser.add_argument("profile", help="JSON profile path: {'steps': [{'train_step': s, 'rollout_step': s}...]}")
    parser.add_argument("--rollout-concurrency", type=float, required=True,
                        help="C: rollout concurrency (node count in flight)")
    parser.add_argument("--batch-groups", type=float, required=True,
                        help="B: batch group count")
    parser.add_argument("--queue-depth", type=float, required=True,
                        help="Q: update queue depth")
    parser.add_argument("--hook-overhead", type=float, default=0.0,
                        help="h: per-update hook overhead in steps (default 0)")
    parser.add_argument("--max-staleness", type=int, default=DEFAULT_STEPS,
                        help="admitted staleness ceiling in steps (default 12)")
    args = parser.parse_args(argv)
    try:
        receipt = json.loads(Path(args.profile).read_text())
        if not isinstance(receipt, dict):
            raise BalanceError("profile must be a JSON object")
        report = profile(_field(receipt, "steps", "profile"),
                         rollout_concurrency=args.rollout_concurrency,
                         batch_groups=args.batch_groups,
                         queue_depth=args.queue_depth,
                         hook_overhead=args.hook_overhead,
                         max_staleness=args.max_staleness)
        payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    except (OSError, ValueError) as error:  # profile validation, decoding or encoding
        print(json.dumps({"schema": SCHEMA, "error": str(error)}), file=sys.stderr)
        return 2
    print(payload)
    print(describe(report), file=sys.stderr)
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
