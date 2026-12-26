"""budget-cdf: attempts solved within a token budget, and a guard on the task subset (Workbook #331).

A solve rate does not show what the solved attempts cost. The budget CDF is the share of attempts
that are solved within B output tokens. The curve of a model that spends less rises further left.
The model cards of the Qwen4-35B-A3B harness adapters report their results this way.

Curves of several settings are comparable only on the same tasks, so they use the tasks with every
attempt graded in every setting. The solve-rate table uses all tasks graded for both arms. On two
different task sets the same difference can have opposite signs. Tokens per solved attempt have
the same problem: they are compared on the tasks that both arms solve. The guard computes each
difference on both sets and reports every one that changes sign. A task graded for one arm only is
in neither set, so the guard names it: a sandbox that breaks on one model's hard tasks removes them.
"""

import json
import math
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .repeatability import T95, _number

SCHEMA = "coreglass/budget-cdf/v1"
ALL, COMPLETE = "all-graded", "complete"
EXPECTED = ('expected {"arms": [BASE, CANDIDATE], "attempts": [{"setting": NAME, "task": ID, "arm": NAME, '
            '"solved": true, "tokens": N}]}')


def _name(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: expected a name, got {value!r}")
    return value


def _budget(value, where):
    number = _number(value, where)
    if number <= 0:
        raise ValueError(f"{where}: must be more than 0")
    return number


def _parse(doc):
    """(arms, {setting: {task: {arm: [tokens of a solved attempt, or None for a failed one]}}}, attempts per task).

    An attempt with ``"solved": null`` was never graded (a sandbox failure). It is not a failed attempt, so it
    counts in no share, and its task is not complete.
    """
    if not isinstance(doc, dict) or not isinstance(doc.get("attempts"), list) or not doc["attempts"]:
        raise ValueError(EXPECTED)
    arms = doc.get("arms")
    if not isinstance(arms, list) or len(arms) != 2 or arms[0] == arms[1]:
        raise ValueError('"arms" must name two different arms, the base first')
    arms = [_name(arm, "arms") for arm in arms]
    settings, listed = {}, {}
    for i, row in enumerate(doc["attempts"]):
        where = f"attempts[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected an object")
        setting, task, arm = (_name(row.get(key), f"{where} {key}") for key in ("setting", "task", "arm"))
        if arm not in arms:
            raise ValueError(f"{where}: arm {arm!r} is not in \"arms\"")
        solved = row.get("solved")
        if solved is not None and not isinstance(solved, bool):
            raise ValueError(f"{where}: \"solved\" must be true, false or null (not graded)")
        graded = settings.setdefault(setting, {}).setdefault(task, {a: [] for a in arms})[arm]
        listed[setting, task, arm] = listed.get((setting, task, arm), 0) + 1
        if solved is not None:
            graded.append(_budget(row.get("tokens"), f"{where} tokens") if solved else None)
    most = max(listed.values())
    expected = doc.get("attempts_per_task", most)
    if isinstance(expected, bool) or not isinstance(expected, int) or expected < 1:
        raise ValueError('"attempts_per_task" must be a whole number of 1 or more')
    if most > expected:
        key = max(listed, key=listed.get)
        raise ValueError(f"{' / '.join(key)}: {most} attempts, more than the {expected} of \"attempts_per_task\"")
    return arms, settings, expected


def _subsets(doc, known):
    subsets = doc.get("subsets", {})
    if not isinstance(subsets, dict):
        raise ValueError('"subsets" must be {NAME: [TASK, ...]}')
    for name, tasks in subsets.items():
        if name in (ALL, COMPLETE):
            raise ValueError(f"subset name {name!r} is reserved")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError(f"subset {name!r}: expected a list of tasks")
        missing = [task for task in tasks if not isinstance(task, str) or task not in known]
        if missing:
            raise ValueError(f"subset {name!r}: no attempts for task {missing[0]!r}")
    return {name: set(tasks) for name, tasks in subsets.items()}


def _share(attempts, budget):
    # exact fractions: with floats, a difference of zero can come out as 1e-17 and count as a sign
    return Fraction(sum(1 for t in attempts if t is not None and (budget is None or t <= budget)), len(attempts))


def _mean_share(tasks, names, arm):
    return sum(_share(tasks[n][arm], None) for n in names) / len(names)


def _difference(tasks, names, arms, budget):
    """Mean over tasks of each arm's share solved within ``budget``, and the paired difference."""
    base, candidate = ([_share(tasks[n][arm], budget) for n in names] for arm in arms)
    paired = [c - b for b, c in zip(base, candidate)]
    count = len(paired)
    delta = sum(paired) / count
    ci = None
    if count > 1:
        half = T95[min(count - 1, len(T95)) - 1] * statistics.stdev(map(float, paired)) / math.sqrt(count)
        ci = [float(delta) - half, float(delta) + half]
    return delta, {"tasks": count, "base": float(sum(base) / count), "candidate": float(sum(candidate) / count),
                   "delta": float(delta), "ci95": ci}


def _solved(tasks, names, arm):
    return sorted(t for n in names for t in tasks[n][arm] if t is not None)


def _curve(solved, total):
    """The budget CDF as its steps: [tokens, share of attempts solved within them]."""
    steps = {}
    for i, tokens in enumerate(solved, 1):
        steps[tokens] = i / total
    return [[tokens, share] for tokens, share in steps.items()]


def _cost(tasks, names, arms):
    """Mean tokens per solved attempt of each arm and the exact difference, or (0, None) when an arm solves nothing."""
    solved = [_solved(tasks, names, arm) for arm in arms]
    if not all(solved):
        return 0, None
    # exact fractions of the costs as they are written, for the reason in _share: 0.1 + 0.7 is not 0.8 in floats
    base, candidate = (sum(Fraction(repr(t)) for t in tokens) / len(tokens) for tokens in solved)
    return candidate - base, {"tasks": len(names), "base": float(base), "candidate": float(candidate),
                              "ratio": float(candidate / base)}


def _limit(budget):
    return "no limit" if budget is None else f"{budget:,.0f} tokens"


def analyze(doc, budgets=None, prov="measured"):
    """`coreglass/budget-cdf/v1`: the curves of two arms, and each difference on every task set."""
    arms, settings, expected = _parse(doc)
    named = _subsets(doc, {task for tasks in settings.values() for task in tasks})
    asked = budgets or doc.get("budgets") or []
    if not isinstance(asked, list):
        raise ValueError('"budgets" must be a list of token counts')
    asked = sorted({_budget(b, "budget") for b in asked})
    # Count full coverage once per task/setting instead of rechecking every
    # setting for each occurrence of a task.
    coverage = Counter(task for tasks in settings.values() for task, by_arm in tasks.items()
                       if all(len(graded) == expected for graded in by_arm.values()))
    complete = {task for task, hits in coverage.items() if hits == len(settings)}
    out, findings = [], []

    def finding(kind, setting, detail, **fields):
        findings.append({"kind": kind, "setting": setting, **fields, "detail": detail})

    for setting, tasks in settings.items():
        everything = sorted(task for task, by_arm in tasks.items() if all(by_arm[arm] for arm in arms))
        if not everything:
            raise ValueError(f"setting {setting!r}: no task is graded for both arms")
        one_arm = {arm: sorted(t for t, by_arm in tasks.items() if by_arm[arm] and not by_arm[other])
                   for arm, other in zip(arms, reversed(arms))}
        for arm, lost in one_arm.items():
            if lost:
                shown = ", ".join(lost[:5]) + (f" and {len(lost) - 5} more" if len(lost) > 5 else "")
                finding("one-arm-only", setting,
                        f"{len(lost)} of {len(tasks)} tasks are graded for {arm} only and are in no comparison; {arm} "
                        f"solves {100 * float(_mean_share(tasks, lost, arm)):.1f}% there: {shown}", arm=arm, tasks=lost)
        sets = {COMPLETE: [t for t in everything if t in complete]}
        sets.update((name, [t for t in everything if t in members]) for name, members in named.items())
        for name in [name for name, members in sets.items() if not members]:
            finding("empty-subset", setting, "no task has every attempt graded in every setting, so there is no curve; "
                    "use one file per benchmark" if name == COMPLETE else "no task of this subset is graded for both arms",
                    subset=name)
            del sets[name]
        limits = asked
        if not limits:  # the quartiles of what a solved attempt cost
            spent = sorted(t for arm in arms for t in _solved(tasks, sets.get(COMPLETE, everything), arm))
            limits = sorted(set(statistics.quantiles(spent, n=4, method="inclusive"))) if len(spent) > 1 else spent
        rows = []
        for budget in [*limits, None]:
            whole, whole_row = _difference(tasks, everything, arms, budget)
            rows.append({"budget": budget, "set": ALL, **whole_row, "sign_flip": False})
            for name, members in sets.items():
                # Every subset is filtered from everything in the same order.
                if len(members) == len(everything):
                    ci = whole_row["ci95"]
                    part_row = {**whole_row, "ci95": None if ci is None else ci.copy()}
                    rows.append({"budget": budget, "set": name, **part_row, "sign_flip": False})
                    continue
                part, part_row = _difference(tasks, members, arms, budget)
                flipped = whole * part < 0
                rows.append({"budget": budget, "set": name, **part_row, "sign_flip": flipped})
                if flipped:
                    finding("sign-flip", setting,
                            f"at {_limit(budget)}, {arms[1]} is {100 * float(part):+.1f} points against {arms[0]} on the "
                            f"{len(members)} {name} tasks but {100 * float(whole):+.1f} on all {len(everything)} graded "
                            "tasks: the task selection decides who leads",
                            metric="solved", budget=budget, subset=name)
        both = [t for t in everything if all(any(tokens is not None for tokens in tasks[t][arm]) for arm in arms)]
        whole, overall = _cost(tasks, everything, arms)
        if len(both) == len(everything):
            part, shared = whole, None if overall is None else dict(overall)
        else:
            part, shared = _cost(tasks, both, arms)
        cost = {"both-solve": shared, ALL: overall}
        if part * whole < 0:
            finding("sign-flip", setting,
                    f"{arms[1]} spends {cost['both-solve']['ratio']:.2f}x the tokens of {arms[0]} per solved attempt on the "
                    f"{len(both)} tasks that both solve but {cost[ALL]['ratio']:.2f}x over all solved attempts",
                    metric="tokens", budget=None, subset="both-solve")
        curve_tasks = sets.get(COMPLETE, [])
        solved = {arm: _solved(tasks, curve_tasks, arm) for arm in arms}
        out.append({"setting": setting, "left_out": [t for t in everything if t not in complete],
                    "one_arm_only": one_arm,
                    "never_graded": sorted(t for t, by_arm in tasks.items() if not any(by_arm.values())),
                    "curves": {arm: _curve(solved[arm], sum(len(tasks[t][arm]) for t in curve_tasks)) for arm in arms},
                    "median_solved": {arm: statistics.median(s) if s else None for arm, s in solved.items()},
                    "rows": rows, "tokens_per_solved": cost})
    return {"schema": SCHEMA, "prov": prov, "arms": arms, "attempts_per_task": expected, "settings": out,
            "findings": findings, "ok": not findings}


def inspect(path, budgets=None):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")), budgets=budgets)


def describe(report):
    base, candidate = report["arms"]
    lines = [f"attempts solved within a budget of output tokens: {base} -> {candidate}, difference in points (95% interval)"]
    for s in report["settings"]:
        left_out = f", {len(s['left_out'])} not complete and left out of the curve" if s["left_out"] else ""
        never = f"; {len(s['never_graded'])} never graded" if s["never_graded"] else ""
        lines.append(f"{s['setting']}: {s['rows'][0]['tasks']} tasks graded for both{left_out}{never}")
        for r in s["rows"]:
            ci = f" ({100 * r['ci95'][0]:+.1f} to {100 * r['ci95'][1]:+.1f})" if r["ci95"] else ""
            lines.append(f"  {_limit(r['budget']):>16}  {r['set']:<10} {r['tasks']:>4} tasks  {100 * r['base']:.1f}% -> "
                         f"{100 * r['candidate']:.1f}%  {100 * r['delta']:+.1f}{ci}{'  SIGN FLIP' if r['sign_flip'] else ''}")
        medians = [s["median_solved"][arm] for arm in report["arms"]]
        if None not in medians:
            lines.append(f"  median solved attempt: {medians[0]:,.0f} -> {medians[1]:,.0f} tokens")
        cost = s["tokens_per_solved"]["both-solve"]
        if cost:
            lines.append(f"  tokens per solved attempt on the {cost['tasks']} tasks both solve: {cost['base']:,.0f} -> "
                         f"{cost['candidate']:,.0f} ({cost['ratio']:.2f}x)")
    lines.extend(f"{f['kind']}: {f['setting']}: {f['detail']}" for f in report["findings"])
    return "\n".join(lines)
