"""stage-repeat: the cost of one GPU stage from a run that dispatches it N times (Workbook #300).

Skipping a stage to time it changes the data every later stage sees. Dispatching it five times
keeps the data valid, and the extra time divided by four is the cost of one pass. ANEMLL Forge
uses this for its prefill stage table (the Q4H_*_REP hooks).

    cost = (wall_xN - wall_x1) / (N - 1)

The stage must give the same output when it runs again on its own input, or the repeated run
measures different work. The repeats also find their data in cache, so the cost is a lower
bound for a stage that reads new memory.
"""

import json
import math
import statistics
from pathlib import Path

from .repeatability import T95, _number

SCHEMA = "coreglass/stage-repeat/v1"
DEFAULT_REPEAT = 5
MIN_RUNS = 3


def _samples(row, key, where):
    values = row.get(key)
    if not isinstance(values, list) or len(values) < MIN_RUNS:
        raise ValueError(f"{where}: {key} needs {MIN_RUNS} or more runs")
    return [_number(v, f"{where} {key}[{i}]") for i, v in enumerate(values)]


def analyze(doc, prov="measured"):
    """`coreglass/stage-repeat/v1` from ``{"unit", "repeat", "stages": [{"stage", "x1", "xn"}]}``."""
    if not isinstance(doc, dict) or not isinstance(doc.get("stages"), list) or not doc["stages"]:
        raise ValueError('expected {"unit": "ms", "repeat": 5, "stages": [{"stage": NAME, "x1": [...], "xn": [...]}]}')
    unit = doc.get("unit")
    if not isinstance(unit, str) or not unit:
        raise ValueError('"unit" is missing, for example "ms"')
    rows, findings, names = [], [], set()
    for i, stage in enumerate(doc["stages"]):
        name = stage.get("stage") if isinstance(stage, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError(f"stages[{i}]: no stage name")
        if name in names:
            raise ValueError(f"stage {name!r} appears twice")
        names.add(name)
        repeat = stage.get("repeat", doc.get("repeat", DEFAULT_REPEAT))
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 2:
            raise ValueError(f"stage {name!r}: repeat must be a whole number of 2 or more")
        once, many = _samples(stage, "x1", f"stage {name!r}"), _samples(stage, "xn", f"stage {name!r}")
        base = statistics.fmean(once)
        cost = (statistics.fmean(many) - base) / (repeat - 1)
        error = math.sqrt(statistics.variance(once) / len(once) + statistics.variance(many) / len(many)) / (repeat - 1)
        # the smaller sample sets the degrees of freedom, which never understates the interval
        half = T95[min(min(len(once), len(many)) - 1, len(T95)) - 1] * error
        ci = [cost - half, cost + half]
        verdict = "resolved" if ci[0] > 0 else "negative" if ci[1] < 0 else "below-noise"
        rows.append({"stage": name, "repeat": repeat, "x1_mean": base, "xn_mean": statistics.fmean(many),
                     "cost": cost, "ci95": ci, "share_pct": 100 * cost / base if base else None, "verdict": verdict})
        if verdict == "below-noise":
            findings.append({"kind": "below-noise", "stage": name,
                             "detail": f"{cost:.4g} {unit} is inside the noise ({ci[0]:.4g} to {ci[1]:.4g}); "
                                       "add runs or repeats"})
        elif verdict == "negative":
            findings.append({"kind": "negative", "stage": name,
                             "detail": f"the repeated run is faster ({cost:.4g} {unit} a pass): the repeats were "
                                       "skipped, or the GPU clock differed between the two runs"})
        elif cost > base:
            findings.append({"kind": "larger-than-run", "stage": name,
                             "detail": f"one pass costs {cost:.4g} {unit}, more than the whole run ({base:.4g} {unit}): "
                                       "the repeats do more work than the first pass"})
    total = sum(r["cost"] for r in rows if r["verdict"] == "resolved")
    base = min(r["x1_mean"] for r in rows)
    if total > base:
        findings.append({"kind": "stages-exceed-run", "stage": None,
                         "detail": f"the stages add up to {total:.4g} {unit} of a {base:.4g} {unit} run: they overlap on "
                                   "the GPU, so the costs cannot be added"})
    return {"schema": SCHEMA, "prov": prov, "unit": unit, "formula": "(xn_mean - x1_mean) / (repeat - 1)",
            "stages": rows, "stage_total": total, "not_covered": base - total, "findings": findings,
            "ok": not findings}


def inspect(path):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")))


def describe(report):
    unit = report["unit"]
    width = max(len(r["stage"]) for r in report["stages"])
    lines = [f"{'stage':<{width}}  cost of one pass, {unit} (95% interval)"]
    for r in sorted(report["stages"], key=lambda r: -r["cost"]):
        share = f"  {r['share_pct']:.1f}% of the run" if r["share_pct"] is not None else ""
        lines.append(f"{r['stage']:<{width}}  {r['cost']:.4g} ({r['ci95'][0]:.4g} to {r['ci95'][1]:.4g}){share}  {r['verdict']}")
    lines.append(f"not covered by these stages: {report['not_covered']:.4g} {unit}")
    lines.extend(f"{f['kind']}: {f['stage'] + ': ' if f['stage'] else ''}{f['detail']}" for f in report["findings"])
    return "\n".join(lines)
