"""hard-strata: does a mean score hide a loss on hard reasoning? (Workbook #333)

A compressed model is often reported by one mean over many benchmarks. Most of them are easier than the hard
reasoning ones, so the mean stays high while those collapse. In Nested-MoE (arXiv:2612.37744), the 64-expert
Qwen3.5-35B-A3B keeps 83% of its teacher's mean over nine benchmarks, but 44% on GPQA-Diamond and FrontierScience.

This compares each stratum of benchmarks with the whole set. A stratum's score is the plain mean of its benchmarks, and
retention is the candidate's mean over the base's, as papers report them. The strata come from the input: a stratum
chosen by looking at the candidate's scores proves nothing.

The means, their difference and the retention are worked out on the scores as they are written, in exact fractions.
In binary floating point 20.1 + 22.9 is 42.99999999999999 and not 43, so a stratum that keeps exactly 90% of its base
had a retention of 0.8999999999999999: it was printed as "keeps 90.0%  BELOW FLOOR" under a floor of 90%, with exit 1.
"""

import json
import math
from fractions import Fraction
from pathlib import Path

from .repeatability import Z95, _number

SCHEMA = "coreglass/hard-strata/v1"
ALL = "all"
FLOOR = 0.9
EXPECTED = ('expected {"arms": [BASE, CANDIDATE, ...], "benchmarks": [{"benchmark": NAME, "stratum": NAME, '
            '"scores": {ARM: PERCENT}}]}')


def _name(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: expected a name, got {value!r}")
    return value


def _percent(value, where):
    number = _number(value, where)
    if not 0 <= number <= 100:
        raise ValueError(f"{where}: must be a percentage from 0 to 100, got {value!r}")
    return number


def _parse(doc):
    if not isinstance(doc, dict) or not isinstance(doc.get("benchmarks"), list) or not doc["benchmarks"]:
        raise ValueError(EXPECTED)
    arms = doc.get("arms")
    if not isinstance(arms, list) or len(arms) < 2:
        raise ValueError('"arms" must name the base first and then one or more candidates')
    arms = [_name(arm, "arms") for arm in arms]
    if len(set(arms)) != len(arms):
        raise ValueError('"arms" names an arm twice')
    rows = []
    for i, entry in enumerate(doc["benchmarks"]):
        where = f"benchmarks[{i}]"
        if not isinstance(entry, dict) or not isinstance(entry.get("scores"), dict):
            raise ValueError(f"{where}: {EXPECTED}")
        row = {key: _name(entry.get(key), f"{where} {key}") for key in ("benchmark", "stratum")}
        if row["stratum"] == ALL:
            raise ValueError(f"{where}: the stratum name {ALL!r} is reserved")
        if any(row["benchmark"] == other["benchmark"] for other in rows):
            raise ValueError(f"{where}: benchmark {row['benchmark']!r} is listed twice")
        unknown = sorted(set(entry["scores"]) - set(arms))
        if unknown:
            raise ValueError(f"{where}: arm {unknown[0]!r} is not in \"arms\"")
        row["scores"] = {arm: None if entry["scores"].get(arm) is None else _percent(entry["scores"][arm], f"{where} {arm}")
                         for arm in arms}
        samples, chance = entry.get("samples"), entry.get("chance")
        if samples is not None and (isinstance(samples, bool) or not isinstance(samples, int) or samples < 1):
            raise ValueError(f"{where} samples: expected a whole number of 1 or more")
        row["samples"] = samples
        row["chance"] = None if chance is None else _percent(chance, f"{where} chance")
        rows.append(row)
    if len({row["stratum"] for row in rows}) < 2:
        raise ValueError("every benchmark is in one stratum, so there is nothing to compare; mark the hard ones")
    scores = [score for row in rows for score in row["scores"].values() if score]
    if scores and max(scores) <= 1:
        raise ValueError("no score is above 1: give percentages from 0 to 100, not fractions")
    return arms, rows


def _variance(score, samples):
    """Binomial variance of one score with one success and one failure added, so that 0% is not taken as certain."""
    share = (score / 100 * samples + 1) / (samples + 2)
    return share * (1 - share) / (samples + 2)


def _exact(number):
    """The number as it is written: repr is the shortest decimal that reads back as this float."""
    return Fraction(repr(float(number)))


def _compare(rows, base, arm, floor):
    count = len(rows)
    before, after = (sum(_exact(row["scores"][a]) for row in rows) / count for a in (base, arm))
    delta, retention = float(after - before), after / before if before else None
    ci = None
    if all(row["samples"] for row in rows):
        # The arms answered the same questions, so treating them as independent makes this interval too wide, not too narrow.
        half = 100 * Z95 / count * math.sqrt(sum(_variance(row["scores"][a], row["samples"])
                                                 for row in rows for a in (base, arm)))
        ci = [delta - half, delta + half]
    return {"benchmarks": count, "base": float(before), "candidate": float(after), "delta": delta, "ci95": ci,
            "retention": None if retention is None else float(retention),
            "below_floor": retention is not None and retention < _exact(floor)}


def analyze(doc, floor=None, prov="measured"):
    """`coreglass/hard-strata/v1`: every candidate against the base, on all benchmarks and on each stratum."""
    arms, rows = _parse(doc)
    floor = _number(FLOOR if floor is None else floor, "floor")
    if not 0 < floor <= 1:
        raise ValueError("floor: must be more than 0 and at most 1")
    base, strata = arms[0], list(dict.fromkeys(row["stratum"] for row in rows))
    out, findings = [], []

    def finding(kind, arm, name, detail):
        findings.append({"kind": kind, "arm": arm, "set": name, "detail": detail})

    for row in rows:
        score, chance = row["scores"][base], row["chance"] or 0
        if score is not None and score <= chance:
            finding("no-headroom", base, row["stratum"],
                    f"{base} scores {score:.1f}% on {row['benchmark']}, and guessing gives {chance:.1f}%: this benchmark "
                    "cannot show a loss")
    for arm in arms[1:]:
        lost = [row for row in rows if row["scores"][base] is None or row["scores"][arm] is None]
        for row in lost:
            finding("not-scored", arm, row["stratum"],
                    f"{row['benchmark']} has no score for {arm if row['scores'][arm] is None else base} and is in no "
                    "comparison; a benchmark that is left out can hide a loss")
        scored = [row for row in rows if row not in lost]
        sets = {ALL: scored, **{name: [row for row in scored if row["stratum"] == name] for name in strata}}
        results = {name: _compare(members, base, arm, floor) for name, members in sets.items() if members}
        whole = results.get(ALL)
        for name, r in results.items():
            out.append({"arm": arm, "set": name, **r})
            unsure = ""
            if r["ci95"] and r["ci95"][1] >= 0:
                unsure = f"; the 95% interval ({r['ci95'][0]:+.1f} to {r['ci95'][1]:+.1f} points) includes no loss"
            if r["below_floor"] and name != ALL and not whole["below_floor"]:
                finding("hidden-loss", arm, name,
                        f"{arm} keeps {100 * whole['retention']:.1f}% of {base} over all benchmarks but "
                        f"{100 * r['retention']:.1f}% on {name}, below the floor of {100 * floor:g}%{unsure}")
            elif r["below_floor"]:
                finding("loss", arm, name, f"{arm} keeps {100 * r['retention']:.1f}% of {base} on "
                        f"{'all benchmarks' if name == ALL else name}, below the floor of {100 * floor:g}%{unsure}")
            elif name != ALL and r["delta"] < 0 < whole["delta"]:
                finding("reversed", arm, name, f"{arm} leads {base} by {whole['delta']:.1f} points over all benchmarks but "
                        f"trails it by {-r['delta']:.1f} on {name}{unsure}")
        for row in scored:
            if row["chance"] is not None and row["scores"][arm] <= row["chance"] < row["scores"][base]:
                finding("at-chance", arm, row["stratum"],
                        f"{arm} scores {row['scores'][arm]:.1f}% on {row['benchmark']}, no better than guessing "
                        f"({row['chance']:.1f}%). Below it, look for answers that are missing or cut off")
    return {"schema": SCHEMA, "prov": prov, "base": base, "candidates": arms[1:], "floor": floor, "strata": strata,
            "rows": out, "findings": findings, "ok": not findings}


def inspect(path, floor=None):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")), floor=floor)


def describe(report):
    width = max(len(name) for name in (ALL, *report["strata"]))
    lines = [f"mean score in percent against {report['base']}; floor {100 * report['floor']:g}% of it"]
    for arm in report["candidates"]:
        lines.append(f"{arm}:")
        for r in (r for r in report["rows"] if r["arm"] == arm):
            kept = "retention unknown (base is 0)" if r["retention"] is None else f"keeps {100 * r['retention']:5.1f}%"
            ci = f"  95% {r['ci95'][0]:+.1f} to {r['ci95'][1]:+.1f}" if r["ci95"] else ""
            lines.append(f"  {r['set']:<{width}}  {r['benchmarks']:>3} benchmarks  {r['base']:5.1f} -> "
                         f"{r['candidate']:5.1f}  ({r['delta']:+.1f}{ci})  {kept}{'  BELOW FLOOR' if r['below_floor'] else ''}")
    lines += [f"{f['kind']}: {f['detail']}" for f in report["findings"]]
    return "\n".join(lines)
