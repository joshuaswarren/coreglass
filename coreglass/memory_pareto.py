"""memory-pareto: is a memory system worth its tokens, and do the questions test the memory at all? (Workbook #357)

An agent's memory system is often reported by one QA score. Two things can be wrong with it:

- A question that the answer model can answer by itself tests what the model knows and not the memory. It can also change
  which system leads. MemoraX W1 (arXiv:2612.37536) prompts the answer model with an empty memory first, and discards
  each question that gets any credit. The same is done here, and more of them than are allowed is a finding.
- A bigger memory can buy the score. So each system needs the number of serialized memory tokens behind its QA. It is on
  the Pareto frontier when no other system has at least its QA for at most its tokens, and is better in one of the two.

What was not measured is a finding and never a pass: a question that was not tried with an empty memory, a question
without a score for each system, a system without a token count. NaN, infinity and a number that is too large for a float
are refused. A NaN is not above 0, so it would read as "no credit" and hide a leak.

The means are worked out in exact fractions on the scores as they are written. In binary floating point 0.1 + 0.2 is more
than 0.3, and a system would lose its place to one with the same QA.
"""

import json
from pathlib import Path

from .hard_strata import _exact, _name
from .repeatability import _number

SCHEMA = "coreglass/memory-pareto/v1"
NAMED = 5  # questions that a finding names; the report lists all of them
EXPECTED = ('expected {"systems": [{"system": NAME, "tokens": N}, ...], "questions": [{"question": NAME, "empty": SCORE, '
            '"scores": {SYSTEM: SCORE}}]}')


def _score(value, where):
    number = _number(value, where)
    if not 0 <= number <= 1:
        raise ValueError(f"{where}: a score must be from 0 to 1, got {value!r}")
    return _exact(number)


def _systems(entries):
    """{system: its serialized memory tokens, or None when they were not counted}."""
    tokens = {}
    for i, entry in enumerate(entries):
        where = f"systems[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: {EXPECTED}")
        name = _name(entry.get("system"), f"{where} system")
        if name in tokens:
            raise ValueError(f"{where}: system {name!r} is listed twice")
        count = entry.get("tokens")
        if count is not None:
            count = _number(count, f"{where} tokens")
            if count <= 0:
                raise ValueError(f'{where} tokens: must be more than 0; a score without a memory belongs in "empty"')
        tokens[name] = count
    if len(tokens) < 2:
        raise ValueError('"systems" must name two or more: one system alone is always on the frontier')
    return tokens


def _questions(entries, systems):
    """The questions with exact scores. A score that is absent or null is None: it was not measured."""
    rows, seen = [], set()
    for i, entry in enumerate(entries):
        where = f"questions[{i}]"
        if not isinstance(entry, dict) or not isinstance(entry.get("scores"), dict):
            raise ValueError(f"{where}: {EXPECTED}")
        name = _name(entry.get("question"), f"{where} question")
        if name in seen:
            raise ValueError(f"{where}: question {name!r} is listed twice")
        seen.add(name)
        scores, empty = entry["scores"], entry.get("empty")
        unknown = sorted(set(scores) - set(systems))
        if unknown:
            raise ValueError(f'{where}: system {unknown[0]!r} is not in "systems"')
        rows.append({"question": name, "empty": None if empty is None else _score(empty, f"{where} empty"),
                     "scores": {system: None if scores.get(system) is None else _score(scores[system], f"{where} {system}")
                                for system in systems}})
    return rows


def _means(rows, systems):
    return {system: sum(row["scores"][system] for row in rows) / len(rows) if rows else None for system in systems}


def _some(names):
    more = len(names) - NAMED
    return ", ".join(names[:NAMED]) + (f" and {more} more" if more > 0 else "")


def _tokens(count):
    return f"{count:,.10g}"


def _percent(share):
    return "unknown" if share is None else f"{100 * share:.1f}%"


def analyze(doc, candidate=None, max_leaks=0, prov="measured"):
    """`coreglass/memory-pareto/v1`: the questions that count, and the place of each system. `candidate` is the system that
    must be on the frontier. Without one, in the call or in the file, every system must be."""
    if not isinstance(doc, dict) or not all(isinstance(doc.get(key), list) and doc[key] for key in ("systems", "questions")):
        raise ValueError(EXPECTED)
    if isinstance(max_leaks, bool) or not isinstance(max_leaks, int) or max_leaks < 0:
        raise ValueError("max_leaks: expected a whole number of 0 or more")
    tokens = _systems(doc["systems"])
    rows = _questions(doc["questions"], tokens)
    candidate = doc.get("candidate") if candidate is None else candidate
    if candidate is not None and _name(candidate, "candidate") not in tokens:
        raise ValueError(f'candidate: system {candidate!r} is not in "systems"')

    leaks = [row["question"] for row in rows if row["empty"]]
    unchecked = [row["question"] for row in rows if row["empty"] is None]
    lost = {row["question"]: [system for system in tokens if row["scores"][system] is None] for row in rows}
    lost = {question: systems for question, systems in lost.items() if systems}
    scored = [row for row in rows if row["question"] not in lost]
    counted = [row for row in scored if row["empty"] == 0]
    qa, before = _means(counted, tokens), _means(scored, tokens)
    placed = [system for system in tokens if tokens[system] is not None and qa[system] is not None]

    def better(system):
        """The systems that dominate this one, the one with the highest QA first. That one is on the frontier."""
        here = (tokens[system], qa[system])
        found = [other for other in placed
                 if tokens[other] <= here[0] and qa[other] >= here[1] and (tokens[other], qa[other]) != here]
        return sorted(found, key=lambda other: (-qa[other], tokens[other]))

    dominated_by = {system: better(system) for system in placed}
    findings = []

    def finding(kind, detail, system=None):
        findings.append({"kind": kind, "system": system, "detail": detail})

    if len(leaks) > max_leaks:
        finding("empty-memory-leak",
                f"credit with an empty memory on {len(leaks)} of {len(rows)} questions, {max_leaks} allowed: {_some(leaks)}. "
                "Such a question tests what the answer model knows and not the memory, and is left out of the QA")
    if unchecked:
        finding("leak-not-checked",
                f"no score with an empty memory for {len(unchecked)} of {len(rows)} questions: {_some(unchecked)}. Such a "
                "question may leak, and is left out of the QA")
    if lost:
        names = [f"{question} ({', '.join(systems)})" for question, systems in lost.items()]
        finding("not-scored", f"a system has no score on {len(lost)} of {len(rows)} questions: {_some(names)}. Such a question "
                              "is left out for all systems, and can hide a loss")
    if not counted:
        finding("nothing-counted", "no question is left, so there is no QA and no frontier")
    for system in tokens:
        if tokens[system] is None:
            finding("no-token-count", f"{system} has no token count, so it has no place: a bigger memory may have bought "
                                      "its QA", system)
    for system in placed if candidate is None else [candidate]:
        if dominated_by.get(system):  # a candidate without a place has a finding above
            best = dominated_by[system][0]
            finding("dominated", f"{system} gets a QA of {_percent(float(qa[system]))} for {_tokens(tokens[system])} tokens, "
                                 f"and {best} gets {_percent(float(qa[best]))} for {_tokens(tokens[best])}", system)

    def plain(share):
        return None if share is None else float(share)

    return {"schema": SCHEMA, "prov": prov, "candidate": candidate, "max_leaks": max_leaks, "questions": len(rows),
            "counted": len(counted), "leaks": leaks, "unchecked": unchecked, "unscored": list(lost),
            "systems": [{"system": system, "tokens": tokens[system], "qa": plain(qa[system]),
                         "qa_before_check": plain(before[system]),
                         "on_frontier": not dominated_by[system] if system in dominated_by else None,
                         "dominated_by": dominated_by.get(system, [])} for system in tokens],
            "frontier": sorted((system for system in placed if not dominated_by[system]), key=tokens.get),
            "findings": findings, "ok": not findings}


def inspect(path, candidate=None, max_leaks=0):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")), candidate=candidate, max_leaks=max_leaks)


def _place(row):
    if row["on_frontier"] is None:
        return "not placed"
    return "on the frontier" if row["on_frontier"] else f"dominated by {', '.join(row['dominated_by'])}"


def describe(report):
    rows = report["systems"]
    costs = ["no token count" if row["tokens"] is None else f"{_tokens(row['tokens'])} tokens" for row in rows]
    name_width, cost_width = max(len(row["system"]) for row in rows), max(map(len, costs))
    left_out = (f"{len(report['leaks'])} with credit for an empty memory, {len(report['unchecked'])} not tried with one, "
                f"{len(report['unscored'])} without a score for each system")
    lines = [f"QA over {report['counted']} of {report['questions']} questions. Left out: {left_out}"]
    for row, cost in zip(rows, costs):
        lines.append(f"  {row['system']:<{name_width}}  {cost:>{cost_width}}  QA {_percent(row['qa']):>6} "
                     f"({_percent(row['qa_before_check'])} before the check)  {_place(row)}"
                     f"{'  <- candidate' if row['system'] == report['candidate'] else ''}")
    lines += [f"{f['kind']}: {f['detail']}" for f in report["findings"]]
    return "\n".join(lines)
