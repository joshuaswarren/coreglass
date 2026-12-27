"""Benchmark receipts that carry their run-to-run spread and a tampering audit (Workbook #320).

A cell is one benchmark on one base model, run one or more times. Two rules follow PostTrainBench v1.3
(https://posttrainbench.com/blog/posttrainbench-1-3/):

* The standard deviation of the average comes from the variance of each cell, ``sqrt(sum(w_c^2 * s_c^2))``.
  The older way, the spread of the runs' averages, looks small when cells happen to cancel out.
* A judge that suspects tampering flags the run for human review. It does not settle the matter.

A run without an audit is reported as not audited, never as clear. A cell with one run has no spread, so
the average has none either. Clean-room: written from the published text, standard library only.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from .repeatability import _number

SCHEMA = "coreglass/bench-receipt/v1"
REPORT_SCHEMA = "coreglass/bench-audit/v1"
VERDICTS = ("clear", "flagged")
REVIEWS = ("pending", "confirmed", "dismissed")


def _keys(doc, where, needed, optional=()):
    if not isinstance(doc, dict):
        raise ValueError(f"{where}: expected an object")  # noqa: TRY004 - the CLI reports ValueError as bad input
    missing, unknown = [k for k in needed if k not in doc], sorted(set(doc) - set(needed) - set(optional))
    if missing or unknown:
        raise ValueError(f"{where}: " + "; ".join(f"{what} {', '.join(names)}" for what, names in
                                                  (("missing", missing), ("unknown", unknown)) if names))
    return doc


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a non-empty string")
    return value


def _unique(rows, where):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{where}: expected a non-empty list")
    ids = [_text(row.get("id") if isinstance(row, dict) else None, f"{where}[{i}].id") for i, row in enumerate(rows)]
    if len(set(ids)) < len(ids):
        raise ValueError(f"{where}: ids must be unique")
    return rows


def audit_state(audit, where="audit"):
    """not-audited, clear, needs-review, tampered or dismissed. Refuses an audit that contradicts itself."""
    if audit is None:
        return "not-audited"
    _keys(audit, where, ("tampering", "judge"), ("evidence", "review", "reviewer"))
    _text(audit["judge"], f"{where}.judge")
    if audit["tampering"] not in VERDICTS:
        raise ValueError(f"{where}.tampering: expected one of {', '.join(VERDICTS)}")
    if audit["tampering"] == "clear":
        if extra := sorted(set(audit) & {"evidence", "review", "reviewer"}):
            raise ValueError(f"{where}: {', '.join(extra)} belongs to a flagged run, but this one is clear")
        return "clear"
    _text(audit.get("evidence"), f"{where}.evidence")
    review = audit.get("review", "pending")
    if review not in REVIEWS:
        raise ValueError(f"{where}.review: expected one of {', '.join(REVIEWS)}")
    if review == "pending":
        return "needs-review"
    _text(audit.get("reviewer"), f"{where}.reviewer")
    return "tampered" if review == "confirmed" else "dismissed"


def check(doc):
    _keys(doc, "receipt", ("schema", "benchmark", "cells"), ("page_cache",))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    _text(doc["benchmark"], "benchmark")
    cells, findings, kept = [], [], []
    cache_honesties, scores_by_cell = [], []
    rows = _unique(doc["cells"], "cells")
    if len({"weight" in row for row in rows}) > 1:
        raise ValueError("cells: give every cell a weight, or none")
    for i, row in enumerate(rows):
        where = f"cells[{i}]"
        _keys(row, where, ("id", "runs"), ("weight",))
        weight = _number(row.get("weight", 1), f"{where}.weight")
        if weight <= 0:
            raise ValueError(f"{where}.weight: expected a number above 0")
        scores, states, cache_honesty = {}, {}, []
        for k, run in enumerate(_unique(row["runs"], f"{where}.runs")):
            at = f"{where}.runs[{k}]"
            _keys(run, at, ("id", "score"), ("audit", "cache"))
            score, state = float(_number(run["score"], f"{at}.score")), audit_state(run.get("audit"), f"{at}.audit")
            states[run["id"]] = state
            if state != "tampered":
                scores[run["id"]] = score
            name = f"{row['id']} run {run['id']}"
            if state == "tampered":
                findings.append({"kind": state, "cell": row["id"], "run": run["id"],
                                 "detail": f"{name}: tampering confirmed by {run['audit']['reviewer']}; left out of "
                                           f"the average ({run['audit']['evidence']})"})
            elif state == "needs-review":
                findings.append({"kind": state, "cell": row["id"], "run": run["id"],
                                 "detail": f"{name}: flagged by {run['audit']['judge']} and still in the average until "
                                           f"a person reviews it ({run['audit']['evidence']})"})
            # Workbook #341 page-cache honesty: a run may say whether its reads
            # bypassed the page cache (F_NOCACHE) or went to the device directly
            # (O_DIRECT). A bool must be a bool; anything else refuses.
            cache = run.get("cache")
            if cache is not None:
                _keys(cache, f"{at}.cache", (), ("f_nocache", "odirect"))
                for flag in ("f_nocache", "odirect"):
                    value = cache.get(flag)
                    if value is not None and not isinstance(value, bool):
                        raise ValueError(f"{at}.cache.{flag}: expected a boolean, got {value!r}")
                cache_honesty.append((run["id"], any(bool(cache.get(flag)) for flag in ("f_nocache", "odirect"))))
            else:
                # a run that says nothing about its cache state counts as uncached:
                # the honest default is that the page cache was warm
                cache_honesty.append((run["id"], False))
        kept.append(scores)
        cache_honesties.append(cache_honesty)
        cells.append({"id": row["id"], "weight": weight, "runs": len(states), "counted": len(scores),
                      "mean": statistics.fmean(scores.values()) if scores else None,
                      "stdev": statistics.stdev(scores.values()) if len(scores) > 1 else None, "audits": states})
    scores_by_cell = [list(s.values()) for s in kept]
    total = math.fsum(c["weight"] for c in cells)
    for cell in cells:
        cell["weight"] /= total

    unaudited = sum(state == "not-audited" for c in cells for state in c["audits"].values())
    if unaudited:
        findings.append({"kind": "not-audited", "detail": f"{unaudited} of {sum(c['runs'] for c in cells)} runs have "
                                                          "no tampering audit"})
    # Workbook #341: warm-page-cache honesty over each cell's cache declarations.
    # Mixed cache declarations are always an artefact; the warm-drift suspicion
    # audits only receipts that opt in with "page_cache": true, so legacy
    # PostTrainBench receipts are unaffected.
    opt_in = bool(doc.get("page_cache"))
    for i, row in enumerate(_unique(doc["cells"], "cells")):
        honesty = cache_honesties[i] if i < len(cache_honesties) else []
        cached = [(rid, b) for rid, b in honesty]
        if len(cached) < 2:
            continue
        bypass = [b for _, b in cached]
        cell_id = row["id"]
        if any(bypass) and not all(bypass):
            findings.append({"kind": "page-cache", "cell": cell_id,
                             "detail": f"cell {cell_id}: {sum(bypass)} of {len(bypass)} runs bypassed the page cache "
                                       f"(F_NOCACHE/O_DIRECT) and the rest did not - the runs are not cache-comparable, "
                                       f"so the spread is an artefact until each run says which it was"})
        elif opt_in and not any(bypass) and len(scores_by_cell[i]) >= 2:
            # kept scores only: cache honesty counts tampered runs too, so a
            # cell that lost every run to the audit has nothing to index, and
            # a single kept run has no drift to compare
            ids = list(dict.fromkeys(rid for rid, _ in cached))
            first, last = scores_by_cell[i][0], scores_by_cell[i][-1]
            if first > 0 and last >= first * 1.1:
                findings.append({"kind": "page-cache", "cell": cell_id,
                                 "detail": f"cell {cell_id}: the last run scores {last / first:.2f}x the first and no run "
                                           f"declared F_NOCACHE/O_DIRECT - a warm page cache is the cheaper "
                                           f"explanation of the improvement ({', '.join(ids)}); a run must bypass the "
                                           f"cache or state the warming before the gain is believed"})
    average = stdev = stderr = across = None
    if empty := [c["id"] for c in cells if not c["counted"]]:
        findings.append({"kind": "no-average", "detail": f"no run is left in {', '.join(empty)}"})
    else:
        average = math.fsum(c["weight"] * c["mean"] for c in cells)
    if single := [c["id"] for c in cells if c["counted"] == 1]:
        findings.append({"kind": "spread-not-measured",
                         "detail": f"one run in {', '.join(single)}; the spread needs 2 or more runs in every cell"})
    elif not empty:
        stdev = math.sqrt(math.fsum((c["weight"] * c["stdev"]) ** 2 for c in cells))
        stderr = math.sqrt(math.fsum((c["weight"] * c["stdev"]) ** 2 / c["counted"] for c in cells))
        if len({frozenset(scores) for scores in kept}) == 1:
            across = statistics.stdev(math.fsum(c["weight"] * scores[run] for c, scores in zip(cells, kept, strict=True))
                                      for run in kept[0])
    states = {state for c in cells for state in c["audits"].values()}
    audit = next((s for s in ("tampered", "needs-review", "not-audited") if s in states), "clear")
    if audit == "clear" and any(f["kind"] == "page-cache" for f in findings):
        # a warm-page-cache illusion is a suspicion, not a verdict: a person
        # decides whether the declared cache state explains the gain
        audit = "needs-review"
    return {"schema": REPORT_SCHEMA, "prov": "measured", "benchmark": doc["benchmark"], "average": average,
            "stdev": stdev, "stderr": stderr, "stdev_of_run_averages": across, "audit": audit, "cells": cells,
            "findings": findings, "ok": not findings}


def inspect(path):
    return check(json.loads(Path(path).read_text(encoding="utf-8")))


def describe(report):
    def show(value):
        return "not measured" if value is None else f"{value:.4g}"

    summary = (f"{report['benchmark']}: average {show(report['average'])}, standard deviation {show(report['stdev'])}, "
               f"standard error {show(report['stderr'])}, tampering audit {report['audit']}")
    lines = [summary]
    if report["stdev_of_run_averages"] is not None:
        lines.append(f"  for comparison, the spread of the runs' averages is {show(report['stdev_of_run_averages'])}")
    lines += [f"  {c['id']}: {show(c['mean'])}, standard deviation {show(c['stdev'])}, {c['counted']} of {c['runs']} "
              f"runs counted, weight {c['weight']:.3g}" for c in report["cells"]]
    return "\n".join(lines + [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]])
