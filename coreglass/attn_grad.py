"""attn-grad: does the attention backward pass hold a full score matrix, and does a batch slice get the
gradient its copy gets? (Workbook #335)

Two faults of an attention backward pass that a forward test does not show.

A fused backward pass works through the scores a tile at a time. One that falls back to the unfused graph holds
every score at once, batch x heads x queries x keys values, and usually several arrays of that size. The receipt
gives the peak memory of one forward and backward call at a short length and at a long one, and the gate compares
them:

* the ``excess`` is the long peak less the short peak times the ratio r of the lengths. Memory that grows as the
  lengths do, or slower, has none. Fixed overhead only lowers it. Each score matrix held raises it by
  S x (1 - 1/r), S being one score matrix at the long length.
* an excess of half that much is the finding, and the excess over that much is the least number of score
  matrices the pass holds.
* a sweep is refused when the short run already holds enough to hide one score matrix under that limit: the
  lengths are too short to tell.

A batch slice is a view that starts partway into its buffer. An engine that applies the offset of the view twice
reads the rows of another batch, or reads past the buffer. The receipt gives each gradient twice, for the view
and for a copy of the same values that starts its own buffer, and the gate:

* compares them value by value. They must be the same numbers unless a tolerance is given, and the tolerance is a
  fraction of the largest gradient of the copy.
* names the other slice whose copy has the gradient the view got, when there is one.
* refuses a receipt in which no view starts past the first element of its buffer.

A second run of a copy (``again``) is the control: when two runs of the copy differ, a difference in the view
says nothing about slicing. Standard library only.
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

from .bench_receipt import _keys, _text, _unique
from .repeatability import _number

SCHEMA = "coreglass/attn-grad/v1"
REPORT_SCHEMA = "coreglass/attn-grad-report/v1"
RUN = ("q_len", "k_len", "peak_bytes")


def _size(count):
    power = min(3, int(math.log(max(abs(count), 1), 1024)))
    return f"{count / 1024 ** power:,.{1 if power else 0}f} {('bytes', 'KiB', 'MiB', 'GiB')[power]}"


def _whole(value, where, least=1):
    if type(value) is not int or not least <= value < 2 ** 63:
        raise ValueError(f"{where}: expected a whole number of {least} or more, below 2**63")
    return value


def sweep(row, where):
    """What the growth of the peak from the short run to the long run holds.

    The verdict is ``linear``, ``score-matrix`` or ``too-short``. ``matrices`` is the least number of score
    matrices a pass with that excess holds.
    """
    _keys(row, where, ("id", "batch", "heads", "itemsize", "short", "long"))
    cell = math.prod(_whole(row[key], f"{where}.{key}") for key in ("batch", "heads", "itemsize"))
    for end in ("short", "long"):
        _keys(row[end], f"{where}.{end}", RUN)
        for key in RUN:
            _whole(row[end][key], f"{where}.{end}.{key}")
    short, long = row["short"], row["long"]
    if long["q_len"] <= short["q_len"] or long["q_len"] * short["k_len"] != short["q_len"] * long["k_len"]:
        raise ValueError(f"{where}: the long run must have more queries than the short run, and keys that grew by "
                         "the same ratio")
    # Keep byte comparisons exact; a rounded ratio of 1 erases the contribution
    # of a score matrix when distinct lengths are close.
    ratio = Fraction(long["q_len"], short["q_len"])
    score = cell * long["q_len"] * long["k_len"]
    per_matrix = score * (1 - 1 / ratio)
    excess = long["peak_bytes"] - short["peak_bytes"] * ratio
    verdict = ("score-matrix" if excess >= per_matrix / 2
               else "too-short" if short["peak_bytes"] * (ratio - 1) > per_matrix / 2 else "linear")
    return {"id": row["id"], "short": short, "long": long, "ratio": float(ratio), "score_bytes": score,
            "excess_bytes": float(excess), "matrices": float(excess / per_matrix), "verdict": verdict}


def _lengths(run):
    return f"{run['q_len']}x{run['k_len']}"


def _values(grad, key, where):
    values = grad[key]
    if not isinstance(values, list) or not values or any(
            type(x) not in (int, float) or type(x) is int and abs(x) > sys.float_info.max for x in values):
        raise ValueError(f"{where}.{key}: expected a non-empty list of numbers that a float can hold")
    if len(values) != len(grad["copy"]):
        raise ValueError(f"{where}.{key}: expected one value for each value of the copy")
    return values


def differ(ref, got, tol):
    """(first value of `got` outside the tolerance or None, values outside, largest finite difference).

    The tolerance is a fraction of the largest finite value of `ref`. A difference that is not finite is outside
    any tolerance.
    """
    limit = tol * max((abs(x) for x in ref if math.isfinite(x)), default=0.0)
    first, outside, worst = None, 0, 0.0
    for i, (a, b) in enumerate(zip(ref, got, strict=True)):
        change = abs(b - a)
        if math.isfinite(change):
            worst = max(worst, change)
            if change <= limit:
                continue
        outside += 1
        first = i if first is None else first
    return first, outside, worst


def check(doc, *, tol=None):
    _keys(doc, "receipt", ("schema", "engine", "sweeps", "slices"), ("tolerance",))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    _text(doc["engine"], "engine")
    if tol is None:
        tol = doc.get("tolerance", 0)
    if _number(tol, "tolerance") < 0:
        raise ValueError("tolerance: expected 0 or more")
    findings = []
    sweeps = [sweep(row, f"sweeps[{i}]") for i, row in enumerate(_unique(doc["sweeps"], "sweeps"))]
    for s in sweeps:
        if s["verdict"] == "score-matrix":
            findings.append({"kind": "score-matrix", "sweep": s["id"],
                             "detail": f"{s['id']}: from {_lengths(s['short'])} to {_lengths(s['long'])} the peak "
                                       f"grows {_size(s['excess_bytes'])} more than the lengths do, and one score "
                                       f"matrix at the long length is {_size(s['score_bytes'])}: the backward pass "
                                       f"holds at least {s['matrices']:.1f} of them"})
        elif s["verdict"] == "too-short":
            findings.append({"kind": "too-short", "sweep": s["id"],
                             "detail": f"{s['id']}: the short run holds {_size(s['short']['peak_bytes'])} and one "
                                       f"score matrix at the long length is {_size(s['score_bytes'])}: overhead of "
                                       "that size can hide a score matrix. Measure a longer length"})
    copies, unstable, repeats = {}, {}, 0
    for i, row in enumerate(_unique(doc["slices"], "slices")):
        where = f"slices[{i}]"
        _keys(row, where, ("id", "offset", "grads"))
        _whole(row["offset"], f"{where}.offset", 0)
        if not isinstance(row["grads"], dict) or not row["grads"]:
            raise ValueError(f"{where}.grads: expected one gradient or more, each under the name of its input")
        for name, grad in row["grads"].items():
            _keys(grad, f"{where}.grads.{name}", ("copy", "view"), ("again",))
            for key in grad:
                _values(grad, key, f"{where}.grads.{name}")
            key = row["id"], name
            copies[key] = grad["copy"]
            if "again" in grad:
                repeats += 1
                first, *_ = differ(grad["copy"], grad["again"], tol)
                if first is not None:
                    unstable[key] = first
    slices = []
    for row in doc["slices"]:
        grads = {}
        for name, grad in row["grads"].items():
            label = f"{row['id']}.{name}"
            control = unstable.get((row["id"], name))
            if control is not None:
                findings.append({"kind": "copy-unstable", "slice": row["id"], "grad": name,
                                 "detail": f"{label}: two runs of the copy differ at value {control}; a "
                                           "difference in the view says nothing about slicing"})
            first, outside, worst = differ(grad["copy"], grad["view"], tol)
            equals = None
            if first is not None and control is None:
                equals = next((other for (other, wrt), copy in copies.items()
                               if other != row["id"] and wrt == name and (other, wrt) not in unstable
                               and len(copy) == len(grad["view"]) and differ(copy, grad["view"], tol)[0] is None), None)
                findings.append({"kind": "slice-mismatch", "slice": row["id"], "grad": name,
                                 "detail": f"{label}: the view at offset {row['offset']} differs from its copy in "
                                           f"{outside} of {len(grad['copy'])} values, first at value {first}, by up "
                                           f"to {worst:.3g}"
                                           + (f"; it is the gradient of the copy of {equals}" if equals else "")})
            grads[name] = {"values": len(grad["copy"]), "outside": outside, "first": first,
                           "max_abs_change": worst, "equals": equals}
            if control is not None:
                grads[name]["copy_unstable"] = True
        slices.append({"id": row["id"], "offset": row["offset"], "grads": grads})
    if not any(s["offset"] for s in slices):
        findings.append({"kind": "no-offset", "detail": "every view starts at the first element of its buffer: a "
                                                        "fault in the offset of a view cannot show"})
    return {"schema": REPORT_SCHEMA, "prov": "measured", "engine": doc["engine"], "tolerance": tol,
            "sweeps": sweeps, "slices": slices, "copy_repeats": repeats, "findings": findings, "ok": not findings}


def inspect(path, *, tol=None):
    return check(json.loads(Path(path).read_text(encoding="utf-8")), tol=tol)


def describe(report):
    sweeps, slices = report["sweeps"], report["slices"]
    grads = [g for s in slices for g in s["grads"].values()]
    lines = [(f"{report['engine']}: {sum(s['verdict'] == 'linear' for s in sweeps)} of {len(sweeps)} length sweeps "
              "show a backward pass that holds no score matrix")]
    lines += [f"  {s['id']}: {_lengths(s['short'])} to {_lengths(s['long'])}, peak {_size(s['short']['peak_bytes'])} "
              f"to {_size(s['long']['peak_bytes'])}, "
              + (f"{_size(s['excess_bytes'])} more than the lengths grow" if s["excess_bytes"] > 0
                 else "no more than the lengths grow")
              + f"; one score matrix at the long length is {_size(s['score_bytes'])}" for s in sweeps]
    gate = "the same numbers" if not report["tolerance"] else f"within {report['tolerance']:g} of its largest"
    lines.append(f"  {sum(not g['outside'] for g in grads)} of {len(grads)} gradients of a batch slice match the "
                 f"copy's ({gate}), at offsets {', '.join(map(str, sorted({s['offset'] for s in slices})))}")
    if not report["copy_repeats"]:
        lines.append("  no second run of a copy: whether the engine repeats itself is not shown")
    return "\n".join(lines + [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]])
