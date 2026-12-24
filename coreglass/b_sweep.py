"""b-sweep: does a matmul give a row the same number at every batch size, and which summation order gave another
one? (Workbook #334)

One output of a matmul is a sum of K products. Floating-point addition depends on the order, so an engine that adds
the K products in another order at another batch size (a one-row kernel at B=1, tiles or lanes above it) gives the same
row another number. Ordinary weights hide this in the last bit. Terms that cancel show it: 2^24 + 1 - 2^24 is 0 in fp32
from first to last, and 1 when the two large terms meet first.

The receipt gives the K terms of one output, and that output in every row of a batch whose rows all hold the same
input, for each batch size. The gate:

* compares every row at every batch size with the run at B=1. They must be the same number.
* adds the terms in the orders that kernels use, in the arithmetic of the case, and names the orders that give the
  number of B=1 and those that give the number that differs.
* refuses a case whose terms give one sum in every order, because it cannot show a change of order.

A second run at B=1 is the control: when the two differ, a difference at another batch size says nothing about the
batch. `probe` makes terms that cancel. Standard library only.
"""

from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path

from .bench_receipt import _keys, _text, _unique
from .repeatability import _number

SCHEMA = "coreglass/b-sweep/v1"
REPORT_SCHEMA = "coreglass/b-sweep-report/v1"
DTYPES = {"fp32": "<f", "fp16": "<e"}
WIDTHS = (2, 4, 8, 16, 32, 64)
K_MAX = 1 << 16


def _cast(value, fmt):
    """`value` rounded to the format. A sum of two fp32 or fp16 numbers that went through a double is rounded right:
    a double has more than twice their precision."""
    try:
        return struct.unpack(fmt, struct.pack(fmt, value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _chain(terms, fmt):
    total = terms[0]
    for term in terms[1:]:
        total = _cast(total + term, fmt)
    return total


def _pairs(terms, fmt):
    while len(terms) > 1:
        terms = [_chain(terms[i:i + 2], fmt) for i in range(0, len(terms), 2)]
    return terms[0]


def order_sums(terms, dtype):
    """{order: the sum of the terms in that order}, each addition rounded to `dtype`."""
    fmt = DTYPES[dtype]
    sums = {"first to last": _chain(terms, fmt), "last to first": _chain(terms[::-1], fmt), "in pairs": _pairs(terms, fmt)}
    for n in (n for n in WIDTHS if n < len(terms)):
        lanes = [_chain(terms[i::n], fmt) for i in range(n)]
        sums[f"{n} lanes"] = _chain(lanes, fmt)
        if n > 2:
            sums[f"{n} lanes in pairs"] = _pairs(lanes, fmt)
        sums[f"blocks of {n}"] = _chain([_chain(terms[i:i + n], fmt) for i in range(0, len(terms), n)], fmt)
    return sums


def probe(k, dtype="fp32"):
    """A receipt without runs. Its terms cancel, and no other order gives the sum from first to last."""
    if not 8 <= k <= K_MAX:
        raise ValueError(f"--probe: expected 8 to {K_MAX} terms, got {k}")
    rng = random.Random(k)
    low, high = {"fp32": (20, 28), "fp16": (6, 8)}[dtype]
    for _ in range(64):
        large = [2.0 ** rng.randint(low, high) for _ in range(k // 4)]
        small = [rng.choice((-1, 1)) * rng.randint(1, 15) / (1 if dtype == "fp32" else 16) for _ in range(k - 2 * len(large))]
        terms = large + [-x for x in large] + small
        rng.shuffle(terms)
        sums = order_sums(terms, dtype)
        first = sums.pop("first to last")
        if math.isfinite(first) and all(math.isfinite(s) and s != first for s in sums.values()):
            return {"schema": SCHEMA, "engine": "", "cases": [{"id": f"k{k}-{dtype}", "dtype": dtype, "terms": terms, "runs": []}]}
    raise ValueError(f"--probe: found no {k} terms in {dtype} whose sum shows every order; try another K")


def _terms(case, where):
    terms, dtype = case["terms"], case.get("dtype", "fp32")
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ValueError(f"{where}.dtype: expected one of {', '.join(DTYPES)}")
    if not isinstance(terms, list) or not 3 <= len(terms) <= K_MAX:
        raise ValueError(f"{where}.terms: expected a list of 3 to {K_MAX} numbers")
    terms = [_number(t, f"{where}.terms[{i}]") for i, t in enumerate(terms)]
    for i, term in enumerate(terms):
        if _cast(term, DTYPES[dtype]) != term:
            raise ValueError(f"{where}.terms[{i}]: {term!r} is not an {dtype} number, so the engine did not add it")
    return terms, dtype


def _runs(case, where):
    """[(batch size, one output for each row)] in the order of the receipt."""
    if not isinstance(case["runs"], list) or not case["runs"]:
        raise ValueError(f"{where}.runs: expected a non-empty list")
    runs = []
    for i, run in enumerate(case["runs"]):
        at = f"{where}.runs[{i}]"
        _keys(run, at, ("b", "out"))
        b, out = run["b"], run["out"]
        if type(b) is not int or b < 1:
            raise ValueError(f"{at}.b: expected a whole batch size of 1 or more")
        if not isinstance(out, list) or len(out) != b or any(type(x) not in (int, float) for x in out):
            raise ValueError(f"{at}.out: expected {b} number{'s' if b > 1 else ''}, one for each row")
        runs.append((b, out))
    if not any(b == 1 for b, _ in runs):
        raise ValueError(f"{where}.runs: expected a run at batch size 1 to compare with")
    return runs


def _named(orders):
    if not orders:
        return "no order of the list gives it"
    more = f" and {len(orders) - 3} more" if len(orders) > 3 else ""
    return "order: " + ", ".join(orders[:3]) + more


def _value(x):
    return f"{x:.9g}" if math.isfinite(x) else "a number that is not finite"


def _case(case, where, findings):
    _keys(case, where, ("id", "terms", "runs"), ("dtype",))
    terms, dtype = _terms(case, where)
    runs, sums = _runs(case, where), order_sums(terms, dtype)
    alone = [out[0] for b, out in runs if b == 1]
    reference, name = alone[0], case["id"]
    if not math.isfinite(reference):
        raise ValueError(f"{where}.runs: the output at batch size 1 is not a finite number")

    def orders(value):
        return [order for order, total in sums.items() if total == value]

    if len(set(sums.values())) == 1:
        findings.append({"kind": "order-hidden", "case": name, "detail":
                         f"{name}: the terms give {_value(sums['first to last'])} in every order, so the case cannot show a "
                         "change of order; use terms that cancel (--probe)"})
    changed = [x for x in alone[1:] if x != reference]
    if changed:
        findings.append({"kind": "repeat", "case": name, "detail":
                         f"{name}: two runs at B=1 differ ({_value(reference)} and {_value(changed[0])}), so a difference at "
                         "another batch size says nothing about the batch"})
    sizes = []
    for b, out in runs:
        if b == 1:
            continue
        rows = [i for i, x in enumerate(out) if x != reference]
        changes = [abs(x - reference) for x in out]  # two finite numbers can be too far apart for a finite change
        size = {"b": b, "differ": len(rows), "first_row": rows[0] if rows else None, "value": None, "orders": [],
                "max_abs_change": max((c for c in changes if math.isfinite(c)), default=None)}
        if rows:
            value = out[rows[0]]
            size["value"], size["orders"] = value if math.isfinite(value) else None, orders(value)
            findings.append({"kind": "batch-size", "case": name, "detail":
                             f"{name}: at B={b}, {len(rows)} of {b} rows differ from B=1. Row {rows[0]} is {_value(value)} "
                             f"({_named(size['orders'])}); B=1 is {_value(reference)} ({_named(orders(reference))})"})
        sizes.append(size)
    if not sizes:
        findings.append({"kind": "no-sweep", "case": name, "detail": f"{name}: no run above B=1, so nothing was compared"})
    exact = abs(math.fsum(terms))
    return {"id": name, "dtype": dtype, "k": len(terms), "reference": reference, "reference_orders": orders(reference),
            "orders": len(sums), "sums": len(set(sums.values())), "repeats": len(alone) - 1,
            "cancellation": math.fsum(map(abs, terms)) / exact if exact else None, "sizes": sizes}


def check(doc):
    _keys(doc, "receipt", ("schema", "engine", "cases"))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    _text(doc["engine"], "engine")
    findings = []
    cases = [_case(case, f"cases[{i}]", findings) for i, case in enumerate(_unique(doc["cases"], "cases"))]
    sizes = [size for case in cases for size in case["sizes"]]
    return {"schema": REPORT_SCHEMA, "prov": "measured", "engine": doc["engine"],
            "batch_sizes": sorted({size["b"] for size in sizes}), "rows": sum(size["b"] for size in sizes),
            "same": sum(size["b"] - size["differ"] for size in sizes), "cases": cases, "findings": findings,
            "ok": not findings}


def inspect(path):
    return check(json.loads(Path(path).read_text()))


def describe(report):
    sizes = ", ".join(map(str, report["batch_sizes"])) or "none"
    lines = [f"{report['engine']}: {report['same']} of {report['rows']} rows give the number of B=1 (batch sizes: {sizes})"]
    for case in report["cases"]:
        cancel = "the terms add up to 0" if case["cancellation"] is None else f"cancellation {case['cancellation']:.3g}x"
        lines.append(f"  {case['id']}: K={case['k']} {case['dtype']}, {cancel}, {case['sums']} different sums in "
                     f"{case['orders']} orders; B=1 is {_value(case['reference'])} ({_named(case['reference_orders'])})"
                     + ("" if case["repeats"] else "; no second run at B=1: whether the engine repeats itself is not shown"))
    return "\n".join(lines + [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]])
