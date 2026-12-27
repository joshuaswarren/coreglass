"""ane-binary-point: which settings of the Neural Engine's accumulator binary point give a matmul its exact number, and
does the engine apply the setting at all? (Workbook #334)

The private MIL attribute ``ANEBinaryPoint`` asks for B fractional bits in the fixed-point accumulator that adds the K
products of a matmul output. Operands and outputs stay fp16. A small B rounds small products to zero. A large B leaves
no room for the sum. ane-native documents both for an M4 on macOS 26.7.1: the accumulator counts in steps of 2^-B, and
a sum that reaches 2^(31-B) overflows. It also says that other compilers or devices may ignore the attribute. An M1 under
Linux was measured to add in the same way (tests/fixtures/ane/binary-point-m1.json), and to hide one overflow: a single
product of 2^(31-B) is an infinity already, and when products of both signs are, the output is 0.

The receipt gives the K factors of one output on each side, and that output for each B of a sweep. The gate:

* works out from the products what an accumulator of B bits can give. A product under half a step counts as 0, any
  other as the step below or above it, because the rounding is not documented. One under two steps can also count as 0:
  an M1 and an M2 Max drop a product when the exponents of its factors add up to less than -B. Partial sums can overflow when the
  products of one sign reach the limit together.
* names the settings that give the exact sum in every case. A setting that loses something is no finding by itself:
  a sweep is there to find it. It is one for the setting in use (``use``).
* calls the attribute ignored when an output is the exact sum at a B that cannot give it.
* compares the orders of the K products. Products rounded before they are added give one sum in every order, unless a
  partial sum can overflow.
* refuses a sweep in which every B can give the exact sum: an ignored attribute could not show.
* compares a whole matmul (``matmul``, optional) with a double-precision reference at each B: the Frobenius norm of the
  difference over the norm of the reference, next to what rounding the reference to fp16 gives. ``max_error`` gates it
  for the setting in use, or for the compiler's choice when none is given.

The limits are modeled and the outputs are measured. Standard library only.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

from .bench_receipt import _keys, _text, _unique
from .repeatability import _number

SCHEMA = "coreglass/ane-binary-point/v1"
REPORT_SCHEMA = "coreglass/ane-binary-point-report/v1"
B_MIN, B_MAX = 4, 31
MODEL = ("steps of 2^-B and overflow at 2^(31-B), as ane-native documents for an M4 on macOS 26.7.1 and as measured on an "
         "M1 under Linux")
_UNIT = 48  # a product of two fp16 numbers is a whole number of 2^-48


def _fp16(value):
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except (OverflowError, struct.error):
        return math.copysign(math.inf, value)


def _half(units):
    """`units` x 2^-48 as the nearest fp16 number. The bits that a double cannot hold are kept as one sticky bit, so the
    sum is rounded once."""
    size = abs(units)
    shift = max(0, size.bit_length() - 53)
    kept = size >> shift | bool(size & (1 << shift) - 1)
    return _fp16(math.copysign(math.ldexp(kept, shift - _UNIT), units))


def _near(units):
    """The fp16 numbers nearest to `units` x 2^-48: one, or both when it lies in the middle, the larger size first."""
    even = _half(units)
    if not math.isfinite(even):
        return (even,)
    other = 2 * units - int(even * 2 ** _UNIT)  # as far from the sum, on its other side
    tie = _half(other)
    if tie == even or not math.isfinite(tie) or int(tie * 2 ** _UNIT) != other:
        return (even,)
    return tuple(sorted((even, tie), key=abs, reverse=True))


def _factors(case, key, where):
    """The factors in units of 2^-24, which every fp16 number is a whole number of."""
    values = case[key]
    if not isinstance(values, list) or not values:
        raise ValueError(f"{where}.{key}: expected a non-empty list of numbers")
    whole = []
    for i, value in enumerate(values):
        number = _number(value, f"{where}.{key}[{i}]")
        try:
            fits = struct.unpack("<e", struct.pack("<e", number))[0] == number
        except OverflowError:
            fits = False
        if not fits:
            raise ValueError(f"{where}.{key}[{i}]: {value!r} is not an fp16 number, so the engine did not multiply it")
        whole.append(int(number * 2 ** 24))
    return whole


def limits(products, b):
    """What an accumulator with `b` fractional bits can give for the products, which are in units of 2^-48."""
    step, top = 1 << _UNIT - b, 1 << _UNIT + 31 - b
    low = high = up = down = rounded = zeroed = 0
    for product in products:
        below = product // step * step
        least, most = below, below + step
        if below == product:
            most = product
        else:
            rounded += 1
            if 2 * abs(product) < step:
                zeroed += 1
                least = most = 0
            elif abs(product) < 2 * step:
                least, most = min(least, 0), max(most, 0)
        low, high = low + least, high + most
        up, down = up + max(most, 0), down + min(least, 0)
    over, under = max(products) >= top, min(products) <= -top  # on an M1, one such product is an infinity already
    return {"low": min(_near(low)), "high": max(_near(high)), "step": math.ldexp(step, -_UNIT),
            "rounded": rounded, "zeroed": zeroed, "up": up >= top, "down": down < -top or under,
            "both": over and under, "must": low >= top or high < -top}


def _can_give(limit, out):
    # An interval alone admits off-grid outputs. Where fp16 spacing is finer
    # than the accumulator step, the step is exactly representable; where
    # fp16 spacing is coarser, the rounded fp16 value is still on the grid.
    if math.isfinite(out) and (_fp16(out) != out or out % limit["step"]):
        return False
    return (not limit["must"] and limit["low"] <= out <= limit["high"]
            or out == math.inf and limit["up"] or out == -math.inf and limit["down"] or out == 0 and limit["both"])


def _bits(b):
    return "the compiler's choice" if b is None else f"B={b}"


def _setting(value, where):
    if type(value) is not int or not B_MIN <= value <= B_MAX:
        raise ValueError(f"{where}: expected a whole number of fractional bits from {B_MIN} to {B_MAX}")
    return value


def _check_output(value, where):
    """Keep NaN/Inf measurements as outcomes, but reject integers too big to compare."""
    if type(value) not in (int, float):
        raise ValueError(f"{where}: expected a number")
    if type(value) is int and abs(value) > sys.float_info.max:
        raise ValueError(f"{where}: the number is too large")


def _runs(case, where):
    """[(fractional bits or None, name of the K order, output)] in the order of the receipt."""
    if not isinstance(case["runs"], list) or not case["runs"]:
        raise ValueError(f"{where}.runs: expected a non-empty list")
    runs = []
    for i, run in enumerate(case["runs"]):
        at = f"{where}.runs[{i}]"
        _keys(run, at, ("b", "out"), ("order",))
        _check_output(run["out"], f"{at}.out")
        b = None if run["b"] is None else _setting(run["b"], f"{at}.b")
        runs.append((b, _text(run["order"], f"{at}.order") if "order" in run else "as listed", run["out"]))
    return runs


def _verdict(limit, out, near):
    if limit and not _can_give(limit, out):
        return "ignored" if out in near else "unexplained"
    if out in near:
        return "exact"
    if math.isinf(out):
        return "overflow"
    if limit and limit["both"] and out == 0:
        return "overflow-zero"
    return "rounded" if limit else "other"


def _loss(limit, out, exact):
    if math.isinf(out):
        return "the sum overflows the accumulator"
    if limit["both"] and out == 0:
        return f"the exact sum is {exact:g}, and products of both signs overflow, which gives 0 and no infinity"
    zeroed = f", {limit['zeroed']} of them to zero" if limit["zeroed"] else ""
    return f"the exact sum is {exact:g}, and the accumulator rounds {limit['rounded']} products{zeroed}"


def _case(case, where, use, findings):
    _keys(case, where, ("id", "lhs", "rhs", "runs"))
    lhs, rhs, name = _factors(case, "lhs", where), _factors(case, "rhs", where), case["id"]
    if len(lhs) != len(rhs):
        raise ValueError(f"{where}: lhs has {len(lhs)} factors and rhs has {len(rhs)}")
    products = [x * y for x, y in zip(lhs, rhs, strict=True)]
    near = _near(sum(products))
    exact = near[0]
    if not math.isfinite(exact):
        raise ValueError(f"{where}: the exact sum does not fit in fp16, so no setting can give it")

    def found(kind, b, detail):
        findings.append({"kind": kind, "case": name, "b": b, "detail": f"{name}: {detail}"})

    rows, first, again = [], {}, {}
    for b, order, out in _runs(case, where):
        limit = None if b is None else limits(products, b)
        verdict = _verdict(limit, out, near)
        rows.append({"b": b, "order": order, "out": out if math.isfinite(out) else str(out), "verdict": verdict,
                     "exact_possible": limit is None or any(_can_give(limit, value) for value in near),
                     "rounded": limit and limit["rounded"], "zeroed": limit and limit["zeroed"],
                     "overflow": limit and ("always" if limit["must"] else
                                            "possible" if limit["up"] or limit["down"] else "no")})
        if verdict == "ignored":
            found("ignored", b, f"at B={b} the output is the exact sum {exact:g}, which an accumulator with {b} "
                                "fractional bits cannot give: the engine ignores the setting, or its accumulator is not "
                                "that of the M4")
        elif verdict == "unexplained":
            found("unexplained", b, f"at B={b} the output is {out:g}, which is neither the exact sum {exact:g} nor a sum "
                                    f"that an accumulator with {b} fractional bits can give")
        elif b is not None and b == use and verdict != "exact":
            found("setting", b, f"at B={b}, the setting in use, the output is {out:g}: {_loss(limit, out, exact)}")
        seen, first_out = first.setdefault(b, (order, out))
        if (out != first_out and order != seen and not (math.isnan(out) and math.isnan(first_out))
                and (limit is None or not (limit["up"] or limit["down"]))):
            found("order", b, f"with {_bits(b)}, the K order {order} gives {out:g} and the K order {seen} gives "
                              f"{first_out:g}: a fixed-point sum that does not overflow is the same in every order")
        again_out = again.setdefault((b, order), out)
        if out != again_out and not (math.isnan(out) and math.isnan(again_out)):
            found("repeat", b, f"with {_bits(b)}, two runs of the K order {order} differ ({again_out:g} and {out:g})")
    if use is not None and use not in first:
        found("setting-not-run", use, f"no run at B={use}, the setting in use")
    return {"id": name, "k": len(products), "exact": exact, "runs": rows}


def _matmul(doc, use, max_error, findings):
    """Error of a whole matmul at each B against a double-precision reference."""
    _keys(doc, "matmul", ("reference", "runs"))
    if not isinstance(doc["reference"], list) or not isinstance(doc["runs"], list) or not doc["runs"]:
        raise ValueError("matmul: expected a list of reference numbers and a non-empty list of runs")
    reference = [_number(v, f"matmul.reference[{i}]") for i, v in enumerate(doc["reference"])]
    norm = math.hypot(*reference)
    rounded = [_fp16(v) for v in reference]
    if not norm or not all(map(math.isfinite, rounded)):
        raise ValueError("matmul.reference: must not be all zero, and every number must fit in fp16")
    floor, rows = math.dist(rounded, reference) / norm, {}
    for i, run in enumerate(doc["runs"]):
        at = f"matmul.runs[{i}]"
        _keys(run, at, ("b", "out"))
        b, out = None if run["b"] is None else _setting(run["b"], f"{at}.b"), run["out"]
        if b in rows:
            raise ValueError(f"{at}: a second run with {_bits(b)}")
        if not isinstance(out, list) or len(out) != len(reference):
            raise ValueError(f"{at}.out: expected {len(reference)} numbers, one for each of the reference")
        for j, value in enumerate(out):
            _check_output(value, f"{at}.out[{j}]")
        overflow = sum(not math.isfinite(v) for v in out)
        # The outputs that are left after an overflow say nothing about the error of the matmul.
        error = None if overflow else math.dist(out, reference) / norm
        if error is not None and not math.isfinite(error):
            raise ValueError(f"{at}.out: too far from the reference to give an error")
        times = error / floor if floor and not overflow else math.inf  # a floor near 0 gives no finite ratio either
        rows[b] = {"b": b, "error": error, "times_floor": times if math.isfinite(times) else None, "overflow": overflow,
                   "lost": sum(v == 0 != r for v, r in zip(out, rounded, strict=True))}
    if max_error is not None:
        run = rows.get(use)
        if run is None:
            findings.append({"kind": "error-not-run", "case": "matmul", "b": use, "detail": f"matmul: no run with {_bits(use)}"})
        elif run["overflow"] or run["error"] > max_error:
            what = f"{run['overflow']} outputs overflow" if run["overflow"] else f"the relative error is {run['error']:.3g}"
            findings.append({"kind": "error", "case": "matmul", "b": use, "detail": f"matmul: with {_bits(use)}, {what}; allowed is "
                                                                                    f"{max_error:g}"})
    return {"outputs": len(reference), "floor": floor, "max_error": max_error, "runs": list(rows.values())}


def check(doc, *, use=None, max_error=None):
    _keys(doc, "receipt", ("schema", "engine", "chip", "cases"), ("use", "matmul", "max_error"))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    for key in ("engine", "chip"):
        _text(doc[key], key)
    if use is None and "use" in doc:
        use = doc["use"]
    if use is not None:
        _setting(use, "use")
    max_error = doc.get("max_error") if max_error is None else max_error
    if max_error is not None and _number(max_error, "max_error") < 0:
        raise ValueError("max_error: expected 0 or more")
    if max_error is not None and "matmul" not in doc:
        raise ValueError("max_error needs a matmul in the receipt")
    findings = []
    cases = [_case(case, f"cases[{i}]", use, findings) for i, case in enumerate(_unique(doc["cases"], "cases"))]
    swept = [{b: all(run["verdict"] == "exact" for run in case["runs"] if run["b"] == b)
              for b in {run["b"] for run in case["runs"]} - {None}} for case in cases]
    everywhere = sorted(set.intersection(*map(set, swept)))
    exact = [b for b in everywhere if all(case[b] for case in swept)]
    if not everywhere:
        findings.append({"kind": "no-sweep", "detail": "no setting was run in every case, so none can be called exact"})
    elif not exact:
        findings.append({"kind": "no-setting", "detail": "no setting that was run in every case gives the exact sum in all "
                                                         "of them"})
    if any(swept) and all(run["exact_possible"] for case in cases for run in case["runs"]):
        findings.append({"kind": "cannot-show", "detail": "every setting of the sweep can give the exact sum, so an engine "
                                                          "that ignores the setting would look the same; add a B too "
                                                          "small for the products or too large for the sum"})
    matmul = _matmul(doc["matmul"], use, max_error, findings) if "matmul" in doc else None
    return {"schema": REPORT_SCHEMA, "prov": "measured", "engine": doc["engine"], "chip": doc["chip"],
            "limits": {"prov": "modeled", "from": MODEL}, "use": use, "settings": everywhere, "exact": exact,
            "cases": cases, "matmul": matmul, "findings": findings, "ok": not findings}


def inspect(path, *, use=None, max_error=None):
    return check(json.loads(Path(path).read_text(encoding="utf-8")), use=use, max_error=max_error)


def describe(report):
    names = ", ".join(map(str, report["exact"])) or "none"
    lines = [f"{report['engine']} on {report['chip']}: {len(report['exact'])} of {len(report['settings'])} settings give "
             f"the exact sum in every case (fractional bits: {names})", f"  limits are modeled: {MODEL}"]
    for case in report["cases"]:
        lines.append(f"  {case['id']}: K={case['k']}, exact sum {case['exact']:g}")
        for run in case["runs"]:
            order = "" if run["order"] == "as listed" else f", order {run['order']}"
            lines.append(f"    {_bits(run['b'])}{order}: {float(run['out']):g} ({run['verdict']})")
    if matmul := report["matmul"]:
        lines.append(f"  matmul: relative error over {matmul['outputs']} outputs; rounding to fp16 alone gives {matmul['floor']:.3g}")
        for run in matmul["runs"]:
            what = f"{run['overflow']} outputs overflow" if run["overflow"] else f"{run['error']:.3g}"
            if run["times_floor"] is not None:
                what += f", {run['times_floor']:.3g} times that"
            lines.append(f"    {_bits(run['b'])}: {what}" + (f", {run['lost']} outputs lost to 0" if run["lost"] else ""))
    return "\n".join(lines + [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]])
