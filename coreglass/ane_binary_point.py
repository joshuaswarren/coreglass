"""ane-binary-point: which settings of the Neural Engine's accumulator binary point give a matmul its exact number, and
does the engine apply the setting at all? (Workbook #334)

The private MIL attribute ``ANEBinaryPoint`` asks for B fractional bits in the fixed-point accumulator that adds the K
products of a matmul output. Operands and outputs stay fp16. A small B rounds small products to zero. A large B leaves
no room for the sum. ane-native documents both for an M4 on macOS 26.7.1: the accumulator counts in steps of 2^-B, and
a sum that reaches 2^(31-B) overflows. It also says that other compilers or devices may ignore the attribute.

The receipt gives the K factors of one output on each side, and that output for each B of a sweep. The gate:

* works out from the products what an accumulator of B bits can give. A product under half a step counts as 0, any
  other as the step below or above it, because the rounding is not documented. A partial sum can overflow when the
  products of one sign reach the limit together.
* names the settings that give the exact sum in every case. A setting that loses something is no finding by itself:
  a sweep is there to find it. It is one for the setting in use (``use``).
* calls the attribute ignored when an output is the exact sum at a B that cannot give it.
* compares the orders of the K products. Products rounded before they are added give one sum in every order, unless a
  partial sum can overflow.
* refuses a sweep in which every B can give the exact sum: an ignored attribute could not show.

The limits are modeled and the outputs are measured. Standard library only.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from .bench_receipt import _keys, _text, _unique
from .repeatability import _number

SCHEMA = "coreglass/ane-binary-point/v1"
REPORT_SCHEMA = "coreglass/ane-binary-point-report/v1"
B_MIN, B_MAX = 4, 31
MODEL = "steps of 2^-B and overflow at 2^(31-B), as ane-native documents for an M4 on macOS 26.7.1"
_UNIT = 48  # a product of two fp16 numbers is a whole number of 2^-48


def _half(units):
    """`units` x 2^-48 as the nearest fp16 number. The bits that a double cannot hold are kept as one sticky bit, so the
    sum is rounded once."""
    size = abs(units)
    shift = max(0, size.bit_length() - 53)
    kept = size >> shift | bool(size & (1 << shift) - 1)
    value = math.copysign(math.ldexp(kept, shift - _UNIT), units)
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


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
        low, high = low + least, high + most
        up, down = up + max(most, 0), down + min(least, 0)
    return {"low": _half(low), "high": _half(high), "rounded": rounded, "zeroed": zeroed,
            "up": up >= top, "down": down < -top, "must": low >= top or high < -top}


def _can_give(limit, out):
    return (not limit["must"] and limit["low"] <= out <= limit["high"]
            or out == math.inf and limit["up"] or out == -math.inf and limit["down"])


def _bits(b):
    return "the compiler's choice" if b is None else f"B={b}"


def _setting(value, where):
    if type(value) is not int or not B_MIN <= value <= B_MAX:
        raise ValueError(f"{where}: expected a whole number of fractional bits from {B_MIN} to {B_MAX}")
    return value


def _runs(case, where):
    """[(fractional bits or None, name of the K order, output)] in the order of the receipt."""
    if not isinstance(case["runs"], list) or not case["runs"]:
        raise ValueError(f"{where}.runs: expected a non-empty list")
    runs = []
    for i, run in enumerate(case["runs"]):
        at = f"{where}.runs[{i}]"
        _keys(run, at, ("b", "out"), ("order",))
        if type(run["out"]) not in (int, float):
            raise ValueError(f"{at}.out: expected a number")
        b = None if run["b"] is None else _setting(run["b"], f"{at}.b")
        runs.append((b, _text(run["order"], f"{at}.order") if "order" in run else "as listed", run["out"]))
    return runs


def _verdict(limit, out, exact):
    if limit and not _can_give(limit, out):
        return "ignored" if out == exact else "unexplained"
    if out == exact:
        return "exact"
    if math.isinf(out):
        return "overflow"
    return "rounded" if limit else "other"


def _loss(limit, out, exact):
    if math.isinf(out):
        return "the sum overflows the accumulator"
    zeroed = f", {limit['zeroed']} of them to zero" if limit["zeroed"] else ""
    return f"the exact sum is {exact:g}, and the accumulator rounds {limit['rounded']} products{zeroed}"


def _case(case, where, use, findings):
    _keys(case, where, ("id", "lhs", "rhs", "runs"))
    lhs, rhs, name = _factors(case, "lhs", where), _factors(case, "rhs", where), case["id"]
    if len(lhs) != len(rhs):
        raise ValueError(f"{where}: lhs has {len(lhs)} factors and rhs has {len(rhs)}")
    products = [x * y for x, y in zip(lhs, rhs, strict=True)]
    exact = _half(sum(products))
    if not math.isfinite(exact):
        raise ValueError(f"{where}: the exact sum does not fit in fp16, so no setting can give it")

    def found(kind, b, detail):
        findings.append({"kind": kind, "case": name, "b": b, "detail": f"{name}: {detail}"})

    rows, first = [], {}
    for b, order, out in _runs(case, where):
        limit = None if b is None else limits(products, b)
        verdict = _verdict(limit, out, exact)
        rows.append({"b": b, "order": order, "out": out if math.isfinite(out) else str(out), "verdict": verdict,
                     "exact_possible": limit is None or _can_give(limit, exact),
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
        known, before = first.setdefault(b, (order, out))
        if out != before and not (math.isnan(out) and math.isnan(before)):
            if order == known:
                found("repeat", b, f"with {_bits(b)}, two runs of one order differ ({before:g} and {out:g})")
            elif limit is None or not (limit["up"] or limit["down"]):
                found("order", b, f"with {_bits(b)}, the K order {order} gives {out:g} and the K order {known} gives "
                                  f"{before:g}: a fixed-point sum that does not overflow is the same in every order")
    if use is not None and use not in first:
        found("setting-not-run", use, f"no run at B={use}, the setting in use")
    return {"id": name, "k": len(products), "exact": exact, "runs": rows}


def check(doc, *, use=None):
    _keys(doc, "receipt", ("schema", "engine", "chip", "cases"), ("use",))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    for key in ("engine", "chip"):
        _text(doc[key], key)
    if use is None and "use" in doc:
        use = doc["use"]
    if use is not None:
        _setting(use, "use")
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
    return {"schema": REPORT_SCHEMA, "prov": "measured", "engine": doc["engine"], "chip": doc["chip"],
            "limits": {"prov": "modeled", "from": MODEL}, "use": use, "settings": everywhere, "exact": exact,
            "cases": cases, "findings": findings, "ok": not findings}


def inspect(path, *, use=None):
    return check(json.loads(Path(path).read_text(encoding="utf-8")), use=use)


def describe(report):
    names = ", ".join(map(str, report["exact"])) or "none"
    lines = [f"{report['engine']} on {report['chip']}: {len(report['exact'])} of {len(report['settings'])} settings give "
             f"the exact sum in every case (fractional bits: {names})", f"  limits are modeled: {MODEL}"]
    for case in report["cases"]:
        lines.append(f"  {case['id']}: K={case['k']}, exact sum {case['exact']:g}")
        for run in case["runs"]:
            order = "" if run["order"] == "as listed" else f", order {run['order']}"
            lines.append(f"    {_bits(run['b'])}{order}: {float(run['out']):g} ({run['verdict']})")
    return "\n".join(lines + [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]])
