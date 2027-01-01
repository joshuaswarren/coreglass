"""check-specs: the declarative spec pack in ``specs/``, checked by machine, with no GPU and no Neural Engine.

A spec file is JSON of schema ``coreglass/spec-pack/v1``: a ``pack`` name and a list of ``invariants``. Each invariant
has an ``id``, a ``kind``, a ``statement`` in words, a ``prov`` (documented, measured, modeled or policy), the
``source`` it is taken from, and the numbers of its kind. The command does three things:

* It checks the pack against itself. A field that is missing, misspelt or of the wrong type is a ``pack`` violation.
  So is a number that the other numbers of the invariant contradict: the registers that an occupancy table says keep
  every warp are worked out again from the register file, and each rounding vector is rounded again.
* It checks the pack against the code. An invariant can name constants of coreglass under ``code``, each with the
  field of the invariant that it must equal (``"coreglass.gate:DEFAULT_KL_MAX": "@metrics.kl_nats.max"``). One that no
  longer has that value is a ``drift`` violation: the spec and the command that enforces it say two things.
* It judges evidence, when a file of schema ``coreglass/spec-evidence/v1`` is given. Each of its ``observations`` names
  an invariant and gives what was measured. A measurement out of bound is an ``evidence`` violation. One that cannot
  be judged is ``unjudged``: a class the invariant does not list, for example. Both fail. A number that is absent was
  not measured, and it is never taken as 0.

The kinds: ``limits`` (each metric within its bounds), ``relation`` (one metric at most a ratio of another),
``ceiling`` (one measured count at most its reviewed ceiling, zero included), ``ulp``
(two lists of numbers within a count of ULPs, or of the same bits), ``rounding`` (the bits that a number is stored as),
``representable`` (numbers of a format), ``fixed-point`` (the Neural Engine's accumulator), ``occupancy`` (registers that
leave every resident warp), ``no-ceiling`` (classes for which no ceiling is published), ``sequence`` (lines of a log, in
order), ``bitfield`` (a field of each of a count of register words) and ``forbidden-access`` (offsets and paths that
may not be touched). ULPs and bits are those of ``coreglass.gate``.

Standard library only. The report schema is ``coreglass/spec-check/v1``.
"""

from __future__ import annotations

import importlib
import json
import math
import re
import struct
from fractions import Fraction
from pathlib import Path

from . import gate

SCHEMA = "coreglass/spec-pack/v1"
EVIDENCE_SCHEMA = "coreglass/spec-evidence/v1"
REPORT_SCHEMA = "coreglass/spec-check/v1"
PROVS = ("documented", "measured", "modeled", "policy")
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "specs"

_ID = re.compile(r"[A-Z][A-Z0-9]*(-[A-Z0-9]+)+")
_CODE = re.compile(r"(coreglass\.[a-z_][a-z0-9_]*):([A-Za-z_][A-Za-z0-9_]*)")  # never a module outside coreglass
_COMMON = ("id", "kind", "statement", "prov", "source", "notes", "code")
_PLUS = re.compile(r"([a-z_]+?)(\d+)(\+?)")
_BOUNDS = ("min", "max", "above", "below")
_FORMATS = {"f16": (">e", ">H", 4), "f32": (">f", ">I", 8)}


_MISSING = object()


class _Unjudged(Exception):
    """The observation is not one that the invariant can judge."""


def _number(value):
    """A finite JSON number. A boolean is not one."""
    return type(value) is int or type(value) is float and math.isfinite(value)


def _show(value):
    """A number for a message. A whole number too large for a float is given by its size."""
    try:
        return f"{value:g}"
    except OverflowError:
        return f"a whole number of {value.bit_length()} bits"


def _whole(value, least=0):
    return type(value) is int and value >= least


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _texts(value):
    return isinstance(value, list) and bool(value) and all(_text(item) for item in value)


def _address(value):
    """A whole number, as a JSON number or as text such as ``0x1010000``. None when it is neither."""
    if _whole(value):
        return value
    if isinstance(value, str) and re.fullmatch(r"0[xX][0-9a-fA-F]+|[0-9]+", value):
        # int(text, 0) refuses a decimal written with leading zeros ("010") — that is
        # still a decimal text, not an invalid one
        return int(value, 16) if value.lower().startswith("0x") else int(value)
    return None


def _member(members, name):
    """The member that covers `name`. ``apple10+`` covers apple10 and every later number."""
    if not isinstance(name, str):
        return None
    if name in members:
        return name
    given = _PLUS.fullmatch(name)
    for member in members:
        open_ended = _PLUS.fullmatch(member)
        if (given and not given[3] and open_ended and open_ended[3] and given[1] == open_ended[1]
                and int(given[2]) >= int(open_ended[2])):
            return member
    return None


def _stored(value, fmt):
    """The bits that `value` is stored as in `fmt`, rounded to nearest and ties to even. Too large is an infinity."""
    pack, unpack, _ = _FORMATS[fmt]
    try:
        raw = struct.pack(pack, value)
    except OverflowError:
        raw = struct.pack(pack, math.copysign(math.inf, value))
    return struct.unpack(unpack, raw)[0]


def _exact(text):
    """A number written as a hexadecimal float, which has no rounding of its own."""
    if not isinstance(text, str) or not re.fullmatch(r"-?0x[0-9a-f]+(\.[0-9a-f]+)?p[+-]?\d+", text.lower()):
        return None
    try:
        return float.fromhex(text)
    except OverflowError:
        # the literal is well formed but past a double's range; it is still a
        # real number, and nearest-even stores it as a signed infinity in
        # every judged format, all of them narrower than a double — without
        # this the file errors out of the check instead of being judged
        return -math.inf if text.startswith("-") else math.inf


def _values(obs, names):
    """The measured numbers of an observation. One that is absent is a problem, never 0."""
    values = obs.get("values")
    if not isinstance(values, dict):
        return None, ["values: expected an object of measured numbers"]
    problems = [f"{name}: not measured" for name in names if name not in values]
    problems += [f"{name}: {values[name]!r} is not a number" for name in names
                 if name in values and not _number(values[name])]
    return values, problems


# ---------------------------------------------------------------------------
# one pair of functions for each kind: the invariant against itself, and an observation against the invariant
# ---------------------------------------------------------------------------

def _limits_spec(inv):
    problems = []
    metrics = inv.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return ["metrics: expected an object of bounds by metric"]
    for name, bounds in metrics.items():
        if not isinstance(bounds, dict) or not bounds or set(bounds) - set(_BOUNDS):
            problems.append(f"metrics.{name}: expected one or more of {', '.join(_BOUNDS)}")
        elif not all(_number(bound) for bound in bounds.values()):
            problems.append(f"metrics.{name}: a bound is not a number")
        elif ("min" in bounds and "above" in bounds) or ("max" in bounds and "below" in bounds):
            problems.append(f"metrics.{name}: two bounds on one side")
        else:
            low, high = bounds.get("min", bounds.get("above")), bounds.get("max", bounds.get("below"))
            strict = "above" in bounds or "below" in bounds
            if low is not None and high is not None and (low > high or strict and low == high):
                problems.append(f"metrics.{name}: no number is within these bounds")
    if "members" in inv and not _texts(inv["members"]):
        problems.append("members: expected a list of class names")
    return problems


def _limits_judge(inv, obs):
    if "members" in inv and _member(inv["members"], obs.get("class")) is None:
        raise _Unjudged(f"class {obs.get('class')!r} is not one of {', '.join(inv['members'])}")
    values, problems = _values(obs, inv["metrics"])
    if values is None:
        return problems
    for name, bounds in inv["metrics"].items():
        value = values.get(name)
        if not _number(value):
            continue
        for bound, limit in bounds.items():
            fails = {"min": value < limit, "max": value > limit, "above": value <= limit, "below": value >= limit}[bound]
            if fails:
                problems.append(f"{name} is {_show(value)}; {bound} {_show(limit)}")
    return problems


def _relation_spec(inv):
    problems = [f"{key}: expected the name of a metric" for key in ("left", "right") if not _text(inv.get(key))]
    if not _number(inv.get("max_ratio")) or inv["max_ratio"] <= 0:
        problems.append("max_ratio: expected a number above 0")
    return problems


def _relation_judge(inv, obs):
    values, problems = _values(obs, (inv["left"], inv["right"]))
    if problems:
        return problems
    left, right = Fraction(values[inv["left"]]), Fraction(values[inv["right"]])
    if right <= 0:
        return [f"{inv['right']} is {_show(values[inv['right']])}; a ratio needs it above 0"]
    if left > Fraction(inv["max_ratio"]) * right:
        return [f"{inv['left']} is {_show(values[inv['left']])}, more than {inv['max_ratio']:g} x {inv['right']} "
                f"({_show(values[inv['right']])})"]
    return []


def _ceiling_spec(inv):
    problems = [f"{key}: expected the name of a metric" for key in ("left", "right") if not _text(inv.get(key))]
    if not problems and inv["left"] == inv["right"]:
        problems.append("left and right: expected two different metrics")
    return problems


def _ceiling_judge(inv, obs):
    values, problems = _values(obs, (inv["left"], inv["right"]))
    if problems:
        return problems
    left, right = Fraction(values[inv["left"]]), Fraction(values[inv["right"]])
    if left < 0:
        return [f"{inv['left']} is {_show(values[inv['left']])}; a measured count is 0 or more"]
    if right < 0:
        return [f"{inv['right']} is {_show(values[inv['right']])}; a ceiling is 0 or more"]
    if left > right:
        return [f"{inv['left']} is {_show(values[inv['left']])}, over its ceiling {inv['right']} "
                f"({_show(values[inv['right']])})"]
    return []


def _ulp_spec(inv):
    problems = []
    dtypes = inv.get("dtypes")
    if not isinstance(dtypes, list) or not dtypes or any(dtype not in gate.DTYPES for dtype in dtypes):
        problems.append(f"dtypes: expected a list from {', '.join(gate.DTYPES)}")
    if not _whole(inv.get("max_ulp")):
        problems.append("max_ulp: expected a whole number, 0 or more")
    if "bitwise" in inv and (inv["bitwise"] is not True or inv.get("max_ulp") != 0):
        problems.append("bitwise: expected true, with max_ulp 0")
    return problems


def _ulp_judge(inv, obs):
    dtype = obs.get("dtype")
    if dtype not in inv["dtypes"]:
        raise _Unjudged(f"dtype {dtype!r} is not one of {', '.join(inv['dtypes'])}")
    lists = [obs.get(key) for key in ("candidate", "reference")]
    if any(not isinstance(numbers, list) or not numbers
           or any(type(n) not in (int, float) for n in numbers) for numbers in lists):
        return ["candidate, reference: expected two lists of numbers, neither empty"]
    if len(lists[0]) != len(lists[1]):
        return [f"candidate has {len(lists[0])} numbers and reference has {len(lists[1])}"]
    worst, where = 0, None
    for i, (a, b) in enumerate(zip(*lists)):
        try:
            if inv.get("bitwise"):
                distance = 0 if gate._same_bits(float(a), float(b), dtype) else max(1, gate._ulp(float(a), float(b), dtype))
            else:
                distance = gate._ulp(float(a), float(b), dtype)
        except OverflowError:
            return [f"[{i}]: {a!r} or {b!r} is too large for {dtype}"]
        if distance > worst:
            worst, where = distance, i
    if worst > inv["max_ulp"]:
        far = "not comparable" if worst == math.inf else f"{worst} ULP apart"
        return [f"[{where}]: {lists[0][where]!r} and {lists[1][where]!r} are {far} in {dtype}; "
                f"at most {inv['max_ulp']}"]
    return []


def _bits_text(value, fmt):
    return f"0x{value:0{_FORMATS[fmt][2]}x}"


def _rounding_spec(inv):
    if inv.get("format") not in _FORMATS:
        return [f"format: expected one of {', '.join(_FORMATS)}"]
    if inv.get("mode") != "nearest-even":
        return ["mode: expected nearest-even"]
    vectors = inv.get("vectors")
    if not isinstance(vectors, list) or not vectors:
        return ["vectors: expected a list of {input, bits}, not empty"]
    problems = []
    for i, vector in enumerate(vectors):
        value = _exact(vector.get("input")) if isinstance(vector, dict) and set(vector) == {"input", "bits"} else None
        bits = _address(vector.get("bits")) if value is not None else None
        if value is None or bits is None:
            problems.append(f"vectors[{i}]: expected input as a hexadecimal float and bits as 0x...")
        elif _stored(value, inv["format"]) != bits:
            problems.append(f"vectors[{i}]: {vector['input']} is stored as "
                            f"{_bits_text(_stored(value, inv['format']), inv['format'])}, not {vector['bits']}")
    return problems


def _rounding_judge(inv, obs):
    value = _exact(obs.get("input"))
    bits = _address(obs.get("bits"))
    if value is None or bits is None:
        return ["expected input as a hexadecimal float and bits as 0x..."]
    want = _stored(value, inv["format"])
    return [] if bits == want else [f"{obs['input']} was stored as {_bits_text(bits, inv['format'])}; "
                                    f"nearest-even gives {_bits_text(want, inv['format'])}"]


def _representable_spec(inv):
    return [] if inv.get("format") == "bf16" else ["format: expected bf16"]


def _representable_judge(inv, obs):
    numbers = obs.get("numbers")
    if not isinstance(numbers, list) or not numbers or any(type(n) not in (int, float) for n in numbers):
        return ["numbers: expected a list of numbers, not empty"]
    problems = []
    for i, number in enumerate(numbers):
        # every value is judged by the bits nearest-even gives it: an infinity
        # holds (bf16 encodes one), nan does not (nan never equals its own
        # packing), and an int too large for a float is no bf16 number
        try:
            kept = struct.unpack(">f", struct.pack(">f", float(number)))[0] == number
        except OverflowError:
            kept = False
        if not kept or _stored(float(number), "f32") & 0xFFFF:
            problems.append(f"numbers[{i}]: {number!r} is not a bf16 number")
    return problems


def _fixed_point_spec(inv):
    keys = ("b_min", "b_max", "overflow_exponent", "product_unit_exponent")
    problems = [f"{key}: expected a whole number, 0 or more" for key in keys if not _whole(inv.get(key))]
    if not problems and not inv["b_min"] <= inv["b_max"] <= inv["overflow_exponent"]:
        problems.append("expected b_min <= b_max <= overflow_exponent")
    return problems


def _fixed_point_judge(inv, obs):
    b, total = obs.get("b"), obs.get("sum")
    if not _whole(b) or not inv["b_min"] <= b <= inv["b_max"]:
        return [f"b is {b!r}; a whole number from {inv['b_min']} to {inv['b_max']}"]
    if not _number(total):
        return ["sum: not measured"]
    e = inv["overflow_exponent"] - b
    n, d = abs(Fraction(total)).numerator, abs(Fraction(total)).denominator
    # |total| >= 2**e decided by shifting the bounded operand, never by
    # materializing 2**e itself: the spec's overflow_exponent is any whole
    # number, and an exponent beyond reach crashes or hangs the check.
    # The pack spec keeps 0 <= b_min <= b_max <= overflow_exponent, so e is
    # never negative here and the negative-exponent branch has no cases.
    overflows = (n >> e) >= d
    return [f"a sum of {_show(total)} reaches 2^{e}, where B={b} overflows"] if overflows else []


def _by_class(inv, key, name):
    value = inv[key]
    return value[name] if isinstance(value, dict) else value


def _resident(inv, name, registers):
    grain = _by_class(inv, "grain", name)
    held = -(-max(registers, 1) // grain) * grain
    return min(inv["caps"][name], _by_class(inv, "register_file", name) // (held * inv["threads_per_unit"]))


def _occupancy_spec(inv):
    caps = inv.get("caps")
    if not isinstance(caps, dict) or not caps or not all(_whole(cap, 1) for cap in caps.values()):
        return ["caps: expected an object of resident units by class, each 1 or more"]
    problems = []
    for key in ("register_file", "grain"):
        value = inv.get(key)
        each = list(value.values()) if isinstance(value, dict) else [value]
        if isinstance(value, dict) and set(value) != set(caps) or not all(_whole(v, 1) for v in each):
            problems.append(f"{key}: expected a whole number, 1 or more, or one for each class of caps")
    if not _whole(inv.get("threads_per_unit"), 1):
        problems.append("threads_per_unit: expected a whole number, 1 or more")
    budget = inv.get("full_occupancy_registers")
    if not isinstance(budget, dict) or set(budget) != set(caps) or not all(_whole(v, 1) for v in budget.values()):
        problems.append("full_occupancy_registers: expected a whole number for each class of caps")
    if "class_pattern" in inv:
        try:
            if re.compile(inv["class_pattern"]).groups != 1:
                raise re.error("it needs one group")
        except (re.error, TypeError) as exc:
            problems.append(f"class_pattern: {exc}")
    if problems:
        return problems
    for name, cap in caps.items():
        grain = _by_class(inv, "grain", name)
        most = _by_class(inv, "register_file", name) // (cap * inv["threads_per_unit"]) // grain * grain
        if most < 1:
            problems.append(f"caps.{name}: no register count leaves {cap} resident")
        elif budget[name] != most:
            problems.append(f"full_occupancy_registers.{name}: {budget[name]}, but the register file leaves "
                            f"{cap} resident up to {most} registers")
    return problems


def _occupancy_judge(inv, obs):
    name = obs.get("class")
    if isinstance(name, str) and "class_pattern" in inv:
        match = re.fullmatch(inv["class_pattern"], name)
        name = match[1] if match else None
    if not isinstance(name, str) or name not in inv["caps"]:
        raise _Unjudged(f"class {obs.get('class')!r} has no resident cap in this invariant, so its occupancy "
                        f"is not known")
    registers = obs.get("registers")
    if not _whole(registers):
        return ["registers: not measured"]
    resident, cap = _resident(inv, name, registers), inv["caps"][name]
    return [] if resident >= cap else [f"{registers} registers leave {resident} of {cap} resident; "
                                       f"up to {inv['full_occupancy_registers'][name]} leave all"]


def _no_ceiling_spec(inv):
    return ([] if _texts(inv.get("members")) else ["members: expected a list of class names"]) \
        + ([] if _text(inv.get("reason")) else ["reason: expected the reason in words"])


def _no_ceiling_judge(inv, obs):
    if _member(inv["members"], obs.get("class")) is None:
        raise _Unjudged(f"class {obs.get('class')!r} is not one of {', '.join(inv['members'])}")
    claims = sorted(set(obs) & {"occupancy", "resident", "cap"})
    return [f"states {', '.join(claims)}: {inv['reason']}"] if claims else []


def _sequence_spec(inv):
    return ([] if _texts(inv.get("in_order")) else ["in_order: expected a list of texts, not empty"]) \
        + ([] if "forbid" not in inv or _texts(inv["forbid"]) else ["forbid: expected a list of texts"])


def _sequence_judge(inv, obs):
    lines = obs.get("lines")
    if not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
        return ["lines: expected the lines of the log, in its order"]
    problems, at = [], 0
    for wanted in inv["in_order"]:
        found = next((i for i in range(at, len(lines)) if wanted in lines[i]), None)
        if found is None:
            problems.append(f"no line with {wanted!r}" + (" after the lines before it" if at else ""))
            break
        at = found + 1
    problems += [f"a line with {bad!r}" for bad in inv.get("forbid", ()) if any(bad in line for line in lines)]
    return problems


def _bitfield_spec(inv):
    problems = [f"{key}: expected a whole number" for key in ("shift", "mask", "equals") if not _whole(inv.get(key))]
    if not _whole(inv.get("words"), 1):
        problems.append("words: expected the count of words, 1 or more")
    if not problems and inv["equals"] & ~inv["mask"]:
        problems.append("equals: has bits outside mask")
    return problems


def _bitfield_judge(inv, obs):
    words = obs.get("words")
    if not isinstance(words, list) or any(_address(word) is None for word in words):
        return ["words: expected a list of register words"]
    problems = [f"{len(words)} words; {inv['words']} are needed"] if len(words) != inv["words"] else []
    for i, word in enumerate(words):
        field = _address(word) >> inv["shift"] & inv["mask"]
        if field != inv["equals"]:
            problems.append(f"words[{i}] ({word}): the field is {field:#x}, not {inv['equals']:#x}")
    return problems


def _forbidden_spec(inv):
    offsets = inv.get("offsets")
    problems = []
    if not isinstance(offsets, list) or not offsets:
        return ["offsets: expected a list of {offset, ops}, not empty"]
    for i, entry in enumerate(offsets):
        if (not isinstance(entry, dict) or set(entry) != {"offset", "ops"} or _address(entry["offset"]) is None
                or not isinstance(entry["ops"], list) or not entry["ops"] or set(entry["ops"]) - {"read", "write"}):
            problems.append(f"offsets[{i}]: expected offset as a number and ops from read, write")
    if "paths" in inv and not _texts(inv["paths"]):
        problems.append("paths: expected a list of paths")
    return problems


def _forbidden_judge(inv, obs):
    accesses = obs.get("accesses")
    if not isinstance(accesses, list):
        return ["accesses: expected the list of {offset, op} that were made; it can be empty"]
    banned = {}
    for entry in inv["offsets"]:  # one offset can be listed twice, with an op in each entry
        banned.setdefault(_address(entry["offset"]), set()).update(entry["ops"])
    problems = []
    for i, access in enumerate(accesses):
        offset = _address(access.get("offset")) if isinstance(access, dict) else None
        if offset is None or access.get("op") not in ("read", "write"):
            problems.append(f"accesses[{i}]: expected offset as a number and op as read or write")
        elif access["op"] in banned.get(offset, ()):
            problems.append(f"accesses[{i}]: a {access['op']} of engine + {offset:#x}")
    paths = obs.get("paths", [])
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        problems.append("paths: expected a list of the paths that were opened")
    else:
        problems += [f"paths: {path} was opened" for path in paths if path in inv.get("paths", ())]
    return problems


# kind -> (fields of the invariant, fields of an observation, the invariant against itself, an observation against it)
KINDS = {
    "limits": (("metrics", "members"), ("class", "values"), _limits_spec, _limits_judge),
    "relation": (("left", "right", "max_ratio"), ("values",), _relation_spec, _relation_judge),
    "ceiling": (("left", "right"), ("values",), _ceiling_spec, _ceiling_judge),
    "ulp": (("dtypes", "max_ulp", "bitwise"), ("dtype", "candidate", "reference"), _ulp_spec, _ulp_judge),
    "rounding": (("format", "mode", "vectors"), ("input", "bits"), _rounding_spec, _rounding_judge),
    "representable": (("format",), ("numbers",), _representable_spec, _representable_judge),
    "fixed-point": (("b_min", "b_max", "overflow_exponent", "product_unit_exponent"), ("b", "sum"),
                    _fixed_point_spec, _fixed_point_judge),
    "occupancy": (("caps", "register_file", "grain", "threads_per_unit", "full_occupancy_registers", "class_pattern"),
                  ("class", "registers"), _occupancy_spec, _occupancy_judge),
    "no-ceiling": (("members", "reason"), ("class", "registers", "occupancy", "resident", "cap"),
                   _no_ceiling_spec, _no_ceiling_judge),
    "sequence": (("in_order", "forbid"), ("lines",), _sequence_spec, _sequence_judge),
    "bitfield": (("words", "shift", "mask", "equals"), ("words",), _bitfield_spec, _bitfield_judge),
    "forbidden-access": (("offsets", "paths"), ("accesses", "paths"), _forbidden_spec, _forbidden_judge),
}


# ---------------------------------------------------------------------------
# the pack, the code and the evidence
# ---------------------------------------------------------------------------

def _plain(value):
    """A constant of the code as JSON would hold it: a tuple as a list, a key as text."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _drift(inv):
    """What the constants that the invariant names say, where it is not what the invariant says."""
    code = inv["code"]
    if not isinstance(code, dict) or not code:
        return [("pack", "code: expected an object of fields by module:NAME")]
    out = []
    for target, want in code.items():
        match = _CODE.fullmatch(target)
        if match is None:
            out.append(("pack", f"code: {target!r} is not coreglass.<module>:<NAME>"))
            continue
        # the value is a field of the invariant, so that the spec cannot state it twice and differently
        path = want[1:].split(".") if isinstance(want, str) and want.startswith("@") else [""]
        want = inv
        for part in path:
            want = want[part] if isinstance(want, dict) and part in want else _MISSING
        if want is _MISSING or path[0] in _COMMON:
            out.append(("pack", f"code.{target}: expected @ and a field of the invariant, such as @metrics.x.max"))
            continue
        try:
            have = getattr(importlib.import_module(match[1]), match[2])
        except (ImportError, AttributeError):
            out.append(("drift", f"{target} is in the spec and not in the code"))
            continue
        if _plain(have) != want or type(_plain(have)) is not type(want):
            out.append(("drift", f"{target} is {_plain(have)!r} in the code and {want!r} in the spec"))
    return out


def _load(path, what):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: cannot read this {what}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: this {what} is not JSON: {exc}") from exc


def load_pack(folder):
    """The invariants of every spec file of `folder`, by id, and what is wrong with the pack."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"{folder}: no such folder of spec files")
    files = sorted(folder.glob("*.json"))
    if not files:
        raise ValueError(f"{folder}: no spec files (*.json) in this folder")
    invariants, violations, packs = {}, [], []

    def wrong(kind, where, detail, invariant=None):
        violations.append({"kind": kind, "invariant": invariant, "where": where, "detail": detail})

    for path in files:
        doc = _load(path, "spec file")
        name = path.name
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
            wrong("pack", name, f"expected an object with schema {SCHEMA}")
            continue
        rows = doc.get("invariants")
        if not _text(doc.get("pack")) or not isinstance(rows, list) or not rows:
            wrong("pack", name, "expected a pack name and a list of invariants, not empty")
            continue
        if set(doc) - {"schema", "pack", "title", "invariants"}:
            wrong("pack", name, f"unknown fields: {', '.join(sorted(set(doc) - {'schema', 'pack', 'title', 'invariants'}))}")
        packs.append({"file": name, "pack": doc["pack"], "invariants": 0})  # counted as each one is accepted
        for i, inv in enumerate(rows):
            where = f"{name}: invariants[{i}]"
            if not isinstance(inv, dict) or not isinstance(inv.get("id"), str) or not _ID.fullmatch(inv["id"]):
                wrong("pack", where, "expected an object with an id such as NUM-ULP-ACCURACY")
                continue
            ident = inv["id"]
            if ident in invariants:
                wrong("pack", where, f"the id is also in {invariants[ident]['file']}", ident)
                continue
            problems = [f"{key}: expected text" for key in ("statement", "source") if not _text(inv.get(key))]
            if inv.get("prov") not in PROVS:
                problems.append(f"prov: expected one of {', '.join(PROVS)}")
            if "notes" in inv and not _text(inv["notes"]):
                problems.append("notes: expected text")
            kind = KINDS.get(inv.get("kind")) if isinstance(inv.get("kind"), str) else None
            if kind is None:
                problems.append(f"kind: expected one of {', '.join(KINDS)}")
            else:
                unknown = sorted(set(inv) - set(_COMMON) - set(kind[0]))
                problems += [f"unknown fields: {', '.join(unknown)}"] if unknown else kind[2](inv)
            for problem in problems:
                wrong("pack", where, problem, ident)
            if problems:
                continue
            tied = _drift(inv) if "code" in inv else []
            for found, detail in tied:
                wrong(found, where, detail, ident)
            if all(found == "drift" for found, _ in tied):  # the invariant is well formed, whatever the code says
                invariants[ident] = {"file": name, "spec": inv}
                packs[-1]["invariants"] += 1
    return invariants, violations, packs


def check(folder=None, evidence=None):
    """The report of the pack in `folder`, and of the observations of the file `evidence` when there is one."""
    folder = DEFAULT_DIR if folder is None else Path(folder)
    if not folder.is_dir() and folder == DEFAULT_DIR:
        raise ValueError(f"{folder}: the spec files are in the specs/ folder of a checkout, and this is not one; "
                         f"give the folder")
    invariants, violations, packs = load_pack(folder)
    results = []
    if evidence is not None:
        doc = _load(Path(evidence), "evidence file")
        observations = doc.get("observations") if isinstance(doc, dict) else None
        if not isinstance(doc, dict) or doc.get("schema") != EVIDENCE_SCHEMA or not isinstance(observations, list):
            raise ValueError(f"{evidence}: expected an object with schema {EVIDENCE_SCHEMA} and a list of observations")
        if not observations:
            raise ValueError(f"{evidence}: no observations, so nothing was judged")
        for i, obs in enumerate(observations):
            where = f"observations[{i}]"
            ident = obs.get("invariant") if isinstance(obs, dict) else None
            ident = ident if isinstance(ident, str) else None
            if ident not in invariants:
                violations.append({"kind": "unjudged", "invariant": ident, "where": where,
                                   "detail": "it names no invariant of the pack" if ident is None or not _ID.fullmatch(ident)
                                   else f"the pack has no valid invariant {ident}"})
                results.append({"observation": i, "invariant": ident, "ok": False})
                continue
            inv = invariants[ident]["spec"]
            fields, judge = KINDS[inv["kind"]][1], KINDS[inv["kind"]][3]
            unknown = sorted(set(obs) - {"invariant", "note"} - set(fields))
            kind = "evidence"
            if unknown:
                problems = [f"unknown fields: {', '.join(unknown)}; a {inv['kind']} observation has "
                            f"{', '.join(fields)}"]
            else:
                try:
                    problems = judge(inv, obs)
                except _Unjudged as exc:
                    kind, problems = "unjudged", [str(exc)]
            violations += [{"kind": kind, "invariant": ident, "where": where, "detail": problem}
                           for problem in problems]
            results.append({"observation": i, "invariant": ident, "ok": not problems})
    return {"schema": REPORT_SCHEMA, "specs": str(folder), "packs": packs, "invariants": len(invariants),
            "evidence": None if evidence is None else str(evidence), "observations": results,
            "violations": violations, "ok": not violations}


def describe(report):
    packs = ", ".join(f"{pack['pack']} ({pack['invariants']})" for pack in report["packs"])
    lines = [f"check-specs: {report['invariants']} valid invariants in {report['specs']}: {packs or 'no pack'}"]
    if report["evidence"] is not None:
        held = sum(result["ok"] for result in report["observations"])
        lines.append(f"  {report['evidence']}: {held} of {len(report['observations'])} observations hold")
    for violation in report["violations"]:
        name = f" {violation['invariant']}" if violation["invariant"] else ""
        lines.append(f"  [{violation['kind']}]{name} ({violation['where']}): {violation['detail']}")
    count = len(report["violations"])
    lines.append("  ok" if report["ok"] else f"  {count} violation" + "s" * (count != 1))
    return "\n".join(lines)
