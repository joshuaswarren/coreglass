"""Static VK_KHR_cooperative_matrix diagnostics. Count sites, not dynamic instructions."""

import re
import struct
from collections import Counter, defaultdict
from math import prod

from coreglass.xray_common import _comp, _counter, _src

# SPV_KHR_cooperative_matrix. Operands below are in binary order, including result IDs.
_TYPE = "OpTypeCooperativeMatrixKHR"
_MMA = "OpCooperativeMatrixMulAddKHR"
_OPS = {"OpCooperativeMatrixLoadKHR": "coopmat_load", "OpCooperativeMatrixStoreKHR": "coopmat_store",
        _MMA: "coopmat_mul_add", "OpCooperativeMatrixLengthKHR": "coopmat_length"}
_CODES = {15: "OpEntryPoint", 21: "OpTypeInt", 43: "OpConstant", 46: "OpConstantNull",
          54: "OpFunction", 56: "OpFunctionEnd",
          57: "OpFunctionCall", 4456: _TYPE, 4457: "OpCooperativeMatrixLoadKHR", 4458: "OpCooperativeMatrixStoreKHR",
          4459: _MMA, 4460: "OpCooperativeMatrixLengthKHR"}
_MIN_ARGS = {"OpFunction": 4, "OpFunctionCall": 3, _TYPE: 6, _MMA: 5, "OpCooperativeMatrixLoadKHR": 4,
             "OpCooperativeMatrixStoreKHR": 3, "OpCooperativeMatrixLengthKHR": 3, "OpEntryPoint": 3}


def _entry(args):
    # Literal strings always start at the low byte of a word, even in a swapped module.
    raw = struct.pack(f"<{len(args) - 2}I", *args[2:])
    name, end, _ = raw.partition(b"\0")
    if not end:
        raise ValueError("unterminated SPIR-V entry name")
    return "GLCompute" if args[0] == 5 else None, args[1], name.decode()


def _binary(data):
    order = {b"\x03\x02\x23\x07": "<", b"\x07\x23\x02\x03": ">"}.get(data[:4])
    if not order:
        raise ValueError("invalid SPIR-V magic")
    if len(data) < 20 or len(data) % 4:
        raise ValueError("truncated SPIR-V module")
    pos = 20
    while pos < len(data):
        header, = struct.unpack_from(order + "I", data, pos)
        size = header >> 16
        if not size or pos + size * 4 > len(data):
            raise ValueError("invalid SPIR-V word count")
        op = _CODES.get(header & 0xffff)
        args = struct.unpack_from(f"{order}{size - 1}I", data, pos + 4)
        yield op, _entry(args) if op == "OpEntryPoint" and len(args) >= 3 else args
        pos += size * 4


# Treat multiline OpSource literals as one token, including embedded semicolons and opcodes.
_TOKEN = re.compile(r';[^\n]*|"(?:[^"\\]|\\.)*+"|[^\s;"]+|\n|"')


def _assembly(text):
    words = []
    for match in _TOKEN.finditer(text + "\n"):
        token = match[0]
        if token == '"':
            raise ValueError("unterminated SPIR-V string")
        if token == "\n" and words:
            yield _instruction(words)
            words = []
        elif not token.startswith((";", "\n")):
            words.append(token)


def _instruction(words):
    if words[0].startswith("%"):
        if len(words) < 3 or words[1] != "=":
            raise ValueError("invalid SPIR-V result")
        result, _, op, *args = words
        args.insert(0 if op.startswith("OpType") else 1, result)
    else:
        op, *args = words
    if not op.startswith("Op"):
        raise ValueError("invalid SPIR-V instruction")
    if op == "OpEntryPoint" and len(args) >= 3:
        args[2] = args[2].strip('"')
    return op, args


def _index(instructions):
    """Only retain declarations, matrix value types, calls and KHR sites."""
    decl, values, statements = defaultdict(list), {}, []
    matrices = set()
    for op, args in instructions:
        if len(args) < _MIN_ARGS.get(op, 0):
            raise ValueError(f"short SPIR-V {op}")
        if len(args) >= 2 and args[0] in matrices:
            values[args[1]] = args[0]  # includes parameters, phi nodes, conversions and constants
        if op == _TYPE:
            matrices.add(args[0])
        if op in ("OpEntryPoint", "OpTypeInt", "OpConstant", "OpConstantNull", _TYPE):
            decl[op].append(args)
        elif op in _OPS or op in ("OpFunction", "OpFunctionEnd", "OpFunctionCall"):
            statements.append((op, args))
    return decl, _functions(statements), values


def _functions(statements):
    functions, body = {}, None
    for op, args in statements:
        if op == "OpFunction":
            if body is not None or args[1] in functions:
                raise ValueError("invalid SPIR-V function")
            functions[args[1]] = body = []
        elif body is None:
            raise ValueError(f"SPIR-V {op} outside function")
        elif op == "OpFunctionEnd":
            body = None
        else:
            body.append((op, args))
    if body is not None:
        raise ValueError("truncated SPIR-V function")
    return functions


def _types(decl):
    # Dimensions, scope and use are 32-bit integer IDs, never specialization defaults.
    ints = {i for i, width, _ in decl["OpTypeInt"] if str(width) == "32"}
    constants = {key: 0 for typ, key in decl["OpConstantNull"] if typ in ints}
    for typ, key, *literal in decl["OpConstant"]:
        if typ in ints and len(literal) == 1 and len(str(literal[0])) <= 10:
            value = int(str(literal[0]), 0)
            if 0 <= value < 2**32:
                constants[key] = value
    return {key: tuple(map(constants.get, args)) for key, _, *args in decl[_TYPE]}


def _tile(args, values, types):
    result, _, a, b, c = args[:5]
    matrix = types.get(result)
    left, right, acc = (types.get(values.get(v)) for v in (a, b, c))
    if not matrix or None in matrix or not left:
        return None
    scope, m, n, use = matrix
    k = left[2]
    if not all((m, n, k)) or use != 2 or acc != matrix:
        return None
    if left == (scope, m, k, 0) and right == (scope, k, n, 1):
        return m, n, k
    return None


def _sites(functions, entry):
    pending, seen = [entry], set()
    while pending:
        fid = pending.pop()
        if fid in seen:
            continue
        if fid not in functions:
            raise ValueError("missing SPIR-V function")
        seen.add(fid)
        for op, args in functions[fid]:
            if op == "OpFunctionCall":
                pending.append(args[2])
            else:
                yield op, args


def _dims(shape):
    return "x".join(map(str, shape))


def _mix(out, src, name, sites, values, types):
    rows = out["attribution"]
    counts, tiles = Counter(), Counter()
    for op, args in sites:
        counts[op] += 1
        if op == _MMA:
            tiles[_tile(args, values, types)] += 1
    for op, key in _OPS.items():
        rows.append(_counter("gpu", key, op, counts[op], "sites", src, scope=name))
    if total := sum(counts[op] for op in _OPS):
        rows.append(_counter("gpu", "coopmat_mma_pct", "MMA share of KHR sites", 100 * counts[_MMA] / total,
                             "%", src, scope=name, prov="modeled", note="MulAdd / (Load + Store + MulAdd + Length)"))
    if not counts[_MMA]:
        out["flags"].append(f"{name}: no OpCooperativeMatrixMulAddKHR site reachable")
    if unknown := tiles.pop(None, 0):
        out["flags"].append(f"{name}: unresolved matrix tile at {unknown} MMA site(s); check types and specialization")
    for tile, count in tiles.items():
        label = f"{_dims(tile)} MMA"
        row = _counter("gpu", "coopmat_tile", label, count, "sites", src, scope=name,
                       note="MxNxK; pass --matrix-shape M N K for tile utilization")
        rows.append(dict(row, tile_mnk=list(tile)))
        rows.append(_counter("gpu", "coopmat_macs", f"{label} work", count * prod(tile), "MACs", src, scope=name,
                             prov="modeled", note="M x N x K per static site, not runtime execution counts"))


def add_utilization(record, shape):
    """Model each distinct tile independently, not as a schedule for a mixed-tile kernel."""
    if not isinstance(shape, (tuple, list)) or len(shape) != 3 or not all(type(d) is int and 0 < d < 2**32 for d in shape):
        raise ValueError("--matrix-shape needs three positive 32-bit dimensions M N K")
    rows = record["attribution"]
    for row in [r for r in rows if r["counter"] == "coopmat_tile"]:
        tile = row["tile_mnk"]
        padded = [((d + t - 1) // t) * t for d, t in zip(shape, tile)]
        row["note"] = f"MxNxK; problem {_dims(shape)} padded to {_dims(padded)}"
        util = _counter("gpu", "coopmat_tile_utilization_pct", f"{_dims(tile)} tile utilization (modeled)",
                        100 * prod(shape) / prod(padded), "%", row["src"], scope=row["scope"], prov="modeled",
                        note=f"useful / padded MACs: {_dims(shape)} / {_dims(padded)}, not runtime GPU utilization")
        rows.append(dict(util, tile_mnk=tile, problem_mnk=list(shape), padded_mnk=padded))


def parse(data, path):
    instructions = _binary(data) if isinstance(data, bytes) else _assembly(data)
    decl, functions, values = _index(instructions)
    if not decl[_TYPE]:
        return None
    src, types = _src(path), _types(decl)
    out = {"tool": "vulkan", "kind": "spirv-coopmat", "attribution": [], "headroom": [], "flags": [],
           "compile": [_comp("gpu", _TYPE, len(types), "types", src, note="module declarations, not MMA sites")]}
    for model, entry, name, *_ in decl["OpEntryPoint"]:
        if model == "GLCompute":
            _mix(out, src, name or str(entry), _sites(functions, entry), values, types)
    return out if out["attribution"] else None
