"""Static Vulkan compute diagnostics from spirv-dis assembly, not a SPIR-V validator."""

import math
import re
import subprocess
from collections import Counter, defaultdict

from . import kernel_counters


def disassemble(path):
    """Use the SPIR-V Tools grammar for binaries; no external tool is needed for assembly."""
    data = path.read_bytes()
    if not data.startswith((b"\x03\x02\x23\x07", b"\x07\x23\x02\x03")):
        return None
    try:
        result = subprocess.run(["spirv-dis", "--raw-id", "-"], input=data, capture_output=True, check=True, timeout=10)
    except FileNotFoundError as exc:
        raise ValueError("binary SPIR-V needs spirv-dis on PATH or a disassembly as input") from exc
    except subprocess.SubprocessError as exc:
        raise ValueError(f"spirv-dis failed: {exc}") from exc
    return result.stdout.decode("utf-8", "replace")


# Keep quoted strings (including multiline OpSource) opaque. A semicolon starts a comment outside a string.
_TOKEN = re.compile(r';[^\n]*|"(?:[^"\\]|\\.)*+"|[^\s;"]+|\n|"')


def _instruction(words):
    result = None
    if words[0].startswith("%"):
        result, equals, *words = words
        if equals != "=":
            raise ValueError("invalid SPIR-V result")
    op, *args = words
    if not op.startswith("Op") or (op == "OpFunction" and not result):
        raise ValueError("not SPIR-V assembly")
    if op == "OpFunctionCall" and len(args) < 2:
        raise ValueError("missing SPIR-V call target")
    return result, op, args


def _instructions(text):
    words = []
    for match in _TOKEN.finditer(text + "\n"):
        token = match[0]
        if token == '"':
            raise ValueError("unterminated SPIR-V string")
        if token.startswith(";"):
            continue
        if token != "\n":
            words.append(token)
        elif words:
            yield _instruction(words)
            words = []


def _functions(instructions):
    """Index the function bodies separately from module declarations."""
    functions, declarations = {}, defaultdict(list)
    body = None
    for result, op, args in instructions:
        if op == "OpFunction":
            if body is not None or result in functions:
                raise ValueError("invalid SPIR-V function")
            functions[result] = body = []
        elif op == "OpFunctionEnd":
            if not body:
                raise ValueError("empty SPIR-V function")
            body = None
        elif body is None:
            declarations[op].append((result, args))
        else:
            body.append((result, op, args))
    if body is not None:
        raise ValueError("truncated SPIR-V function")
    return functions, declarations


def _reachable(functions, entry):
    """Count static sites once even when a helper is called repeatedly."""
    pending, seen = [entry], set()
    while pending:
        fid = pending.pop()
        if fid in seen:
            continue
        if fid not in functions:
            raise ValueError("missing SPIR-V function")
        seen.add(fid)
        body = functions[fid]
        if not any(op == "OpLabel" for _, op, _ in body):
            raise ValueError("SPIR-V function without a body")  # its barriers are unknown, not 0
        pending.extend(args[1] for _, op, args in body if op == "OpFunctionCall")
        yield body


def _literal(token):
    if re.fullmatch(r"[0-9]{1,10}|0[xX][0-9a-fA-F]{1,8}", token):
        return int(token, 16 if token.lower().startswith("0x") else 10)
    return None


def _modes(decl, constants):
    modes = defaultdict(dict)
    for _, args in decl["OpExecutionMode"] + decl["OpExecutionModeId"]:
        if len(args) >= 3:
            entry, mode, *values = args
            resolve = constants.get if mode == "LocalSizeId" else _literal
            modes[entry][mode.removesuffix("Id")] = [resolve(v) for v in values]
    # BuiltIn WorkgroupSize overrides LocalSize, even when it needs specialization.
    composites = {key: args[1:] for key, args in decl["OpConstantComposite"]}
    builtins = {args[0]: [constants.get(v) for v in composites.get(args[0], [])]
                for _, args in decl["OpDecorate"] if args[1:] == ["BuiltIn", "WorkgroupSize"]}
    return modes, builtins


def _local_size(mode, builtins, bodies, single_entry):
    if builtins:
        # A linked module may have a different WorkgroupSize constant for each entry.
        used = (builtins.keys() if single_entry else
                {v for body in bodies for _, _, args in body for v in args if v in builtins})
        if len(used) > 1:
            return []  # ambiguous, not a reason to pick the first declaration
        if used:
            return builtins[next(iter(used))]
    return mode.get("LocalSize", [])


def _geometry(size, width):
    if len(size) != 3 or not all(n and n < 2**32 for n in size):
        return None
    threads = math.prod(size)
    occ = {"local_size": size, "threads_per_workgroup": threads, "prov": "modeled",
           "basis": "static workgroup lane fill, not resident occupancy"}
    if type(width) is int and 0 < width <= 128 and width & (width - 1) == 0:
        occ.update(kernel_counters.subgroups(threads, width))
    else:
        occ["scenarios"] = [kernel_counters.subgroups(threads, w) for w in (32, 64)]
    return occ


def _pressure(body):
    """Linear live ranges of function-local SSA values. Labels, types and module constants are not temporaries."""
    local = {result for result, op, _ in body if result and op != "OpLabel"}
    live = set()
    peak = across = 0
    for result, op, args in reversed(body):
        if op == "OpControlBarrier":
            across = max(across, len(live))
        live.discard(result)
        live.update(arg for arg in args if arg in local)
        peak = max(peak, len(live))
    return peak, across


def _diagnose(bodies, constants):
    scopes = Counter()
    memory = subgroup = peak = across = 0
    for body in bodies:
        live, spanning = _pressure(body)
        peak, across = max(peak, live), max(across, spanning)
        for _, op, args in body:
            if op == "OpControlBarrier":
                if len(args) != 3:
                    raise ValueError("malformed OpControlBarrier")
                scopes[constants.get(args[0])] += 1
            elif op == "OpMemoryBarrier":
                if len(args) != 2:
                    raise ValueError("malformed OpMemoryBarrier")
                memory += 1
            elif op.startswith(("OpGroupNonUniform", "OpSubgroup")):
                subgroup += 1
    counters = {"subgroup_ops": subgroup, "barriers": scopes.total() + memory,
                "control_barriers": scopes.total(), "memory_barriers": memory}
    if None not in scopes:  # SPIR-V Scope: Workgroup = 2, Subgroup = 3
        counters.update(workgroup_barriers=scopes[2], subgroup_barriers=scopes[3])
    pressure = {"prov": "modeled", "basis": "linear SSA estimate per function; ignores control flow and call overlap",
                "peak_live_ids": peak, "live_across_barrier": across}
    return counters, pressure


def analyze(text, width=None):
    """Per-entry geometry and static evidence. Never resolve specialization constants to their defaults."""
    functions, decl = _functions(_instructions(text))
    if not decl["OpMemoryModel"]:
        raise ValueError("missing SPIR-V memory model")  # every module has one, so this text is only a part
    constants = {key: _literal(args[1]) for key, args in decl["OpConstant"] if len(args) == 2}
    modes, builtins = _modes(decl, constants)
    for _, args in decl["OpEntryPoint"]:
        if len(args) < 3 or args[0] != "GLCompute" or not args[2].startswith('"'):
            continue
        entry, name = args[1], args[2][1:-1]
        mode = modes[entry]
        bodies = list(_reachable(functions, entry))
        size = _local_size(mode, builtins, bodies, len(decl["OpEntryPoint"]) == 1)
        geometry = _geometry(size, width if width is not None else mode.get("SubgroupSize", [None])[0])
        counters, pressure = _diagnose(bodies, constants)
        yield name or entry, geometry, counters, pressure
