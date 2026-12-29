"""Static barrier sites per GLCompute entry point in spirv-dis output."""

import re
from collections import Counter

from coreglass import kernel_counters
from coreglass.xray_common import _comp, _src

# OpSource and OpString can contain newlines, semicolons and even whole instructions.
_TOKEN = re.compile(r';[^\n]*|"(?:[^"\\]++|\\.)*+"|[^\s;"]+|\n|"', re.DOTALL)
_EXECUTION_SCOPE = {"2": "workgroup_barriers", "3": "subgroup_barriers"}


def _instructions(text):
    words = []
    for match in _TOKEN.finditer(text):
        token = match[0]
        if token == '"':
            raise ValueError("unterminated SPIR-V string")
        if token == "\n":
            if words:
                yield words
                words = []
        elif not token.startswith(";"):
            words.append(token)
    if words:
        yield words


def _scan(text):
    entries, scopes, functions = [], {}, {}
    has_memory_model = False
    function = None
    for words in _instructions(text):
        result = None
        if len(words) >= 3 and words[1] == "=":
            result = words[0]
            words = words[2:]
        op = words[0]
        if op == "OpMemoryModel" and len(words) == 3:
            has_memory_model = True
        elif op == "OpEntryPoint" and len(words) > 1 and words[1] == "GLCompute":
            if len(words) < 4 or not words[3].startswith('"'):
                raise ValueError("incomplete SPIR-V compute entry point")
            name = re.sub(r"\\(.)", r"\1", words[3][1:-1])
            entries.append((words[2], name or words[2]))
        elif op == "OpConstant" and len(words) == 3 and words[2] in _EXECUTION_SCOPE:
            # Never fold an OpSpecConstant default: the pipeline can override it.
            scopes[result] = _EXECUTION_SCOPE[words[2]]
        elif op == "OpFunction":
            if function is not None or not result or result in functions:
                raise ValueError("invalid SPIR-V function boundary")
            function = result
        elif op == "OpLabel" and function is not None and function not in functions:
            # A declaration without a body cannot prove zero barriers.
            functions[function] = set(), Counter()
        elif op == "OpFunctionEnd":
            function = None
        elif op in ("OpFunctionCall", "OpControlBarrier", "OpMemoryBarrier"):
            if function not in functions:
                raise ValueError(f"SPIR-V {op} outside a function body")
            callees, counts = functions[function]
            if op == "OpFunctionCall" and len(words) >= 3:
                callees.add(words[2])
            elif op == "OpMemoryBarrier" and len(words) == 3:
                counts["memory_barriers"] += 1
            elif op == "OpControlBarrier" and len(words) == 4:
                counts["control_barriers"] += 1
                counts[scopes.get(words[1], "unresolved")] += 1
            else:
                raise ValueError(f"invalid SPIR-V {op} operands")
    if function is not None:
        raise ValueError("missing SPIR-V OpFunctionEnd")
    return entries if has_memory_model else [], functions


def _sites(entry, functions):
    pending, seen, totals = [entry], set(), Counter()
    while pending:
        function = pending.pop()
        if function in seen:
            continue
        if function not in functions:
            raise ValueError(f"missing SPIR-V function body for {function}")
        seen.add(function)
        callees, counts = functions[function]
        pending.extend(callees)
        totals.update(counts)
    return totals


def _spirv_barriers(text, path):
    entries, functions = _scan(text)
    if not entries:
        return None
    src = _src(path)
    flags = ["Static SPIR-V sites count each reachable function once per compute entry, not runtime executions or stalls."]
    compiled, kernels = [], []
    for entry, name in entries:
        totals = _sites(entry, functions)
        counters = {key: totals[key] for key in ("control_barriers", "memory_barriers")}
        if totals["unresolved"]:
            flags.append(f"{name}: unresolved OpControlBarrier execution scope; no workgroup/subgroup split.")
        else:
            counters.update((key, totals[key]) for key in _EXECUTION_SCOPE.values())
        kernels.extend(kernel_counters.kernel(name, src, **counters))
        for key, count in counters.items():
            label = kernel_counters.COUNTERS[key][0]
            unit = "site" if count == 1 else "sites"
            compiled.append(_comp("gpu", f"{name}: {label}", count, unit, src, prov="modeled"))
    return {"tool": "vulkan", "kind": "spirv-barriers", "attribution": [], "headroom": [],
            "flags": flags, "compile": compiled, "kernels": kernels}
