"""Integrity guards for compile storms, benchmark claims and quant manifests.

Workbook #75 (#14139, PreTrainBench clean-room findings):
  - `scan_int_attr_guards` is the static half of the torch.compile
    integer-attribute recompile-storm detector: a `self.<attr> <cmp> <int>`
    comparison inside a compiled function makes dynamo specialize on the
    attribute value, so every distinct int recompiles the graph — the
    PreTrainBench `self.layer_idx == 0` case collapsed H100 TFLOPS from
    265 to 91 until the index was converted to a boolean flag.
  - `recompile_storm` is the runtime half: it reads a dynamo recompiles
    log (TORCH_LOGS=recompiles or TORCH_COMPILE_DEBUG output, or a plain
    list of recompile/guard-failure lines) and flags any code object that
    recompiled at or past dynamo's cache limit (default 8) plus every
    guard-failure reason that names an integer-attribute comparison.
  - `iso_token_guard` flags a speedup claim that is iso-token only —
    equal token counts across arms with no wall-clock throughput parity
    evidence — the apples-to-oranges the Iso-Time critique warns about.

Workbook #76 (#14172, RedHatAI 3-layer DFlash2 for Inkling-2-Mini):
  - `quant_manifest_guard` verifies a selective-FP8 quantization manifest:
    conv projections, candidate selectors and norm layers must stay
    BF16/FP32. An FP8/INT4 row on one of those tensors silently collapses
    draft acceptance.
"""

from __future__ import annotations

import ast
import re

# dynamo's default per-code-object recompile budget (torch._dynamo
# config.cache_size_limit). At or past it the graph falls back to eager and
# every further specialization is pure cost.
DEFAULT_RECOMPILE_LIMIT = 8

# Comparison operators dynamo installs value guards on. Membership and
# containment specialize the same way, so they count too.
_INT_GUARD_OPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
                  ast.In, ast.NotIn)


def _torch_compile_decorated(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr == "compile":
            return True
        if isinstance(target, ast.Name) and target.id in ("compile", "torch_compile"):
            return True
    return False


def _nn_module_class(node: ast.ClassDef) -> bool:
    for base in node.bases:
        if isinstance(base, ast.Attribute) and base.attr == "Module":
            return True
        if isinstance(base, ast.Name) and base.id in ("Module", "nn_Module"):
            return True
    return False


def _self_int_cmp(node: ast.AST) -> str | None:
    """`self.<attr> <op> <int>` (or `<int> <op> self.<attr>`) -> the attr name."""
    if not isinstance(node, ast.Compare) or len(node.ops) != len(node.comparators):
        return None
    sides = [node.left, *node.comparators]
    ops = node.ops
    for i, op in enumerate(ops):
        if not isinstance(op, _INT_GUARD_OPS):
            continue
        a, b = sides[i], sides[i + 1]
        # `self.attr in [ints]` and `<int> == self.attr` both specialize the
        # attribute; `<int> in self.attr` guards the container, not an int.
        orders = [(a, b)] if isinstance(op, (ast.In, ast.NotIn)) else [(a, b), (b, a)]
        for attr_side, lit_side in orders:
            if not (isinstance(attr_side, ast.Attribute)
                    and isinstance(attr_side.value, ast.Name)
                    and attr_side.value.id == "self"):
                continue
            if (isinstance(lit_side, ast.Constant)
                    and isinstance(lit_side.value, int)
                    and not isinstance(lit_side.value, bool)):
                return attr_side.attr
            if (isinstance(lit_side, (ast.List, ast.Tuple, ast.Set))
                    and lit_side.elts
                    and all(isinstance(e, ast.Constant)
                            and isinstance(e.value, int)
                            and not isinstance(e.value, bool)
                            for e in lit_side.elts)):
                return attr_side.attr
    return None


def scan_int_attr_guards(source: str, path: str = "<source>") -> list[dict]:
    """Static scan of one Python source file for integer-attribute dynamo
    guards: `self.<attr> <cmp> <int>` comparisons inside torch.compile'd
    functions and `nn.Module` methods. Returns findings with file, line,
    function, attribute and the offending expression."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [{"file": path, "line": e.lineno or 0, "func": "?",
                 "attr": "?", "expr": "<unparseable>",
                 "note": f"source does not parse: {e.msg}"}]
    findings = []

    def walk_body(nodes, func_name, hot):
        if not hot:
            return
        stack = list(nodes)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef, ast.Lambda)):
                continue  # nested scope: visit() scans it with its own context
            attr = _self_int_cmp(node)
            if attr:
                seg = ast.get_source_segment(source, node) or "?"
                findings.append({
                    "file": path, "line": node.lineno, "func": func_name,
                    "attr": attr, "expr": " ".join(seg.split()),
                    "note": "dynamo specializes on the int attribute value — "
                            "one recompile per distinct value; hoist to a "
                            "boolean flag set once on the module"})
            stack.extend(ast.iter_child_nodes(node))

    def visit(node, hot, func_name):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                # methods under an nn.Module can be inlined into a
                # compiled forward; __init__ runs at construction and is
                # never traced, so its comparisons cannot recompile.
                visit(child, hot or _nn_module_class(child), func_name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_hot = (hot and child.name != "__init__") \
                          or _torch_compile_decorated(child)
                walk_body(child.body, child.name, fn_hot)
                visit(child, fn_hot, child.name)
            else:
                visit(child, hot, func_name)

    visit(tree, False, "?")
    return findings


_RECOMPILE_LINE = re.compile(
    r"recompil", re.IGNORECASE)
_GUARD_REASON = re.compile(
    r"self['\"\]]*\s*(?:\.\s*|\[\s*['\"])([A-Za-z_]\w*)['\"]?\s*\]?\s*"
    r"(?:(?:==|!=|<=?|>=?)\s*-?\d+|(?:not\s+in|in)\s*\[\s*-?\d+)", re.IGNORECASE)
_FUNC_NAME = re.compile(
    r"(?:function|fn|code object|frame)\s+[`'\"]?([\w.<>]+)", re.IGNORECASE)


def int_guard_attr(text: str) -> str | None:
    """The attribute name in a `self.<attr> == <int>`-style guard expression,
    or None. Accepts plain `self.x`, dynamo `L['self'].x` and `self["x"]`
    spellings."""
    m = _GUARD_REASON.search(text)
    return m.group(1) if m else None


def recompile_records(text: str) -> list[dict]:
    """Structured rows out of dynamo recompile/guard-failure log text:
    [{name, recompiles, guard_failures}]. Guard-failure lines that cannot be
    tied to a function land on the "?" row."""
    by_name: dict[str, dict] = {}
    for line in text.splitlines():
        attr = int_guard_attr(line)
        is_recompile = _RECOMPILE_LINE.search(line)
        if not attr and not is_recompile:
            continue
        fn = _FUNC_NAME.search(line)
        name = fn.group(1) if fn else "?"
        rec = by_name.setdefault(
            name, {"name": name, "recompiles": 0, "guard_failures": []})
        if is_recompile:
            rec["recompiles"] += 1
        if attr and line.strip() not in rec["guard_failures"]:
            rec["guard_failures"].append(line.strip())
    return list(by_name.values())


def recompile_storm(text: str, *, limit: int = DEFAULT_RECOMPILE_LIMIT) -> tuple[bool, list[str]]:
    """Runtime half of the detector. Reads dynamo recompile/guard-failure
    log text; returns (ok, reasons). A code object at or past `limit`
    recompiles is a storm, and every guard-failure line that names a
    `self.<attr> == <int>` comparison points at the fix."""
    if limit <= 0:
        raise ValueError("recompile limit must be positive")
    reasons = []
    for rec in recompile_records(text):
        if rec["recompiles"] >= limit:
            reasons.append(
                f"{rec['name']}: {rec['recompiles']} recompiles at limit "
                f"{limit} — cache-limit storm, the graph runs eager past "
                "the budget")
    attrs = {int_guard_attr(g) for r in recompile_records(text)
             for g in r["guard_failures"]}
    for attr in sorted(a for a in attrs if a):
        reasons.append(
            f"guard on integer attribute self.{attr} — specialize once as a "
            "boolean flag instead of recompiling per int value")
    return not reasons, reasons


def iso_token_guard(claim: dict) -> tuple[bool, list[str]]:
    """(ok, reasons) for a speedup-claim record. `claim` names baseline and
    candidate arms (`baseline`/`candidate` or a two-entry `arms` list), each
    with `tokens` and optional `wall_s`/`wall_ms`, plus an optional `speedup`
    or `claim` field. Iso-token evidence (equal token counts) without
    wall-clock throughput parity fails the guard."""
    if not isinstance(claim, dict):
        return False, ["claim record must be a JSON object"]
    if "baseline" in claim and "candidate" in claim:
        arms = [("baseline", claim["baseline"]), ("candidate", claim["candidate"])]
    else:
        rows = claim.get("arms")
        if not isinstance(rows, list) or len(rows) < 2:
            return False, ["claim names fewer than two arms — nothing to compare"]
        arms = [(r.get("name", f"arm{i}") if isinstance(r, dict) else f"arm{i}", r)
                for i, r in enumerate(rows[:2])]
    for name, arm in arms:
        if not isinstance(arm, dict):
            return False, [f"{name} arm is not a record"]
    toks = [a.get("tokens") for _n, a in arms]
    if not all(isinstance(t, (int, float)) and not isinstance(t, bool)
               and t > 0 for t in toks):
        return False, ["every arm needs a positive token count"]
    iso_token = toks[0] == toks[1]

    def wall_s(arm):
        if isinstance(arm.get("wall_s"), (int, float)) and not isinstance(arm["wall_s"], bool) and arm["wall_s"] > 0:
            return float(arm["wall_s"])
        if isinstance(arm.get("wall_ms"), (int, float)) and not isinstance(arm["wall_ms"], bool) and arm["wall_ms"] > 0:
            return float(arm["wall_ms"]) / 1000.0
        return None

    walls = [wall_s(a) for _n, a in arms]
    claimed = claim.get("speedup", claim.get("claim"))
    reasons = []
    if iso_token and None in walls:
        reasons.append(
            "iso-token comparison with no wall-clock on at least one arm — "
            "an equal-token speedup says nothing about iso-time throughput")
    if all(w is not None for w in walls):
        rates = [t / w for t, w in zip(toks, walls)]
        realized = rates[1] / rates[0] if rates[0] else 0.0
        if isinstance(claimed, (int, float)) and claimed > 1.0 and realized <= 1.0:
            reasons.append(
                f"claimed {claimed}x but wall-clock throughput parity is "
                f"{realized:.3f}x — iso-token only, no iso-time speedup")
        elif isinstance(claimed, (int, float)) and realized < claimed * 0.9:
            reasons.append(
                f"claimed {claimed}x but realized wall-clock throughput is "
                f"{realized:.3f}x — iso-token evidence overstates the claim")
    return not reasons, reasons


# Tensors that must stay full-precision in a selectively quantized drafter:
# DFlash2 conv kernel projections, the candidate selector, and every norm.
PROTECTED_NAME_PATTERNS = (
    "kernel_projection", "candidate_selector", "selector", "conv", "norm",
)

_QUANT_DTYPE = re.compile(
    r"fp8|fp4|float8|float4|int4|int8|uint4|uint8|nf4|w4|w8|q4|q8|e4m3|e5m2|mxfp|nvfp",
    re.IGNORECASE)


def quant_manifest_entries(manifest: dict) -> list[tuple[str, str | None]]:
    """(name, dtype) pairs out of the manifest shapes producers emit:
    {"layers"|"tensors": [{"name", "dtype"|"quant"|"precision"}]},
    a flat {name: dtype} mapping, or a bare [{"name", "dtype"}] list."""
    rows = manifest if isinstance(manifest, list) else (
        manifest.get("layers") or manifest.get("tensors")
        if isinstance(manifest, dict) else None)
    if isinstance(rows, list):
        out = []
        for r in rows:
            if isinstance(r, dict) and isinstance(r.get("name"), str):
                out.append((r["name"], r.get("dtype") or r.get("quant")
                            or r.get("precision")))
        return out
    if isinstance(manifest, dict) and all(isinstance(v, str) for v in manifest.values()):
        return [(k, v) for k, v in manifest.items()]
    return []


def quant_manifest_guard(manifest, *, protected=PROTECTED_NAME_PATTERNS) -> tuple[bool, list[str]]:
    """(ok, violations) for a selective-quantization manifest. Protected
    tensors (conv / selector / norm / kernel projection) must carry a
    full-precision dtype; a quantized dtype on one is a violation, and a
    missing dtype on one is unverified — never silently passed. An empty
    manifest fails closed."""
    entries = quant_manifest_entries(manifest)
    if not entries:
        return False, ["manifest carries no (name, dtype) entries — nothing verified"]
    violations = []
    for name, dtype in entries:
        low = name.lower()
        if not any(p in low for p in protected):
            continue
        if dtype is None:
            violations.append(f"{name}: no dtype recorded — protected tensor unverified")
        elif _QUANT_DTYPE.search(str(dtype)):
            violations.append(
                f"{name}: {dtype} on a protected tensor — conv/selector/norm "
                "must stay BF16/FP32 or draft acceptance collapses")
    return not violations, violations
