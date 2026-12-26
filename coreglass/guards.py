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

Workbook #88 (#14252, TensorLean PTX semantics — lean/PtxSem):
  - `ptx_static_guard` is a <1s pre-merge RSI-1 gate over CUDA source and
    PTX text, covering the three bug classes TensorLean's sm_120/sm_121
    formal model pins down:
    * `scan_int32_index` — signed 32-bit stride/offset arithmetic feeding
      addressing (`mad.lo.s32`/`mul.lo.s32` truncate at 2^31; TensorLean
      models them as wrap-at-width while `mul.wide`/`mad.wide` widen).
      At 1M-token contexts `token * kv_stride` crosses 2^31.
    * `scan_async_sync` — async-proxy hazards: `tcgen05.mma/cp` with no
      `tcgen05.commit` (the mbarrier never arrives), `tcgen05.alloc`
      without `dealloc`, `cp.async.bulk`/`st.bulk` with no
      `commit_group`/`wait_group`, `complete_tx` bulk copies issued
      before any `expect_tx`, generic-proxy stores feeding async-proxy
      reads with no `fence.proxy.async`, and `elect.sync` mixed with
      manual `%laneid` election.
    * `scan_kv_boundary` — division/modulo by a KV/sequence-length bound
      with no zero guard (the empty-context case TensorLean's FA3 and
      paged-MQA specs split out explicitly), and scale/dequant buffers
      read through vectorized or TMA/bulk paths with no alignment check.
"""

from __future__ import annotations

import ast
import math
import re
from itertools import pairwise
import struct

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
    seen: dict[str, set] = {}
    for line in text.splitlines():
        low = line.lower()
        # "recompil" and "self" are literal prefixes every accepted line
        # carries: substring gates skip the regexes on noise lines.
        is_recompile = "recompil" in low
        attr = int_guard_attr(line) if "self" in low else None
        if not attr and not is_recompile:
            continue
        fn = _FUNC_NAME.search(line)
        name = fn.group(1) if fn else "?"
        rec = by_name.setdefault(
            name, {"name": name, "recompiles": 0, "guard_failures": []})
        if is_recompile:
            rec["recompiles"] += 1
        if attr:
            stripped = line.strip()
            if stripped not in seen.setdefault(name, set()):
                seen[name].add(stripped)
                rec["guard_failures"].append(stripped)
    return list(by_name.values())


def recompile_storm(text: str, *, limit: int = DEFAULT_RECOMPILE_LIMIT,
                    records: list | None = None) -> tuple[bool, list[str]]:
    """Runtime half of the detector. Reads dynamo recompile/guard-failure
    log text; returns (ok, reasons). A code object at or past `limit`
    recompiles is a storm, and every guard-failure line that names a
    `self.<attr> == <int>` comparison points at the fix. `records` accepts
    a `recompile_records` result the caller already computed."""
    if limit <= 0:
        raise ValueError("recompile limit must be positive")
    if records is None:
        records = recompile_records(text)
    reasons = []
    for rec in records:
        if rec["recompiles"] >= limit:
            reasons.append(
                f"{rec['name']}: {rec['recompiles']} recompiles at limit "
                f"{limit} — cache-limit storm, the graph runs eager past "
                "the budget")
    attrs = {int_guard_attr(g) for r in records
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
        for key, scale in (("wall_s", 1.0), ("wall_ms", 1000.0)):
            v = arm.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                try:
                    s = float(v) / scale
                except OverflowError:
                    return None
                return s if math.isfinite(s) else None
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
    if isinstance(manifest, dict):
        # `xray` knows a manifest by its "schema". That key names the format and is no tensor: counted as one, it made
        # a manifest without any tensor pass.
        flat = {k: v for k, v in manifest.items() if k != "schema"}
        if all(isinstance(v, str) for v in flat.values()):
            return list(flat.items())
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

# ---------------------------------------------------------------------------
# Workbook #88: static PTX/kernel bug-pattern gate (TensorLean lean/PtxSem)
# ---------------------------------------------------------------------------
#
# Each scanner returns [{file, line, rule, detail}]. They run over CUDA C++
# source and PTX text alike — the instruction spellings come from
# TensorLean's Syntax.lean constructors.

_PTX_SRC_EXT = (".cu", ".cuh", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".ptx")

# Index/offset-shaped identifiers: arithmetic on one of these in 32 bits is a
# 2^31 wrap candidate (token * kv_stride at 1M context).
_IDX_NAME = re.compile(
    r"off|idx|index|pos|stride|token|seq|kv|row|col|elem|elt|tid", re.I)

# PTX: a low-half .s32/.u32 product or sum is the wrap site (TensorLean models
# mul.lo/mad.lo as wrap-at-width; mul.wide/mad.wide are the safe forms).
_PTX_INT32_OP = re.compile(
    r"^\s*(mul|mad|add|sub)\.lo\.(s32|u32)\s+(%r\d+)\s*,")
_PTX_ADDR_USE = re.compile(r"\[[^\]]*(%r\d+)\b")
_PTX_WIDE_CVT = re.compile(r"^\s*cvt\.u64\.(s32|u32)\s+%rd\d+\s*,\s*(%r\d+)")


def _strip_comments(lines):
    """Drop // and /* */ comments so pattern hits are real code."""
    out, in_block = [], False
    for ln in lines:
        s = ln
        if in_block:
            end = s.find("*/")
            if end < 0:
                out.append("")
                continue
            s, in_block = s[end + 2:], False
        while "/*" in s:
            i = s.find("/*")
            j = s.find("*/", i + 2)
            if j < 0:
                s, in_block = s[:i], True
                break
            s = s[:i] + s[j + 2:]
        cut = s.find("//")
        out.append(s[:cut] if cut >= 0 else s)
    return out


def scan_int32_index(source: str, path: str = "<source>") -> list[dict]:
    """Signed/unsigned 32-bit index arithmetic feeding memory addressing.

    PTX: `mul.lo|mad.lo|add|sub .s32|.u32` results that land in a `[...]`
    address operand or a `cvt` up to a 64-bit register. CUDA source:
    `int`/`int32_t` index-named locals assigned a product, and narrowing
    `(int)`/`(int32_t)` casts over a product or wide value.
    """
    lines = _strip_comments(source.splitlines())
    is_ptx = bool(re.search(r"^\s*\.version\b|^\s*(mul|mad)\.lo\.", source, re.M))
    findings = []
    if is_ptx:
        narrow = {}  # %rN -> (lineno, op text)
        for i, ln in enumerate(lines, 1):
            m = _PTX_INT32_OP.match(ln)
            if m:
                narrow[m.group(3)] = (i, ln.strip())
            a = _PTX_ADDR_USE.search(ln)
            c = _PTX_WIDE_CVT.match(ln)
            for reg in (([a.group(1)] if a else [])
                        + ([c.group(2)] if c else [])):
                if reg in narrow:
                    oi, otext = narrow[reg]
                    findings.append({
                        "file": path, "line": oi, "rule": "int32-index-wrap",
                        "detail": f"{otext} — {reg} is 32-bit low-half "
                                  f"arithmetic feeding addressing; "
                                  f"token*stride wraps at 2^31, use .wide",
                    })
                    del narrow[reg]
    else:
        decl = re.compile(
            r"\b(?:unsigned\s+)?(?:int|int32_t|uint32_t)\s+"
            r"(\w*(?:off|idx|index|pos|stride|token|seq|kv|row|col|elem|elt)\w*)"
            r"\s*=\s*([^;]*\*[^;]*);", re.I)
        cast = re.compile(r"\((?:int|int32_t|uint32_t)\)\s*\([^)]*(?:\*|size_t"
                          r"|int64_t|uint64_t|long\s+long)")
        for i, ln in enumerate(lines, 1):
            if decl.search(ln):
                findings.append({
                    "file": path, "line": i, "rule": "int32-index-wrap",
                    "detail": ln.strip() + " — 32-bit index product wraps at "
                                         "2^31; use int64_t/size_t"})
            elif cast.search(ln):
                findings.append({
                    "file": path, "line": i, "rule": "int32-narrow-cast",
                    "detail": ln.strip() + " — narrowing cast over a "
                                           "product/wide value wraps at 2^31"})
    return findings


# TensorLean Syntax.lean spellings (sm_90/100/120/121 async-proxy family):
#   st.bulk{.weak}, mbarrier.init|arrive{.expect_tx}|expect_tx|try_wait|
#   test_wait.parity, cp.async.bulk.*, elect.sync, fence.proxy.async,
#   tcgen05.alloc|dealloc|mma|commit|cp, cp.async.bulk.commit_group
_MBAR_WAIT = re.compile(r"\bmbarrier\.(?:try_wait|test_wait)\b")
_MBAR_PRODUCER = re.compile(
    r"\bmbarrier\.(?:arrive|expect_tx)\b|mbarrier::complete_tx")
_MBAR_EXPECT = re.compile(r"\bmbarrier\.(?:expect_tx|arrive\.expect_tx)\b")
_BULK_COPY = re.compile(r"\b(?:cp\.async\.bulk|cp\.reduce\.async\.bulk)\b")
_BULK_COMPLETE = re.compile(r"\bcp\.async\.bulk\.commit_group\b")
_BULK_WAIT = re.compile(r"\bcp\.async\.bulk\.wait_group\b")
_TC_ISSUE = re.compile(r"\btcgen05\.(?:mma|cp)\b")
_TC_COMMIT = re.compile(r"\btcgen05\.commit\b")
_TC_ALLOC = re.compile(r"\btcgen05\.alloc\b")
_TC_DEALLOC = re.compile(r"\btcgen05\.dealloc\b")
_ST_BULK = re.compile(r"\bst\.bulk\b")
_FENCE_ASYNC = re.compile(r"\bfence\.proxy\.async\b")
_ELECT = re.compile(r"\belect\.sync\b")
_LANEID_CMP = re.compile(
    r"\blaneid\b|setp\.(?:eq|ne)\.[su]32\s+%p\w*\s*,\s*%laneid\s*,\s*0", re.I)
# Generic-proxy writers: plain C stores through pointers and PTX
# st.global/shared, red, atom — the proxy fence.proxy.async must separate
# them from async-proxy consumers (TMA bulk copies, tcgen05).
_GENERIC_ST = re.compile(
    r"\bst\.(?:weak\.)?(?:global|shared)|\b(?:red|atom)\.(?:\w+\.)*"
    r"(?:global|shared)|\*[\w.\]\[\-<>]+\s*=(?!=)")


def scan_async_sync(source: str, path: str = "<source>") -> list[dict]:
    """sm_120/sm_121 async-proxy sync hazards.

    Pairing/order rules, per file: tcgen05.mma/cp need a tcgen05.commit;
    tcgen05.alloc needs a dealloc; cp.async.bulk/st.bulk need
    commit_group + wait_group; complete_tx bulk copies must be preceded
    by expect_tx; generic-proxy stores feeding async-proxy ops need
    fence.proxy.async; mbarrier waits need a producer; elect.sync must
    not mix with manual %laneid election.
    """
    lines = _strip_comments(source.splitlines())

    def first(rx):
        for i, ln in enumerate(lines, 1):
            if rx.search(ln):
                return i
        return None

    def any_(rx):
        return any(rx.search(ln) for ln in lines)

    findings = []

    def hit(line, rule, detail):
        findings.append({"file": path, "line": line, "rule": rule,
                         "detail": detail})

    tc_issue = first(_TC_ISSUE)
    if tc_issue and not any_(_TC_COMMIT):
        hit(tc_issue, "tcgen05-no-commit",
            "tcgen05.mma/cp issued with no tcgen05.commit — the mbarrier "
            "never arrives, every waiter hangs")
    tc_alloc = first(_TC_ALLOC)
    if tc_alloc and not any_(_TC_DEALLOC):
        hit(tc_alloc, "tcgen05-alloc-leak",
            "tcgen05.alloc with no tcgen05.dealloc — tensor-memory columns "
            "leak, later kernels see alloc exhaustion")
    bulk = first(_BULK_COPY)
    if bulk and not any_(_BULK_COMPLETE):
        hit(bulk, "bulk-no-commit-group",
            "cp.async.bulk issued with no cp.async.bulk.commit_group — "
            "wait_group can never observe completion")
    st_bulk = first(_ST_BULK)
    if st_bulk and not (any_(_BULK_COMPLETE) or any_(_BULK_WAIT)):
        hit(st_bulk, "st-bulk-unordered",
            "st.bulk with no commit_group/wait_group — shared-memory "
            "visibility is unordered")
    if bulk:
        expect = first(_MBAR_EXPECT)
        complete_tx = first(re.compile(
            r"cp\.(?:async\.bulk|reduce\.async\.bulk)[^\n]*mbarrier::complete_tx"))
        if complete_tx and (expect is None or expect > complete_tx):
            hit(complete_tx, "expect-tx-order",
                "complete_tx bulk copy issued before any "
                "mbarrier.expect_tx/arrive.expect_tx — tx bytes never "
                "posted, try_wait phase never flips")
    wait = first(_MBAR_WAIT)
    if wait and not any_(_MBAR_PRODUCER):
        hit(wait, "mbarrier-no-producer",
            "mbarrier try_wait/test_wait with no arrive, expect_tx or "
            "complete_tx producer in the file — the wait spins forever")
    if (bulk or st_bulk or tc_issue) and not any_(_FENCE_ASYNC):
        gst = first(_GENERIC_ST)
        if gst:
            hit(gst, "no-async-proxy-fence",
                "generic-proxy store/red/atom shares memory with "
                "async-proxy ops and no fence.proxy.async — the async "
                "proxy may read stale data")
    elect = first(_ELECT)
    if elect:
        lane = first(_LANEID_CMP)
        if lane and lane != elect:
            hit(lane, "mixed-election",
                "elect.sync mixed with manual %laneid election in one "
                "file — pick one leader-election discipline")
    return findings


# Bound names whose zero case a kernel must check before dividing or
# dereferencing (FA3 num_splits, paged-MQA context_len — both zero for an
# empty context in the TensorLean specs).
_KV_BOUND = re.compile(
    r"\b(kv_len|context_len|seqlen_k|seq_len_kv|num_kv|n_kv|new_kv|"
    r"kv_seqlen|num_splits|n_splits|kv_tokens|num_pages|n_pages)\b")
_SCALE_BUF = re.compile(r"\b\w*(scale|dequant|quant)\w*\b", re.I)
_VEC_LOAD = re.compile(
    r"\b(?:ld\.global\.(?:v2|v4|nc)|ld\.volatile\.global|cp\.async\b|"
    r"cp\.async\.bulk\b|ld\.matrix\b)|"
    r"\((?:const\s+)?(?:float4|float2|half2|uint4|int4|uchar4|"
    r"__nv_bfloat162|double2|longlong2)\s*\*")
_ALIGN_CHECK = re.compile(r"align|% \s*16|%16|alignof|assert")


def scan_kv_boundary(source: str, path: str = "<source>") -> list[dict]:
    """Unaligned scale-buffer and empty-KV boundary checks.

    TensorLean's FA3/paged-MQA specs give an empty context one split and
    zero ceil_div(context_len, SPLIT) work — a kernel dividing by such a
    bound without a guard crashes. Scale factors reach tensor memory
    through aligned bulk/vector paths — a cast to float4/int4 or a
    cp.async source with no 16-byte check is the unaligned-scale class.
    """
    lines = _strip_comments(source.splitlines())
    findings = []
    bound_vars = set()
    for i, ln in enumerate(lines, 1):
        for m in _KV_BOUND.finditer(ln):
            bound_vars.add(m.group(1))
        div = re.search(r"[/%]\s*\(?\s*(\w+)", ln)
        if div and _KV_BOUND.fullmatch(div.group(1)):
            var = div.group(1)
            guarded = any(re.search(
                rf"\b{re.escape(var)}\b\s*(?:==|!=|<=|>=|<|>)\s*(?:0|1)\b"
                rf"|\b(?:if|assert|static_assert)\s*\([^)]*\b{re.escape(var)}\b",
                l2) for l2 in lines[:i - 1])
            if not guarded:
                findings.append({
                    "file": path, "line": i, "rule": "empty-kv-div",
                    "detail": ln.strip() + f" — '{var}' has no zero check "
                                         f"before this line; an empty "
                                         f"context divides by it"})
        if _SCALE_BUF.search(ln) and _VEC_LOAD.search(ln):
            name = _SCALE_BUF.search(ln).group(0)
            aligned = any(re.search(
                rf"{re.escape(name)}.*(?:align|% \s*16|%16)|"
                rf"(?:align|% \s*16|%16|alignof).*{re.escape(name)}",
                l2) for l2 in lines[:i])
            if not aligned:
                findings.append({
                    "file": path, "line": i, "rule": "scale-align",
                    "detail": ln.strip() + f" — '{name}' reaches a vector/"
                                           f"bulk load with no 16-byte "
                                           f"alignment check"})
        if re.search(r"\b(?:k_cache|v_cache|kv_cache|k_ptr|v_ptr)\w*\s*\[",
                     ln) and bound_vars:
            guarded = any(re.search(
                rf"\b{re.escape(v)}\b\s*(?:==|!=|<=|>=|<|>)\s*(?:0|1)\b",
                l2) for v in bound_vars for l2 in lines[:i - 1])
            if not guarded:
                findings.append({
                    "file": path, "line": i, "rule": "empty-kv-deref",
                    "detail": ln.strip() + " — KV cache dereferenced with "
                                           "no empty-context bound check "
                                           "before this line"})
    return findings


def ptx_static_guard(source: str, path: str = "<source>") -> list[dict]:
    """All Workbook #88 static checks over one CUDA/PTX source text."""
    return (scan_int32_index(source, path)
            + scan_async_sync(source, path)
            + scan_kv_boundary(source, path))


# ---------------------------------------------------------------------------
# Workbook #179 — spec-verify cliff micro-profiler, ne00 alignment drops,
# DFlash host-copy prefill canary
# ---------------------------------------------------------------------------

SPEC_VERIFY_WIDTHS = tuple(range(1, 17))          # B=1..16 sweep
SPEC_VERIFY_CLIFF_RATIO = 1.15                    # +15% over the B=1 floor
NE00_ALIGNMENTS = (8, 16, 32, 64, 128, 256)       # ggml innermost-dim quanta
NE00_DROP_RATIO = 1.20                            # >20% slower than aligned


def spec_verify_plan() -> dict:
    """The B=1..16 spec-verify sweep a producer runs: for each draft width,
    one pass of the verifier over B proposed tokens; record wall ms per B.
    Receipt rows: {"batch": int, "ms": float} (+ optional "tok_s")."""
    return {"schema": "coreglass/spec-verify-plan/v1",
            "widths": list(SPEC_VERIFY_WIDTHS),
            "measure": "wall ms for one verify pass of B drafted tokens",
            "cliff": "first B whose wall ms regresses >= "
                     f"{SPEC_VERIFY_CLIFF_RATIO}x the floor below it"}


def spec_verify_cliff(rows, *, widths=SPEC_VERIFY_WIDTHS,
                      ratio=SPEC_VERIFY_CLIFF_RATIO) -> tuple[bool, list[str]]:
    """Detect the speculative-verify width cliff from a B=1..16 sweep.

    One verify pass over B drafted tokens is fixed-cost while the pass
    stays parallel — wall ms should hold ~flat as B grows. The cliff is
    the smallest B whose wall ms exceeds `ratio` x the fastest pass seen
    at any smaller width: the point where verify stops scaling (register
    pressure, shared-mem occupancy, wave quantization).

    rows: [{"batch": int, "ms": float} ...]. Missing widths, duplicate
    widths and non-finite times are reported, never silently skipped —
    a sweep with holes cannot support a cliff verdict.
    """
    findings = []
    by_b = {}
    for row in rows:
        try:
            b, ms = int(row["batch"]), float(row["ms"])
        except (KeyError, TypeError, ValueError) as e:
            findings.append(f"malformed row {row!r}: {e}")
            continue
        if b in by_b:
            findings.append(f"duplicate width B={b}")
        by_b[b] = ms
    missing = [b for b in widths if b not in by_b]
    if missing:
        findings.append(f"sweep missing widths {missing}")
    bad = [b for b, ms in by_b.items() if not (ms == ms and ms > 0)]
    if bad:
        findings.append(f"non-positive/non-finite ms at widths {sorted(bad)}")
    if findings:
        return False, findings
    cliff = None
    for b in sorted(by_b):
        floor = min((by_b[j] for j in by_b if j < b), default=None)
        if floor is not None and by_b[b] >= floor * ratio and cliff is None:
            cliff = b
    if cliff is None:
        return True, []
    out = {b: round(by_b[b] / b, 6) for b in sorted(by_b)}
    return False, [f"spec-verify cliff at B={cliff}: verify pass "
                   f"{by_b[cliff]:.4g} ms is >={ratio}x the "
                   f"{min(by_b.values()):.4g} ms floor",
                   f"per-token ms by width: {out}"]


def ne00_alignment_drops(rows, *, alignments=NE00_ALIGNMENTS,
                         ratio=NE00_DROP_RATIO) -> tuple[bool, list[str]]:
    """Detect ne[0]-width alignment drops in a kernel width sweep.

    rows: [{"ne0": int, "ms"|"tok_s"}]. Each width's alignment class is the
    largest quantum dividing it; rows in the top class (ne0 % 256 == 0 by
    default) trace the fast-path baseline. Every lower-class row is
    compared against the per-element cost interpolated between its
    bracketing baseline neighbors — slower than `ratio` x that curve is a
    width-alignment drop (the kernel left its vector path).
    """
    top = max(alignments)
    pts = []                                          # (ne0, cost, klass)
    for row in rows:
        try:
            ne0 = int(row["ne0"])
        except (KeyError, TypeError, ValueError):
            return False, [f"malformed row {row!r}: needs integer ne0"]
        if ne0 <= 0:
            return False, [f"row {row!r}: ne0 must be positive"]
        rate, ms = row.get("tok_s"), row.get("ms")
        if rate is not None:
            if not (float(rate) > 0):
                return False, [f"row {row!r}: tok_s must be positive"]
            cost = 1.0 / float(rate)
        elif ms is not None:
            if not (float(ms) > 0):
                return False, [f"row {row!r}: ms must be positive"]
            cost = float(ms) / ne0
        else:
            return False, [f"row {row!r}: needs ms or tok_s"]
        klass = max((a for a in alignments if ne0 % a == 0), default=0)
        pts.append((ne0, cost, klass))
    base = sorted((n, v) for n, v, k in pts if k == top)
    if not base:
        return False, [f"no rows at the top alignment class ({top}) to "
                       f"anchor the baseline"]
    findings = []
    for ne0, cost, klass in pts:
        if klass == top:
            continue
        below = [p for p in base if p[0] < ne0]
        above = [p for p in base if p[0] > ne0]
        if below and above:
            (n0, v0), (n1, v1) = below[-1], above[0]
            interp = v0 + (v1 - v0) * (ne0 - n0) / (n1 - n0)
        else:
            interp = (below[-1] if below else above[0])[1]
        if cost > interp * ratio:
            slower = f"{cost / interp:.2f}x slower" if interp > 0 else "no baseline"
            findings.append(f"ne0={ne0} (class {klass}): {cost:.4g} vs "
                            f"interpolated {interp:.4g} ({slower})")
    return not findings, findings


def dflash_hostcopy_canary(events) -> tuple[bool, list[str]]:
    """DFlash prefill must stay on-device: any host<->device copy landing
    inside the prefill span serializes the pipeline.

    events: [{"kind": ..., "phase"?, "t0"?, "t1"?}]. A copy is flagged when
    its phase == "prefill", or when it overlaps a marked prefill window —
    window bounds come from any event carrying "prefill_start"/"prefill_end"
    fields (the common trace convention), else events tagged phase="prefill"
    define the window by their min/max times.
    """
    copies = ("memcpy_h2d", "memcpy_d2h", "memcpy_dtoh", "memcpy_htod",
              "h2d", "d2h", "dtoh", "htod", "host_copy", "sync_copy")
    rows = [e for e in events
            if str(e.get("kind", "")).lower() in copies
            or "memcpy" in str(e.get("kind", "")).lower()]
    starts = [float(e["prefill_start"]) for e in events if "prefill_start" in e]
    ends = [float(e["prefill_end"]) for e in events if "prefill_end" in e]
    if starts and ends:
        win = (min(starts), max(ends))
        hits = [e for e in rows
                if e.get("t0") is not None and float(e["t0"]) < win[1]
                and float(e.get("t1", e["t0"])) > win[0]]
    else:
        hits = [e for e in rows if e.get("phase") == "prefill"]
    findings = [f"host copy inside prefill: {e.get('name', e.get('kind'))} "
                f"kind={e.get('kind')} t0={e.get('t0')}" for e in hits]
    return not findings, findings


# ---------------------------------------------------------------------------
# Workbook #181 — Mesa Honeykrisp/KosmicKrisp Vulkan timestamp query-pool
# guard, GDN split-invariance, DGX Spark CU_CTX_SCHED_BLOCKING_SYNC
# ---------------------------------------------------------------------------

VK_QUERY_POOL_MAX = 4096    # Honeykrisp/KosmicKrisp safe query-pool ceiling


def vulkan_timestamp_guard(spec) -> tuple[bool, list[str]]:
    """Mesa Honeykrisp/KosmicKrisp timestamp guard (Workbook #181).

    spec: {"query_pool_size"|"queries": int, "driver"?: str,
           "timestamps"?: [int|{"ns": int}]}.
    Checks: the timestamp query pool must stay <4096 queries, and a
    timestamp list with zero or duplicate values is evidence the pool
    wrapped — the receipt must then record "per_dispatch_cb" fallback
    (one command buffer + fresh query range per dispatch) or the timings
    are untrustworthy.
    """
    findings = []
    pool = spec.get("query_pool_size", spec.get("queries"))
    if pool is not None and int(pool) >= VK_QUERY_POOL_MAX:
        findings.append(f"query pool {pool} >= {VK_QUERY_POOL_MAX}: "
                        f"Honeykrisp/KosmicKrisp wrap risk — split the pool")
    fallback = bool(spec.get("per_dispatch_cb") or spec.get("cb_fallback"))
    ts = spec.get("timestamps")
    if ts is not None:
        vals = [float(t["ns"]) if isinstance(t, dict) else float(t) for t in ts]
        zeros = sum(1 for v in vals if v == 0)
        nonzero = [v for v in vals if v != 0]
        dups = len(nonzero) - len(set(nonzero))
        if zeros:
            findings.append(f"{zeros} zero timestamp(s): unread query slots — "
                            f"per-dispatch CB fallback required")
        if dups:
            findings.append(f"{dups} duplicated timestamp value(s): pool "
                            f"collision — per-dispatch CB fallback required")
        if (zeros or dups) and fallback:
            findings = [f for f in findings if "required" not in f]
    return not findings, findings


def _bits_list(t, where):
    """(dtype_bits_width, [ordered bit ints]) for a {dtype,shape,data} tensor —
    mirrors gate.py's NaN-is-NaN bitwise semantics without importing it."""
    dtype = t.get("dtype")
    if dtype not in ("f32", "f16", "bf16"):
        raise ValueError(f"{where}: dtype must be f32/f16/bf16")
    data = t.get("data")
    if not isinstance(data, list):
        raise ValueError(f"{where}: data must be a flat list")
    width = {"f32": 32, "f16": 16, "bf16": 16}[dtype]
    fmt = {"f32": "<f", "f16": "<e", "bf16": "<f"}[dtype]
    bits = []
    for v in data:
        if dtype == "bf16":                       # bf16 = top 16 bits of f32
            bits.append(struct.unpack("<H", struct.pack("<f", float(v))[2:])[0])
        else:
            bits.append(struct.unpack(f"<{'I' if width == 32 else 'H'}",
                                      struct.pack(fmt, float(v)))[0])
    return width, bits


def gdn_split_invariance(case, *, ulp_bound=0) -> tuple[bool, list[str]]:
    """Gated-DeltaNet split invariance (Workbook #181): the kernel's output
    must be invariant under the split/block factor it is launched with —
    case = {"outputs": [{"split": int, "tensor": {dtype,shape,data}}]}.
    Bitwise-identical by default; ulp_bound>0 relaxes to ULP distance."""
    outs = case.get("outputs")
    if not isinstance(outs, list) or len(outs) < 2:
        return False, ["need >= 2 outputs at different split factors"]
    splits = [o.get("split") for o in outs]
    if len(set(splits)) != len(splits):
        return False, [f"duplicate split factors {splits}"]
    try:
        ref_w, ref = _bits_list(outs[0]["tensor"], "outputs[0].tensor")
    except (ValueError, KeyError) as e:
        return False, [str(e)]
    findings = []
    for i, o in enumerate(outs[1:], 1):
        try:
            w, bits = _bits_list(o["tensor"], f"outputs[{i}].tensor")
        except (ValueError, KeyError) as e:
            findings.append(str(e))
            continue
        if w != ref_w or len(bits) != len(ref):
            findings.append(f"split {o['split']}: shape/dtype differs from "
                            f"split {outs[0]['split']}")
            continue
        if ulp_bound == 0:
            bad = sum(1 for a, b in zip(ref, bits) if a != b)
            if bad:
                findings.append(f"split {o['split']}: {bad} element(s) differ "
                                f"bitwise from split {outs[0]['split']}")
        else:
            sign = 1 << (ref_w - 1)
            full = (1 << ref_w) - 1

            def order(b):
                return b if b < sign else full - b

            bad = sum(1 for a, b in zip(ref, bits)
                      if abs(order(a) - order(b)) > ulp_bound)
            if bad:
                findings.append(f"split {o['split']}: {bad} element(s) beyond "
                                f"{ulp_bound} ULP from split {outs[0]['split']}")
    return not findings, findings


QWEN_GDN_BLOCK_SIZE = 528
QWEN_GDN_REFERENCE_SPLITS = 1


def gdn_parity_preset(case, *, block_size=QWEN_GDN_BLOCK_SIZE,
                      reference_split=QWEN_GDN_REFERENCE_SPLITS,
                      ulp_bound=0) -> tuple[bool, list[str]]:
    """Qwen GDN launch-config parity preset (block_size=528, num_splits=1
    reference arm).

    On top of `gdn_split_invariance`, the preset pins the case to the known
    Qwen GDN launch contract so a case file cannot silently validate a
    different kernel configuration:
      - every arm is launched at ``block_size`` (top-level ``block_size`` or
        per-output, all equal to 528), and
      - exactly one output is the ``num_splits`` reference arm (``split`` ==
        ``reference_split``), which anchors the bitwise/ULP comparison.
    """
    if not isinstance(case, dict):
        return False, ["case must be a JSON object"]
    outs = case.get("outputs")
    if not isinstance(outs, list) or not outs:
        return False, ["need an outputs list of {split, tensor} arms"]
    reasons = []
    bs = case.get("block_size")
    for i, o in enumerate(outs):
        # A per-output block_size is checked on its own: a top-level
        # block_size must not shadow a wrong per-output value.
        arm_bs = (o.get("block_size") if isinstance(o, dict) and "block_size" in o
                  else bs)
        if arm_bs != block_size:
            reasons.append(f"outputs[{i}]: block_size {arm_bs!r} != preset {block_size}")
    ref = [o for o in outs if isinstance(o, dict) and o.get("split") == reference_split]
    if len(ref) != 1:
        reasons.append(f"need exactly one num_splits={reference_split} reference arm, "
                       f"got {len(ref)}")
    if reasons:
        return False, reasons
    # Anchor the comparison on the num_splits=1 arm wherever it sits in the
    # file — gdn_split_invariance takes outputs[0] as the reference.
    ordered = dict(case)
    ordered["outputs"] = ref + [o for o in outs if o is not ref[0]]
    return gdn_split_invariance(ordered, ulp_bound=ulp_bound)


def spark_blocking_sync(receipt) -> tuple[bool, list[str]]:
    """DGX Spark (GB10) timing guard (Workbook #181): without
    CU_CTX_SCHED_BLOCKING_SYNC (or ctx flag SCHED_BLOCKING_SYNC) kernel
    launches retire asynchronously and wall-timed rows silently undercount.

    receipt: {"device"|"gpu": str, "env"?: {NAME: val},
              "ctx_flags"?: [str]}.
    """
    dev = str(receipt.get("device", receipt.get("gpu", ""))).lower()
    on_spark = any(k in dev for k in ("spark", "gb10", "gb100"))
    env = {str(k): str(v) for k, v in (receipt.get("env") or {}).items()}
    flags = {str(f).upper() for f in (receipt.get("ctx_flags") or [])}
    blocking = (env.get("CU_CTX_SCHED_BLOCKING_SYNC") in ("1", "true", "True")
                or "SCHED_BLOCKING_SYNC" in flags
                or "CU_CTX_SCHED_BLOCKING_SYNC" in flags)
    if not on_spark:
        return True, []
    if blocking:
        return True, []
    return False, ["Spark (GB10) receipt has no CU_CTX_SCHED_BLOCKING_SYNC: "
                   "launches may retire asynchronously — wall timings "
                   "undercount; set env or ctx flag and re-capture"]


# ---------------------------------------------------------------------------
# Workbook #186 (Shiftedx) — fp16-scale -> fp32-matmul promotion detector,
# use_ij_pos_encoding vision check
# ---------------------------------------------------------------------------

# scale-ish identifiers carry the dequant scale; promoting them per element
# inside the fp32 accumulation loop is both a numerics path change and a
# per-element conversion cost — promote once outside the loop instead.
_FP16_TYPE = r"(?:half|__half|float16_t|_Float16|ushort)"
_SCALE_NAME = re.compile(r"(?:scale|dmin|dmax|^ds?$|_ds?$)", re.IGNORECASE)
_FP16_DECL = re.compile(rf"\b{_FP16_TYPE}\s+([A-Za-z_]\w*)\b")
_PROMOTE_EXPR = re.compile(
    r"\b(?:float|static_cast\s*<\s*float\s*>|\(float\)|_Float32|cvt)"
    r"\s*\(?\s*([A-Za-z_]\w*)")
_ACC_LINE = re.compile(r"\b(?:acc|sum|acc_f32|accum)\w*\s*(?:\+?)=|\bfma\b|"
                       r"\+=")


def scan_fp16_scale_promotion(source: str, path: str = "<source>") -> list[dict]:
    """Workbook #186: fp16 scale -> fp32 matmul promotion detector.

    Flags the two promotion sites Shiftedx's MLX kernels hide in:

    * a `half`/`__half`/`float16_t`/`ushort` scale variable consumed inside
      an accumulation line (acc += / fma) — the fp16 scale is promoted to
      fp32 per element, silently changing the numerics path;
    * an explicit `float(scale)`/`static_cast<float>(scale)` /
      `cvt`-to-f32 inside a `for`/`while` loop body — a per-element promote
      that belongs once outside the loop.
    """
    findings = []
    fp16_scales = set()
    for m in _FP16_DECL.finditer(source):
        if _SCALE_NAME.search(m.group(1)):
            fp16_scales.add(m.group(1))
    depth = 0
    loop_depths = []            # brace depth of each open loop
    for i, ln in enumerate(source.splitlines(), 1):
        code = ln.split("//")[0]
        if re.search(r"\b(for|while)\s*\(", code):
            loop_depths.append(depth + code.count("{") or depth + 1)
        for name in fp16_scales:
            if (re.search(rf"\b{name}\b", code)
                    and _ACC_LINE.search(code)):
                findings.append({
                    "file": path, "line": i,
                    "rule": "fp16-scale-in-fp32-acc",
                    "detail": ln.strip() + f" — fp16 scale '{name}' feeds an "
                                          f"fp32 accumulation; promotion "
                                          f"happens per element"})
                break
        if loop_depths:
            for m in _PROMOTE_EXPR.finditer(code):
                if _SCALE_NAME.search(m.group(1)):
                    findings.append({
                        "file": path, "line": i,
                        "rule": "per-element-scale-promote",
                        "detail": ln.strip() + f" — '{m.group(1)}' promoted to "
                                              f"fp32 inside a loop; hoist the "
                                              f"promotion outside"})
                    break
        depth += code.count("{") - code.count("}")
        loop_depths = [d for d in loop_depths if depth >= d]
    return findings


def ij_pos_encoding_guard(config) -> tuple[bool, list[str]]:
    """Workbook #186: the Shiftedx/MLX vision path needs i,j grid positional
    encoding — a vision config missing `use_ij_pos_encoding` (or carrying it
    as false with no `pos_encoding: ij` alternative) silently falls back to
    the learned/1-D encoding and scrambles patch coordinates.

    config: the model/vision config dict — the flag may sit at top level or
    inside `vision_config` / `vision_tower` / `image_encoder`.
    """
    def find_flag(d, seen):
        if not isinstance(d, dict) or id(d) in seen:
            return None
        seen.add(id(d))
        if "use_ij_pos_encoding" in d:
            return d["use_ij_pos_encoding"]
        for key in ("vision_config", "vision_tower", "image_encoder",
                    "vit", "encoder"):
            r = find_flag(d.get(key), seen)
            if r is not None:
                return r
        return None

    if not isinstance(config, dict):
        return False, ["vision check needs a config object"]
    vision_keys = ("vision_config", "vision_tower", "image_encoder", "vit")
    has_vision = any(k in config for k in vision_keys) or \
        "use_ij_pos_encoding" in config
    if not has_vision:
        return False, ["no vision config section found — the flag's absence "
                       "cannot be verified; refusing to pass blindly"]
    flag = find_flag(config, set())
    posenc = None
    for key in vision_keys:
        sub = config.get(key)
        if isinstance(sub, dict):
            posenc = posenc or sub.get("pos_encoding")
    if flag is True or (flag is None and posenc == "ij") \
            or str(posenc) == "ij":
        return True, []
    if flag is None:
        return False, ["use_ij_pos_encoding absent from the vision config — "
                       "the encoder falls back to learned 1-D positions"]
    return False, [f"use_ij_pos_encoding is {flag!r} — the encoder will not "
                   f"get the i,j grid positions it was trained with"]


# ---------------------------------------------------------------------------
# reset-refined checks: #179 BF16 KV, #181 MoE WAR, #186 affine scale dtype
# ---------------------------------------------------------------------------

def kv_bf16_guard(receipt) -> tuple[bool, list[str]]:
    """Workbook #179 (sm_120/sm_121): the verify-batch KV path must stay
    BF16 — fp16 KV drifts on the exponent-short mantissa, fp8/int KV
    collapses verify parity outright.

    receipt: {"kv_dtype"|"kv_cache_dtype"|"cache_dtype": str}.
    """
    dtype = None
    for k in ("kv_dtype", "kv_cache_dtype", "cache_dtype", "kv_type"):
        if k in receipt:
            dtype = str(receipt[k]).lower()
            break
    if dtype is None:
        return False, ["no KV dtype field (kv_dtype/kv_cache_dtype) — the "
                       "verify path's KV precision cannot be verified"]
    if dtype in ("bf16", "bfloat16"):
        return True, []
    return False, [f"KV dtype {dtype!r} on the verify path — Blackwell/Spark "
                   f"verify expects bf16; fp16 loses mantissa, fp8/int loses "
                   f"parity"]


def moe_war_guard(events) -> tuple[bool, list[str]]:
    """Workbook #181 (Apple Vulkan): MoE expert buffers must not be written
    while a prior read can still be in flight — a write-after-read hazard
    with no barrier is the KosmicKrisp crash class.

    events: [{"op": "read"|"write"|"barrier", "buffer": name, "t0", "t1",
              "queue"}]. A write is flagged when it follows a read of the
    same buffer with no barrier event on that buffer between them, or when
    its window overlaps the read's on any queue.
    """
    findings = []
    by_buf = {}
    for e in events:
        buf = e.get("buffer")
        op = str(e.get("op", "")).lower()
        if buf is None or op not in ("read", "write", "barrier"):
            continue
        by_buf.setdefault(buf, []).append(e)
    for buf, evs in sorted(by_buf.items()):
        evs.sort(key=lambda e: (float(e.get("t0", 0)), float(e.get("t1", 0))))
        pending_reads = []
        for e in evs:
            op, t0 = str(e["op"]).lower(), float(e.get("t0", 0))
            t1 = float(e.get("t1", t0))
            if op == "barrier":
                pending_reads = []
            elif op == "read":
                pending_reads.append(e)
            else:  # write
                for r in pending_reads:
                    rt1 = float(r.get("t1", r.get("t0", 0)))
                    same_q = e.get("queue") == r.get("queue")
                    overlap = t0 < rt1
                    if overlap or same_q:
                        findings.append(
                            f"{buf}: write at t0={t0} follows read "
                            f"[{r.get('t0')},{rt1}] with no barrier"
                            + (" (overlapping windows)" if overlap else ""))
                pending_reads = []   # consumed: a write is not a WAR source
    return not findings, findings


def affine_scale_guard(spec) -> tuple[bool, list[str]]:
    """Workbook #186 (Shiftedx/MLX): the affine dequant pair must share one
    half-precision dtype — a bf16 scale with an fp16 bias (or vice versa)
    silently re-interprets the 8/16-bit exponent split, and a bf16 affine
    scale feeding fp16 weights is a dtype-mix the kernel never announced.

    spec: {"scale_dtype", "bias_dtype"?, "weight_dtype"?, "kernel"?}.
    """
    findings = []
    sd, bd = spec.get("scale_dtype"), spec.get("bias_dtype")
    wd = spec.get("weight_dtype")
    if sd is None:
        return False, ["no scale_dtype field — the affine scale's precision "
                       "path cannot be verified"]
    sd_l = str(sd).lower()
    if bd is not None and str(bd).lower() != sd_l:
        findings.append(f"affine pair mixes dtypes: scale {sd} vs bias {bd} — "
                        f"the exponent split differs between fp16 and bf16")
    if wd is not None and sd_l == "bf16" and str(wd).lower() in ("fp16", "f16", "half"):
        findings.append(f"bf16 affine scale on fp16 weights ({spec.get('kernel', '?')}): "
                        f"the scale's 8-bit exponent re-interprets fp16's 5-bit "
                        f"field silently")
    return not findings, findings


# ---------------------------------------------------------------------------
# #183 SPDE sub-4-bit quant-safety guard (tensor manifests)
# ---------------------------------------------------------------------------

# Tensor classes whose sub-4-bit quantization correlates with the
# prompt-degradation / prompt-injection regression class (the IQ3_XXS
# 26.2% regression in the #183 receipt). Prompt-critical = anything the
# prompt path touches every token of: embeddings, final norm/head, and
# the attention K/V projections that shape prompt-state geometry.
SPDE_CRITICAL_PATTERNS = (
    re.compile(r"token_embd|tok_embeddings|embed_tokens|\.embd\.", re.I),
    re.compile(r"output(?:_norm)?\.weight|lm_head|final_norm|\.norm\.", re.I),
    re.compile(r"attn_(?:k|v)|\.k_proj|\.v_proj|\.wk\b|\.wv\b", re.I),
)

_QTYPE_BPW = {
    "q8_0": 8.5, "q6_k": 6.5625, "q5_k_m": 5.5, "q5_1": 5.5, "q5_0": 5.0,
    "q4_k_m": 4.85, "q4_k_s": 4.5, "q4_1": 4.5, "q4_0": 4.25,
    "q3_k_l": 3.875, "q3_k_m": 3.4375, "q3_k_s": 3.0625,
    "iq4_nl": 4.5, "iq4_xs": 4.25, "iq3_xxs": 3.0625, "iq3_s": 3.4375,
    "iq2_xxs": 2.0625, "iq2_xs": 2.3125, "iq2_s": 2.5, "iq1_s": 1.5625,
    "iq1_m": 1.75, "tq1_0": 1.6875, "tq2_0": 2.625,
    "f16": 16.0, "bf16": 16.0, "f32": 32.0,
}


def _tensor_bpw(t):
    """bits-per-weight from a manifest tensor entry: explicit bpw wins,
    else the quantization type name."""
    for k in ("bpw", "bits_per_weight"):
        if k in t:
            try:
                return float(t[k])
            except (TypeError, ValueError):
                pass
    qt = str(t.get("type", t.get("qtype", ""))).lower()
    if qt in _QTYPE_BPW:
        return _QTYPE_BPW[qt]
    m = re.match(r"q(\d+)", qt)
    if m:
        return float(m.group(1)) + 0.5  # type-only guess incl. scale overhead
    return None


def spde_sub4_guard(manifest, *, min_bpw=4.0,
                    patterns=SPDE_CRITICAL_PATTERNS) -> tuple[bool, list[str]]:
    """Workbook #183 (ISTA GSQ-RCO): sub-4-bit SPDE safety — no
    prompt-critical tensor may sit below the 4 bpw floor in a manifest
    that will serve prompt-heavy traffic. A lower-bpw sibling existing
    elsewhere is fine; the guard fires on the *actual* dtype each
    critical tensor ships at.

    manifest: {"tensors": [{"name": str, "bpw"?: float, "type"?: str}, ...]}
    or a bare list of tensor entries. Fail-closed on empty input.
    """
    tensors = manifest.get("tensors") if isinstance(manifest, dict) else manifest
    if not isinstance(tensors, list):
        return False, ["SPDE check needs a tensor list ({\"tensors\": [...]})"]
    if not tensors:
        return False, ["empty tensor list — no manifest to certify; "
                       "refusing to pass blindly"]
    findings, unpriced = [], []
    for t in tensors:
        if not isinstance(t, dict):
            continue
        name = str(t.get("name", ""))
        if not any(p.search(name) for p in patterns):
            continue
        bpw = _tensor_bpw(t)
        if bpw is None:
            unpriced.append(name)
            continue
        if bpw < min_bpw:
            findings.append(f"{name}: {bpw:g} bpw below the {min_bpw:g} floor on a "
                            f"prompt-critical tensor (SPDE exposure class)")
    for name in unpriced:
        findings.append(f"{name}: prompt-critical tensor has no readable bpw/type — "
                        f"cannot certify it above {min_bpw:g}")
    return not findings, findings


# ---------------------------------------------------------------------------
# Workbook #216: benchmark-card discipline + license provenance firewall
# ---------------------------------------------------------------------------

LOOKUP_CORPUS_VALUES = ("none", "public", "private")

# Decode-mode separation (Workbook #216): a benchmark card may never quote one
# undifferentiated decode tok/s. Cold fresh-prose decode (new prose the model
# has never seen) and reused/edit decode (re-decode of reused or edited
# context, e.g. a prefix the engine already holds) are different numbers and
# must appear as separate labelled cells — or the card must declare exactly
# which mode its single number covers.
_DECODE_MODE_LABELS = ("cold_fresh", "reused_edit")
_DECODE_MODE_ALIASES = {
    "cold_fresh": ("cold_fresh", "cold-fresh", "cold", "fresh", "fresh_prose",
                   "cold_fresh_prose", "new_prose"),
    "reused_edit": ("reused_edit", "reused-edit", "reused", "edit", "edited",
                    "re-decode", "redecode", "cached"),
}
_BARE_DECODE_KEYS = ("decode_tok_s", "decode_tps", "decode_tokens_per_s",
                    "generation_tps", "decode_rate", "decode_speed_tok_s")
_DECODE_MODE_KEYS = ("decode_mode", "decode_context", "decode_kind")

# Prefix-cache hit-rate attribution (ArtRL Fig B.1 group-salted caching): a
# card may report a KV prefix-cache hit-rate, but never as one flat number —
# under hot weight/LoRA reloads a single aggregate hides a per-group
# re-prefill storm. The metric must be broken out per group_id.
_BARE_PREFIX_CACHE_KEYS = ("prefix_cache_hit_rate", "prefix_hit_rate",
                           "kv_prefix_hit_rate", "prompt_cache_hit_rate")


def _num(v):
    """A finite number (NaN/Inf rejected: comparisons against them are all
    False, so they would otherwise slip past the range checks below)."""
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


def _prefix_group_stats(gid: str, stats) -> list[str]:
    """Field-level findings for one group's prefix-cache counters."""
    if not isinstance(stats, dict):
        return [f"group {gid!r}: stats must be an object"]
    reasons = []
    hits, lookups, rate = stats.get("hits"), stats.get("lookups"), stats.get("hit_rate")
    if rate is None and (hits is None or lookups is None):
        return [f"group {gid!r}: needs hit_rate or hits+lookups"]
    if rate is not None and (not _num(rate) or not 0.0 <= rate <= 1.0):
        reasons.append(f"group {gid!r}: hit_rate {rate!r} must be in [0, 1]")
    for key, val in (("hits", hits), ("lookups", lookups)):
        if val is not None and (not _num(val) or val < 0):
            reasons.append(f"group {gid!r}: {key} {val!r} must be a non-negative number")
    if _num(hits) and _num(lookups):
        if lookups == 0:
            reasons.append(f"group {gid!r}: lookups is 0 — hit_rate is undefined")
        elif hits > lookups:
            reasons.append(f"group {gid!r}: hits {hits} > lookups {lookups}")
        elif _num(rate) and abs(rate - hits / lookups) > 1e-3:
            reasons.append(f"group {gid!r}: hit_rate {rate} does not match "
                           f"hits/lookups ({hits}/{lookups})")
    return reasons


def _prefix_cache_findings(card: dict, name: str) -> list[str]:
    """ArtRL Fig B.1 prefix-cache discipline for one benchmark card.

    Absent prefix-cache fields are fine — the metric is optional. But a card
    that reports one reports it per group_id, so a group whose namespace a
    hot reload just flushed cannot hide inside a healthy aggregate."""
    reasons = []
    for key in _BARE_PREFIX_CACHE_KEYS:
        # Any present numeric value (NaN/Inf included) is a flat
        # hit-rate: _num alone would let a non-finite one slip through.
        if isinstance(card.get(key), (int, float)) and not isinstance(card.get(key), bool):
            reasons.append(
                f"{name}: undifferentiated prefix-cache hit-rate ({key}) — "
                "report the metric per group_id (ArtRL Fig B.1 group-salted "
                "prefix caching)")
    pc = card.get("prefix_cache")
    if pc is None:
        return reasons
    if not isinstance(pc, dict):
        return reasons + [f"{name}: prefix_cache must be an object of per-group stats"]
    # Resolve the {group_id, ...} single-group shorthand before the
    # "hit_rate without groups" guard: a shorthand carrying its own
    # hit_rate is a clean per-group report, not a flat aggregate.
    groups = pc.get("groups")
    if groups is None and "group_id" in pc:
        if not isinstance(pc["group_id"], str) or not pc["group_id"]:
            return reasons + [f"{name}: prefix_cache.group_id must be a non-empty string"]
        groups = {pc["group_id"]: pc}   # single-group shorthand
    if _num(pc.get("hit_rate")) and groups is None:
        reasons.append(
            f"{name}: prefix_cache.hit_rate without groups — "
            "report the metric per group_id")
        return reasons
    if not isinstance(groups, dict) or not groups:
        return reasons + [
            f"{name}: prefix_cache declares no groups — "
            "report hit-rate per group_id"]
    for gid, stats in groups.items():
        for r in _prefix_group_stats(str(gid), stats):
            reasons.append(f"{name}: {r}")
    # A quoted aggregate must equal the lookups-weighted per-group rollup —
    # otherwise the headline number is computed from different data than the
    # per-group rows it summarizes.
    agg = pc.get("hit_rate")
    if isinstance(agg, (int, float)) and not isinstance(agg, bool) and not _num(agg):
        reasons.append(
            f"{name}: prefix_cache.hit_rate {agg!r} is not a finite number")
    if _num(agg) and all(
            isinstance(s, dict) and _num(s.get("lookups")) and _num(s.get("hits"))
            for s in groups.values()):
        total_lookups = sum(s["lookups"] for s in groups.values())
        total_hits = sum(s["hits"] for s in groups.values())
        if total_lookups > 0 and abs(agg - total_hits / total_lookups) > 0.01:
            reasons.append(
                f"{name}: prefix_cache.hit_rate {agg} does not match the "
                f"per-group rollup {total_hits}/{total_lookups}")
    return reasons


def _norm_label(value) -> str | None:
    """Canonical decode-mode label for a free-form mode/context value."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower().replace(" ", "_").replace("/", "_")
    for canon, aliases in _DECODE_MODE_ALIASES.items():
        if v in aliases:
            return canon
    return None


def _decode_sections(card: dict) -> dict:
    """Decode numbers found on the card: {mode: [field paths]}, plus any bare
    undifferentiated decode field under ``bare``."""
    found = {"bare": []}
    # nested decode section: {"decode": {"cold_fresh": ..., "reused_edit": ...}}
    dec = card.get("decode")
    if isinstance(dec, dict):
        for key, val in dec.items():
            mode = _norm_label(key)
            if mode:
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    found.setdefault(mode, []).append(f"decode.{key}")
                elif isinstance(val, dict) and any(
                        isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in val.values()):
                    found.setdefault(mode, []).append(f"decode.{key}")
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                found["bare"].append(f"decode.{key}")
    for k in _BARE_DECODE_KEYS:
        if isinstance(card.get(k), (int, float)) and not isinstance(card[k], bool):
            found["bare"].append(k)
        # split form: decode_cold_fresh_tok_s / decode_reused_edit_tok_s
    for mode, aliases in _DECODE_MODE_ALIASES.items():
        for a in aliases:
            for key in (f"decode_{a}_tok_s", f"{a}_decode_tok_s", f"{a}_tok_s"):
                if isinstance(card.get(key), (int, float)) and not isinstance(card[key], bool):
                    found.setdefault(mode, []).append(key)
    return found


def _lookup_corpus(card: dict):
    """The lookup-corpus disclosure value, wherever it is declared."""
    for key in ("lookup_corpus", "lookup_corpus_disclosure"):
        if key in card:
            return card[key], key
    dec = card.get("lookup")
    if isinstance(dec, dict) and "corpus" in dec:
        return dec["corpus"], "lookup.corpus"
    return None, None


def _one_bench_card(card, name: str) -> list[str]:
    """Discipline findings for one benchmark card."""
    reasons = []
    if not isinstance(card, dict):
        return [f"{name}: card must be a JSON object"]
    sections = _decode_sections(card)
    if sections["bare"]:
        reasons.append(
            f"{name}: undifferentiated decode rate ({', '.join(sections['bare'])}) — "
            "benchmark cards must separate cold fresh-prose decode from "
            "reused/edit decode")
    modes = [m for m in _DECODE_MODE_LABELS if sections.get(m)]
    declared = None
    for k in _DECODE_MODE_KEYS:
        if card.get(k) is not None:
            declared = _norm_label(card[k])
            if declared is None:
                reasons.append(f"{name}: {k}={card[k]!r} is not a known decode mode "
                               f"({'/'.join(_DECODE_MODE_LABELS)})")
            break
    if not modes and not sections["bare"] and declared is None:
        reasons.append(f"{name}: no decode disclosure at all — declare "
                       f"decode_mode ({'/'.join(_DECODE_MODE_LABELS)}) or "
                       "split cold_fresh/reused_edit decode cells")
    corpus, ckey = _lookup_corpus(card)
    if corpus is None:
        reasons.append(f"{name}: no lookup-corpus disclosure — add "
                       f"lookup_corpus: {'|'.join(LOOKUP_CORPUS_VALUES)}")
    elif not isinstance(corpus, str) or corpus.strip().lower() not in LOOKUP_CORPUS_VALUES:
        reasons.append(f"{name}: {ckey}={corpus!r} is not one of "
                       f"{'|'.join(LOOKUP_CORPUS_VALUES)}")
    reasons += _prefix_cache_findings(card, name)
    reasons += _dense_baseline_findings(card, name)
    return reasons


def bench_card_guard(doc) -> tuple[bool, list[str]]:
    """(ok, reasons) for a benchmark card or a {"cards": [...]} file.

    Workbook #216: every card must (a) separate cold fresh-prose decode from
    reused/edit decode — a bare `decode_tok_s` fails — and (b) disclose the
    lookup corpus as `lookup_corpus: none|public|private` so a retrieval-
    assisted number can never pass as a pure model number. A card that reports
    a KV prefix-cache hit-rate must report it per group_id (ArtRL Fig B.1):
    a bare `prefix_cache_hit_rate` or a `prefix_cache` object without groups
    fails, and a quoted aggregate must match the per-group rollup.
    Issue #16288: a declared sparse/candidate arm must sit next to a dense
    baseline arm at matched precision (see _dense_baseline_findings).
    """
    cards = doc.get("cards") if isinstance(doc, dict) else None
    if isinstance(cards, list):
        if not cards:
            return False, ["empty cards list — nothing to certify"]
        reasons = []
        for i, card in enumerate(cards):
            name = (card.get("name") or card.get("model")
                    if isinstance(card, dict) else None) or f"card[{i}]"
            reasons += _one_bench_card(card, str(name))
        return not reasons, reasons
    return _ret(_one_bench_card(doc, "card"))


def _ret(reasons):
    return not reasons, reasons


# License provenance firewall (Workbook #216). Each entry maps a license
# family to the reason it is flagged on a redistribution/serving surface.
LICENSE_FIREWALL = (
    # (id, patterns, why it is a copy trap)
    ("AGPL-3.0", ("agpl", "affero"),
     "network copyleft: serving the model over a network triggers source "
     "offering obligations for the covered work"),
    ("LGPL-3.0", ("lgpl", "lesser general public license", "gnu lesser"),
     "weak copyleft: derivative/combined works carry relinking and "
     "notice obligations; not a drop-in permissive weight license"),
    ("MITNC-1.0", ("mitnc", "mit-nc", "mit non-commercial", "mit noncommercial",
                   "non-commercial mit", "noncommercial mit"),
     "non-commercial restriction: the MITNC rider forbids commercial use — "
     "not OSI, blocks hosted/paid serving and bundling"),
    ("Mistral-MaaS", ("mistral-maas", "mistral maas", "maas",
                      "mistral research license", "mrl",
                      "mistral ai non-production", "mnpl",
                      "mistral non-production"),
     "Mistral non-OSI restriction: research/non-production terms forbid "
     "production use and redistribution outside the MaaS terms"),
)

_LICENSE_ENTRY_KEYS = ("name", "id", "model", "package", "repo")


def _license_entries(doc) -> list[tuple[str, str | None]]:
    """(name, license-string) pairs from any manifest shape: a bare license
    string, a list of strings or {name, license} records, a {name: license}
    map, or {"models"/"dependencies"/"licenses": [...]}."""
    out = []

    def rec(entry, i):
        if isinstance(entry, str):
            out.append((entry, entry))
        elif isinstance(entry, dict):
            name = next((str(entry[k]) for k in _LICENSE_ENTRY_KEYS
                         if entry.get(k)), f"entry[{i}]")
            lic = entry.get("license") or entry.get("license_id") or entry.get("spdx")
            if isinstance(lic, dict):
                lic = lic.get("id") or lic.get("name") or lic.get("spdx")
            out.append((name, lic if isinstance(lic, str) else None))

    if isinstance(doc, str):
        return [(_LICENSE_ENTRY_KEYS[0], doc)]
    if isinstance(doc, list):
        for i, e in enumerate(doc):
            rec(e, i)
        return out
    if isinstance(doc, dict):
        for key in ("models", "dependencies", "licenses", "entries", "weights"):
            if isinstance(doc.get(key), list):
                for i, e in enumerate(doc[key]):
                    rec(e, i)
                return out
        if "license" in doc or "license_id" in doc or "spdx" in doc:
            rec(doc, 0)
            return out
        # flat {name: license} map
        for k, v in doc.items():
            if isinstance(v, str):
                out.append((k, v))
    return out


def _license_family(lic: str) -> tuple[str, str] | None:
    """(family, reason) for a flagged license string, else None."""
    v = re.sub(r"[^a-z0-9.\- ]+", " ", lic.lower())
    v = re.sub(r"\s+", " ", v).strip()
    words = set(v.replace("-", " ").split())
    compact = re.sub(r"[^a-z0-9]+", "", v)
    for family, patterns, why in LICENSE_FIREWALL:
        for pat in patterns:
            pl = pat.lower()
            if " " in pl or "-" in pl:
                # multi-word pattern: compare punctuation-free forms
                pc = re.sub(r"[^a-z0-9]+", "", pl)
                if pc and pc in compact:
                    return family, why
            elif pl in words or pl in compact:
                return family, why
    return None


def license_lint(doc) -> tuple[bool, list[str]]:
    """(ok, reasons) license-provenance firewall.

    Flags copy-trap and non-OSI licenses that must never reach a
    redistribution or serving surface without review: AGPL-3.0 (network
    copyleft), LGPL-3.0 (weak copyleft), MITNC-1.0 (non-commercial rider),
    and the Mistral-MaaS family of non-OSI research/non-production terms.
    Entries with no declared license fail too — provenance requires a
    license string, not a guess.
    """
    entries = _license_entries(doc)
    if not entries:
        return False, ["no license entries found — nothing to certify"]
    reasons = []
    for name, lic in entries:
        if not lic:
            reasons.append(f"{name}: no license declared — provenance unknown")
            continue
        hit = _license_family(lic)
        if hit:
            reasons.append(f"{name}: {lic!r} matches {hit[0]} — {hit[1]}")
    return not reasons, reasons

# ---------------------------------------------------------------------------
# Workbook #217 — SYCL enable_profiling() Level Zero V2 launch-overhead lint,
# plain-vs-speculative + configured-vs-filled context report fields
# Workbook #218 — post-long-prompt staging-slot reset parity (Strata v0.2.36.1)
# ---------------------------------------------------------------------------

_SYCL_SRC_EXT = (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".h")

_SYCL_PROF_PROP = re.compile(
    r"property\s*::\s*queue\s*::\s*enable_profiling"
    r"|enable_profiling\s*(?:\(\s*\)|\{\s*\})")
_SYCL_PROF_READ = re.compile(
    r"get_profiling_info\s*<|get_profiling_info\s*\(")
_SYCL_IN_ORDER = re.compile(r"in_order")
_SYCL_ALLOW = re.compile(r"coreglass\s*:\s*allow")


def sycl_profiling_lint(source: str, path: str = "<source>") -> list[dict]:
    """Static scan of one SYCL C++ source for profiling-enabled launch
    overhead under Level Zero V2.

    `sycl::property::queue::enable_profiling` on a queue makes every command
    group carry timestamp bookkeeping; under the Level Zero V2 adapter the
    cost lands on the hot submit path — every append to the command list gets
    profiling state, so an always-profiled in-order queue pays launch
    overhead even when no timing is ever read. `event::get_profiling_info`
    has the same requirement and silently re-enables that path when it is
    called in a timing loop.

    Findings carry file/line/rule/detail. A line marked
    `coreglass: allow` suppresses the finding for deliberate,
    review-approved profiling builds.
    """
    findings = []
    in_order = bool(_SYCL_IN_ORDER.search(source))
    for lineno, line in enumerate(source.splitlines(), 1):
        if _SYCL_ALLOW.search(line):
            continue
        if _SYCL_PROF_PROP.search(line):
            detail = ("enable_profiling on an in-order queue — Level Zero V2 "
                      "appends timestamp commands to every launch on the hot "
                      "path; gate profiling behind a build/runtime flag"
                      if in_order else
                      "enable_profiling queue property — under Level Zero V2 "
                      "every submission carries timestamp bookkeeping; gate "
                      "profiling behind a build/runtime flag")
            findings.append({"file": path, "line": lineno,
                             "rule": "sycl-enable-profiling",
                             "detail": detail})
        if _SYCL_PROF_READ.search(line):
            findings.append({"file": path, "line": lineno,
                             "rule": "sycl-get-profiling-info",
                             "detail": "get_profiling_info requires a "
                                       "profiling queue — keep timing reads "
                                       "out of the submit hot path under "
                                       "Level Zero V2"})
    return findings


_PLAIN_DECODE_KEYS = ("plain_decode_tok_s", "decode_plain_tok_s",
                      "plain_tok_s", "baseline_decode_tok_s")
_SPEC_DECODE_KEYS = ("spec_decode_tok_s", "speculative_decode_tok_s",
                     "decode_spec_tok_s", "spec_tok_s")
_AMBIG_DECODE_KEYS = ("decode_tok_s", "decode_tps", "generation_tps",
                      "tok_s_decode")
_CTX_CONFIGURED_KEYS = ("context_configured", "ctx_configured",
                        "configured_context", "context_window")
_CTX_FILLED_KEYS = ("context_filled", "ctx_filled", "filled_context",
                    "prompt_tokens", "context_used")
_AMBIG_CTX_KEYS = ("context", "ctx", "context_tokens", "context_length",
                   "context_size")


def _flat(d):
    """One-level flattening: nested maps merge into the top level so
    `decode: {plain: {tok_s}}`-style shapes are found by key scan."""
    out = dict(d)
    for v in d.values():
        if isinstance(v, dict):
            out.update(_flat(v))
    return out


def _has_key(d, keys) -> str | None:
    for k in keys:
        if k in d:
            return k
    return None


def _one_spec_ctx(report, name) -> list[str]:
    reasons = []
    if not isinstance(report, dict):
        return [f"{name}: not an object"]
    d = _flat(report)
    plain = _has_key(d, _PLAIN_DECODE_KEYS)
    spec = _has_key(d, _SPEC_DECODE_KEYS)
    ambig = _has_key(d, _AMBIG_DECODE_KEYS)
    nested_decode = (d.get("decode") if isinstance(d.get("decode"), dict)
                     else None) or {}
    nd = _flat(nested_decode)
    plain = plain or _has_key(nd, _PLAIN_DECODE_KEYS) or (
        "plain" if "plain" in nd else None)
    spec = spec or _has_key(nd, _SPEC_DECODE_KEYS) or (
        "speculative" if "speculative" in nd else None)
    if not (plain or spec):
        has_decode = bool(ambig or "decode" in d or "tok_s" in d
                          or "cold_fresh" in d or "reused_edit" in d)
        if ambig:
            reasons.append(f"{name}: {ambig!r} is undifferentiated — decode "
                           "must be labelled plain vs speculative")
        elif has_decode:
            reasons.append(f"{name}: decode numbers present but not labelled "
                           "plain vs speculative")
        else:
            reasons.append(f"{name}: no decode tok/s fields at all")
    if spec and not plain:
        reasons.append(f"{name}: speculative decode number without a paired "
                       "plain decode baseline — speedup is unverifiable")
    conf = _has_key(d, _CTX_CONFIGURED_KEYS)
    filled = _has_key(d, _CTX_FILLED_KEYS)
    ctx = d.get("context")
    if isinstance(ctx, dict):
        conf = conf or _has_key(_flat(ctx), ("configured",))
        filled = filled or _has_key(_flat(ctx), ("filled", "used", "tokens"))
        ctx = None
    ambig_ctx = _has_key(d, _AMBIG_CTX_KEYS)
    if ambig_ctx and not (conf or filled):
        reasons.append(f"{name}: {ambig_ctx!r} does not say configured vs "
                       "filled — quote context_configured and context_filled")
    elif not (conf and filled):
        missing = [k for k, have in
                   (("context_configured", conf), ("context_filled", filled))
                   if not have]
        reasons.append(f"{name}: missing {', '.join(missing)} — a tok/s "
                       "claim needs the configured window and the tokens "
                       "actually filled")
    else:
        try:
            cval = float(d.get(conf) if conf in d else _flat(ctx or {})[conf])
            fval = float(d.get(filled) if filled in d
                         else _flat(ctx or {})[filled])
            if fval > cval:
                reasons.append(f"{name}: context_filled {fval:g} exceeds "
                               f"context_configured {cval:g} — impossible")
        except (KeyError, TypeError, ValueError):
            pass
    reasons += _dense_baseline_findings(report, name)
    return reasons


# Matched-precision dense baseline (issue #16288). A sparse or speculative
# candidate's speedup is only meaningful against a dense baseline measured
# at the same precision — a sparse-INT4 arm next to a dense-BF16 arm
# measures the quantization change, not the routing/sparsity win. Precision
# disclosure is opt-in: a report with no dtype fields is untouched, but once
# either arm declares one the other side must too (undeclared is
# unverifiable), and the two must match.

_PRECISION_KEYS = ("dtype", "precision", "compute_dtype", "quant")
_BASELINE_NAMES = ("dense", "baseline", "plain")
_CANDIDATE_NAMES = ("sparse", "candidate", "spec", "speculative")
_DTYPE_ALIASES = {"float16": "fp16", "float32": "fp32", "float64": "fp64",
                  "bfloat16": "bf16", "half": "fp16", "single": "fp32",
                  "double": "fp64"}


def _comparison_arms(flat: dict) -> dict:
    """{arm_name: record} for every baseline/candidate arm a report declares —
    nested objects (`decode: {plain: …}` or `sparse: {…}`), flat
    `sparse_decode_tok_s`-style keys, and `arms: [{name, …}]` entries."""
    arms = {}
    for n in _BASELINE_NAMES + _CANDIDATE_NAMES:
        v = flat.get(n)
        if isinstance(v, dict):
            arms[n] = _flat(v)
        elif any(isinstance(k, str) and k.startswith(n + "_") for k in flat):
            arms[n] = {}
    for a in flat.get("arms") or []:
        if isinstance(a, dict) and a.get("name") in (*_BASELINE_NAMES,
                                                   *_CANDIDATE_NAMES):
            arms[a["name"]] = _flat(a)
    return arms


def _norm_dtype(value) -> str:
    s = re.sub(r"[\s_\-.]", "", str(value).lower())
    return _DTYPE_ALIASES.get(s, s)


def _dense_baseline_findings(report, name) -> list[str]:
    """Matched-precision dense-baseline check for one benchmark report/card.

    Precision disclosure is opt-in: nothing fires unless some arm (or the
    report top-level) declares a dtype. Once it does, a declared candidate
    precision with no baseline arm, an undeclared side, or a normalized
    dtype mismatch each fail."""
    if not isinstance(report, dict):
        return []
    flat = _flat(report)
    arms = _comparison_arms(flat)
    cand = [n for n in _CANDIDATE_NAMES if n in arms]
    base = [n for n in _BASELINE_NAMES if n in arms]
    uni = next((report[k].strip() for k in _PRECISION_KEYS
                if isinstance(report.get(k), str) and report[k].strip()), None)

    def prec(n):
        arm = arms[n]
        for k in _PRECISION_KEYS:
            v = arm.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        for k in _PRECISION_KEYS:
            v = flat.get(f"{n}_{k}")
            if isinstance(v, str) and v.strip():
                return v.strip()
        return uni

    cps = {n: prec(n) for n in cand}
    bps = {n: prec(n) for n in base}
    if not any(cps.values()) and not any(bps.values()):
        return []
    if not base or not cand:
        n = next((n for n, p in cps.items() if p), None)
        if n is None:
            return []
        return [f"{name}: {n} declares precision {cps[n]!r} but no "
                f"dense-baseline arm ({'|'.join(_BASELINE_NAMES)}) is "
                "present — the speedup is unverifiable"]
    reasons = []
    for cn, cp in cps.items():
        for bn, bp in bps.items():
            if cp is None or bp is None:
                reasons.append(f"{name}: {cn}/{bn} arm precision is "
                               "undeclared — a matched-precision comparison "
                               "is unverifiable")
            elif _norm_dtype(cp) != _norm_dtype(bp):
                reasons.append(f"{name}: {cn} precision {cp!r} vs {bn} "
                               f"dense-baseline precision {bp!r} — speedup "
                               "claims require a matched-precision dense "
                               "baseline")
    return reasons


def spec_context_guard(doc) -> tuple[bool, list[str]]:
    """(ok, reasons) report-field discipline for decode and context claims.

    Workbook #217: (a) decode numbers must be labelled plain vs speculative —
    a bare `decode_tok_s` fails, and a speculative number without a paired
    plain baseline fails; (b) every report must quote BOTH the configured
    context window and the tokens actually filled — a bare `context` count
    fails, and filled > configured is impossible; (c) issue #16288 — when the
    report declares a precision for a sparse/candidate arm, the dense baseline
    must declare a matched precision (see _dense_baseline_findings).
    """
    reports = ((doc.get("reports") or doc.get("cards"))
               if isinstance(doc, dict) else None)
    if isinstance(reports, list):
        if not reports:
            return False, ["empty reports list — nothing to certify"]
        reasons = []
        for i, rep in enumerate(reports):
            name = (rep.get("name") or rep.get("model")
                    if isinstance(rep, dict) else None) or f"report[{i}]"
            reasons += _one_spec_ctx(rep, str(name))
        return not reasons, reasons
    return _ret(_one_spec_ctx(doc, "report"))


STAGING_RESET_LONG_PROMPT = 8192      # prompt tokens that make the check apply
STAGING_RESET_PARITY_TOL = 0.10       # post-prompt decode may sag at most 10%


def _staging_state(d) -> dict:
    slot = d.get("staging_slot") or d.get("staging") or {}
    return slot if isinstance(slot, dict) else {}


def staging_reset_guard(receipt) -> tuple[bool, list[str]]:
    """(ok, reasons) post-long-prompt staging-slot reset parity.

    Workbook #218 — the Strata v0.2.36.1 regression: after a long prompt the
    staging slot stayed populated and post-prompt decode tok/s silently
    degraded. A receipt with a prompt >= STAGING_RESET_LONG_PROMPT tokens
    must record an explicit staging-slot reset (and a drained slot if byte
    counts are quoted), and post-prompt decode must hold within
    STAGING_RESET_PARITY_TOL of the pre-prompt baseline.
    """
    if not isinstance(receipt, dict):
        return False, ["receipt is not an object"]
    d = _flat(receipt)
    prompt = next((d[k] for k in ("prompt_tokens", "long_prompt_tokens",
                                  "context_filled")
                   if isinstance(d.get(k), (int, float))), None)
    lp = d.get("long_prompt")
    if prompt is None and isinstance(lp, dict):
        prompt = lp.get("tokens") or lp.get("prompt_tokens")
    if prompt is None:
        return False, ["no prompt_tokens/long_prompt.tokens recorded — "
                       "cannot tell whether the reset check applies"]
    if prompt < STAGING_RESET_LONG_PROMPT:
        return True, []
    reasons = []
    slot = _staging_state(d)
    reset = slot.get("reset", slot.get("reset_after_prompt",
                d.get("staging_reset", d.get("staging_slot_reset"))))
    if reset is not True:
        reasons.append("no staging-slot reset recorded after a "
                       f"{prompt:g}-token prompt — the Strata v0.2.36.1 "
                       "regression left the slot populated and post-prompt "
                       "decode silently degraded")
    resid = next((slot[k] for k in ("bytes_after_prompt", "bytes_after",
                                    "resident_bytes")
                  if isinstance(slot.get(k), (int, float))), None)
    if resid is not None and resid > 0:
        reasons.append(f"staging slot still holds {resid:g} bytes after the "
                       "prompt — slot was not drained")
    base = next((d[k] for k in ("baseline_decode_tok_s", "pre_decode_tok_s",
                                "plain_decode_tok_s", "decode_tok_s_before")
                 if isinstance(d.get(k), (int, float))), None)
    post = next((d[k] for k in ("post_prompt_decode_tok_s",
                                "post_decode_tok_s", "decode_tok_s_after")
                 if isinstance(d.get(k), (int, float))), None)
    if base is None or post is None:
        reasons.append("missing baseline_decode_tok_s or "
                       "post_prompt_decode_tok_s — reset parity cannot be "
                       "verified")
    elif post < base * (1 - STAGING_RESET_PARITY_TOL):
        drop = 100 * (1 - post / base)
        reasons.append(f"post-long-prompt decode regressed {drop:.1f}% "
                       f"({base:g} -> {post:g} tok/s, tolerance "
                       f"{STAGING_RESET_PARITY_TOL:.0%}) — consistent with "
                       "an un-reset staging slot")
    return not reasons, reasons

# ---------------------------------------------------------------------------
# Workbook #224 (@anemll findings): ANEC program-pack static quant lint
#
# Three silent quantization faults a mil-hwxc ANEC manifest carries without
# ever warning: a low-precision tensor compiled down to float16 surfaces (the
# HWX silent-FP16 fallback — the emitted dtype reads float16 and the
# requested quant path is simply gone), an FP8 scale group wider than 64
# lanes, and a zero-point pinned at the int8 edge (-128). `xray` runs this
# over every parsed anec-package receipt; `guard anec-quant` lints a manifest
# file directly.
# ---------------------------------------------------------------------------

_FP16_SURFACE = re.compile(r"^(fp16|f16|float16|float_16|half)$", re.IGNORECASE)
_FP8_SCHEME = re.compile(r"fp8|float8|e4m3|e5m2", re.IGNORECASE)
_QUANT_LOW = re.compile(
    r"fp8|fp4|float8|float4|int4|int8|uint4|uint8|nf4|w4|w8|q4|q8|e4m3|e5m2|"
    r"mxfp|nvfp|lut\d+|palette", re.IGNORECASE)
FP8_MAX_GROUP = 64
ZP_EDGE = -128

# Fields that declare what precision was *requested* of the compiler.
_DECLARED_DT_KEYS = ("sourceDtype", "sourcePrecision", "requestedDtype",
                     "requestedPrecision", "declaredDtype", "milDtype",
                     "scheme", "kind", "format")
# Fields that record the dtype the compiler *emitted* on a surface/tensor.
_EMITTED_DT_KEYS = ("dtype", "dataType", "precision", "computeDtype",
                    "computePrecision", "surfaceDtype")
# Nested descriptors that carry the quant scheme for their parent tensor.
_QUANT_DESC_KEYS = ("quantization", "quant", "compression", "quantScheme",
                    "quantize", "dequantize")
_GROUP_KEYS = ("groupSize", "group_size", "blockSize", "block_size",
               "clusterSize", "cluster_size", "quantGroupSize")
_ZP_KEYS = ("zeroPoint", "zero_point", "zp", "zeroPt", "zeroPtValue")


def _anec_nodes(node):
    """Every dict in the manifest tree (surfaces, constantInputs, descriptors)."""
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _anec_nodes(v)
    elif isinstance(node, list):
        for v in node:
            yield from _anec_nodes(v)


def _anec_declared(d):
    """Low-precision spellings a dict declares, including its quant descriptors."""
    found = []
    for k in _DECLARED_DT_KEYS + ("dtype", "dataType"):
        v = d.get(k)
        if isinstance(v, str) and _QUANT_LOW.search(v):
            found.append(v)
    for k in _QUANT_DESC_KEYS:
        sub = d.get(k)
        if isinstance(sub, dict):
            for kk in ("scheme", "kind", "format", "dtype", "dataType", "type"):
                v = sub.get(kk)
                if isinstance(v, str) and _QUANT_LOW.search(v):
                    found.append(str(v))
            bits = sub.get("numBits", sub.get("bits"))
            if isinstance(bits, (int, float)) and not isinstance(bits, bool) and bits <= 8:
                found.append(f"numBits={bits:g}")
    return found


def _anec_emitted(d):
    for k in _EMITTED_DT_KEYS:
        v = d.get(k)
        if isinstance(v, str):
            return v
    return None


def anec_quant_lint(manifest) -> list[str]:
    """Static quant lint over an ANEC program-pack manifest dict.

    Returns violation strings (empty when clean). Each check names the tensor/
    program node it fired on so the flag lands next to the failing artifact.
    """
    violations = []
    for i, d in enumerate(_anec_nodes(manifest)):
        label = d.get("name") or d.get("file") or d.get("operation") or f"node[{i}]"
        declared = _anec_declared(d)
        emitted = _anec_emitted(d)
        if declared and emitted and _FP16_SURFACE.match(emitted):
            violations.append(
                f"{label}: HWX silent FP16 fallback — declared {declared[0]} "
                f"but the emitted surface dtype is {emitted}; the quant path "
                "was compiled away without a warning")
        schemes = " ".join(declared)
        if _FP8_SCHEME.search(schemes) or any(
                isinstance(d.get(k), str) and _FP8_SCHEME.search(d[k])
                for k in ("scheme", "kind", "format", "dtype", "dataType")):
            for k in _GROUP_KEYS:
                g = d.get(k)
                if isinstance(g, (int, float)) and not isinstance(g, bool) and g > FP8_MAX_GROUP:
                    violations.append(
                        f"{label}: FP8 {k}={g:g} > {FP8_MAX_GROUP} — a scale "
                        "group that wide smears the error across lanes the "
                        "hardware quantizes together")
        for k in _ZP_KEYS:
            z = d.get(k)
            if isinstance(z, (int, float)) and not isinstance(z, bool) and z == ZP_EDGE:
                violations.append(
                    f"{label}: {k}=-128 sits on the int8 edge — an asymmetric "
                    "zero-point at the range floor is the @anemll saturation "
                    "pattern, not a valid offset")
    return violations


_CUDA_BARRIER_EXT = (".cu", ".cuh", ".cc", ".cpp", ".cxx", ".h", ".hpp")
_CUDA_ALLOW = re.compile(r"coreglass\s*:\s*allow")
_CUDA_PROVEN = re.compile(r"coreglass\s*:\s*proven")
_BLOCK_BARRIER = re.compile(
    r"__syncthreads(?:_count|_and|_or)?\s*\(|"
    r"__barrier_sync\s*\(|"
    r"\bbarrier\.sync\b|"
    r"this_thread_block\s*\(\s*\)\s*\.sync\s*\(|"
    r"this_grid\s*\(\s*\)\s*\.sync\s*\(")
_THREAD_VARY = re.compile(r"\b(?:threadIdx|laneid|lane_id)\b")
_SHARED_DECL = re.compile(
    r"__shared__\s+(?:extern\s+)?(?:const\s+|volatile\s+|unsigned\s+|signed\s+)*"
    r"[\w:]+\s+(\w+)\s*[\[;]")
_ASSERT_STMT = re.compile(r"\bassert\s*\((.*)\)\s*;")
_SKIP_ID = frozenset({
    "true", "false", "threadIdx", "blockIdx", "blockDim", "gridDim",
    "assert", "sizeof",
})


def _cuda_code(line: str) -> str:
    return line.split("//", 1)[0]


def _if_condition(code: str) -> str | None:
    i = 0
    while True:
        j = code.find("if", i)
        if j < 0:
            return None
        before = code[j - 1] if j else ""
        after = code[j + 2] if j + 2 < len(code) else ""
        if (before.isalnum() or before == "_" or after.isalnum() or after == "_"):
            i = j + 2
            continue
        k = code.find("(", j)
        if k < 0:
            return None
        depth = 0
        for n in range(k, len(code)):
            if code[n] == "(":
                depth += 1
            elif code[n] == ")":
                depth -= 1
                if depth == 0:
                    return code[k + 1:n]
        return code[k + 1:]


def _shared_names(source: str) -> set[str]:
    names = set()
    for raw in source.splitlines():
        m = _SHARED_DECL.search(_cuda_code(raw))
        if m:
            names.add(m.group(1))
    return names


def _assert_var(expr: str) -> str | None:
    for tok in re.findall(r"\b[A-Za-z_]\w*\b", expr):
        if tok not in _SKIP_ID:
            return tok
    return None


def _shared_writes(code: str, shared: set[str]) -> set[str]:
    return {m.group(1) for m in re.finditer(
        r"\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])+\s*[-+*/|&^]?=(?!=)", code)
        if m.group(1) in shared}


def _shared_reads(code: str, shared: set[str]) -> set[str]:
    found = set()
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])+", code):
        name = m.group(1)
        if name not in shared:
            continue
        # A plain `name[...] =` is a write, even when this line also writes
        # that name. `==`, an RHS `name[...]`, and compound `+=` are reads.
        if re.match(r"\s*=(?!=)", code[m.end():]):
            continue
        found.add(name)
    return found


def cuda_barrier_lint(source: str, path: str = "<source>") -> list[dict]:
    """Static CUDA scan for three barrier and shared-memory hazards.

    uniform-barriers: a CTA barrier inside a threadIdx or lane branch, or
    after a thread-varying return, so not every participant reaches it.
    shared-race: a shared-memory read in the same barrier phase as an
    earlier write of that symbol.
    unproven-assert-elision: an assert is the only guard before that
    variable is used as an index. A `coreglass: proven` mark means the
    assert was discharged and may be erased. `coreglass: allow` suppresses
    the line.
    """
    findings = []
    shared = _shared_names(source)
    ifs = []
    depth = 0
    divergent_return = False
    written = {}
    pending_assert = None
    elision_fired = False

    for lineno, raw in enumerate(source.splitlines(), 1):
        allow = bool(_CUDA_ALLOW.search(raw))
        proven = bool(_CUDA_PROVEN.search(raw))
        code = _cuda_code(raw)
        if re.search(r"\b__(?:global|device)__\b", code):
            ifs.clear()
            depth = 0
            divergent_return = False
            written.clear()
            pending_assert = None
            elision_fired = False

        cond = _if_condition(code)
        varying_if = bool(cond is not None and _THREAD_VARY.search(cond))
        has_barrier = bool(_BLOCK_BARRIER.search(code))
        has_return = bool(re.search(r"\breturn\b", code))
        opens = code.count("{")
        closes = code.count("}")

        if varying_if and opens == 0 and not allow:
            if has_barrier:
                findings.append({
                    "file": path, "line": lineno, "rule": "uniform-barriers",
                    "detail": "block barrier sits in a thread-varying branch; "
                              "every participant must reach it"})
            if has_return:
                divergent_return = True
        elif cond is not None and opens:
            ifs.append({"depth": depth + 1, "varying": varying_if,
                        "saw_return": False})

        inside_varying = any(fr["varying"] for fr in ifs)
        if has_return and inside_varying:
            for fr in reversed(ifs):
                if fr["varying"]:
                    fr["saw_return"] = True
                    break

        if not allow and shared and "__shared__" not in code:
            writes = _shared_writes(code, shared)
            for name in sorted(_shared_reads(code, shared)):
                if name in written:
                    findings.append({
                        "file": path, "line": lineno, "rule": "shared-race",
                        "detail": f"same-phase read of shared {name} after a "
                                  "write with no block barrier"})
            for name in writes:
                written.setdefault(name, lineno)

        if (not allow and pending_assert and not elision_fired
                and pending_assert[1] and re.search(
                    rf"\w+\s*\[\s*{re.escape(pending_assert[1])}\s*\]", code)):
            findings.append({
                "file": path, "line": lineno,
                "rule": "unproven-assert-elision",
                "detail": f"assert on {pending_assert[1]} is the only guard "
                          "before this index; erasing an unproven assert "
                          "leaves the access unchecked"})
            elision_fired = True
            pending_assert = None

        if has_barrier and not allow:
            if divergent_return and not inside_varying:
                findings.append({
                    "file": path, "line": lineno, "rule": "uniform-barriers",
                    "detail": "a thread-varying return already left this "
                              "barrier unreached"})
            elif inside_varying and not (varying_if and opens == 0):
                findings.append({
                    "file": path, "line": lineno, "rule": "uniform-barriers",
                    "detail": "block barrier sits in a thread-varying branch; "
                              "every participant must reach it"})
            written.clear()
            pending_assert = None

        depth += opens - closes
        if depth < 0:
            depth = 0
        while ifs and ifs[-1]["depth"] > depth:
            closed = ifs.pop()
            if closed["varying"] and closed["saw_return"]:
                divergent_return = True

        asserted = _ASSERT_STMT.search(code)
        if asserted:
            if proven:
                pending_assert = None
            else:
                pending_assert = (lineno, _assert_var(asserted.group(1)))
                elision_fired = False
        elif pending_assert and lineno - pending_assert[0] > 3:
            pending_assert = None

    return findings


# ---------------------------------------------------------------------------
# #262 dequant-redundancy roofline + event-vs-HW-timer split (kernel traces)
# ---------------------------------------------------------------------------

_DEQUANT_RE = re.compile(r"(?i)dequant|requant|unpack_q|quant_row")
_MATMUL_RE = re.compile(r"(?i)gemm|gemv|matmul|sgemm|hgemm|mma")
# a decompressed copy re-read by the next matmul more than doubles the weight
# traffic the fused (dequantize-in-registers) path needs
_REDUNDANT_FRACTION = 0.5
_TIMER_DIVERGENCE = 0.05   # event-vs-HW-timer split above 5% flags


def _trace_kernels(trace):
    """The kernel rows of a trace, or None when it is malformed. No kernels at all is an empty trace."""
    kernels = (trace.get("kernels") or []) if isinstance(trace, dict) else None
    ok = isinstance(kernels, list) and all(isinstance(k, dict) for k in kernels)
    return kernels if ok else None


_MALFORMED_TRACE = 'malformed trace: expected {"kernels": [{"name": ...}, ...]} — nothing was checked'


def dequant_redundancy_guard(trace) -> tuple[bool, list[str]]:
    """Workbook #262: a dequant kernel whose decompressed output the following
    matmul re-reads pays the weight volume twice — the fused path needs one
    weight read. Also splits attribution when the same kernel was timed by a
    CUDA/event timer and a hardware (SM) timer that disagree past 5%: overlapping
    launches make wall-clock events over-attribute against HW cycles.

    trace: {"kernels": [{"name", "output_bytes"?, "weight_bytes"?, "gpu_ms"?,
                         "timer_ms": {"event": .., "hw": ..}?}, ...]}.
    """
    findings = []
    kernels = _trace_kernels(trace)
    if kernels is None:
        return False, [_MALFORMED_TRACE]
    for k in kernels:
        timers = k.get("timer_ms") if isinstance(k.get("timer_ms"), dict) else {}
        for field, v in (("output_bytes", k.get("output_bytes")), ("weight_bytes", k.get("weight_bytes")),
                         ("timer_ms.event", timers.get("event")), ("timer_ms.hw", timers.get("hw"))):
            if v is not None and not (_num(v) and v >= 0):
                findings.append(f"{k.get('name')}: {field} {v!r} is not a finite non-negative number")
    for prev, cur in pairwise(kernels):
        if not (_DEQUANT_RE.search(str(prev.get("name") or ""))
                and _MATMUL_RE.search(str(cur.get("name") or ""))):
            continue
        out_b, w_b = prev.get("output_bytes"), cur.get("weight_bytes")
        if not (_num(out_b) and _num(w_b) and out_b > 0 and w_b > 0):
            continue
        if out_b >= _REDUNDANT_FRACTION * w_b:
            findings.append(
                f"dequant-redundancy: {prev.get('name')} decompressed "
                f"{out_b / (1 << 20):.1f} MiB that {cur.get('name')} re-reads "
                f"({out_b / w_b:.2f}x the weight volume) — the fused "
                f"dequantize-in-registers path needs one weight read")
    for k in kernels:
        timers = k.get("timer_ms")
        if not isinstance(timers, dict):
            continue
        event, hw = timers.get("event"), timers.get("hw")
        if not (_num(event) and _num(hw) and min(event, hw) >= 0 and max(event, hw) > 0):
            continue
        if abs(event - hw) / max(event, hw) > _TIMER_DIVERGENCE:
            findings.append(
                f"{k.get('name')}: event timer {event:g} ms vs hw timer {hw:g} ms "
                f"({abs(event - hw) / max(event, hw):.0%} apart) — split attribution: "
                f"overlapping launches make events over-attribute")
    return not findings, findings


# ---------------------------------------------------------------------------
# #260 LoRA fusion-breaking dequant/recast split (per-layer launch sequences)
# ---------------------------------------------------------------------------

# cast needs a boundary or a conversion prefix: a bare substring hits the
# broadcast family (not a conversion); re/up/down/type- compounds still match.
_RECAST_RE = re.compile(r"(?i)\bcvt_|(?<![a-z0-9])(?:re|up|down|type)?cast|convert|_to_f16|_to_f32|_to_bf16")
# the adapter side must be an adapter *matmul* — an adapter_copy launch is not
_ADAPTER_RE = re.compile(r"(?i)lora|adapter|lo_cr|pulid")


def lora_fusion_break_guard(layer) -> tuple[bool, list[str]]:
    """Workbook #260: a fused LoRA application reads base quant weights once and
    adds the adapter in registers. The broken shape is a launch sequence that
    materializes the weights (dequant), converts them again (recast), and only
    then runs the adapter matmuls — the recast exists to undo the dequant's
    dtype, which is the fusion failing.

    layer: {"kernels": [{"name", "bytes"?}, ...]} for one layer's launches, in order.
    """
    findings = []
    kernels = _trace_kernels(layer)
    if kernels is None:
        return False, [_MALFORMED_TRACE]
    names = [str(k.get("name") or "") for k in kernels]
    for i, name in enumerate(names[:-1]):
        if not (_DEQUANT_RE.search(name) and i + 1 < len(names)
                and _RECAST_RE.search(names[i + 1])):
            continue
        adapter = next((n for n in names[i + 2:]
                        if _ADAPTER_RE.search(n) and _MATMUL_RE.search(n)), None)
        if adapter is None:
            continue
        findings.append(
            f"LoRA fusion broke: {name} -> {names[i + 1]} -> {adapter} — the "
            f"dequant/recast split materializes and re-casts the weights the fused "
            f"adapter add was meant to leave compressed")
        break
    return not findings, findings


# ---------------------------------------------------------------------------
# Workbook #294 Transfer #3 — static kernel audit: -ffast-math-unsafe isnan(),
# unclamped 0x7fffffff router sentinels, NaN-swallowing min/clamp/fminf/fmaxf.
# Scope: MSL, CUDA, WGSL, GLSL (and OpenCL/HLSL spellings of the same builtins).
# ---------------------------------------------------------------------------

_NAN_KERNEL_EXT = (".cu", ".cuh", ".metal", ".wgsl", ".glsl", ".comp",
                   ".frag", ".vert", ".geom", ".cl", ".hlsl",
                   ".cc", ".cpp", ".cxx", ".h", ".hpp")

# isnan() under -ffast-math/-ffinite-math-only is free to fold to a constant
# false: the optimizer assumes no NaN exists, so the guard the author wrote
# silently never runs. A NaN check has to be a bit test — e.g.
# (as_uint(x) & 0x7fffffff) > 0x7f800000 — or live in a no-fast-math region.
_ISNAN_CALL = re.compile(r"\bisnan\s*\(")

# MoE/router sentinel: 0x7fffffff (INT_MAX) marks "no expert selected". If the
# sentinel reaches expert-index arithmetic or a gather offset unclamped it is
# an OOB read, not a skip. A literal counts as clamped only when the same
# statement bounds it (min/clamp around the value itself).
_ROUTER_SENTINEL = re.compile(
    r"0[xX]7[fF]{7}[uUlL]*\b|\bINT_MAX\b|\b2147483647[uUlL]*\b")
_SENTINEL_CLAMPED = re.compile(
    r"\b(?:min|clamp)\s*\([^;]*(?:0[xX]7[fF]{7}|INT_MAX|\b2147483647)")
# `bits & 0x7fffffff` is the sign-clearing mask of the isnan-free bit test
# (the one ffastmath-isnan recommends), not a sentinel value.
_SENTINEL_MASK = re.compile(
    r"&\s*(?:0[xX]7[fF]{7}|2147483647)[uUlL]*\b|"
    r"\b(?:0[xX]7[fF]{7}|2147483647)[uUlL]*\s*&(?!&)")

# Float min/max/clamp spellings that drop or propagate NaN differently across
# platforms (IEEE fmin/fmax vs fast-math select) — one NaN score/partial can
# silently change which expert/branch/token wins.
_NAN_SWALLOW = re.compile(
    r"\b(?:fminf|fmaxf|fmin|fmax|fminimum|fmaximum|fast::(?:min|max|clamp)|"
    r"metal::(?:min|max|clamp))\s*\(")
# bare min()/max()/clamp() only counts when a float literal or float-typed token
# is on the same line — integer index min() or clamp() is not a NaN surface.
_BARE_MINMAX = re.compile(r"(?<!f)(?<!::)\b(?:min|max|clamp)\s*\(")
_FLOAT_HINT = re.compile(
    r"\d+\.\d|\df\b|\b(?:float|half|f16|f32|bfloat|bf16|vec[234]<float>)\b")


def scan_ffastmath_isnan(source: str, path: str = "<source>") -> list[dict]:
    """isnan() call sites — unsafe wherever -ffast-math/-ffinite-math-only can
    reach the translation unit (nvcc -use_fast_math, Metal -ffast-math default
    on, WGSL/GLSL fast-math pipelines)."""
    findings = []
    for i, ln in enumerate(_strip_comments(source.splitlines()), 1):
        if _ISNAN_CALL.search(ln):
            findings.append({
                "file": path, "line": i, "rule": "ffastmath-isnan",
                "detail": ln.strip() + " — isnan() folds to false under "
                                       "-ffast-math/-ffinite-math-only; use "
                                       "a bit test ((bits & 0x7fffffff) > "
                                       "0x7f800000) or pin this TU to "
                                       "finite-math-off",
            })
    return findings


def scan_router_sentinel(source: str, path: str = "<source>") -> list[dict]:
    """0x7fffffff/INT_MAX router sentinels that reach code unclamped."""
    findings = []
    for i, ln in enumerate(_strip_comments(source.splitlines()), 1):
        if (_ROUTER_SENTINEL.search(_SENTINEL_MASK.sub(" ", ln))
                and not _SENTINEL_CLAMPED.search(ln)):
            findings.append({
                "file": path, "line": i, "rule": "router-sentinel-unclamped",
                "detail": ln.strip() + " — 0x7fffffff router sentinel without "
                                       "a clamp on this statement; if it "
                                       "reaches expert-index/gather "
                                       "arithmetic it is an OOB read, not a "
                                       "skip — clamp before use",
            })
    return findings


def scan_nan_swallow(source: str, path: str = "<source>") -> list[dict]:
    """min/clamp/fminf/fmaxf on float operands — NaN propagation differs per
    platform (IEEE fmin drops NaN; fast-math min may propagate it), so the same
    weights diverge across MSL/CUDA/WGSL/GLSL."""
    findings = []
    for i, ln in enumerate(_strip_comments(source.splitlines()), 1):
        if _NAN_SWALLOW.search(ln) or (
                _BARE_MINMAX.search(ln) and _FLOAT_HINT.search(ln)):
            findings.append({
                "file": path, "line": i, "rule": "nan-swallow-minmax",
                "detail": ln.strip() + " — min/max/clamp NaN semantics differ "
                                       "across platforms (fmin drops NaN, "
                                       "fast-math selects may keep it); "
                                       "canonicalize NaN (isnan-free bit "
                                       "test) before the reduction or "
                                       "document the chosen semantic",
            })
    return findings


def nan_static_guard(source: str, path: str = "<source>") -> list[dict]:
    """All Workbook #294 Transfer #3 static checks over one kernel source."""
    return (scan_ffastmath_isnan(source, path)
            + scan_router_sentinel(source, path)
            + scan_nan_swallow(source, path))


# ---------------------------------------------------------------------------
# Workbook #294 Transfer #3 — Pre-Ready Weight Residency Gate: verify the
# model's wired bytes before Request #1, with speculative decode OFF.
# ---------------------------------------------------------------------------

RESIDENCY_WIRED_TOL = 0.98   # wired bytes must reach >= 98% of expected
RESIDENCY_WIRED_HI = 1.02    # and not overshoot expected by > 2%

# Receipt key spellings accepted from producers (first hit wins, like the
# other guards' key conventions).
_RES_WIRED_KEYS = ("wired_bytes", "resident_wired_bytes", "wired")
_RES_EXPECTED_KEYS = ("expected_bytes", "weights_bytes", "manifest_bytes",
                      "expected_wired_bytes")
_RES_REQUEST_KEYS = ("requests_served", "requests_completed",
                     "requests_handled", "request_index")
_RES_SPEC_KEYS = ("spec_decode", "speculative_decode", "spec_decode_enabled",
                  "speculative_decode_enabled", "spec_decoding", "draft",
                  "draft_model", "draft_tokens")
_RES_PREREADY_KEYS = ("pre_ready", "before_first_request", "phase")


def _first_num(d, keys):
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return k, v
    return None, None


_SPEC_OFF_STRINGS = ("off", "disabled", "false", "no", "none", "0", "")


def _spec_off(v) -> bool:
    """An explicit "off": False, 0, null, or an off spelling. Absence is not off."""
    if v is None or v is False:
        return True
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v == 0
    return isinstance(v, str) and v.strip().lower() in _SPEC_OFF_STRINGS


def weight_residency_plan() -> dict:
    """The producer contract for a residency receipt: load the model with
    speculative decode OFF, snapshot wired/resident bytes before Request #1,
    record requests_served == 0 plus the manifest's expected weight bytes."""
    return {"schema": "coreglass/weight-residency-plan/v1",
            "record": {"wired_bytes": "resident/wired bytes after load, "
                                    "before request #1",
                       "expected_bytes": "weight bytes the manifest expects",
                       "requests_served": 0,
                       "spec_decode": "must be off/false during the gate"},
            "tol": {"wired >= expected": RESIDENCY_WIRED_TOL,
                    "wired <= expected": RESIDENCY_WIRED_HI}}


def weight_residency_gate(d, *, tol=RESIDENCY_WIRED_TOL,
                          hi=RESIDENCY_WIRED_HI) -> tuple[bool, list[str]]:
    """Pre-Ready Weight Residency Gate over one receipt dict.

    Passes only when the receipt proves (a) the measurement happened before
    Request #1, (b) speculative decode was OFF, and (c) wired bytes sit within
    [tol, hi] of the expected weight bytes. Missing fields fail — an
    unverifiable gate is not a gate.
    """
    reasons = []
    if not isinstance(d, dict):
        return False, ["receipt is not a JSON object"]

    # (a) must be measured pre-Request #1. Every request counter present must
    # say zero: one zero beside a nonzero sibling is not a pre-Ready snapshot.
    counts = [(k, d[k]) for k in _RES_REQUEST_KEYS if k in d]
    phase = next((d[k] for k in _RES_PREREADY_KEYS if d.get(k) is not None),
                 None)
    pre_ready = phase is True or phase == "pre-ready"
    if not counts and not pre_ready:
        reasons.append("missing requests_served/pre_ready field — cannot "
                       "prove residency was measured before Request #1")
    for key, n in counts:
        if (not isinstance(n, (int, float)) or isinstance(n, bool)
                or not math.isfinite(n)):
            reasons.append(f"{key}={n!r} — not a request count; cannot prove "
                           "residency was measured before Request #1")
        elif n != 0:
            reasons.append(f"{key}={n:g} — residency measured after request "
                           "#1; gate requires the pre-Ready snapshot")

    # (b) speculative decode must be OFF while wired bytes are sampled —
    # draft-model scratch distorts the resident set. Off must be stated: a
    # receipt that never mentions speculative decode cannot prove it was off.
    spec = [(k, d[k]) for k in _RES_SPEC_KEYS if k in d]
    if not spec:
        reasons.append("missing spec_decode field — cannot prove speculative "
                       "decode was OFF during the residency gate")
    for k, v in spec:
        if not _spec_off(v):
            reasons.append(f"{k}={v} — speculative decode was ON during the "
                           "residency gate; re-measure with it OFF")

    # (c) wired bytes within [tol, hi] of expected.
    wkey, wired = _first_num(d, _RES_WIRED_KEYS)
    ekey, expected = _first_num(d, _RES_EXPECTED_KEYS)
    if wkey is None:
        reasons.append("missing wired_bytes — the gate's whole measurement")
    elif not (math.isfinite(wired) and wired > 0):
        reasons.append(f"{wkey}={wired!r} — wired bytes must be a finite "
                       "positive count")
        wired = None
    if ekey is None:
        reasons.append("missing expected_bytes — nothing to verify wired "
                       "bytes against")
    elif not (math.isfinite(expected) and expected > 0):
        reasons.append(f"{ekey}={expected!r} — expected bytes must be a "
                       "finite positive count")
    elif wired is not None:
        if wired < expected * tol:
            reasons.append(
                f"{wkey}={wired:g} < {tol:.0%} of {ekey}={expected:g} — "
                f"weights not fully resident before Request #1 (silent "
                f"page-in on first requests)")
        elif wired > expected * hi:
            reasons.append(
                f"{wkey}={wired:g} > {hi:.0%} of {ekey}={expected:g} — "
                f"more than the weights are wired; check for scratch/draft "
                f"allocations polluting the gate")
    return not reasons, reasons
