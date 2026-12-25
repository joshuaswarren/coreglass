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
