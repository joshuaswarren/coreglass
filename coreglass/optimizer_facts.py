"""FTLC-style optimizer refusal receipts from kernel compiler passes.

Producers report decisions, Coreglass does not infer them from lowered code.
A producer's (kernel, pass, site) identifies an opportunity across runs;
reason and detail say why it was refused, and are not part of that identity.

Accepts both Coreglass `coreglass/optimizer-facts/v1` captures and native
FTLC `--facts=facts.json` (`{"ftlc_facts": 1, "opt": N, "functions": [...]}`)
captures (Workbook #389).
"""

import json
from pathlib import Path

SCHEMA = "coreglass/optimizer-facts/v1"
FTLC_KEY = "ftlc_facts"
FTLC_VERSION = 1
FTLC_PRODUCER = "ftlc"
PROVENANCE = ("measured", "replay", "modeled", "demo")
IDENTITY = ("kernel", "pass", "site")
_FIELDS = (*IDENTITY, "reason", "detail")
_EFFECTS = ("may_throw", "allocates", "syscall")
_FTLC_COUNT_KEYS = (
    "functions_analyzed",
    "runtime_functions_skipped",
    "inlined_calls",
    "refused_calls",
    "vectorized_loops",
    "refused_loops",
    "effect_barriers",
    "spill_functions",
    "total_spill_slots",
    "total_code_bytes",
    "total_ir_after",
)
_MISSING = object()

_INLINING_REASONS = (
    ("callee too large", "callee-too-large"),
    ("caller too large", "caller-too-large"),
    ("cold call site", "cold-call-site"),
    ("recursive", "recursive"),
    ("declared noinline", "declared-noinline"),
    ("indirect call", "indirect-call"),
    ("no definition in the program", "no-definition"),
    ("never returns", "never-returns"),
    ("calls setjmp", "calls-setjmp"),
    ("function-pointer dispatcher", "fnptr-dispatch"),
    ("an arm of a function-pointer table", "fnptr-thunk"),
    ("a block copy or fill", "codegen-memop"),
    ("-o0 inlines only", "opt-o0"),
    ("its asm pins its own frame", "asm-frame-pin"),
    ("not considered by the inliner", "inliner-skipped"),
)

_VECTORIZATION_REASONS = (
    ("fewer than 8 iterations", "trip-count-too-small"),
    ("floating-point value carried across iterations", "fp-reduction-order"),
    ("integer division", "integer-division"),
    ("counter steps by", "non-unit-stride"),
    ("control flow in its body", "control-flow"),
    ("not a counted loop", "not-counted-loop"),
    ("calls '", "call-in-loop"),
    ("no vectorizer takes its operations", "unsupported-ops"),
)


def is_ftlc_facts(doc):
    """True when `doc` carries FTLC's native `--facts=facts.json` envelope."""
    return isinstance(doc, dict) and FTLC_KEY in doc


def _text(obj, key, where):
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}.{key}: expected nonempty text")
    return value


def _opt_text(obj, key, where):
    if key not in obj or obj[key] is None:
        return None
    return _text(obj, key, where)


def _nonneg_int(obj, key, where, *, required=False):
    if key not in obj or obj[key] is None:
        if required:
            raise ValueError(f"{where}.{key}: expected an integer >= 0")
        return None
    value = obj[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"{where}.{key}: expected an integer >= 0")
    return value


def _identity(row):
    return tuple(row[key] for key in IDENTITY)


def _classify(why, table, fallback):
    low = why.lower()
    for needle, slug in table:
        if needle in low:
            return slug
    return fallback


def _unique_site(indexed, kernel, pass_name, base_site):
    site = base_site
    seq = 1
    while (kernel, pass_name, site) in indexed:
        seq += 1
        site = f"{base_site}#{seq}"
    return site


def _from_ftlc(doc, where, *, include_runtime=False):
    version = doc.get(FTLC_KEY)
    if type(version) is not int or version != FTLC_VERSION:
        raise ValueError(f"{where}.{FTLC_KEY}: expected version {FTLC_VERSION}")
    opt = _nonneg_int(doc, "opt", where, required=True)
    prov = doc.get("prov", "measured")
    if prov not in PROVENANCE:
        raise ValueError(f"{where}.prov: expected one of {', '.join(PROVENANCE)}")
    functions = doc.get("functions")
    if not isinstance(functions, list):
        raise ValueError(f"{where}.functions: expected a list")

    indexed = {}
    seen_kernels = set()
    functions_analyzed = 0
    runtime_skipped = 0
    inlined_calls = 0
    refused_calls = 0
    vectorized_loops = 0
    refused_loops = 0
    effect_barriers = 0
    spill_functions = 0
    total_spill_slots = 0
    total_code_bytes = 0
    total_ir_before = 0
    has_ir_before = False
    total_ir_after = 0

    for i, fn in enumerate(functions):
        f_at = f"{where}.functions[{i}]"
        if not isinstance(fn, dict):
            raise ValueError(f"{f_at}: expected a function object")
        kernel = _text(fn, "name", f_at)
        if "shown" in fn and fn["shown"] is not None:
            _text(fn, "shown", f_at)
        fn_loc = _opt_text(fn, "at", f_at)
        runtime = fn.get("runtime", False)
        if type(runtime) is not bool:
            raise ValueError(f"{f_at}.runtime: expected a boolean")
        if runtime and not include_runtime:
            runtime_skipped += 1
            continue
        if kernel in seen_kernels:
            raise ValueError(f"{f_at}.name: duplicate function {kernel!r}")
        seen_kernels.add(kernel)
        functions_analyzed += 1

        ir_before = _nonneg_int(fn, "ir_before", f_at)
        if ir_before is not None:
            has_ir_before = True
            total_ir_before += ir_before
        ir_after = _nonneg_int(fn, "ir_after", f_at)
        if ir_after is not None:
            total_ir_after += ir_after
        code_bytes = _nonneg_int(fn, "code_bytes", f_at)
        if code_bytes is not None:
            total_code_bytes += code_bytes
        frame_bytes = _nonneg_int(fn, "frame_bytes", f_at)
        spill_slots = _nonneg_int(fn, "spill_slots", f_at)

        inlined = fn.get("inlined", [])
        if not isinstance(inlined, list):
            raise ValueError(f"{f_at}.inlined: expected a list")
        for j, entry in enumerate(inlined):
            e_at = f"{f_at}.inlined[{j}]"
            if not isinstance(entry, dict):
                raise ValueError(f"{e_at}: expected an object")
            _text(entry, "callee", e_at)
            _opt_text(entry, "at", e_at)
        inlined_calls += len(inlined)

        calls = fn.get("calls", [])
        if not isinstance(calls, list):
            raise ValueError(f"{f_at}.calls: expected a list")
        for j, call in enumerate(calls):
            c_at = f"{f_at}.calls[{j}]"
            if not isinstance(call, dict):
                raise ValueError(f"{c_at}: expected a call object")
            callee = call.get("callee")
            if not isinstance(callee, str):
                raise ValueError(f"{c_at}.callee: expected a string")
            callee_label = callee.strip() or "<indirect>"
            loc = _opt_text(call, "at", c_at)
            why = _text(call, "why", c_at)
            base_site = f"{callee_label}@{loc}" if loc else f"{callee_label}#{j}"
            site = _unique_site(indexed, kernel, "inlining", base_site)
            indexed[(kernel, "inlining", site)] = {
                "kernel": kernel,
                "pass": "inlining",
                "site": site,
                "reason": _classify(why, _INLINING_REASONS, "inlining-refused"),
                "detail": why,
            }
            refused_calls += 1

        loops = fn.get("loops", [])
        if not isinstance(loops, list):
            raise ValueError(f"{f_at}.loops: expected a list")
        for j, loop in enumerate(loops):
            l_at = f"{f_at}.loops[{j}]"
            if not isinstance(loop, dict):
                raise ValueError(f"{l_at}: expected a loop object")
            vec = loop.get("vectorized")
            if type(vec) is not bool:
                raise ValueError(f"{l_at}.vectorized: expected a boolean")
            loc = _opt_text(loop, "at", l_at)
            if vec:
                _opt_text(loop, "how", l_at)
                vectorized_loops += 1
                continue
            why = _text(loop, "why", l_at)
            sub_notes = []
            sub_refused = loop.get("refused", [])
            if not isinstance(sub_refused, list):
                raise ValueError(f"{l_at}.refused: expected a list")
            for q, sub in enumerate(sub_refused):
                s_at = f"{l_at}.refused[{q}]"
                if not isinstance(sub, dict):
                    raise ValueError(f"{s_at}: expected a refusal object")
                by = _text(sub, "by", s_at)
                sub_why = _text(sub, "why", s_at)
                op = _opt_text(sub, "op", s_at)
                sub_loc = _opt_text(sub, "at", s_at)
                ctx = " ".join(p for p in (op, f"@{sub_loc}" if sub_loc else None) if p)
                sub_notes.append(f"{by}: {sub_why}" + (f" ({ctx})" if ctx else ""))
            detail = why + (f" [pass refusals: {'; '.join(sub_notes)}]" if sub_notes else "")
            base_site = f"loop@{loc}" if loc else f"loop#{j}"
            site = _unique_site(indexed, kernel, "vectorization", base_site)
            indexed[(kernel, "vectorization", site)] = {
                "kernel": kernel,
                "pass": "vectorization",
                "site": site,
                "reason": _classify(why, _VECTORIZATION_REASONS, "vectorization-refused"),
                "detail": detail,
            }
            refused_loops += 1

        for effect in _EFFECTS:
            witness = fn.get(effect)
            if witness is None:
                continue
            e_at = f"{f_at}.{effect}"
            if not isinstance(witness, dict):
                raise ValueError(f"{e_at}: expected null or an effect witness object")
            w_callee = _opt_text(witness, "callee", e_at)
            w_what = _opt_text(witness, "what", e_at)
            if w_callee is None and w_what is None:
                raise ValueError(f"{e_at}: expected nonempty callee or what")
            w_loc = _opt_text(witness, "at", e_at)
            w_detail = f"via call {w_callee}" if w_callee is not None else w_what
            if w_loc:
                w_detail = f"{w_detail} ({w_loc})"
            base_site = f"{effect}@{w_loc}" if w_loc else effect
            site = _unique_site(indexed, kernel, "effects", base_site)
            indexed[(kernel, "effects", site)] = {
                "kernel": kernel,
                "pass": "effects",
                "site": site,
                "reason": effect.replace("_", "-"),
                "detail": w_detail,
            }
            effect_barriers += 1

        if spill_slots:
            spill_functions += 1
            total_spill_slots += spill_slots
            parts = [f"{spill_slots} spill slot(s)"]
            if frame_bytes is not None:
                parts.append(f"{frame_bytes} B frame")
            if code_bytes is not None:
                parts.append(f"{code_bytes} B code")
            base_site = f"frame@{fn_loc}" if fn_loc else "frame"
            site = _unique_site(indexed, kernel, "regalloc", base_site)
            indexed[(kernel, "regalloc", site)] = {
                "kernel": kernel,
                "pass": "regalloc",
                "site": site,
                "reason": "register-spill",
                "detail": ", ".join(parts),
            }

    return {
        "schema": SCHEMA,
        "producer": FTLC_PRODUCER,
        "prov": prov,
        "refusals": [indexed[key] for key in sorted(indexed)],
        "ftlc": {
            "version": FTLC_VERSION,
            "opt": opt,
            "include_runtime": bool(include_runtime),
            "functions_analyzed": functions_analyzed,
            "runtime_functions_skipped": runtime_skipped,
            "inlined_calls": inlined_calls,
            "refused_calls": refused_calls,
            "vectorized_loops": vectorized_loops,
            "refused_loops": refused_loops,
            "effect_barriers": effect_barriers,
            "spill_functions": spill_functions,
            "total_spill_slots": total_spill_slots,
            "total_code_bytes": total_code_bytes,
            "total_ir_before": total_ir_before if has_ir_before else None,
            "total_ir_after": total_ir_after,
        },
    }


def _validate_ftlc_block(ftlc, where):
    if not isinstance(ftlc, dict):
        raise ValueError(f"{where}: expected an object")
    version = ftlc.get("version")
    if type(version) is not int or version != FTLC_VERSION:
        raise ValueError(f"{where}.version: expected version {FTLC_VERSION}")
    _nonneg_int(ftlc, "opt", where, required=True)
    if type(ftlc.get("include_runtime")) is not bool:
        raise ValueError(f"{where}.include_runtime: expected a boolean")
    for key in _FTLC_COUNT_KEYS:
        _nonneg_int(ftlc, key, where, required=True)
    _nonneg_int(ftlc, "total_ir_before", where)
    return dict(ftlc)


def _snapshot(doc, where, *, include_runtime=False):
    if is_ftlc_facts(doc):
        return _from_ftlc(doc, where, include_runtime=include_runtime)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"{where}: expected a {SCHEMA} or native FTLC ({FTLC_KEY}: {FTLC_VERSION}) object")
    producer = _text(doc, "producer", where)
    prov = doc.get("prov")
    if prov not in PROVENANCE:
        raise ValueError(f"{where}.prov: expected one of {', '.join(PROVENANCE)}")
    rows = doc.get("refusals")
    if not isinstance(rows, list):
        raise ValueError(f"{where}.refusals: expected a list (empty if no refusals were recorded)")
    indexed = {}
    for i, row in enumerate(rows):
        at = f"{where}.refusals[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{at}: expected a refusal object")
        refusal = {key: _text(row, key, at) for key in _FIELDS}
        identity = _identity(refusal)
        if identity in indexed:
            raise ValueError(f"{at}: duplicate kernel/pass/site {identity!r}")
        indexed[identity] = refusal
    out = {"schema": SCHEMA, "producer": producer, "prov": prov,
           "refusals": [indexed[key] for key in sorted(indexed)]}
    if "ftlc" in doc:
        out["ftlc"] = _validate_ftlc_block(doc["ftlc"], f"{where}.ftlc")
    return out


def _changes(before, after):
    left = {_identity(row): row for row in before}
    right = {_identity(row): row for row in after}
    changes = []
    for key in sorted(left.keys() | right.keys()):
        old, new = left.get(key), right.get(key)
        if old == new:
            continue
        kind = "added" if old is None else "removed" if new is None else "changed"
        changes.append({"kind": kind, "before": old, "after": new})
    return changes


def analyze(doc, *, baseline=_MISSING, include_runtime=False):
    """Canonicalize a snapshot, optionally comparing it to a second snapshot.

    Reports embed the baseline so the diff can be reproduced from the receipt.
    A removed refusal only says it was not reported in the new capture.
    """
    report = {**_snapshot(doc, "facts", include_runtime=include_runtime), "ok": True}
    if baseline is _MISSING:
        baseline = doc.get("baseline", _MISSING)
    if baseline is not _MISSING:
        previous = _snapshot(baseline, "baseline", include_runtime=include_runtime)
        if previous["producer"] != report["producer"]:
            raise ValueError("baseline.producer: compare captures from the same producer (site IDs are producer-scoped)")
        report["baseline"] = previous
        report["changes"] = _changes(previous["refusals"], report["refusals"])
    return report


def inspect(facts, baseline=None, *, include_runtime=False):
    doc = json.loads(Path(facts).read_text(encoding="utf-8"))
    if baseline is None:
        return analyze(doc, include_runtime=include_runtime)
    return analyze(doc, baseline=json.loads(Path(baseline).read_text(encoding="utf-8")),
                   include_runtime=include_runtime)


def describe(report):
    def label(row):
        return f"{row['kernel']} / {row['pass']} / {row['site']}"

    def why(row):
        return f"{row['reason']}: {row['detail']}"

    rows = report["refusals"]
    lines = [f"{report['producer']} optimizer facts ({report['prov']}): {len(rows)} refusal(s) recorded"]
    if ftlc := report.get("ftlc"):
        rt_note = (f" ({ftlc['runtime_functions_skipped']} runtime skipped)"
                   if ftlc.get("runtime_functions_skipped") else "")
        lines.append(
            f"  FTLC -O{ftlc['opt']}: {ftlc['functions_analyzed']} function(s){rt_note}, "
            f"{ftlc['inlined_calls']} inlined, {ftlc['refused_calls']} call refusal(s), "
            f"{ftlc['vectorized_loops']} vectorized / {ftlc['refused_loops']} refused loop(s), "
            f"{ftlc['effect_barriers']} effect barrier(s), {ftlc['total_spill_slots']} spill slot(s)"
        )
    lines.extend(f"  {label(row)} — {why(row)}" for row in rows)
    if "changes" in report:
        changes = report["changes"]
        lines.append(f"vs baseline ({report['baseline']['prov']}): {len(changes)} changed site(s)")
        for change in changes:
            old, new = change["before"], change["after"]
            if old is None:
                lines.append(f"  added {label(new)} — {why(new)}")
            elif new is None:
                lines.append(f"  no longer reported {label(old)} — was {why(old)}")
            else:
                lines.append(f"  changed {label(new)} — {why(old)} → {why(new)}")
    return "\n".join(lines)
