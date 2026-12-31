"""Small report-receipt analyzers for `coreglass xray` that wrap sibling coreglass modules
(roofline, attunekv, mem-cliff, ggml timings, hawkeye, ...).

Split out of ``xray.py`` (G14 modular vendor analyzers); ``coreglass.xray`` re-exports the
entry points."""

import json
import statistics
from pathlib import Path

from coreglass import (
    attunekv,
    exl3_kernels,
    gate,
    ggml_timings,
    guards,
    litertlm,
    locate_error,
    looped_moe,
    mem_cliff,
    optimizer_facts,
    physical_bounds,
    rank_timeline,
    roofline,
    split_crossover,
    vk_decode_xray,
)
from coreglass.shader_analysis import SPILL_CLIFF
from coreglass.xray_common import (
    _att,
    _comp,
    _dicts,
    _finite,
    _fnum,
    _g,
    _head,
    _plural,
    _positive,
    _share01,
    _src,
)
from coreglass.xray_mlx import (
    _grid_note,
)


def _ggml_matmuls(out, src, name, unit, rows, prov, rule, top=5):
    """The rates of `rows`, [(shape text, calls, us, amount)], as one row over all shapes and the longest ones."""
    rows = [r for r in rows if _finite(r[2]) and _finite(r[3])]
    if not rows:
        return
    fastest = max(rows, key=lambda r: r[3] / r[2])
    whole = [("all shapes", *(sum(r[i] for r in rows) for i in (1, 2, 3)))] if len(rows) > 1 else []
    for i, (shape, calls, us, amount) in enumerate(whole + rows[:top]):
        note = f"{calls} dispatches, {us / 1e3:.3f} ms" + (f"; {rule}" if i == 0 else "")
        if whole and i == 0:
            note += f"; fastest: {fastest[0]} at {fastest[3] / fastest[2] / 1e3:.4g} {unit}"
        out["attribution"].append(_att("gpu", f"{name}, {shape}", float(f"{amount / us / 1e3:.4g}"), unit, src, prov=prov,
                                       note=note))

def _ggml_timings(path, found, pipelines=None, top=12):
    """`ggml_timings.parse` output: GPU time per op of a llama.cpp Vulkan run, and the rates of its matmuls. `pipelines`
    is the record of the pipeline statistics in the same log."""
    src, reports = _src(path), found["reports"]
    ops = ggml_timings.merged(reports)
    calls, total = sum(op.calls for op in ops), sum(op.us for op in ops)
    untimed = sum(op.calls for op in ops if not op.us)
    ops = [op for op in ops if op.us]
    out = {"tool": "llama.cpp", "kind": "vulkan-timings", "attribution": [], "headroom": [], "compile": [], "kernels": [],
           "meta": {"reports": len(reports), "dispatches": calls, "gpu_ms": round(total / 1e3, 3)},
           "flags": [("perf logger: a barrier follows every op, and a time includes any wait since the op before; these "
                      "timings are not release performance")]}
    if len(found["devices"]) == 1:
        out["meta"]["device"] = found["devices"][0]
    if untimed:
        rec = out if ops else pipelines or out
        rec["flags"].append(f"{untimed} dispatches took 0 us in the log: the GPU did not time them, so they have no row")
        if not ops:
            return rec
    kinds = {}
    for op in ops:
        row = kinds.setdefault(ggml_timings.kind(op), [0, 0.0])
        row[0], row[1] = row[0] + op.calls, row[1] + op.us
    ranked = sorted(kinds.items(), key=lambda kv: (-kv[1][1], kv[0]))
    rest = [row for _, row in ranked[top:]]
    if rest:
        ranked[top:] = [("other ops", [sum(r[0] for r in rest), sum(r[1] for r in rest)])]
    for name, (n, us) in ranked:
        out["attribution"].append(_att("gpu", name, round(us / n, 3), "us/dispatch", src, share=round(us / total, 4),
                                       note=f"{n} dispatches, {us / 1e3:.3f} ms"))

    many, one, together, unsized = [], [], 0.0, {}
    for op in ops:
        shape = ggml_timings.matmul(op)
        if shape is None:
            together += op.us if len(ggml_timings.members(op)) > 1 else 0.0
            continue
        text = f"{shape.inputs} in, {shape.outputs} out, {shape.type}"
        text += f", {shape.matrices} experts" if shape.matrices > 1 else ""
        text += f", batch {shape.batch}" if shape.batch > 1 else ""
        if shape.rows * shape.batch > 1:
            many.append((f"{shape.rows} rows, {text}", op.calls, op.us, ggml_timings.flop(shape) * op.calls))
        elif (size := ggml_timings.matrix_bytes(shape)) is None:
            unsized[shape.type] = unsized.get(shape.type, 0.0) + op.us
        else:
            one.append((text, op.calls, op.us, size * op.calls))
    if many:
        _ggml_matmuls(out, src, "matmul", "GFLOP/s", many, "measured", "FLOP as llama.cpp counts them")
    if one:
        _ggml_matmuls(out, src, "one-row matmul", "GB/s", one, "modeled", "a one-row matmul reads its matrix once")
    cheap = min(ops, key=lambda op: op.us / op.calls)
    fixed = cheap.us / cheap.calls
    out["attribution"].append(_att(
        "gpu", "fixed cost of a dispatch, at most", round(fixed, 3), "us/dispatch", src, prov="modeled",
        note=f"the mean of the cheapest op, {cheap.name}; for all {calls} dispatches at most {fixed * calls / 1e3:.3f} ms, "
             f"{fixed * calls / total:.1%} of the GPU time"))
    if len(reports) > 1:
        each = [sum(op.us for op in ops) / 1e3 for ops, _ in reports]
        out["attribution"].append(_att(
            "gpu", "GPU time per report, median", round(statistics.median(each), 3), "ms/report", src,
            note=f"{len(each)} reports, {min(each):.3f} to {max(each):.3f} ms; a report is one graph unless "
                 "GGML_VK_PERF_LOGGER_FREQUENCY was set"))
    if lost := ggml_timings.lost(reports):
        out["flags"].append(f"the totals in the log hold {lost / 1e3:.3f} ms more than its lines: lines are missing or mixed")
    if together:
        out["flags"].append(f"GGML_VK_PERF_LOGGER_CONCURRENT: {together / 1e3:.3f} ms are of ops timed together, so their "
                            "matmuls have no rate")
    if unsized:
        out["flags"].append(f"one-row matmul: no read rate for {sum(unsized.values()) / 1e3:.3f} ms, because the size of "
                            f"{', '.join(sorted(unsized))} is not known")
    if pipelines:
        name = f"{pipelines['tool']}:{pipelines['kind']}"
        for key in ("attribution", "headroom", "compile", "kernels"):
            out[key] += [{**row, "tool": name if key in ("attribution", "headroom") else pipelines["tool"],
                          "tool_name": pipelines["tool"], "tool_kind": name} for row in pipelines.get(key, [])]
        out["flags"] += pipelines["flags"]
        if "evidence" in pipelines:
            out["evidence"] = pipelines["evidence"]
        out["meta"] = {**pipelines["meta"], **out["meta"]}
    return out

def _hawkeye_check(d, path):
    """A coreglass/hawkeye-check/v1 receipt: naive vs optimized kernel times
    plus the profiler counters that prove the strategy engaged. When the
    named cell exists in the matrix the verdict is recomputed from the
    receipt's numbers — the receipt's own flags are never trusted."""
    src = _src(path)
    out = {"tool": "hawkeye", "kind": "check", "attribution": [], "headroom": [],
           "flags": [], "meta": {}, "timeline": []}
    chip, strategy = d.get("chip"), d.get("strategy")
    out["meta"] = {"chip": chip, "strategy": strategy, "workload": d.get("workload"),
                   "naive_us": d.get("naive_us"), "optimized_us": d.get("optimized_us")}

    # Recompute the cell check when the matrix has the cell; fall back to the
    # receipt's own verdict fields otherwise.
    evald = None
    try:
        from . import hawkeye
        _dir, cfg, problems = hawkeye._load_cell(chip, strategy)
        if cfg is not None:
            evald = hawkeye.evaluate_check(cfg, d)
    except (ImportError, SystemExit, OSError, ValueError):
        evald = None
    if evald is not None:
        out["meta"]["verdict"] = evald["verdict"]
        out["meta"]["speedup"] = evald["speedup"]
        out["meta"]["expected_gain_min"] = evald["expected_gain_min"]
        out["meta"]["checks"] = evald["checks"]
        out["flags"] += [f"check: {p}" for p in evald["problems"]]
        for c in evald["checks"]:
            if c["got"] is not None:
                out["attribution"].append(_att(
                    "gpu", f"{chip}/{strategy} {c['metric']}", c["got"], "counter", src,
                    note=f"{c['backend']}: want {c['op']} {c['want']}; "
                         f"{'ok' if c['ok'] else 'FAILED'}"))
    else:
        out["flags"].append(f"no matrix cell for {chip}/{strategy}; "
                            "receipt verdict taken as reported")
        out["meta"]["verdict"] = d.get("verdict")
        out["meta"]["speedup"] = d.get("speedup")

    naive_us, opt_us = d.get("naive_us"), d.get("optimized_us")
    if isinstance(naive_us, (int, float)) and isinstance(opt_us, (int, float)) \
            and naive_us > 0 and opt_us > 0:
        out["meta"]["speedup"] = round(naive_us / opt_us, 3)
        out["headroom"].append(_head(
            f"{chip}/{strategy} optimized kernel time vs naive", opt_us, naive_us, "us", src,
            note="headroom = share of naive kernel time eliminated"))
    return out

# ---------------------------------------------------------------------------
# v0.3 diagnostics: ODR duplicates, spill cliffs, CP-KV, bandwidth profiler
# ---------------------------------------------------------------------------

def _dump_num(v):
    """Coerce a numeric dump field; None/strings/bools are 0."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

def _odr_elfmap(d, path):
    """`coreglass odr-scan --out` (schema "coreglass/odr-elfmap/1"): symbol
    tables from one or more .so/.metallib objects, from `nm -C --defined-only`
    output or a metallib function table. Cross-object same-name symbols are
    the ODR hazard: template instantiations and static tables colliding
    between Metal/C++ kernel headers of one link unit."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "odr-elfmap", "attribution": [], "headroom": [],
           "flags": [], "meta": {"objects": len(d.get("objects") or [])}}
    # ODR risk tiers: lowercase nm types and u/v/w are file-local or
    # weak-object symbols the linker always folds safely, and U is
    # undefined — none is ever a duplicate-definition risk. Uppercase
    # V/W are weak/COMDAT: folded BY DESIGN, so only a hazard when the
    # folded definitions actually differ (differing size) — a silently
    # wrong pick. Everything else (T/D/B/R/...) is a strong global: any
    # definition in two objects is a link/AOT failure waiting to happen.
    _LOCAL = set("Uuvw")
    seen = {}
    for obj in d.get("objects") or []:
        p = obj.get("path", "?")
        for sym in obj.get("symbols") or []:
            name = sym.get("name") or "?"
            t = sym.get("type", "?")
            if t in _LOCAL or (len(t) == 1 and t.islower() and t.isalpha()):
                continue
            seen.setdefault(name, []).append((p, t,
                                              sym.get("demangled") or name,
                                              sym.get("size")))
    for name, hits in sorted(seen.items()):
        paths = sorted({p for p, _t, _d, _s in hits})
        label = name if len(name) <= 60 else name[:57] + "..."
        dup_in_object = len(paths) < len(hits)
        sizes = {s for s in (_s for _p, _t, _d, _s in hits) if s is not None}
        weak = all(t in ("V", "W") for _p, t, _d, _s in hits)
        risk = ((len(paths) >= 2 and not weak)
                or (weak and len(sizes) > 1)
                or (dup_in_object and len(sizes) > 1))
        if risk:
            out["flags"].append(
                f"{label}: defined in {len(paths)} objects ({', '.join(paths)}) — "
                "ODR duplicate-symbol risk at link/AOT time")
            out["attribution"].append(_att("gpu", label, len(paths), "objects", src,
                                           note=f"{len(hits)} definitions"))
        else:
            out["attribution"].append(_att("gpu", name, len(paths), "object", src,
                                           note=f"type {hits[0][1]}: {hits[0][2]}"))
    return out

def _spill_cliff(d, path):
    """`coreglass spill-cliff --out` (schema "coreglass/spill-cliff/1"): per-kernel
    register/spill rows in whatever ISA terms the dump provides. The cliff is
    >=252 registers on register-file ISAs (CUDA sm, RDNA4/AGX VGPR files hit
    allocation walls near there) and applies ONLY to spilled_regs/reg rows:
    AGX/Intel spill+fill op counts are operation counts, not register-file
    occupancy, so they get an attribution row but never trip the cliff."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "spill-cliff", "attribution": [], "headroom": [],
           "flags": [], "compile": [],
           "meta": {"platform": d.get("platform"), "kernels": 0}}
    at_cliff = 0
    for k in d.get("kernels") or []:
        name = k.get("name", "?")
        isa = k.get("isa", "rdna4")
        regs_raw = k.get("regs", k.get("gprs"))
        # Every captured kernel counts and carries its registers row when the
        # dump provides one; a regs-only kernel ({regs:255}) is a valid
        # capture below the cliff, not an empty record.
        out["meta"]["kernels"] += 1
        regs = _dump_num(regs_raw) if regs_raw is not None else None
        if k.get("spilled_regs") is not None:
            spilled = _dump_num(k.get("spilled_regs"))
            out["attribution"].append(_att("gpu", f"{name} spilled regs", spilled,
                                           "regs", src,
                                           note=f"{regs} live regs, "
                                                f"{_dump_num(k.get('scratch_bytes', 0))} B scratch"
                                                if regs else None))
            if spilled and spilled + (regs or 0) >= SPILL_CLIFF:
                at_cliff += 1
                out["flags"].append(
                    f"{name}: {spilled} spilled regs at {regs} live — past the "
                    f"{SPILL_CLIFF}-reg allocation cliff, spills to memory")
        elif k.get("spills") is not None:
            # Spill+fill op counts (AGX/Intel dumps): operations, not
            # register-file occupancy — never compared to the 252 cliff.
            spills = _dump_num(k.get("spills"))
            fills = _dump_num(k.get("fills"))
            out["attribution"].append(_att("gpu", f"{name} spill+fill ops",
                                           spills + fills, "ops", src,
                                           note=f"{spills} spills / {fills} fills"))
        if regs is not None:
            out["attribution"].append(_att("gpu", f"{name} registers", regs,
                                           "regs", src))
    out["compile"].append(_comp("gpu", "kernels at or past the spill cliff",
                                at_cliff, "kernels", src))
    out["compile"].append(_comp("gpu", "captured kernels", out["meta"]["kernels"],
                                "kernels", src))
    if out["meta"]["kernels"]:
        out["headroom"].append(_head(
            "kernels below the spill cliff", 100.0 * (out["meta"]["kernels"] - at_cliff)
            / out["meta"]["kernels"], 100.0, "%", src, prov="measured",
            note="share of captured kernels with no >=252-reg spill"))
    return out

def _cp_kv(d, path):
    """`coreglass cp-kv --out` (schema "coreglass/cp-kv/1"): per-window KV-cache
    prefix accounting from a serving loop — queued, evicted, and cache-hit token
    counts. Eviction against a hot queue is the contention signature this
    counter exists to catch."""
    src = _src(path)
    uuid = d.get("gpu_uuid") or "unknown"
    out = {"tool": "coreglass", "kind": "cp-kv", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"gpu_uuid": uuid}}
    out["attribution"].append(_att("gpu", "gpu uuid", uuid, "id", src))
    windows = d.get("windows") or []
    for i, w in enumerate(windows, 1):
        queued = w.get("queued_tokens", 0)
        evicted = w.get("evicted_tokens", 0)
        hits = w.get("cache_hit_tokens", 0)
        out["attribution"].append(_att("gpu", f"window queued tokens", queued,
                                       "tokens", src, note=f"window {i}"))
        out["attribution"].append(_att("gpu", "window cache-hit tokens", hits,
                                       "tokens", src, note=f"window {i}"))
        if evicted:
            rate = 100.0 * evicted / queued if queued else 0.0
            out["flags"].append(f"window {i}: evicting {rate:.0f}% of queued tokens "
                                f"({evicted}/{queued}) — KV cache thrashing")
        if i == 1 or evicted:
            out["attribution"].append(_att("gpu", "window evicted tokens", evicted,
                                           "tokens", src, note=f"window {i}"))
    if windows:
        q = sum(w.get("queued_tokens", 0) for w in windows)
        e = sum(w.get("evicted_tokens", 0) for w in windows)
        h = sum(w.get("cache_hit_tokens", 0) for w in windows)
        out["compile"].append(_comp("gpu", "queued tokens, all windows", q, "tokens", src))
        out["compile"].append(_comp("gpu", "evicted tokens, all windows", e, "tokens", src))
        out["compile"].append(_comp("gpu", "cache-hit tokens, all windows", h, "tokens", src))
        out["compile"].append(_comp("gpu", "windows", len(windows), "windows", src))
    return out

def _bw_profile(d, path):
    """`coreglass bw --out` (schema "coreglass/bw/1"): FreeToken's overlapped
    simultaneous contention probe — PCIe DMA (B_P) and host CPU GEMV (B_H)
    measured concurrently, yielding the residual bandwidth B_R, the crossover
    cache size, and the optimal miss split q* = m * B_P / B_H."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "bw", "attribution": [], "headroom": [],
           "flags": [], "compile": [],
           "meta": {"gpu_uuid": d.get("gpu_uuid") or "unknown",
                    "gpu_name": d.get("gpu_name")}}
    dp, gp, ov = (d.get(k) if isinstance(d.get(k), dict) else {} for k in ("dma_probe", "gemv_probe", "overlap"))
    dp_s, gp_s, ov_s = (_positive(p.get("seconds")) for p in (dp, gp, ov))
    rates = {}
    for key, name, label, probe, seconds in (("dma_probe", "B_P", "PCIe DMA rate", dp, dp_s),
                                             ("gemv_probe", "B_H", "host GEMV rate", gp, gp_s)):
        size = _positive(probe.get("bytes"))
        if size and seconds:
            rates[name] = size / seconds / 1e9
            out["attribution"].append(_att("gpu", label, round(rates[name], 6), "GB/s", src,
                                           note=f"{name} from {size} B"))
        elif d.get(key) is not None:
            # a rate of 0 or below is no measurement: it must not print as one, nor feed the crossover
            out["flags"].append(f"{key}: bytes and seconds must be numbers above 0; {name} is not reported")
    b_p, b_h = rates.get("B_P"), rates.get("B_H")
    if ov_s:
        out["attribution"].append(_att("gpu", "overlap wall", ov_s, "s", src))
        # Contention: the overlapped run should cost about as much as the
        # longer probe alone (perfect overlap). Past 1.25x the two probes
        # are fighting for the same bus (<80% of perfect-overlap
        # efficiency) — flag it. The old sum-of-parts rule missed every
        # genuinely contended run whose overlap still beat the serial sum
        # (e.g. 0.9 s overlapped against 0.5 + 0.5 s parts).
        t_max = max(dp_s or 0, gp_s or 0)
        if t_max and ov_s > 1.25 * t_max:
            out["flags"].append(
                f"overlapped run ({ov_s} s) is "
                f"{ov_s / t_max:.2f}x the longer probe ({t_max} s) — the two "
                "probes contend instead of overlapping")
    if b_p and b_h:
        out["compile"].append(_comp("gpu", "PCIe DMA vs GEMV rate ratio",
                                    round(b_h / b_p, 6), "x", src))
        # Crossover cache size: the miss pool size m at which fetching via
        # PCIe (rate B_P) breaks even with computing via GEMV (rate B_H) is
        # m * B_P / B_H — dimensionless ratio times the pool size in GB.
        pools = (d.get("miss_bytes"), d.get("model_bytes"), gp.get("cache_bytes"))
        m_bytes = next(filter(None, map(_positive, pools)), None)
        if m_bytes:
            m_gb = m_bytes / 1e9
            out["compile"].append(_comp("gpu", "crossover cache size",
                                        round(m_gb * b_p / b_h, 9), "GB", src,
                                        note=f"m = {m_gb:g} GB"))
        # q* is the fraction of the miss pool served via PCIe; an explicit 0
        # miss ratio must survive (or-mask made miss_ratio_m=0 fall back to
        # 1.0 and report q*=2.0).
        m = 1.0 if d.get("miss_ratio_m") is None else _share01(d["miss_ratio_m"])
        if m is None:
            out["flags"].append(f"miss_ratio_m {d['miss_ratio_m']!r} is not a share from 0 to 1; q* is not reported")
        else:
            out["compile"].append(_comp("gpu", "optimal miss split q*", round(m * b_p / b_h, 6),
                                        "fraction", src, note=f"q* = m * B_P / B_H with m={m}"))
    return out

def _twincore_parity(d, path):
    """`coreglass twincore --out` (schema "coreglass/twincore-parity/1"):
    reduction-tile bit-exactness pairs (arXiv:2612.28716) — a reference and a
    candidate tile digest per reduction tile. Any digest mismatch is a
    reduction-order change, never a rounding drift: flag it by name."""
    src = _src(path)
    kernel = d.get("kernel", "?")
    out = {"tool": "coreglass", "kind": "twincore-parity", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"kernel": kernel}}
    exact = mism = unverified = 0
    for pair in d.get("pairs") or []:
        tile = pair.get("tile", "?")
        rd, cd = pair.get("ref_digest"), pair.get("cand_digest")
        # A pair is bit-exact only when BOTH digests are present non-empty
        # strings: None == None would otherwise count an empty receipt as
        # 100% parity (w71's catch).
        verified = (isinstance(rd, str) and bool(rd)
                    and isinstance(cd, str) and bool(cd))
        if not verified:
            unverified += 1
            out["attribution"].append(_att(
                "gpu", f"tile {tile}", 0, "exact", src,
                note=f"digests missing or empty (ref {rd!r}, cand {cd!r}) — unverified"))
            out["flags"].append(
                f"{kernel} tile {tile}: ref/cand digests missing or empty — "
                "pair unverified, not counted bit-exact")
            continue
        out["attribution"].append(_att(
            "gpu", f"tile {tile}", 1 if rd == cd else 0, "exact", src,
            note=f"ref {rd} vs cand {cd}, {pair.get('elements', '?')} elements"
                 if rd != cd else None))
        if rd == cd:
            exact += 1
        else:
            mism += 1
            out["flags"].append(
                f"{kernel} tile {tile}: candidate digest {cd} differs from reference "
                f"{rd} — reduction order changed, not bit-exact")
    out["compile"].append(_comp("gpu", "bit-exact pairs", exact, "pairs", src))
    out["compile"].append(_comp("gpu", "mismatched pairs", mism, "pairs", src))
    out["compile"].append(_comp("gpu", "unverified pairs", unverified, "pairs", src))
    out["compile"].append(_comp("gpu", "tiles compared", exact + mism + unverified,
                                "tiles", src))
    if exact + mism:
        out["headroom"].append(_head(
            f"{kernel} bit-exact tile share", 100.0 * exact / (exact + mism),
            100.0, "%", src, prov="measured",
            note="reference-vs-candidate digest matches, unverified pairs excluded"))
    return out

def _torch_compile_report(d, path):
    """`coreglass guard recompiles --emit` (schema "coreglass/torch-compile-report/v1"):
    per code-object recompile counts plus the guard-failure reasons dynamo logged
    (TORCH_LOGS=recompiles). The integer-attribute guards the Workbook #75 detector
    names — `self.layer_idx == 0` specializations that collapse training TFLOPS —
    are flagged here; storms are code objects at or past the recompile limit."""
    src = _src(path)
    limit = _dump_num(d.get("recompile_limit")) or guards.DEFAULT_RECOMPILE_LIMIT
    out = {"tool": "coreglass", "kind": "torch-compile-report", "attribution": [],
           "headroom": [], "flags": [], "compile": [],
           "meta": {"recompile_limit": limit, "code_objects": 0}}
    storms = int_guards = 0
    for o in d.get("code_objects") or []:
        name = o.get("name", "?")
        n = _dump_num(o.get("recompiles"))
        out["meta"]["code_objects"] += 1
        out["attribution"].append(_att("host", f"{name} recompiles", n,
                                       "recompiles", src))
        if n >= limit:
            storms += 1
            out["flags"].append(
                f"{name}: {n} recompiles at limit {limit} — recompile storm, "
                "the graph runs eager past the dynamo cache budget")
        for g in o.get("guard_failures") or []:
            reason = g.get("reason", "") if isinstance(g, dict) else str(g)
            attr = guards.int_guard_attr(reason)
            if attr:
                int_guards += 1
                out["flags"].append(
                    f"{name}: guard on integer attribute self.{attr} "
                    f"({reason}) — specialize once as a boolean flag instead "
                    "of recompiling per int value")
    for f in d.get("static_findings") or []:
        out["flags"].append(f"static scan: {f}")
    out["compile"].append(_comp("host", "code objects seen",
                                out["meta"]["code_objects"], "objects", src))
    out["compile"].append(_comp("host", "recompile storms", storms, "objects", src))
    out["compile"].append(_comp("host", "integer-attribute guards", int_guards,
                                "guards", src))
    return out

def _iso_claim(d, path):
    """A `coreglass/iso-claim/v1` speedup-claim record: baseline and candidate
    arms with token counts and optional wall times. The Iso-Time vs Iso-Token
    guard (Workbook #75) fails an equal-token comparison that carries no
    wall-clock throughput parity evidence."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "iso-claim", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    ok, reasons = guards.iso_token_guard(d)
    out["meta"]["iso_guard_ok"] = ok
    out["flags"] += [f"iso guard: {r}" for r in reasons]
    claimed = d.get("speedup", d.get("claim"))
    if isinstance(claimed, (int, float)) and not isinstance(claimed, bool):
        out["attribution"].append(_att("host", "claimed speedup", claimed, "x", src,
                                       prov="measured"))
    for name, arm in (("baseline", d.get("baseline")), ("candidate", d.get("candidate"))):
        if isinstance(arm, dict):
            wall = arm.get("wall_s") if _finite(arm.get("wall_s")) else None
            if wall is None and _finite(arm.get("wall_ms")):
                wall = arm["wall_ms"] / 1000.0
            if _finite(arm.get("tokens")) and wall:
                rate = arm["tokens"] / wall
                if _finite(rate):
                    out["attribution"].append(_att(
                        "host", f"{name} wall-clock throughput",
                        round(rate, 2), "tok/s", src))
    return out

def _quant_manifest(d, path):
    """`coreglass guard quant-manifest --emit` (schema "coreglass/quant-manifest/v1"):
    a selective-quantization manifest — per-tensor dtype rows for a model or
    drafter. Workbook #76's guard fails closed: FP8/INT4 on a conv projection,
    candidate selector or norm tensor is a violation, and a protected tensor
    with no recorded dtype is unverified."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "quant-manifest", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    entries = guards.quant_manifest_entries(d)
    protected = [n for n, _t in entries
                 if any(p in n.lower() for p in guards.PROTECTED_NAME_PATTERNS)]
    ok, violations = guards.quant_manifest_guard(d)
    out["meta"]["entries"] = len(entries)
    out["meta"]["protected_entries"] = len(protected)
    out["meta"]["guard_ok"] = ok
    out["flags"] += [f"quant manifest: {v}" for v in violations]
    out["attribution"].append(_att("host", "manifest tensors", len(entries),
                                   "tensors", src))
    out["attribution"].append(_att("host", "protected tensors (conv/selector/norm)",
                                   len(protected), "tensors", src,
                                   note=", ".join(protected[:8]) or None))
    return out

def _looped_moe(d, path):
    """Compute routing metrics from captured selections, not saved summaries."""
    rows = looped_moe.profile(d)
    src = _src(path)
    # Even for measured input IDs, the ratios and entropies are derived.
    source = d.get("prov")
    prov = source if source in ("demo", "replay") else "modeled"
    metrics = (
        ("unique_experts", "U_R", "experts/token", "mean distinct experts through R"),
        ("amplification", "U_R / k", "x", "mean distinct experts through R / k"),
        ("active_neurons", "active neurons", "neurons", "distinct routed experts with ≥1 dispatch"),
        ("k_token_union_sparsity", "k-token union sparsity", "share",
         "1 − mean |∪ top-k| / num_experts over non-overlapping k-token groups"),
        ("jaccard", "Jaccard", "ratio", "mean token intersection / union of loops R-1 and R"),
        ("h_route_bits", "H_route", "bits", "mean token entropy of full router probabilities"),
        ("selection_entropy_bits", "selection entropy", "bits", "entropy of top-k dispatch frequencies"),
    )
    attribution, flags = [], []
    model = d.get("model", "MoE")
    for row in rows:
        label = f"{model} layer {row['layer']} loop {row['loop']}"
        context = f"{row['tokens']} tokens, k={d['k']} of {d['num_experts']}"
        if source:
            context += f", {source} input"
        for key, name, unit, rule in metrics:
            if row[key] is not None:
                attribution.append(_att("moe", f"{label} {name}", row[key], unit, src,
                                        prov=prov, note=f"{rule}; {context}"))
        if row["h_route_bits"] is None:
            flags.append(f"{label}: H_route not captured (no router_probs)")
    return {"tool": "coreglass", "kind": "looped-moe", "meta": {"model": d.get("model")},
            "attribution": attribution, "headroom": [], "flags": flags}

def _optimizer_facts(d, path):
    report = optimizer_facts.analyze(d)
    src, prov = _src(path), report["prov"]
    counts = {}
    for row in report["refusals"]:
        counts[row["pass"]] = counts.get(row["pass"], 0) + 1
    note = ", ".join(f"{k}×{v}" for k, v in sorted(counts.items())) or None
    label = f"{report['producer']} optimizer refusals"
    rows = [_att("host", label, len(report["refusals"]), "refusals", src, prov=prov, note=note)]
    compiled = []
    if ftlc := report.get("ftlc"):
        opt_note = f"FTLC -O{ftlc['opt']} ({ftlc['functions_analyzed']} user function(s))"
        for metric_label, value, unit in (
            ("inlined calls", ftlc["inlined_calls"], "calls"),
            ("call refusals", ftlc["refused_calls"], "calls"),
            ("vectorized loops", ftlc["vectorized_loops"], "loops"),
            ("loop refusals", ftlc["refused_loops"], "loops"),
            ("effect barriers", ftlc["effect_barriers"], "barriers"),
            ("spill slots", ftlc["total_spill_slots"], "slots"),
            ("code size", ftlc["total_code_bytes"], "B"),
        ):
            compiled.append({**_comp("compiler", metric_label, value, unit, src, note=opt_note), "prov": prov})
    out = {"tool": "coreglass", "kind": "optimizer-facts", "meta": {"producer": report["producer"]},
           "attribution": rows, "headroom": [],
           "flags": [line.strip() for line in optimizer_facts.describe(report).splitlines()[1:]]}
    if compiled:
        out["compile"] = compiled
    return out

def _vk_bottleneck_report(d, path):
    """Ingest a ``coreglass/vk-bottleneck/v1`` Trace-vs-Physical-Bound report into xray."""
    src = _src(path)
    axes = d.get("axes") if isinstance(d.get("axes"), dict) else {}
    pb = d.get("physical_bounds") if isinstance(d.get("physical_bounds"), dict) else None
    attribution, headroom, compiled, flags = [], [], [], []
    meta = {}
    if pb and isinstance(pb.get("name"), str) and pb["name"].strip():
        meta["device"] = pb["name"]
        if isinstance(pb.get("gpu_cores"), int):
            meta["gpu_cores"] = pb["gpu_cores"]

    dram = axes.get("dram_bandwidth") if isinstance(axes.get("dram_bandwidth"), dict) else {}
    if _finite(dram.get("achieved_gbs")):
        peak_bw = dram.get("peak_bw_gbs") if _finite(dram.get("peak_bw_gbs")) else None
        sat_txt = f"; {dram['saturation_pct']}% of {peak_bw} GB/s roof" if peak_bw and _finite(dram.get("saturation_pct")) else ""
        attribution.append(_att(
            "mem", "decode weight-read bandwidth", dram["achieved_gbs"], "GB/s", src, prov="modeled",
            at_most=dram.get("at_most_gbs") if _finite(dram.get("at_most_gbs")) else None,
            note=f"{dram.get('status', 'measured')}{sat_txt}"))
        if peak_bw and peak_bw > 0 and dram["achieved_gbs"] >= 0:
            headroom.append(_head(
                "DRAM bandwidth vs physical roof", dram["achieved_gbs"], peak_bw, "GB/s", src, prov="modeled",
                note=f"ceiling: {meta.get('device', 'calibrated GPU')} physical DRAM roof"))

    comp = axes.get("compute_throughput") if isinstance(axes.get("compute_throughput"), dict) else {}
    if _finite(comp.get("achieved_tflops")):
        peak_f = comp.get("peak_tflops") if _finite(comp.get("peak_tflops")) else None
        sat_txt = f"; {comp['saturation_pct']}% of {peak_f} TFLOP/s roof" if peak_f and _finite(comp.get("saturation_pct")) else ""
        attribution.append(_att(
            "gpu", "prefill matmul compute", comp["achieved_tflops"], "TFLOP/s", src, prov="modeled",
            at_most=comp.get("at_most_tflops") if _finite(comp.get("at_most_tflops")) else None,
            note=f"{comp.get('status', 'measured')}{sat_txt}"))
        if peak_f and peak_f > 0 and comp["achieved_tflops"] >= 0:
            headroom.append(_head(
                "compute throughput vs physical roof", comp["achieved_tflops"], peak_f, "TFLOP/s", src, prov="modeled",
                note=f"ceiling: {meta.get('device', 'calibrated GPU')} physical compute roof"))
    elif _finite(comp.get("nax_stream_share_pct")):
        headroom.append(_head(
            "NAX matrix stream share", comp["nax_stream_share_pct"], 100.0, "%", src, prov="measured",
            note="compute streams executing on the NAX matrix engine"))

    act = axes.get("gpu_activity") if isinstance(axes.get("gpu_activity"), dict) else {}
    if _finite(act.get("gpu_busy_pct")):
        headroom.append(_head(
            "GPU busy in trace window", act["gpu_busy_pct"], 100.0, "%", src, prov="modeled",
            note=f"{act.get('status', 'measured')}; {act.get('gpu_busy_ms')} / {act.get('wall_ms')} ms"))

    grid = axes.get("grid_parallelism") if isinstance(axes.get("grid_parallelism"), dict) else {}
    if _finite(grid.get("starved_time_pct")):
        attribution.append(_att(
            "gpu", "under-filled grid share", grid["starved_time_pct"], "%", src, prov="modeled",
            note=f"GPU time running fewer than {grid.get('gpu_cores')} workgroups ({grid.get('status')})"))

    sh = axes.get("shader_compiler") if isinstance(axes.get("shader_compiler"), dict) else {}
    if isinstance(sh.get("shader_count"), int) and sh["shader_count"] > 0:
        compiled.append(_comp("gpu", "profiled shaders", sh["shader_count"], "shaders", src))
        if isinstance(sh.get("spilling_shaders"), int):
            compiled.append(_comp("gpu", "spilling shaders", sh["spilling_shaders"], "shaders", src))
        if _finite(sh.get("worst_occupancy_pct")):
            compiled.append(_comp(
                "gpu", "worst shader occupancy", sh["worst_occupancy_pct"], "%", src,
                note=sh.get("worst_occupancy_shader")))
        agx3 = sh.get("agx3_totals") if isinstance(sh.get("agx3_totals"), dict) else {}
        for key, label in (("loop_cf_drains", "AGX3 loop CF drains"), ("carriers", "AGX3 wait carriers"),
                           ("staging_copies", "AGX3 staging copies")):
            if _finite(agx3.get(key)) and agx3[key] > 0:
                compiled.append(_comp("gpu", label, agx3[key], "ops", src))

    seen_b = set()
    for b in _dicts(d.get("bottlenecks")):
        kind = b.get("kind")
        if not isinstance(kind, str) or not kind.strip() or kind in seen_b:
            continue
        seen_b.add(kind)
        comp_name = "host" if b.get("axis") == "gpu_activity" else "mem" if b.get("axis") == "dram_bandwidth" else "gpu"
        val = b["headroom_factor"] if _finite(b.get("headroom_factor")) else 1.0
        unit = "x" if _finite(b.get("headroom_factor")) else "finding"
        note = " | ".join(x for x in (b.get("detail"), f"lever: {b['lever']}" if b.get("lever") else None) if x)
        attribution.append(_att(
            comp_name, f"bottleneck: {kind}", val, unit, src,
            prov=b.get("prov") if b.get("prov") in ("measured", "modeled", "replay", "demo") else "modeled",
            note=note or None))

    for f in _dicts(d.get("findings")):
        if isinstance(f.get("detail"), str) and f["detail"].strip():
            flags.append(f"{f.get('kind', 'finding')}: {f['detail']}")

    return {"tool": "coreglass", "kind": "vk-bottleneck", "attribution": attribution, "headroom": headroom,
            "compile": compiled, "flags": flags, "meta": meta}

def _physical_bounds_report(d, path):
    # The emitted report retains the input fields. Recompute rather than trust saved ratios or findings.
    r = physical_bounds.analyze({**d, "schema": physical_bounds.SCHEMA})
    src = _src(path)
    rows, roofs = [], []
    for item in r["collectives"]:
        rows.append(_att("host", f"{item['name']} trace / byte floor", item["trace_over_floor"], "x", src,
                         prov="modeled", note=item["note"]))
    for item in r["rooflines"]:
        rows.append(_att("gpu", f"{item['name']} arithmetic intensity", item["intensity_flops_per_byte"], "FLOP/B", src,
                         prov="modeled", note=f"{item['regime']}; device ridge {item['ridge_flops_per_byte']:.6g} FLOP/B"))
        if "observed_us" in item:
            roofs.append(_head(f"{item['name']} · {item['regime']} roof", item["achieved_pct"], 100.0, "% roof", src,
                               prov="modeled", note=f"{item['observed_us']:.6g} us vs {item['physical_floor_us']:.6g} us floor; {item['status']}"))
    for item in r["prefix_kv"]:
        rows.append(_att("gpu", f"{item['name']} grouped prefix DRAM", item["group_floor_pct"], "%", src,
                         prov="modeled", note=f"{item['group_floor_us']:.6g} us grouped vs "
                         f"{item['slot_floor_us']:.6g} us per-slot floor for {item['agents']} agents"))
    for item in r["macos_memory"]:
        for key, value in item.items():
            if key not in ("name", "warning"):
                label, unit = key.rsplit("_", 1)
                rows.append(_att("host", f"{item['name']} {label}", value, unit, src, prov="replay",
                                 note="Process counters and timings have separate scopes; do not sum them."))
    for item in r["swizzles"]:
        rows.append(_att("gpu", f"{item['name']} K padding", item["padding_factor"], "x", src, prov="modeled",
                         note=f"TP={item['tp']}, {item['efficiency']:.2%} efficient; {item['status']}"))
    for item in r["repeat_jitter"]:
        note = item["note"]
        if n := item["host_stall_samples"]:
            note += (f" Host stall measured in {n} of {len(item['repeats'])} repeats: "
                     f"{item['host_stall_min_us']:.6g} to {item['host_stall_max_us']:.6g} us.")
        rows.extend((_att("gpu", f"{item['name']} GPU compute CV", item["gpu_compute_cv_pct"], "%", src,
                          prov="modeled", note=note),
                     _att("host", f"{item['name']} wall RPS CV", item["wall_rps_cv_pct"], "%", src,
                          prov="modeled", note=note)))
    return {"tool": "coreglass", "kind": "physical-bounds", "attribution": rows, "headroom": roofs,
            "flags": r["findings"]}

def _vk_decode_xray_report(d, path):
    """`coreglass vk-decode-xray` input manifest or emitted report (`coreglass/vk-decode-xray/v1`)."""
    src = _src(path)
    if d.get("schema") == vk_decode_xray.SCHEMA:
        r = vk_decode_xray.inspect_manifest(Path(path))
    else:
        r = d
    hw = r.get("hardware") if isinstance(r.get("hardware"), dict) else {}
    bw_roof = _positive(hw.get("bw_gbs"))
    rows, headroom, flags = [], [], []
    for arm in _dicts(r.get("arms")):
        lbl = str(arm.get("label") or arm.get("engine") or "arm")
        prov = arm.get("prov") if arm.get("prov") in ("measured", "replay", "demo") else "measured"
        if (tps := _positive(arm.get("decode_tok_s"))) is not None:
            rows.append(_att("gpu", f"{lbl} decode throughput", tps, "tok/s", src, prov=prov,
                             note=f"{arm.get('engine', '')} ({arm.get('format', '')})"))
        if (wall := _positive(arm.get("wall_ms_per_tok"))) is not None:
            rows.append(_att("gpu", f"{lbl} wall time", wall, "ms/tok", src, prov=prov))
        if (gpu := _positive(arm.get("gpu_active_ms_per_tok"))) is not None:
            rows.append(_att("gpu", f"{lbl} GPU active time", gpu, "ms/tok", src, prov=prov))
        if (host := _fnum(arm.get("host_overhead_ms_per_tok"))) is not None:
            rows.append(_att("host", f"{lbl} host/sync overhead", host, "ms/tok", src, prov="modeled",
                             note="wall minus GPU active per token"))
        pb = arm.get("physical_bounds") if isinstance(arm.get("physical_bounds"), dict) else {}
        if (eff_bw := _positive(pb.get("effective_bw_gbs"))) is not None:
            headroom.append(_head(f"{lbl} DRAM bandwidth", eff_bw, bw_roof, "GB/s", src,
                                  prov="modeled", note=pb.get("effective_bw_basis")))
        if (ratio := _positive(pb.get("trace_over_physical_floor"))) is not None:
            rows.append(_att("gpu", f"{lbl} trace / physical floor", ratio, "x", src, prov="modeled",
                             note=f"limit={pb.get('dominant_physical_limit') or 'n/a'}"))
    for cmp in _dicts(r.get("comparisons")):
        pair = f"{cmp.get('baseline')} vs {cmp.get('reference')}"
        if (delta := _fnum(cmp.get("wall_delta_ms_per_tok"))) is not None:
            rows.append(_att("gpu", f"{pair} wall delta", delta, "ms/tok", src, prov="modeled",
                             note=f"primary driver: {cmp.get('primary_gap_driver') or 'undetermined'}"))
    for f in _dicts(r.get("findings")):
        flags.append(f"[{str(f.get('severity') or 'warn').upper()}] {f.get('engine')}: {f.get('code')} — {f.get('detail')}")
    ev = r.get("evidence") if isinstance(r.get("evidence"), dict) else {}
    evidence = {k: list(ev[k]) for k in ("observations", "inferences", "unknowns", "limitations")
                if isinstance(ev.get(k), list) and ev[k]}
    out = {"tool": "coreglass", "kind": "vk-decode-xray", "attribution": rows,
           "headroom": headroom, "flags": flags,
           "meta": {"hardware": hw.get("name"), "arms": len(_dicts(r.get("arms")))}}
    if evidence:
        out["evidence"] = evidence
    return out

def _mem_cliff_report(d, path):
    # The emitted report retains the input fields. Recompute rather than trust saved ratios or findings.
    r = mem_cliff.analyze({**d, "schema": mem_cliff.SCHEMA})
    src = _src(path)
    rows = []
    for item in r["rows"]:
        note = f"{item['status']}; {r['cache']} hit {item['hit_rate']:.2%} ({item['hit_rate_prov']}). {item['note']}"
        rows.append(_att("gpu", f"{item['name']} DRAM saturation", item["saturation"], "x", src,
                         prov="modeled", note=note))
    if r["cache_capacity_est_bytes"] is not None:
        rows.append(_att("gpu", "effective cache capacity", r["cache_capacity_est_bytes"], "B", src,
                         prov="modeled", note="largest swept working set that still hit"))
    return {"tool": "coreglass", "kind": "mem-cliff", "attribution": rows, "headroom": [],
            "flags": r["findings"]}

def _rank_timeline_report(d, path):
    # The emitted report retains the trace. Recompute rather than trust saved splits or findings.
    r = rank_timeline.analyze({**d, "schema": rank_timeline.SCHEMA})
    src = _src(path)
    rows = []
    for item in r["collectives"]:
        note = f"{item['status']}; {len(item['members'])} ranks"
        if item["straggler_rank"] is not None:
            note += f", last in rank {item['straggler_rank']}"
        if item["byte_floor_us"] <= 0:
            note += "; no positive modeled byte floor"
        rows.append(_att("host", f"{item['name']} arrival spread", item["arrival_spread_us"], "us", src,
                         prov="measured", note=note))
        if item["byte_floor_us"] <= 0:
            continue  # A one-member ring has no inter-rank traffic; the ratio is undefined.
        rows.append(_att("host", f"{item['name']} window / byte floor",
                         item["window_us"] / item["byte_floor_us"], "x", src, prov="modeled",
                         note=f"{item['stagger_us']:.6g} us stagger + {item['unattributed_us']:.6g} us "
                              f"unattributed"))
    return {"tool": "coreglass", "kind": "rank-timeline", "attribution": rows, "headroom": [],
            "flags": r["findings"]}

def _roofline_report(d, path):
    # Recompute from the saved inputs. A stale or edited floor must not decide a CI gate.
    r = roofline.from_receipt(d)
    name = r["profile"]["name"]
    note = f"{name}: {r['bound']} limit, {r['ceiling_tflops']:.6g} TFLOP/s modeled ceiling"
    src = _src(path)
    out = {"tool": "coreglass", "kind": "roofline", "meta": {"chip": name}, "flags": [], "headroom": [],
           "attribution": [_att("gpu", "roofline latency floor", r["floor_ms"], "ms", src, prov="modeled", note=note)]}
    if "measured_ms" in r:
        out["headroom"].append(_head(f"{name} workloads/s", 1000 / r["measured_ms"], 1000 / r["floor_ms"],
                                     "workloads/s", src, prov="modeled", note=note))
        if r["measured_ms"] < r["floor_ms"]:
            out["flags"].append(f"{name}: observed latency beats the modeled floor; check counts and calibration")
    return out

def _model_roofline_report(d, path):
    # Recompute from the saved inputs, as for a roofline receipt.
    sides = {side: roofline.calculate(d["profile"], d[side]["flops"], d[side]["bytes"]) for side in ("decode", "prefill")}
    name, src = sides["decode"]["profile"]["name"], _src(path)
    out = {"tool": "coreglass", "kind": "model-roofline", "flags": [], "headroom": [], "attribution": [],
           "meta": {"chip": name, "model": d["model"].get("model"), "context": d["context"]}}
    for side, r in sides.items():
        tokens = d["context"] if side == "prefill" else 1
        ceiling = tokens * 1000 / r["floor_ms"] if _finite(tokens) else None
        note = f"{name}: {r['bound']} limit" + (f", {ceiling:.4g} tok/s modeled ceiling" if ceiling else "")
        out["attribution"].append(_att("gpu", f"{side} latency floor", r["floor_ms"], "ms", src, prov="modeled", note=note))
    if left := d["model"].get("unmodeled"):
        more = f"; and {len(left) - 1} more" if len(left) > 1 else ""
        out["flags"].append(f"{name}: the ceiling leaves out a part of the model, so it can be too high: {left[0]}{more}")
    return out

def _split_crossover_report(d, path):
    # The floors again from the side receipts the report embeds, as for a roofline receipt: a
    # stale or edited floor must not decide a CI gate. A floor stays modeled even when the run
    # measured a leg, and a measured leg is a row only when the receipt carries one.
    r = split_crossover.crossover(d["ane"], d["gpu"], measured=d.get("measured"))
    ane, gpu, src = r["engines"]["ane"], r["engines"]["gpu"], _src(path)
    out = {"tool": "coreglass", "kind": "split-crossover", "flags": [], "headroom": [], "attribution": [],
           "meta": {"engines": f"{ane} vs {gpu}", "prov": r["prov"]}}
    for phase in split_crossover.PHASES:
        floor = r["floors"].get(phase)
        if floor:
            component = "ane" if floor["winner"] == ane else "gpu"
            out["attribution"].append(_att(component, f"{phase} roofline floor",
                                           floor["ane_ms"] if component == "ane" else floor["gpu_ms"], "ms",
                                           src, prov="modeled",
                                           note=f"{phase} favors {floor['winner']} "
                                                f"({floor['ratio']:.2f}x the other engine's floor)"))
    measured = d.get("measured")
    if isinstance(measured, dict):
        for phase in split_crossover.PHASES:
            legs = measured.get(f"{phase}_ms")
            named = {engine: ms for engine, ms in legs.items()
                     if isinstance(ms, (int, float)) and not isinstance(ms, bool) and _finite(ms)} \
                if isinstance(legs, dict) else {}
            if named:
                best = min(named, key=named.get)
                component = "ane" if best == ane else "gpu" if best == gpu else "host"
                out["attribution"].append(_att(component, f"measured {phase}", named[best], "ms", src,
                                               note=f"{best} wins the measured {phase}"))
    out["flags"] = [f"{f['kind']}: {f['detail']}" for f in r["findings"]]
    return out

def _attunekv_report(d, path):
    """A decision of `coreglass attunekv`. Counts, bytes and norms: no row is a time or a rate, so none trips a gate."""
    if d["schema"] == attunekv.EVENT_SCHEMA:
        d = attunekv.simulate(d)
    src, prov, n = _src(path), d["prov"], d["message_positions"]
    removal, payload, cover, forwards = d["removal"], d["payload"], d["coverage"], d["token_forwards"]
    rows = [("message positions to recompute", len(d["recompute"]), "positions",
             f"of {n}, b={_g(d['recompute_fraction'])}"),
            ("message KV to keep", payload["retained_bytes"], "B",
             f"{len(d['retain'])} of {n} positions, rho={_g(d['retention_fraction'])}, score {d['retention_score']}; "
             f"{payload['transferred_bytes']} B transferred"),
            ("output change of the eviction, mean", removal["output_error_mean"], "L2 norm",
             f"max {_g(removal['output_error_max'], '.4g')}; evicted rows hold {_g(removal['evicted_attention_mean'], '.2%')} of the "
             "probe's attention")]
    if forwards:
        rows.append(("tokens forwarded before the first output", forwards["attunekv"], "tokens",
                     f"dense prefill {forwards['dense']}, direct reuse {forwards['direct_reuse']}; not a latency"))
    out = {"tool": "coreglass", "kind": "attunekv", "meta": {}, "headroom": [],
           "attribution": [_att("kv", f"handoff: {label}", value, unit, src, prov=prov, note=note)
                           for label, value, unit, note in rows],
           "flags": [f"{f['rule']}: {f['detail']}" for f in d["findings"]]}
    if cover and cover["probe"] is not None:
        out["headroom"].append(_head("later attention that the recomputed positions cover", 100 * cover["probe"],
                                     100 * cover["oracle"], "%", src, prov=prov,
                                     note=f"ceiling: the best {cover['positions']} positions in hindsight; a random "
                                          f"choice covers {_g(cover['random_expected'], '.1%')}"))
    if prov == "demo":
        out["flags"].append("attunekv: a toy cache, not a model")
    return out

def _attune_handoff(records, bad, path):
    """neuralsplice tools/attune_hf.py: measured handoffs on a real model, each against a full prefill."""
    src = _src(path)
    arms, findings = attunekv.handoff_arms(records)
    right = {a["layout"]: a["right"] for a in arms if a["arm"] == attunekv.HANDOFF_BASELINE}
    out = {"tool": "neuralsplice", "kind": "attune-handoff", "meta": {}, "headroom": [], "attribution": [],
           "flags": findings}
    for a in arms:
        if a["arm"] == attunekv.HANDOFF_BASELINE:
            continue
        full = f" ({right[a['layout']]} after a full prefill)" if a["layout"] in right else ""
        out["attribution"].append(_att(
            "kv", f"handoff {a['layout']}, {a['arm']}: KL to a full prefill", a["kl"], "nats", src,
            note=f"{_g(a['kl'], '.3g')}, mean of {a['cases']} cases; top-1 {_g(a['top1'], '.1%')}, {a['changed']} replies changed, "
                 f"{a['right']} right{full}"))
    if bad:
        out["flags"].append(f"{bad} unreadable lines skipped")
    return out

def _gate_report(d, path):
    """`coreglass gate CASE.json --emit` (schema "coreglass/gate/v1"): the
    Workbook #142 pre-bench verifier verdict — five offline checks (static
    LOCAL:0/spill + SMEM ceiling, <=1 ULP accuracy, bitwise determinism,
    top-k logprob forward-KL vs BF16, c=1 vs c=N batch invariance). Each
    check's ok/detail surfaces as a flag; pass/fail lands in meta."""
    src = _src(path)
    checks = d.get("checks") or {}
    out = {"tool": "coreglass", "kind": "gate-report", "attribution": [],
           "headroom": [], "flags": [], "meta": {"case": d.get("name"),
                                                "gate_ok": bool(d.get("ok"))}}
    failed = 0
    for name in gate.CHECKS:
        c = checks.get(name)
        if not isinstance(c, dict):
            continue
        detail = str(c.get("detail") or "")
        if not c.get("ok"):
            failed += 1
            out["flags"].append(f"gate {name}: FAIL — {detail}")
        for v in c.get("violations") or []:
            out["flags"].append(f"gate {name}: {v}")
        metric = c.get("max_ulp", c.get("max_kl"))
        out["attribution"].append(_att(
            "gpu", f"gate {name}", metric if isinstance(metric, (int, float)) else int(c.get("ok")),
            "ulp" if "max_ulp" in c else ("nats" if "kl" in name or "max_kl" in c else "ok"), src,
            note=detail or None))
    out["meta"]["checks_failed"] = failed
    out["meta"]["checks_run"] = len(checks)
    return out

def _exl3_kslab_bench(d, path):
    """omarchy-mlx scripts/exl3_kslab_ab_bench.py --out: the EXL3 GEMV in a single pass and in K-slabs."""
    src, device = _src(path), str(d.get("device") or "")
    found = exl3_kernels.slab_bench(d)
    noise, peak = found["noise_pct"], exl3_kernels.bandwidth(device)
    out = {"tool": "omarchy-mlx", "kind": "exl3-kslab-bench", "attribution": [], "headroom": [], "flags": found["findings"],
           "meta": {"provenance": d.get("provenance")}}
    around = "noise not known" if noise is None else f"the controls move by up to {_g(noise, '.2f')}%"
    for s in found["shapes"]:
        if not all(_finite(s.get(k)) for k in ("bytes", "single_us", "slab_us", "change_pct")) \
                or not s["single_us"] or not s["slab_us"]:
            continue
        name = f"EXL3 GEMV, {s['inputs']} in, {s['outputs']} out, {s['bits']} bits"
        if not _finite(s["bytes"]) or not _finite(s["single_us"]) or not _finite(s["slab_us"]):
            continue  # an unmeasurable shape cannot be priced as a rate
        size = f"{s['bytes'] / 2 ** 20:.1f} MiB"
        single, slab = (float(f"{s['bytes'] / s[key] / 1e3:.4g}") for key in ("single_us", "slab_us"))
        if not (_finite(single) and _finite(slab)):
            continue
        control = "" if s["slabs"] > 1 else f"; control: one pass in both arms, {_g(s['change_pct'], '+.2f')}%"
        out["attribution"].append(_att("gpu", f"{name}, single pass", single, "GB/s", src,
                                       note=f"{size}, {_g(s['single_us'], '.1f')} us{control}"))
        if s["slabs"] > 1:
            out["attribution"].append(_att("gpu", f"{name}, K-slabs", slab, "GB/s", src, note=(
                f"{s['slabs']} slabs, {_g(s['slab_us'], '.1f')} us, {_g(s['change_pct'], '+.2f')}% time: {s['verdict']} ({around})")))
        if peak and s["bytes"] > exl3_kernels.UNCACHED:
            out["headroom"].append(_head(f"{name}: read rate of the faster arm", max(single, slab), peak[0], "GB/s", src,
                                         prov="modeled", note=f"ceiling: read bandwidth measured on an {peak[1]}"))
    if found["step"]:
        below, above = found["step"]
        rates = [s["bytes"] / s["single_us"] / 1e3 for s in (below, above)
                 if _finite(s["bytes"]) and _finite(s["single_us"]) and s["single_us"]]
        if len(rates) == 2 and rates[0] and _finite(rates[0]) and _finite(rates[1]):
            change, step = 100 * (rates[1] / rates[0] - 1), exl3_kernels.STEP
            lost = noise is not None and change < -noise
            out["attribution"].append(_att(
                "gpu", "EXL3 GEMV, single pass: change of the read rate above the slab limit", round(change, 2), "%", src, prov="modeled",
                note=f"{rates[0]:.1f} GB/s at {below['bytes'] / 2 ** 20:.1f} MiB, {rates[1]:.1f} GB/s at "
                     f"{above['bytes'] / 2 ** 20:.1f} MiB; {around}. K-slabs can only win back a loss. {step['source']}: "
                     f"{100 * (step['above'] / step['below'] - 1):.1f}%"))
            if noise is not None and not lost:
                out["flags"].append("the single pass loses no read rate above the slab limit, so K-slabs have nothing to win back here")
    return out

def _sandwich_norm_bench(d, path):
    """omarchy-mlx scripts/rms_norm_sandwich_ab_bench.py --out: separate norms and residual add against one dispatch."""
    src, device = _src(path), str(d.get("device") or "")
    rows, findings = exl3_kernels.norm_bench(d)
    out = {"tool": "omarchy-mlx", "kind": "sandwich-norm-bench", "attribution": [], "headroom": [], "flags": findings,
           "meta": {"provenance": d.get("provenance")}}
    for r in rows:
        name = f"sandwich RMSNorm, {_plural(r['rows'], 'row')} x {r['width']}"
        out["attribution"] += [
            _att("gpu", f"{name}, separate ops", round(r["separate_us"], 2), "us/boundary", src),
            _att("gpu", f"{name}, fused", round(r["fused_us"], 2), "us/boundary", src,
                 note=f"{r['change_pct']:+.2f}% time; {_grid_note(r['rows'], device)}")]
    return out

def _locate_report(d, path):
    if not isinstance(d.get("ok"), bool) or d["ok"] != (d["first_index"] is None):
        raise ValueError("inconsistent locate-error verdict")
    note = locate_error.describe(d)
    return {"tool": "coreglass", "kind": "locate-error", "meta": {"first_index": d["first_index"]},
            "flags": [] if d["ok"] else [note], "headroom": [],
            "attribution": [_att("gpu", "numerical divergence", int(not d["ok"]), "findings", _src(path),
                                 prov="modeled", note=note)]}

def _litertlm(header, path):
    """Static byte counts are not time attribution or live ANE counters."""
    info = litertlm.inspect(header)
    rows, flags = [], []

    def add(target, label, value, unit="bytes", note="", prov="measured"):
        rows.append({"target": target, "label": label, "value": value, "unit": unit,
                     "note": note, "prov": prov, "src": _src(path)})

    metadata = info["system_metadata"]
    add("LiteRT-LM", f"Bundle v{info['version']}", info["file_bytes"],
        note=json.dumps(metadata, sort_keys=True) if metadata else "")
    if info["drafter_speedup"] is not None:
        off, on = info["drafter_tok_s"]
        add("Drafter", "Decode speedup (on / off)", info["drafter_speedup"], "x",
            f"{on:g} / {off:g} tok/s", "modeled")
    else:
        flags.append("Drafter speedup not captured; supply --drafter-tok-s OFF ON.")
    for part, size in info["partition_bytes"].items():
        add("Partition", part.replace("_", " "), size, prov="modeled")
    if info["ane_payload_bytes"] is not None:
        add("Core AI", "ANE payload estimate", info["ane_payload_bytes"],
            note="prefill_decode + mtp_drafter, excluding incompatible backends", prov="modeled")
        add("Core AI", "ANE payload / file", 100 * info["ane_payload_fraction"], "%", prov="modeled")
        flags.append("ANE payload assumes the Core AI decoder/drafter layout; not runtime ANE residency.")
    else:
        flags.append("Core AI ANE payload not identified.")
    if info["ane_resident_bytes"] is not None:
        add("ANE", "Resident footprint", info["ane_resident_bytes"])
        add("ANE", "Resident / file", 100 * info["ane_resident_to_file"], "%", prov="modeled")
    else:
        flags.append("ANE residency not captured; supply --ane-resident-bytes N.")
    add("LiteRT-LM", "Header", info["header_bytes"])
    add("LiteRT-LM", "Padding", info["padding_bytes"], prov="modeled")
    for i, s in enumerate(info["sections"]):
        model = s["items"].get("model_type", "")
        label = f"{i}: {s['data_type']} {model}".strip()
        add("Section", "".join(c if c.isprintable() else "?" for c in label), s["bytes"],
            note=f"{s['partition']} [{s['begin_offset']}, {s['end_offset']})")
    return {"tool": "litertlm", "kind": "litertlm-bundle", "attribution": [], "headroom": [],
            "compile": rows, "flags": flags, "litertlm": {"src": _src(path), **info},
            "meta": info["system_metadata"]}
