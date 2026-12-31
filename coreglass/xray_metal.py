"""Apple Metal receipt analyzers for `coreglass xray`: metal-xray summaries, shader and dispatch
profiles, stream xray, counters, frame anatomy and the metal diff alarm shapes.

Split out of ``xray.py`` (G14 modular vendor analyzers); ``coreglass.xray`` re-exports the
entry points."""

import math
import re
from operator import itemgetter

from coreglass import (
    kernel_counters,
    metal_air_cert,
    metal_counters,
    metal_nax,
    shader_analysis,
    shader_profile,
    vulkan_stats,
)
from coreglass.kernel_counters import unsigned_count as _metal_byte_count
from coreglass.xray_common import (
    _att,
    _comp,
    _counter,
    _dicts,
    _finite,
    _g,
    _head,
    _positive,
    _share01,
    _spans_record,
    _src,
)

# ---------------------------------------------------------------------------
# metal-xray
# ---------------------------------------------------------------------------

def _metal_spill_total(air):
    """An explicit total or two measured components, never a one-sided sum."""
    reported = _metal_byte_count(air.get("spill_bytes"))
    if reported is not None:
        return reported
    stores, loads = (_metal_byte_count(air.get(key)) for key in ("spill_stores", "spill_loads"))
    if stores is not None and loads is not None:
        return _metal_byte_count(stores + loads)
    return None

_metal_groups = kernel_counters.subgroups

def _metal_occupancy(workloads):
    """metal-xray models each workload with SIMD32. Keep the limiting workload's geometry."""
    valid = (w for w in workloads if _finite(w.get("occupancy_factor")) and 0 <= w["occupancy_factor"] <= 1)
    worst = min(valid, key=itemgetter("occupancy_factor"), default=None)
    if worst is None:
        return None
    return {"prov": "modeled", "basis": "minimum workload occupancy_factor",
            "pct": round(100 * worst["occupancy_factor"], 1),
            **_metal_groups(_metal_byte_count(worst.get("threads_per_tg")), 32)}

def _metal_group_note(occ):
    if not occ or "subgroups_per_workgroup" not in occ:
        return ""
    return (f"{occ['subgroups_per_workgroup']} subgroups/workgroup (SIMD{occ['wave_size']}, "
            f"{occ['lane_fill_pct']:g}% lane fill)")


def _air_mix(functions, entry):
    counts = {"air_simd_mma": 0, "air_matmul2d": 0, "air_multiply_adds": 0,
              "air_fp_ops": 0, "air_loads": 0, "air_stores": 0}
    for ins in metal_air_cert.reachable_instructions(functions, entry):
        op, callee = ins["opcode"], ins["callee"]
        if op == "load":
            counts["air_loads"] += 1
        elif op == "store":
            counts["air_stores"] += 1
        elif op in ("fneg", "fadd", "fsub", "fmul", "fdiv", "frem"):
            counts["air_fp_ops"] += 1
        elif callee:
            if callee.startswith(("llvm.fma.", "llvm.fmuladd.", "air.fma.", "air.fast_fma.")):
                counts["air_multiply_adds"] += 1
            elif callee.startswith("air.simdgroup_matrix_8x8_multiply_accumulate."):
                counts["air_simd_mma"] += 1
            elif metal_nax.MATMUL2D_RUN.fullmatch(callee):
                counts["air_matmul2d"] += 1
    return counts


def _metal_air_mix(text, path):
    mod = metal_air_cert.parse_air(text)
    if not mod["complete"] or not mod["kernel_list_complete"] or not set(mod["kernels"]) <= mod["functions"].keys():
        return None
    src = _src(path)
    kernels, rows = [], []
    for name in mod["kernels"]:
        counts = _air_mix(mod["functions"], name)
        kernels.extend(kernel_counters.kernel(name, src, **counts))
        for key, value in counts.items():
            label = kernel_counters.COUNTERS[key][0]
            rows.append(_comp("shader", f"{name}: {label}", value, "site" if value == 1 else "sites", src, prov="modeled"))
    return {"tool": "metal", "kind": "air-mix", "compile": rows, "kernels": kernels,
            "attribution": [], "headroom": [],
            "flags": [("Static AIR sites, not GPU executions. Follow direct calls within the module; "
                       "count each function once per kernel.")]}


def _metal_nax(d, path):
    """Counts overlap across signatures. Read the scanner's module totals, never sum runs."""
    modules = d.get("modules")
    total = modules.get("wrapped_bitcode") if isinstance(modules, dict) else None
    if d.get("ok") is not True or type(total) is not int or not 0 <= total < 2**64:
        return None
    src = _src(path)
    rows = [_comp("gpu", "Metal AIR", total, "modules", src)]
    for data, key, label in (
        (modules, "nax_ops_present", "NAX ops present"),
        (d, "int8_int32_modules", "matmul2d INT8 x INT8 to INT32"),
        (d, "fp8_fp8_modules", "matmul2d two FP8 inputs"),
        (d, "fp8_mixed_modules", "matmul2d one FP8 input"),
    ):
        if key in data:
            count = data[key]
            if type(count) is not int or not 0 <= count <= total:
                count = None  # parse() reports invalid observations under unknowns
            rows.append(_comp("gpu", label, count, "modules", src))
    return {"tool": "metal-nax", "kind": "air-census", "compile": rows, "meta": {},
            "attribution": [], "headroom": [],
            "flags": ["Static AIR module counts can overlap; they do not measure GPU execution."]}


def _matrix_densities(blocks, mma, tensor):
    # metal-xray folds helper hits into the entry, and includes Metal 4 hits in mma_ops.
    if not blocks or tensor is None:
        return
    basis = f"/ {blocks} entry-function blocks; includes staging and helpers folded per call"
    if mma is not None and tensor <= mma:
        yield ("simdgroup_matrix density", (mma - tensor) / blocks, "ops/block",
               f"({mma} MMA - {tensor} tensor hits) {basis}")
    yield "Metal 4 tensor-op density", tensor / blocks, "ops/block", f"{tensor} tensor hits {basis}"


def _air_profile_metrics(air, unknown_fields, loop_mix, access):
    """Keep whole-kernel intrinsics separate from the producer's weighted loop counts."""
    def count(key):
        return None if key in unknown_fields else _metal_byte_count(air.get(key))

    def loop_total(fields):
        values = [count(key) for key, _ in fields if key.startswith("loop_")]
        return sum(values) if None not in values else None

    yield from _matrix_densities(count("num_basic_blocks"), count("mma_ops"), count("metal4_tensor_ops"))

    barriers, inner = count("barriers_total"), count("barriers_in_loop")
    if barriers is not None:
        loops = f"; {inner} in loops" if inner is not None and inner <= barriers else ""
        yield ("potential threadgroup barrier stalls", barriers, "sites",
               f"static workgroup barriers{loops}; not measured wait time")

    alu, memory = loop_total(loop_mix), loop_total(access)
    if alu is not None and memory:
        yield ("loop ALU-to-memory ratio", alu / memory, "ops/access",
               f"{alu} weighted loop ops including conversions / {memory} global + threadgroup loop loads and stores")


def _metal_analyze(d, path):
    src = _src(path)
    est = d.get("cost_estimate") or {}
    air = d.get("air_profile") or {}
    fe = air.get("field_evidence") or {}
    unavailable = {k for k, v in fe.items() if isinstance(v, str) and v.startswith(("unavailable", "unmeasured"))}
    available = {k: v for k, v in air.items() if k not in unavailable} if unavailable else air
    prov = air.get("compile_provenance")
    if not isinstance(prov, dict):
        prov = {}
    out = {"tool": "metal-xray", "kind": "analyze", "attribution": [], "headroom": [],
           "flags": [], "meta": {"chip": d.get("chip"),
                                 "kernel": est.get("function_name") or air.get("function_name"),
                                 "family": est.get("family"),
                                 "backend": d.get("backend")}}
    for f in est.get("bottleneck_flags") or []:
        out["flags"].append(str(f))
    regs = air.get("est_live_regs_32b")
    static_tg = _metal_byte_count(air.get("static_tg_bytes"))
    pso_static_tg = _metal_byte_count(air.get("pso_static_tg_bytes"))
    shared = pso_static_tg if pso_static_tg is not None else static_tg
    if shared is None:
        shared = _metal_byte_count(air.get("disjoint_tg_peak_bytes"))
    spill = _metal_spill_total(available)
    workloads = _dicts(est.get("workload_costs"))
    occupancy = _metal_occupancy(workloads)
    kernel = out["meta"]["kernel"] or "kernel"
    resources = kernel_counters.resources(occupancy, "threadgroup", shared, spill,
                                          prov="reflection" if pso_static_tg is not None else "modeled")
    shader_analysis.annotate(resources, available, spill, high_pressure="HIGH_LIVE_REGISTERS" in out["flags"])
    if prov.get("compile_succeeded") is False or (d.get("backend") or air.get("evidence_kind")) == "source_fallback":
        for hint in resources.get("shader_analysis", {}).values():
            hint["prov"] = "modeled"
    out["flags"].extend(shader_analysis.notes(kernel, resources))
    out["kernels"] = kernel_counters.kernel(
        kernel, src, resources=resources, registers=regs, max_threads=air.get("pso_max_threads_per_tg"),
        shared_bytes=shared, spill_bytes=spill, scratch_bytes=air.get("private_alloca_bytes"),
        barriers=air.get("barriers_total"))
    if occupancy:
        note = "; ".join(filter(None, (str(kernel), occupancy["basis"], _metal_group_note(occupancy))))
        out["compile"] = [_comp("shader", "modeled subgroup occupancy", occupancy["pct"], "%", src,
                                note=note, prov="modeled")]
    if regs:
        out["attribution"].append(_att(
            "gpu", "live registers (AIR proxy)", regs, "regs32", src,
            prov="modeled",
            note=fe.get("est_live_regs_32b") or
            "backward-liveness estimate, not allocated GPU registers"))
    # Explicit zero is the known no-reservation baseline for a residency cliff.
    if static_tg is not None:
        out["attribution"].append(_att("gpu", "static threadgroup", static_tg,
                                       "B", src, prov="modeled",
                                       note=fe.get("static_tg_bytes") or
                                       "static layout hypothesis, not measured"))
    if air.get("disjoint_tg_peak_bytes") is not None:
        out["attribution"].append(_att(
            "gpu", "peak threadgroup (disjoint)", air["disjoint_tg_peak_bytes"], "B", src,
            prov="modeled",
            note=(fe.get("disjoint_tg_peak_bytes") or
                  "modeled_from_static_air_cfg_branch_exclusivity") +
            "; occupancy hinges on this"))
    if air.get("disjoint_tg_reclaimable_bytes") is not None:
        out["attribution"].append(_att(
            "gpu", "reclaimable threadgroup (disjoint)",
            air["disjoint_tg_reclaimable_bytes"], "B", src, prov="modeled",
            note=(fe.get("disjoint_tg_reclaimable_bytes") or
                  "modeled_from_static_air_cfg_branch_exclusivity") +
            "; recoverable by reordering/rescheduling"))
    if air.get("private_alloca_bytes") is not None:
        out["attribution"].append(_att("gpu", "private alloca", air["private_alloca_bytes"],
                                       "B", src, prov="modeled",
                                       note=fe.get("private_alloca_bytes") or
                                       "static layout hypothesis, not measured"))
    if pso_static_tg is not None:
        out["attribution"].append(_att(
            "gpu", "PSO static threadgroup", pso_static_tg, "B", src,
            prov="reflection", note=fe.get("pso_static_tg_bytes") or
            "driver-reported PSO threadgroup memory"))
    if air.get("pso_max_threads_per_tg") is not None:
        out["attribution"].append(_att(
            "gpu", "PSO max threads/TG", air["pso_max_threads_per_tg"], "threads", src,
            prov="reflection", note=fe.get("pso_max_threads_per_tg") or
            "reflection if supplied, not occupancy: TG-SRAM/register pressure "
            "lowers residency"))
    if spill is not None:
        if spill > 0:
            out["attribution"].append(_att("gpu", "register spill", spill, "B", src,
                                           note="spill stores+loads bytes — register "
                                                "pressure is spilling to memory"))
            out["flags"].append(
                f"register spill: {_g(spill)} B of spill stores+loads in {kernel} — "
                "live values no longer fit the registers; trim accumulators or "
                "control unrolling before trusting any speedup")
        else:
            out["attribution"].append(_att("gpu", "register spill", 0, "B", src,
                                           note="producer-reported zero spill"))
    code = air.get("code_size_bytes")
    if code is None:
        code = air.get("air_bytes")
    if isinstance(code, (int, float)) and not isinstance(code, bool) and code:
        out["attribution"].append(_att("gpu", "shader code size", code, "B", src,
                                       note="compiled shader size; a multi-x cliff "
                                            "between runs is the compiler-shape alarm"))
    kernel = out["meta"]["kernel"]
    if isinstance(kernel, str) and kernel.strip():
        for row in out["attribution"]:
            if row["label"] in METAL_SHAPE_LABELS:
                row["kernel"] = kernel
    # Real metal-xray shape: bank_conflict_arrays is a list of TG-SRAM array
    # names ("name[dim]"), flagged by a static layout hypothesis, not measured
    # hardware conflicts.
    bank = resources.get("shader_analysis", {}).get("threadgroup_bank_conflict", {})
    if names := bank.get("arrays"):
        out["attribution"].append(_att("gpu", "bank-conflict arrays", len(names),
                                       "arrays", src, prov="modeled",
                                       note=(fe.get("bank_conflict_arrays") or
                                             "static layout hypothesis, not measured conflicts")
                                          + "; " + ", ".join(names)))
        out["flags"].append("TG-SRAM bank conflicts suspected (static layout hypothesis) "
                            "— pad or reorder: " + ", ".join(names))
    # The compute mix the AIR profile counts per kernel: tensor/MMA work, SIMD-group
    # collectives, the FP32 / FP16 / int / transcendental split inside loops, and the
    # Metal 4 tensor ops. A kernel whose loop body is all transcendentals reads very
    # differently from one that is all HMMA, and the regime split alone does not say.
    for key, label in (("mma_ops", "MMA ops"), ("metal4_tensor_ops", "Metal 4 tensor ops"),
                       ("simd_collectives", "SIMD collectives")):
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "ops", src))
    loop_mix = [("loop_fp32_ops", "loop FP32 ops"), ("loop_fp16_bf16_ops", "loop FP16/BF16 ops"),
                ("loop_int_bitops", "loop int/bit ops"),
                ("loop_fdiv_transcendentals", "loop div/transcendental ops"),
                ("loop_dtype_conversions", "loop dtype conversions")]
    mix = [(label, air[key]) for key, label in loop_mix if _finite(air.get(key))]
    if mix:
        total_ops = sum(v for _, v in mix) or 1
        for label, n in mix:
            if n and _finite(total_ops):
                out["attribution"].append(_att(
                    "gpu", label, n, "ops", src, share=round(n / total_ops, 4),
                    note=f"{round(100.0 * n / total_ops, 1)}% of counted loop ops; "
                         "rule: op class / loop op total"))
    # A device fence can be part of a workgroup barrier, not a separate stall.
    for key, label in (("barriers_total", "barriers"), ("barriers_in_loop", "barriers in loop"),
                       ("device_barriers", "device barriers"),
                       ("global_atomics", "global atomics"), ("tg_atomics", "threadgroup atomics")):
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "count", src))
    # The loop/CFG shape and the global-memory access classification inside vs outside loops.
    cfg = [("num_basic_blocks", "basic blocks"), ("num_loops", "loops"),
           ("max_loop_depth", "max loop depth"), ("loop_step_hint", "loop step hint")]
    for key, label in cfg:
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "count", src))
    access = [("loop_vec_coalesced_loads", "loop vector coalesced loads"),
              ("loop_scalar_coalesced_loads", "loop scalar coalesced loads"),
              ("loop_strided_or_gather_loads", "loop strided/gather loads"),
              ("loop_uniform_loads", "loop uniform loads"),
              ("loop_global_stores", "loop global stores"),
              ("loop_tg_loads", "loop threadgroup loads"),
              ("loop_tg_stores", "loop threadgroup stores"),
              ("outer_global_loads", "outer global loads"),
              ("outer_global_stores", "outer global stores")]
    for key, label in access:
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "ops", src))
    # Per-iteration byte volume: the algorithmic tile-reuse numbers a roofline lane needs.
    for key, label in (("loop_coalesced_bytes_per_iter", "coalesced B/iter"),
                       ("loop_gather_bytes_per_iter", "gather B/iter"),
                       ("loop_uniform_bytes_per_iter", "uniform B/iter"),
                       ("loop_store_bytes_per_iter", "store B/iter")):
        if air.get(key):
            out["attribution"].append(_att("gpu", label, air[key], "B", src,
                                           prov="modeled",
                                           note="per loop iteration, per thread"))
    if air.get("max_vec_load_bytes"):
        # the widest single load the loop body issues; 16 B is one `float4`, below that the
        # accesses are narrower than the cache line and coalescing pays for it.
        width = air["max_vec_load_bytes"]
        out["attribution"].append(_att("gpu", "max vector load width", width, "B", src,
                                       prov="modeled"))
        if width < 16:
            out["flags"].append(f"widest loop load is {width} B — below one 16 B float4; "
                                "vectorize the load to lift coalescing")
    # per-workload regime split: mem vs compute vs launch microseconds
    wcs = [w for w in workloads if _finite(w.get("est_total_us"))]  # no total, no share
    if wcs:
        total = sum(w.get("est_total_us") or 0 for w in wcs)
        if total > 0 and _finite(total):
            for part in ("est_mem_us", "est_compute_us", "est_launch_us"):
                s = kernel_counters.total(*(w.get(part) for w in wcs))
                lane = {"est_mem_us": "mem", "est_compute_us": "compute",
                        "est_launch_us": "launch"}[part]
                out["attribution"].append(_att(
                    "gpu", f"{lane} regime", None if s is None else round(s, 1), "us", src,
                    prov="modeled", share=round(s / total, 3) if s is not None and _finite(s) else None,
                    note="sum over modeled workloads; rule: cost_model regime split"))
    out["meta"]["primary_bottleneck"] = est.get("primary_bottleneck")
    out["meta"]["geomean_est_us"] = est.get("geomean_est_us")
    out["meta"]["worst_workload_est_us"] = est.get("worst_workload_est_us")
    # Compile provenance travels with the receipt: which backend derived the AIR, the
    # Metal standard it targeted, and whether the kernel ranked at all. A source-text
    # fallback (`evidence_kind: source_fallback`) is hints, not compiler evidence.
    out["meta"]["evidence_kind"] = d.get("backend") or air.get("evidence_kind")
    out["meta"]["metal_std"] = air.get("metal_std")
    if prov:
        out["meta"]["compile_provenance"] = {
            k: prov.get(k) for k in ("origin", "compiler_identity_available", "compile_succeeded",
                                    "effective_metal_std", "requested_metal_std")
            if prov.get(k) is not None}
        if prov.get("compile_succeeded") is False:
            out["flags"].append("AIR profile did not come from a successful compile — "
                                "counts are source-text heuristics, not compiler evidence")
    # Two caveats the producer attaches to a profile and this report must not lose: an
    # unresolved [[function_constant]] makes the TG/switch numbers union-summed guesses,
    # and unranked specialization evidence means the profile cannot pick a winner.
    if air.get("unspecialized_fc") is True or air.get("unresolved_function_constants"):
        fcs = air.get("unresolved_function_constants") or []
        names = [str(fc.get("name") if isinstance(fc, dict) else fc) for fc in fcs][:8]
        out["flags"].append("unspecialized [[function_constant]]s"
                            + (f" ({', '.join(names)})" if names else "")
                            + " — static TG bytes may union-sum mutually exclusive FC tiers")
    unknown_fields = sorted(unavailable)
    if (air.get("available") is not False and prov.get("compile_succeeded") is not False
            and air.get("evidence_kind") not in ("source_fallback", "unavailable")):
        for label, value, unit, note in _air_profile_metrics(air, unknown_fields, loop_mix, access):
            out.setdefault("compile", []).append(_comp(
                "shader", f"{kernel or 'kernel'}: {label}", value, unit, src, note=note, prov="modeled"))
    if unknown_fields:
        out["evidence"] = {"unknowns": [{"what": "AIR profile fields unavailable",
                                         "kernel": air.get("function_name"),
                                         "values": unknown_fields}],
                           "limitations": [f"derived by: {air['field_evidence'][f]}"
                                           for f in unknown_fields[:8]]}
    if spill is None and any(key in air for key in ("spill_bytes", "spill_stores", "spill_loads")):
        values = ["need a valid spill_bytes total or both spill_stores and spill_loads"]
        for key in ("spill_stores", "spill_loads"):
            if (count := _metal_byte_count(air.get(key))) is not None:
                values.append(f"{key}: {count} B (partial)")
        out.setdefault("evidence", {}).setdefault("unknowns", []).append({
            "what": "register spill total unavailable", "kernel": out["meta"]["kernel"], "values": values,
        })
    for arr in air.get("bank_conflict_details") or []:
        if isinstance(arr, dict) and arr.get("suggestion"):
            out["flags"].append(f"{arr.get('array', '?')}: {arr['suggestion']}")
    if est.get("eligible_for_ranking") is False:
        out["flags"].append("cost estimate not eligible for ranking: "
                            + "; ".join(est.get("limitations") or []))
    return out

def _metal_shader_profile(d, path):
    """metal-xray `engine-profile`/`shader-profile` report ({"kind": "shader_profile"}): per-kernel
    GPU seconds measured by the shader profiler for one launched process."""
    src = _src(path)
    proc = d.get("process")
    out = {"tool": "metal-xray", "kind": "shader-profile", "attribution": [], "headroom": [],
           "timeline": [], "flags": [],
           "meta": {"ok": d.get("ok"),
                    "process": proc.get("name") if isinstance(proc, dict) else proc,
                    "executable_sha256": str(d.get("executable_sha256") or "")[:16] or None,
                    "metal3_counters_forced": d.get("metal3_counters_forced"),
                    "matched_rows": d.get("matched_rows"),
                    "excluded_rows": d.get("excluded_rows"),
                    "suggested_steady_state_start_s": d.get("suggested_steady_state_start_s")}}
    total_s = d.get("total_seconds")
    if _finite(total_s) and total_s > 0:
        out["attribution"].append(_att("gpu", "sampled GPU total",
                                       round(total_s * 1e3, 3), "ms", src))
    kernels = _dicts(d.get("kernels"))
    for k in kernels[:12]:
        secs = k.get("seconds")
        if not isinstance(secs, (int, float)):
            continue
        note = f"{k.get('samples')} samples, avg {k.get('avg_us')} us"
        out["attribution"].append(_att("gpu", str(k.get("name") or "?"),
                                       round(secs * 1e3, 3), "ms", src,
                                       share=_share01(k.get("share")), note=note))
    if d.get("ok") is False:
        out["flags"].append(f"shader profile failed: {d.get('reason') or '?'}")
    for key, label in (("excluded_rows", "shader samples outside the launched process excluded"),
                       ("window_excluded_rows", "shader samples outside the time window excluded")):
        if d.get(key):
            out["flags"].append(f"{d[key]} {label}")
    if d.get("matched_rows") == 0 and d.get("ok"):
        out["flags"].append("no shader samples matched the launched process")
    for lim in d.get("limitations") or []:
        out["flags"].append(f"limitation: {lim}")
    return out

# metal-xray's threadgroup occupancy tier: "4,096 B (4 TG/c)" on a fixed pool,
# "4,096 B (25% of 128 KiB dyn pool/TG)" on a dynamic-caching chip
_TG_PER_CORE = re.compile(r"(\d+)\s*TG/c")

def _metal_dispatch_profile(d, path):
    """metal-xray `dispatch-profile` (schema_version "metal_xray.dispatch_profile.v1"): per-kernel
    GPU time from a dyld dispatch swizzle, with the threadgroup SRAM each kernel asks for and the
    threadgroups per dispatch against the chip's GPU cores. Kernels naming a declared NAX
    reference kernel (coreglass/metal_reference.py) are gated against it right here."""
    from .metal_reference import metal_reference_gate

    src = _src(path)
    chip = d.get("chip") if isinstance(d.get("chip"), dict) else {}
    out = {"tool": "metal-xray", "kind": "dispatch-profile", "attribution": [], "headroom": [],
           "timeline": [], "flags": [],
           "meta": {"chip": chip.get("chip_id") or chip.get("display_name"),
                    "device": d.get("device_name"),
                    "gpu_cores": chip.get("gpu_cores"),
                    "total_gpu_ms": d.get("total_gpu_ms"),
                    "dispatches": d.get("total_dispatches"),
                    "attribution_mode": d.get("attribution_mode"),
                    "exact_dispatch_ratio": d.get("exact_dispatch_ratio")}}
    cores = chip.get("gpu_cores")
    emitted = 0
    under_filled = []
    limit_kb = _positive(chip.get("max_tg_mem_kb"))
    limit = _metal_byte_count(limit_kb * 1024) if limit_kb else None
    out["kernels"] = []
    for i, k in enumerate(_dicts(d.get("kernels"))):
        name = str(k.get("name") or "?")
        out["flags"].extend(metal_reference_gate(k))
        shape = k.get("sample_tg")
        occ = None
        if isinstance(shape, dict):
            threads = math.prod(_metal_byte_count(shape.get(axis)) or 0 for axis in "xyz")
            occ = _metal_groups(threads, _metal_byte_count(k.get("simd_width")))
            if occ:
                occ.update(prov="modeled", basis="sample threadgroup and SIMD width")
        tg = _metal_byte_count(k.get("static_tg_bytes"))
        spill = _metal_spill_total(k)
        resources = kernel_counters.resources(occ, "threadgroup", tg, spill, prov="reflection", limit=limit)
        shader_analysis.annotate(resources, k, spill)
        out["flags"].extend(shader_analysis.notes(name, resources))
        out["kernels"].extend(kernel_counters.kernel(
            name, src, resources=resources, shared_bytes=tg, spill_bytes=spill,
            max_threads=_metal_byte_count(k.get("max_threads_per_tg"))))
        if spill:
            out["flags"].append(f"{name}: register spill: {spill} B")
        ms = k.get("gpu_ms")
        if i >= 12 or not isinstance(ms, (int, float)) or not _finite(ms):
            continue
        emitted += 1
        pct = k.get("share_pct")
        share = _share01(pct / 100.0) if _finite(pct) else None
        bits = [f"{k.get('calls')} calls"]
        if isinstance(k.get("avg_us"), (int, float)):
            bits.append(f"avg {k['avg_us']} us")
        tgs = k.get("avg_tgs_per_call")
        if isinstance(tgs, (int, float)) and not isinstance(tgs, bool):
            bits.append(f"{tgs} TGs/call")
        if occ:
            bits.append(_metal_group_note(occ))
        if tg is not None:
            bits.append(f"{tg} B static TG ({k.get('tg_occupancy_tier') or '?'})")
            if limit:
                bits.append(f"{resources['shared_memory']['pct_of_limit']:g}% of threadgroup limit")
        if isinstance(k.get("max_threads_per_tg"), (int, float)) and k["max_threads_per_tg"]:
            bits.append(f"{k['max_threads_per_tg']} threads/TG")
        out["attribution"].append(_att("gpu", name, round(ms, 3), "ms", src,
                                       share=share, note="; ".join(bits)))
        tier = str(k.get("tg_occupancy_tier") or "")
        # the producer's tier names the threadgroups one core can host: two or
        # fewer is the occupancy ceiling the kernel's threadgroup memory sets
        per_core = _TG_PER_CORE.search(tier)
        if per_core and int(per_core.group(1)) <= 2:
            out["flags"].append(f"{name}: {tier} — the threadgroup memory allows "
                                f"{per_core.group(1)} threadgroup(s) per core, an occupancy ceiling")
        if k.get("low_grid_warning") is True and isinstance(tgs, (int, float)) and not isinstance(tgs, bool) \
                and isinstance(cores, (int, float)) and not isinstance(cores, bool):
            out["flags"].append(f"{name}: avg {tgs} TGs/dispatch against {cores} GPU cores — under-filled grid")
            under_filled.append((share or 0.0, name, tgs))
    # one grid-fill row, for the kernel that costs the most GPU time: a row per
    # kernel would rank a tiny copy kernel's 0.13 TGs/call as a 292x factor
    if under_filled and isinstance(cores, (int, float)) and not isinstance(cores, bool) and cores:
        _share, name, tgs = max(under_filled)
        out["headroom"].append(_head(f"grid fill {name}", tgs, cores, "tgs/core", src, prov="modeled",
                                     note="ceiling: every GPU core running one threadgroup"))
    total = d.get("total_gpu_ms")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        spans = d.get("total_dispatches")
        out["timeline"].append({"track": "gpu", "label": "dispatch profile",
                                "spans": spans if isinstance(spans, int) and not isinstance(spans, bool) else None,
                                "busy_ms": round(total, 3),
                                "wall_ms": None, "busy_pct": None, "median_us": None, "p99_us": None,
                                "prov": "measured", "src": src})
    ratio = d.get("exact_dispatch_ratio")
    if d.get("attribution_mode") and d.get("attribution_mode") != "exact_per_op":
        out["flags"].append(f"dispatch time is {d.get('attribution_mode')}"
                            + (f" ({100.0 * ratio:.0f}% of dispatches timed exactly)"
                               if isinstance(ratio, (int, float)) and not isinstance(ratio, bool) else ""))
    if not emitted:
        out["flags"].append("no kernel rows in the receipt")
    return out

def _metal_stream_xray(d, path):
    """metal-xray `stream-xray` report ({"kind": "stream_xray"}): a captured window's critical path —
    GPU busy vs stalls on SSD/CPU — plus per-event forensics and hotspot layers."""
    src = _src(path)
    cp = d.get("critical_path") or {}
    out = {"tool": "metal-xray", "kind": "stream-xray", "attribution": [], "headroom": [],
           "timeline": [], "flags": [],
           "meta": {"ok": d.get("ok"), "event_count": d.get("event_count"),
                    "window_ms": cp.get("window_ms")}}
    rows = (("GPU busy", "gpu", "gpu_busy_ms", "gpu_busy_pct"),
            ("GPU idle", "gpu", "gpu_idle_ms", None),
            ("stalled on SSD", "ssd", "stalled_on_ssd_ms", "stalled_on_ssd_pct"),
            ("stalled on CPU", "cpu", "stalled_on_cpu_ms", "stalled_on_cpu_pct"),
            ("unattributed idle", "host", "unattributed_idle_ms", "unattributed_idle_pct"))
    for label, comp, ms_key, pct_key in rows:
        ms = cp.get(ms_key)
        if not isinstance(ms, (int, float)):
            continue
        pct = cp.get(pct_key)
        share = _share01(pct / 100.0) if _finite(pct) else None
        out["attribution"].append(_att(comp, label, round(ms, 3), "ms", src,
                                       share=round(share, 4) if share is not None else None))
    if isinstance(cp.get("gpu_busy_pct"), (int, float)):
        out["headroom"].append(_head("GPU busy in the window", cp["gpu_busy_pct"], 100.0,
                                     "%", src, note="idle share of the captured window"))
    if isinstance(cp.get("window_ms"), (int, float)) and isinstance(cp.get("gpu_busy_ms"), (int, float)):
        out["timeline"].append({"track": "gpu", "label": "critical path",
                                "spans": d.get("event_count"),
                                "busy_ms": round(cp["gpu_busy_ms"], 3),
                                "wall_ms": round(cp["window_ms"], 3),
                                "busy_pct": cp.get("gpu_busy_pct"),
                                "median_us": None, "p99_us": None,
                                "prov": "measured", "src": src})
    ssd = d.get("ssd") if isinstance(d.get("ssd"), dict) else {}
    if ssd.get("reads"):
        out["headroom"].append(_head("SSD read bandwidth", ssd.get("active_read_gbs"), ssd.get("nvme_ceiling_gbs"),
                                     "GB/s", src, note=f"while reading; {ssd.get('wall_read_gbs')} GB/s over the window, "
                                                       f"{ssd['reads']} reads, {ssd.get('small_read_pct')}% under 64 KiB"))
    # the forensics maps key on the event name: {name: {count, total_ms, share_of_gpu_busy_pct, p50/p95}}
    for forensics, comp in ((d.get("gpu"), "gpu"), (d.get("cpu"), "cpu")):
        if not isinstance(forensics, dict):
            continue
        entries = sorted(((n, s) for n, s in forensics.items() if isinstance(s, dict)),
                         key=lambda kv: -(kv[1].get("total_ms") or 0))[:8]
        for name, st in entries:
            ms = st.get("total_ms")
            if not isinstance(ms, (int, float)):
                continue
            pct = st.get("share_of_gpu_busy_pct")
            share = _share01(pct / 100.0) if _finite(pct) else None
            note_bits = [f"{st.get('count')} events"]
            if isinstance(st.get("p95_us"), (int, float)):
                note_bits.append(f"p95 {st['p95_us']} us")
            out["attribution"].append(_att(
                comp, f"kernel {name}" if comp == "gpu" else f"host {name}",
                round(ms, 3), "ms", src,
                share=round(share, 4) if share is not None else None,
                note=", ".join(note_bits)))
    # Metal 4 counter kernels carry seconds + dispatch samples (+ optional PSO reflection fields)
    kernels = _dicts(d.get("metal4_kernels"))[:8]
    names = [k.get("name") for k in kernels]
    for i, k in enumerate(kernels):
        name, secs = k.get("name"), k.get("seconds")
        if name and _finite(secs):
            if names.count(name) > 1 and isinstance(k.get("fc_values"), dict):  # one row per pipeline variant
                name = f"{name} [{', '.join(f'{c}={v}' for c, v in sorted(k['fc_values'].items()))}]"
            note = f"{k.get('samples')} dispatches, avg {k.get('avg_us')} us"
            out["attribution"].append(_att("gpu", f"metal4 kernel {name}",
                                           round(secs * 1e3, 3), "ms", src,
                                           share=_share01(k.get("share")),
                                           note=note))
        if i == 0 and isinstance(k.get("pso_max_threads_per_tg"), int):
            # the top kernel's threadgroup cap: < 1024 signals spill-driven occupancy capping
            out["meta"]["pso_max_threads_per_tg"] = k["pso_max_threads_per_tg"]
    out["meta"].update({"dispatch_count": d.get("metal4_dispatch_count"),
                        "layer_hotspots": _dicts(d.get("layer_hotspots"))[:8]})
    if d.get("ok") is False:
        out["flags"].append(f"stream xray failed: {d.get('reason') or '?'}")
    for f in _dicts(d.get("findings")):
        sev = f.get("severity")
        cat = f.get("category")
        msg = f.get("message") or f.get("summary") or str(f)
        out["flags"].append(f"[{sev or 'info'}] {f'{cat}: ' if cat else ''}{msg}")
    return out

def _shader_profile_ab(doc, path):
    src = _src(path)
    prov = doc.get("prov", "measured")
    rows, flags = [], list(doc["findings"])
    for side in ("baseline", "candidate"):
        arm = doc[side]
        scope = f"{side} · {arm['kernel']}"
        flags.extend(f"{side}: {note}" for note in arm["notes"])
        for key, (label, unit) in shader_profile.METRICS.items():
            if key in arm["metrics"]:
                note = f"{arm['alu_pipe']} pipe" if key.startswith("alu_") and arm["alu_pipe"] else None
                rows.append(_att("gpu", f"{scope} · {label}", arm["metrics"][key], unit, src, prov=prov, note=note))
        for kind, label in shader_profile.ISA_LABELS.items():
            sites = [f"{r['pc']} {r['op']}" for r in arm["isa"]["sites"] if r["kind"] == kind]
            note = ", ".join(sites[:8]) + ("; more PCs in the shader-profile receipt" if len(sites) > 8 else "")
            rows.append(_att("gpu", f"{scope} · ISA: {label}", arm["isa"]["counts"][kind], "static instructions",
                             src, prov=prov, note=note or None))
    return {"tool": "coreglass", "kind": "shader-profile-ab", "attribution": rows, "headroom": [], "flags": flags,
            "meta": {"chip": doc["arch"]}}

def _gpudebug_profiles(doc, path):
    """A gpudebug export can hold several runs. Keep limiter pairs and replay times local to each run."""
    found = {"tool": "gpudebug", "meta": {"device": doc.get("device")}, "flags": [], "scopes": []}
    for name, profile in doc["profiles"].items():
        if not name or not isinstance(profile, dict) or not metal_counters.is_gpudebug(profile):
            continue
        run = metal_counters.parse_gpudebug(profile)
        found["flags"].extend(f"{name}: {flag}" for flag in run["flags"])
        for scope in run["scopes"]:
            scope.update(name=name, gpu_ms=run["meta"]["gpu_ms"])
            found["scopes"].append(scope)
    return _metal_counters(found, path)

def _metal_counters(found, path):
    """Apple GPU hardware counters (coreglass.metal_counters): one row per counter and scope. The
    values are percent of a unit's peak, not shares of run time, so no row carries a `share`."""
    src = _src(path)
    out = {"tool": found["tool"], "kind": metal_counters.KIND, "attribution": [], "headroom": [],
           "flags": list(found["flags"]), "meta": found["meta"]}
    for i, scope in enumerate(found["scopes"]):
        prefix = f"{scope['name']}: " if scope["name"] else ""
        values = {key: stat["value"] for key, stat in scope["counters"].items()}
        for key, (label, unit) in metal_counters.LABELS.items():
            stat = scope["counters"].get(key)
            if stat is None:
                continue
            notes = ["gpudebug reported average (not a total)"] if key in metal_counters.BANK_COUNTS else []
            util = values.get(key.replace("_limiter", "_utilization")) if key.endswith("_limiter") else None
            if util is not None:
                notes.append(f"stalled {max(0.0, stat['value'] - util):.1f} points (limiter - utilization)")
            if stat.get("min") is not None and stat.get("max") is not None:
                notes.append(f"range {_g(stat['min'], '.4g')} to {_g(stat['max'], '.4g')}")
            row = _att("gpu", prefix + label, round(stat["value"], 3), unit, src, note="; ".join(notes) or None)
            out["attribution"].append({**row, "counter": key, "scope": scope["name"]})
        for unit, delta in metal_counters.unit_stall_points(values).items():
            name = metal_counters.COUNTERS[f"{unit}_limiter"][0].removesuffix(" Limiter")
            row = _att("gpu", prefix + f"{name} stall points", round(delta, 3), "points",
                       src, prov="modeled", note="Limiter minus utilization, points of this unit's peak")
            out["attribution"].append({**row, "counter": f"{unit}_stall_points", "scope": scope["name"]})
        if scope.get("gpu_ms") is not None:
            out["attribution"].append(_att("gpu", prefix + "profiled GPU time", scope["gpu_ms"], "ms", src,
                                           note="profiler replay, not an application timing"))
        if i >= metal_counters.MAX_ENCODERS:
            continue
        nax = values.get(metal_counters.NAX_UTIL)
        if nax is not None and nax >= metal_counters.NAX_IDLE:
            out["headroom"].append(_head(f"{prefix}Neural Accelerator Utilization", round(nax, 3), 100.0, "%", src,
                                         note="ceiling: the matrix units' peak rate"))
        out["flags"].extend(prefix + line for line in metal_counters.reading(values))
    if found["meta"].get("gpu_ms") is not None:
        out["attribution"].append(_att("gpu", "profiled GPU time", found["meta"]["gpu_ms"], "ms", src,
                                       note="profiler replay, not an application timing"))
    return out

# ---------------------------------------------------------------------------
# Honeykrisp frame anatomy: the opt-in sampled-submit profiler
# (HK_FRAME_ANATOMY log). S = sampled submit, R = render stream, C = compute
# stream; C records carry the NAX `matrix=` flag and `cs=` per-program
# instr/gpr/spill counters; R records carry fb stats and `fs=`/`vs=` counters.
# Field grammar per hk_frame_anatomy.c.
# ---------------------------------------------------------------------------
_HKFA_HEADER = re.compile(r"^# hk frame anatomy pid=\d+ chip=(\w+)\(0x([0-9a-fA-F]+)\)"
                          r" ts_hz=(\d+) every=(\d+) ts=(\w+) ring_recs=(\d+)")

_HKFA_END = re.compile(r"^# end submits=(\d+) sampled=(\d+) unretired=(\d+)"
                       r" notes=(\d+) dropped=(\d+)")

_HKFA_SUBMIT = re.compile(r"^S s=(\d+) q=(\d+) pt=(\d+) cmds=(\d+) recs=(\d+) dropped=(\d+)"
                          r" cpu_ns=(-?\d+) result=(-?\d+)")

_HKFA_COMPUTE = re.compile(r"^C s=(\d+) cb=(\d+) i=(\d+) dispatches=(\d+) api=(\d+)"
                           r" flushes=(\d+) merged=(\d+) imm=(\d+) rq=(\d+)"
                           r"(?: m5_rq=\d+)? matrix=([01]) scratch=(\S)")

_HKFA_RENDER = re.compile(r"^R s=(\d+) cb=(\d+) i=(\d+) fb=(\d+)x(\d+)x(\d+) ms=(\d+)"
                          r" tile=(\d+)x(\d+) tib=(\d+)B draws=(\d+) api=(\d+)")

# fs= entries append :ss<sample-shading>, cs= entries append :n<threads>:w<groups>
# :x<indirect>, vs= entries stop after sp<spills+fills> — the tails are optional.
_HKFA_PROG = re.compile(r"\b(fs|vs|cs)=([0-9a-f]{8}):d(\d+):i(\d+):g(\d+):t(\d+):sp(\d+)"
                        r"(?::sc(\d+))?(?::ss(\d+))?(?::n(\d+):w(\d+):x(\d+))?")

_HKFA_PRE = re.compile(r"\bpre=(\d+):d(\d+)(?::t(\d+)|:indirect)")

_HKFA_TSNS = re.compile(r"\bts_ns=([\d,]+)")

_HKFA_US = re.compile(r"\b(dur_us|vtx_us|gap_us|frg_us|total_us)=([\d.]+)")

# Record fields the grammar documents but this handler does not model — they
# are listed verbatim under evidence.unknowns, never silently dropped.
_HKFA_UNMODELED = re.compile(
    r"\b(pass|flags|xcb|rp|rp_head|rp_tail|rp_next|rt\d+|z|zls|area|pet|cov|st|pt|"
    r"apibar|apibar_n|fs_other|vs_other|cs_other|pre_other|bar|prior|ts|scratch|"
    r"prims<)=")

def _hk_anatomy(text, path):
    """An HK_FRAME_ANATOMY log: Honeykrisp's sampled-submit profiler (the
    Borealis lane's capture). Compute records flag NAX (cooperative-matrix)
    streams and bind each program's instr/gpr/thread/spill counters to the
    dispatch that ran it; render records do the same per stage."""
    if " s=" not in text and "hk frame anatomy" not in text:
        return None
    src = _src(path)
    lines = text.splitlines()
    header = next((_HKFA_HEADER.match(ln) for ln in lines[:40]
                   if _HKFA_HEADER.match(ln)), None)
    submits, streams = [], []
    observations, unmodeled = [], set()
    end = None
    for ln in lines:
        if ln.startswith("#"):
            end = _HKFA_END.match(ln) or end
            continue
        if "=" in ln:
            unmodeled.update(_HKFA_UNMODELED.findall(ln))
        c0 = ln[:1]
        m = _HKFA_SUBMIT.match(ln) if c0 == "S" else None
        if m:
            submits.append({"s": int(m[1]), "cmds": int(m[4]), "recs": int(m[5]),
                            "dropped": int(m[6]), "cpu_ns": int(m[7]), "result": int(m[8])})
            continue
        m = _HKFA_COMPUTE.match(ln) if c0 == "C" else None
        if m:
            ts = _HKFA_TSNS.search(ln)
            us = {k: float(v) for k, v in _HKFA_US.findall(ln)}
            pre = _HKFA_PRE.findall(ln)
            # precompute programs are a real counter surface but unmodeled —
            # record their dispatch counts verbatim as observations.
            for prog, d, t in pre:
                observations.append(
                    {"what": "precompute dispatch",
                     "stream": f"s{m[1]}.{m[2]}.{m[3]}",
                     "values": [f"program {prog}: {d} dispatch(es)"
                                + (f", {t} threads" if t else ", indirect")]})
            streams.append({"kind": "C", "s": int(m[1]), "cb": int(m[2]), "i": int(m[3]),
                            "dispatches": int(m[4]), "api": int(m[5]), "flushes": int(m[6]),
                            "merged": int(m[7]), "matrix": m[10] == "1",
                            "dur_us": us.get("dur_us"),
                            "ts": [int(t) for t in ts[1].split(",")] if ts else [],
                            "progs": _HKFA_PROG.findall(ln)})
            continue
        m = _HKFA_RENDER.match(ln) if c0 == "R" else None
        if m:
            ts = _HKFA_TSNS.search(ln)
            us = {k: float(v) for k, v in _HKFA_US.findall(ln)}
            # render stamps are vtx start, vtx end, frag start, frag end
            t = [int(x) for x in ts[1].split(",")] if ts else []
            streams.append({"kind": "R", "s": int(m[1]), "cb": int(m[2]), "i": int(m[3]),
                            "fb": f"{m[4]}x{m[5]}x{m[6]}", "ms": int(m[7]),
                            "draws": int(m[11]), "api": int(m[12]),
                            "dur_us": us.get("total_us"), "us": us,
                            "ts": t,
                            "progs": _HKFA_PROG.findall(ln)})
    if not header and len(streams) + len(submits) < 2:
        return None
    # Timed spans go through the shared decode: per-track busy share and the
    # top stream names as attribution, in the usual (track, name, ts, dur) ns.
    # ts_ns stamps write 0 for "not written" — a stage with a missing stamp is
    # dropped from the range, never read as epoch 0.
    spans = []
    nax_ns = nax_timed = 0
    for st in streams:
        t = st["ts"]
        ranges = []
        if st["kind"] == "R" and len(t) == 4:
            ranges = [(a, b) for a, b in ((t[0], t[1]), (t[2], t[3]))
                      if a > 0 and b > a]
        elif st["kind"] == "C" and len(t) >= 2 and t[0] > 0 and t[1] > t[0]:
            ranges = [(t[0], t[1])]
        if not ranges:
            continue
        name = (f"{'compute' if st['kind'] == 'C' else 'render'} stream "
                f"s{st['s']}.{st['cb']}.{st['i']}")
        if st["kind"] == "C" and st["matrix"]:
            name += " [NAX]"
            nax_ns += t[1] - t[0]
            nax_timed += 1
        spans.append(("gpu", name, ranges[0][0], ranges[-1][1] - ranges[0][0]))
    out = _spans_record("honeykrisp", "frame-anatomy", src, spans)
    if header:
        out["meta"].update({"chip": header[1], "chip_id": f"0x{header[2]}",
                            "ts_hz": int(header[3]), "every": int(header[4]),
                            "ts_mode": header[5]})
    # Matrix use belongs to the stream. Its flag does not identify the program that used NAX.
    progs = {}
    for st in streams:
        for p in st["progs"]:
            kind, h, d, i, g, t, sp, sc, ss, n, w, x = p
            entry = progs.setdefault((kind, h), {"kind": kind, "hash": h, "instrs": int(i),
                                                 "gprs": int(g), "threads": int(t),
                                                 "spill": int(sp),
                                                 "scratch": int(sc) if sc != "" else None,
                                                 "ss": None, "n": None, "w": None,
                                                 "x": None,
                                                 "draws": 0, "streams": 0, "matrix": False})
            entry["draws"] += int(d)
            entry["streams"] += 1
            entry["matrix"] = entry["matrix"] or (st["kind"] == "C" and st["matrix"])
            # Per-occurrence launch fields aggregate across streams — the same
            # binary can be dispatched with different geometry each time.
            if ss != "":
                entry["ss"] = max(entry["ss"] or 0, int(ss))
            for key, val in (("n", n), ("w", w), ("x", x)):
                if val != "":
                    entry[key] = (entry[key] or 0) + int(val)
    hk_kernels = []
    for (kind, h), p in sorted(progs.items(), key=lambda kv: -kv[1]["instrs"]):
        nax = ", on a NAX stream" if p["matrix"] else ""
        extra = (f", {p['n']} thr x {p['w']} grp, indirect x{p['x']}" if p["n"] is not None
                 else (f", sample-shading x{p['ss']}" if p["ss"] else ""))
        scratch = (f"{p['scratch']} B scratch" if p["scratch"] is not None
                   else "scratch not reported")
        out["attribution"].append(_att(
            "gpu", f"{kind} program {h}", p["instrs"], "instrs", src,
            note=f"{p['gprs']} gprs, {p['threads']} threads, {p['spill']} spill-ops, "
                 f"{scratch}, {p['draws']} draws{nax}{extra}"))
        resources = vulkan_stats.shader_resources("agx", p, p["spill"]) if kind == "cs" else None
        hk_kernels.extend(kernel_counters.kernel(
            f"{kind} program {h}", src, ident=h, registers=p["gprs"], max_threads=p["threads"],
            spill_ops=p["spill"], scratch_bytes=p["scratch"], instructions=p["instrs"], resources=resources))
        if p["spill"]:
            out["flags"].append(f"{kind} program {h}: {p['spill']} spill-ops, "
                                f"{scratch} — register pressure spills to memory")
    if hk_kernels:
        out["kernels"] = hk_kernels
    matrix_streams = [s for s in streams if s["kind"] == "C" and s["matrix"]]
    nax_dispatches = sum(s["dispatches"] for s in matrix_streams)
    if matrix_streams:
        out["flags"].append(
            f"{len(matrix_streams)} compute stream(s) use the NAX matrix engine ({nax_dispatches} dispatches)")
    if nax_timed:
        out["attribution"].append(_counter(
            "gpu", "nax_stream_time_ns", "Time in NAX streams", nax_ns, "ns", src,
            note=f"Sum of {nax_timed} of {len(matrix_streams)} sampled matrix streams with both GPU timestamps"))
    for s in submits:
        if s["result"]:
            out["flags"].append(f"submit s={s['s']} finished result={s['result']}")
        if s["dropped"]:
            out["flags"].append(f"submit s={s['s']} dropped {s['dropped']} anatomy record(s)")
    if end and (end[3] != "0" or end[4] != "0" or end[5] != "0"):
        out["flags"].append(f"anatomy ring lost records: unretired={end[3]} notes={end[4]} dropped={end[5]}")
    n_c = sum(1 for s in streams if s["kind"] == "C")
    n_r = len(streams) - n_c
    spill_free = sum(1 for p in progs.values() if not p["spill"])
    total_us = sum(s["dur_us"] for s in streams if s["dur_us"] is not None)
    if n_c:
        out["attribution"].append(_counter(
            "gpu", "nax_stream_dispatches", "Dispatches in NAX streams", nax_dispatches, "dispatches", src,
            note="All dispatches on sampled matrix=1 streams, including any non-matrix work"))
        out["headroom"].append(_head(
            "NAX matrix stream share", round(100.0 * len(matrix_streams) / n_c, 1), 100.0, "%", src,
            prov="measured", note=f"{len(matrix_streams)} of {n_c} compute streams carry the "
                                  "matrix=1 flag (DRM_ASAHI_COMPUTE_USES_MATRIX)"))
    if progs:
        out["headroom"].append(_head(
            "spill-free program share", round(100.0 * spill_free / len(progs), 1), 100.0, "%", src,
            prov="modeled", note=f"{spill_free} of {len(progs)} unique programs show zero spill-ops"))
    out["meta"].update({"submits": len(submits), "streams": len(streams),
                        "compute_streams": n_c, "render_streams": n_r,
                        "matrix_streams": len(matrix_streams), "programs": len(progs),
                        "dispatches": sum(s["dispatches"] for s in streams if s["kind"] == "C"),
                        "stream_time_us": round(total_us, 1) if total_us else None,
                        "sampled": int(end[2]) if end else None,
                        "unretired": int(end[3]) if end else None})
    out["compile"] = [_comp("gpu", label, value, unit, src) for label, value, unit in (
        ("sampled submits", len(submits), "submits"),
        ("stream records", len(streams), "streams"),
        ("NAX (matrix) compute streams", len(matrix_streams), "streams"),
        ("unique programs", len(progs), "programs"),
        ("program spill ops", sum(p["spill"] for p in progs.values()), "ops"),
        ("largest program gpr count", max((p["gprs"] for p in progs.values()), default=0), "gprs"),
        ("total stream time", round(total_us, 1), "us")) if value or unit in ("streams", "submits")]
    # #14477: fields the grammar documents but this handler does not model
    # list verbatim under unknowns; vs programs emit no :sc tail, so their
    # scratch bytes are an explicit unknown, never a silent zero.
    unknowns = []
    if unmodeled:
        unknowns.append({"what": "unmodeled anatomy record fields",
                         "values": sorted(unmodeled)})
    no_scratch = sorted(h for (kind, h), p in progs.items() if p["scratch"] is None)
    if no_scratch:
        unknowns.append({"what": "program scratch bytes not emitted",
                         "values": no_scratch})
    if observations or unknowns:
        out["evidence"] = {"observations": observations, "unknowns": unknowns,
                           "limitations": [("vs= program tails carry no :sc "
                                            "scratch counter; sync/barrier and "
                                            "render-pass fields are named but "
                                            "not interpreted")]}
    return out

# --- Workbook #359 (DeeStiz/quench): metal compile-shape cliff alarms ---
# metal-xray's own diff-test calls a PSO maxThreadsPerThreadgroup drop the
# "register-spill occupancy cliff"; a threadgroup-SRAM growth that crosses one
# of the Apple7/8 fixed-partition residency tiers (8,192/10,922/16,384/32,768 B
# -> 4/3/2/1 TGs/core) is the TG cliff; an explicit spill counter growing (or
# appearing) is the spill alarm; and a shader that balloons is the code-size
# cliff. Quench banked the mirror-image win: one kernel went 217 KB code /
# 2,928 B spill -> 6.6 KB / 0 spill when its fix landed, and the cliff is how
# they caught it. Alarms are diff regressions with a named cause, so a CI gate
# trips on the shape, not just the milliseconds.

METAL_TOOL = "metal-xray"

SPILL_LABEL = "register spill"

CODE_SIZE_LABEL = "shader code size"

PSO_THREADS_LABEL = "PSO max threads/TG"

TG_LABELS = ("static threadgroup", "PSO static threadgroup")

METAL_SHAPE_LABELS = (*TG_LABELS, SPILL_LABEL, PSO_THREADS_LABEL, CODE_SIZE_LABEL)

TG_RESIDENCY_TIERS = ((8192.0, 4), (10922.0, 3), (16384.0, 2), (32768.0, 1))

CODE_SIZE_CLIFF_RATIO = 4.0     # after/before at which a growth is a cliff...

CODE_SIZE_CLIFF_FLOOR_BYTES = 32768.0  # ...and the growth it must exceed (a

# 2x on a 20 KB shader is an edit, not a cliff; 6.6 KB -> 217 KB is both)


def _metal_shape_row(row):
    return row.get("label") in METAL_SHAPE_LABELS and (
        row.get("tool_name") == METAL_TOOL
        or any(str(row.get(key) or "").startswith(METAL_TOOL + ":") for key in ("tool_kind", "tool"))
    )

def _tg_residency_tier(static_tg_bytes):
    """Threadgroups per core at this static TG size on the Apple7/8 fixed
    partitions (metal-xray's own 4/3/2/1 thresholds); None for invalid counts."""
    b = _metal_byte_count(static_tg_bytes)
    if b is None:
        return None
    for cap, tier in TG_RESIDENCY_TIERS:
        if b <= cap:
            return tier
    return 0  # above 32 KiB: no fixed-partition residency left at all

def _metal_alarm(kind, a, b, note, *, direction="regression"):
    """One alarm row, shaped like a diff delta row so tables can render it."""
    return {"alarm": kind, "direction": direction,
            "component": a.get("component"), "label": a.get("label"),
            "tool": a.get("tool"), "tool_name": a.get("tool_name") or METAL_TOOL,
            "tool_kind": a.get("tool_kind") or a.get("tool"),
            "kernel": a["kernel"], "unit": a.get("unit"), "before": (b or {}).get("value"),
            "after": a.get("value"),
            "delta": (None if not isinstance(a.get("value"), (int, float))
                      or not isinstance((b or {}).get("value"), (int, float))
                      else round(a["value"] - b["value"], 6)),
            "src_before": (b or {}).get("src"), "src_after": a.get("src"),
            "prov": a.get("prov") or (b or {}).get("prov"), "note": note}
