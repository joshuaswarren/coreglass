"""Metal and metal-xray receipt analyzers."""

import re

from coreglass.xray_common import _att, _dicts, _head, _share01, _src


# ---------------------------------------------------------------------------
# metal-xray
# ---------------------------------------------------------------------------

def _metal_analyze(d, path):
    src = _src(path)
    est = d.get("cost_estimate") or {}
    air = d.get("air_profile") or {}
    fe = air.get("field_evidence") or {}
    out = {"tool": "metal-xray", "kind": "analyze", "attribution": [], "headroom": [],
           "flags": [], "meta": {"chip": d.get("chip"),
                                 "kernel": est.get("function_name") or air.get("function_name"),
                                 "family": est.get("family"),
                                 "backend": d.get("backend")}}
    for f in est.get("bottleneck_flags") or []:
        out["flags"].append(str(f))
    regs = air.get("est_live_regs_32b")
    if regs:
        out["attribution"].append(_att(
            "gpu", "live registers (AIR proxy)", regs, "regs32", src,
            prov="modeled",
            note=fe.get("est_live_regs_32b") or
            "backward-liveness estimate, not allocated GPU registers"))
    if air.get("static_tg_bytes"):
        out["attribution"].append(_att("gpu", "static threadgroup", air["static_tg_bytes"],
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
    if air.get("pso_static_tg_bytes") is not None:
        out["attribution"].append(_att(
            "gpu", "PSO static threadgroup", air["pso_static_tg_bytes"], "B", src,
            prov="reflection", note=fe.get("pso_static_tg_bytes") or
            "driver-reported PSO threadgroup memory"))
    if air.get("pso_max_threads_per_tg") is not None:
        out["attribution"].append(_att(
            "gpu", "PSO max threads/TG", air["pso_max_threads_per_tg"], "threads", src,
            prov="reflection", note=fe.get("pso_max_threads_per_tg") or
            "reflection if supplied, not occupancy: TG-SRAM/register pressure "
            "lowers residency"))
    # Real metal-xray shape: bank_conflict_arrays is a list of TG-SRAM array
    # names ("name[dim]"), flagged by a static layout hypothesis, not measured
    # hardware conflicts.
    bca = air.get("bank_conflict_arrays")
    if bca:
        names = bca if isinstance(bca, list) else [bca]
        out["attribution"].append(_att("gpu", "bank-conflict arrays", len(names),
                                       "arrays", src, prov="modeled",
                                       note=(fe.get("bank_conflict_arrays") or
                                             "static layout hypothesis, not measured conflicts")
                                          + ("; " + ", ".join(str(n) for n in names)
                                             if names else "")))
        out["flags"].append("TG-SRAM bank conflicts suspected (static layout hypothesis) "
                            "— pad or reorder: " + ", ".join(str(n) for n in names))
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
    mix = [(label, air[key]) for key, label in loop_mix if isinstance(air.get(key), (int, float))
           and not isinstance(air.get(key), bool)]
    if mix:
        total_ops = sum(v for _, v in mix) or 1
        for label, n in mix:
            if n:
                out["attribution"].append(_att(
                    "gpu", label, n, "ops", src, share=round(n / total_ops, 4),
                    note=f"{round(100.0 * n / total_ops, 1)}% of counted loop ops; "
                         "rule: op class / loop op total"))
    # Synchronization and atomics: barriers inside vs outside the loop (a barrier in the
    # loop stalls every iteration), device-wide barriers, and atomic traffic by space.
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
    wcs = est.get("workload_costs") or []
    if wcs:
        total = sum(w.get("est_total_us") or 0 for w in wcs)
        if total > 0:
            for part in ("est_mem_us", "est_compute_us", "est_launch_us"):
                s = sum(w.get(part) or 0 for w in wcs)
                lane = {"est_mem_us": "mem", "est_compute_us": "compute",
                        "est_launch_us": "launch"}[part]
                out["attribution"].append(_att(
                    "gpu", f"{lane} regime", round(s, 1), "us", src,
                    prov="modeled", share=round(s / total, 3),
                    note="sum over modeled workloads; rule: cost_model regime split"))
    out["meta"]["primary_bottleneck"] = est.get("primary_bottleneck")
    out["meta"]["geomean_est_us"] = est.get("geomean_est_us")
    out["meta"]["worst_workload_est_us"] = est.get("worst_workload_est_us")
    # Compile provenance travels with the receipt: which backend derived the AIR, the
    # Metal standard it targeted, and whether the kernel ranked at all. A source-text
    # fallback (`evidence_kind: source_fallback`) is hints, not compiler evidence.
    out["meta"]["evidence_kind"] = d.get("backend") or air.get("evidence_kind")
    out["meta"]["metal_std"] = air.get("metal_std")
    prov = air.get("compile_provenance") if isinstance(air.get("compile_provenance"), dict) else {}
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
    unknown_fields = sorted(k for k, v in (air.get("field_evidence") or {}).items()
                            if isinstance(v, str) and v.startswith(("unavailable", "unmeasured")))
    if unknown_fields:
        out["evidence"] = {"unknowns": [{"what": "AIR profile fields unavailable",
                                         "kernel": air.get("function_name"),
                                         "values": unknown_fields}],
                           "limitations": [f"derived by: {air['field_evidence'][f]}"
                                           for f in unknown_fields[:8]]}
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
    if isinstance(total_s, (int, float)) and total_s > 0:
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
    for k in _dicts(d.get("kernels"))[:12]:
        ms = k.get("gpu_ms")
        if not isinstance(ms, (int, float)) or isinstance(ms, bool):
            continue
        emitted += 1
        name = str(k.get("name") or "?")
        pct = k.get("share_pct")
        share = _share01(pct / 100.0) if isinstance(pct, (int, float)) and not isinstance(pct, bool) else None
        bits = [f"{k.get('calls')} calls"]
        if isinstance(k.get("avg_us"), (int, float)):
            bits.append(f"avg {k['avg_us']} us")
        tgs = k.get("avg_tgs_per_call")
        if isinstance(tgs, (int, float)) and not isinstance(tgs, bool):
            bits.append(f"{tgs} TGs/call")
        tg = k.get("static_tg_bytes")
        if isinstance(tg, (int, float)) and not isinstance(tg, bool) and tg:
            bits.append(f"{tg} B static TG ({k.get('tg_occupancy_tier') or '?'})")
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
    # every row is reference-gated; only the display rows above carry the 12-row cap
    for k in _dicts(d.get("kernels")):
        out["flags"].extend(metal_reference_gate(k))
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
        share = _share01(pct / 100.0) if isinstance(pct, (int, float)) else None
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
            share = _share01(pct / 100.0) if isinstance(pct, (int, float)) else None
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
    for i, k in enumerate(kernels):
        name, secs = k.get("name"), k.get("seconds")
        if name and isinstance(secs, (int, float)):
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
