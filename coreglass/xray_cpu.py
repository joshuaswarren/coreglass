"""CPU and cpu-xray receipt analyzers."""

from coreglass.xray_common import _att, _dicts, _head, _share01, _src


# ---------------------------------------------------------------------------
# cpu-xray
# ---------------------------------------------------------------------------

def _cpu_xray(d, path):
    """cpu-xray live receipt (`{"host", "memory_probe", "static_discovery"}`): the host's measured
    memory hierarchy, the pointer-chase ladder behind the MLP figure, and the statically ranked
    hotspots with their Amdahl ceilings.

    Two provenance traps live in this receipt. `static_discovery` is usually a *source scan*
    (`mode: static_scan`, `weight_unit: static_score`), so its `exclusive_pct` is a heuristic
    score share, not a measured CPU-work share — the producer says so in its own warnings and
    sets every Amdahl field to None. Ranking those rows as sampled percentages, or printing an
    occupancy ceiling the file does not contain, invents evidence; both are handled here."""
    src = _src(path)
    host = d.get("host") if isinstance(d.get("host"), dict) else {}
    out = {"tool": "cpu-xray", "kind": "live-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {"host": host.get("brand")}}
    # Host topology the receipt measured: cores, memory, caches, PMU availability and the
    # load the probe ran under. `quiet_for_timing` is the producer's own verdict.
    for key, label, unit in (("p_cores", "P-cores", "cores"), ("e_cores", "E-cores", "cores"),
                             ("affinity_cpus", "allowed CPUs", "cpus"),
                             ("mem_bytes", "host memory", "B"),
                             ("l3_bytes", "L3", "B"), ("p_l2_bytes", "P-core L2", "B"),
                             ("cacheline_bytes", "cache line", "B")):
        v = host.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v:
            out["attribution"].append(_att("host", label, v, unit, src,
                                           note=f"host-info: {host.get('os') or '?'}"))
    for key, label in (("pmu_counters_available", "PMU hardware counters"),
                       ("task_clock_available", "task-clock accounting")):
        if host.get(key) is not None:
            out["meta"][key] = bool(host[key])
            if host[key] is False:
                out["flags"].append(f"{label} unavailable on this host — cycle/IPC numbers "
                                    "from a probe here are wall-clock estimates, not PMU counts")
    if host.get("quiet_for_timing") is False:
        out["flags"].append(f"host was not quiet for timing (load1 {host.get('loadavg_1m')}); "
                            "wall-clock comparisons on this receipt are contended")
    if host.get("counter_source"):
        out["meta"]["counter_source"] = host["counter_source"]
    probe = d.get("memory_probe") or {}
    gbs = probe.get("stream_read_gbs")
    if gbs:
        out["headroom"].append(_head("stream read bandwidth", gbs, None, "GB/s", src,
                                     note="no DRAM ceiling in the receipt; compare to the "
                                          "chip's spec by hand"))
        mlp = probe.get("mlp_probe") or {}
        if mlp.get("mlp8_speedup"):
            detail = [f"{mlp['size_kb']} KiB" if mlp.get("size_kb") else None,
                      (f"{mlp['serial_ns_per_load']} -> {mlp['mlp8_effective_ns_per_load']} ns/load"
                       if mlp.get("serial_ns_per_load") is not None
                       and mlp.get("mlp8_effective_ns_per_load") is not None else None)]
            out["attribution"].append(_att(
                "cpu", "MLP-8 speedup", mlp["mlp8_speedup"], "x", src,
                note="parallel-chain MSHR probe"
                     + (f" at {detail[0]}" if detail[0] else "")
                     + (f": {detail[1]}" if detail[1] else "")))
        # The pointer-chase ladder is the measurement behind the MLP figure: one
        # ns/load per tier, with the producer's own cliff annotation where a tier
        # steps up >1.75x. Without it the receipt carries a speedup and no curve.
        ladder = _dicts(probe.get("ladder"))
        peak_kb = None
        for r in ladder:
            ns = r.get("ns_per_load")
            if not isinstance(ns, (int, float)) or isinstance(ns, bool):
                continue
            bits = []
            if r.get("cycles_per_load") is not None:
                bits.append(f"{r['cycles_per_load']} cyc/load")
            if r.get("latency_cliff_ratio"):
                bits.append(f"cliff x{r['latency_cliff_ratio']}")
            if r.get("pmu_ok") is False:
                bits.append("no PMU: ns from the wall clock")
            out["attribution"].append(_att(
                "cpu", f"latency at {r.get('size_kb')} KiB", ns, "ns/load", src,
                note="; ".join(bits) or None))
            if isinstance(r.get("size_kb"), (int, float)) and (
                    peak_kb is None or ns >= peak_kb[1]):
                peak_kb = (r["size_kb"], ns)
        if peak_kb:
            out["meta"]["latency_peak_tier_kb"] = peak_kb[0]
    if probe.get("ok") is False:
        # a failed probe carries no stream_read_gbs, so this must not sit inside that branch
        out["flags"].append(f"memory probe failed ({probe.get('error_kind') or '?'}): "
                            f"{str(probe.get('error') or 'no error text')[:160]}")
    disc = d.get("static_discovery") if isinstance(d.get("static_discovery"), dict) else {}
    # `weight_unit` names what `exclusive_pct` is a share *of*. `static_score` is a
    # heuristic source scan: real ranking signal, but not measured CPU work.
    weight_unit = disc.get("weight_unit")
    mode = str(disc.get("mode") or "")
    modeled = weight_unit in ("static_score", "static_weight") or mode.startswith(
        ("static_scan", "static_entry"))
    for h in _dicts(disc.get("hotspots"))[:8]:
        pct = h.get("exclusive_pct")
        if not isinstance(pct, (int, float)) or isinstance(pct, bool):
            continue
        ceiling = h.get("amdahl_max_ceiling")
        note = h.get("source_location") or None
        if isinstance(ceiling, (int, float)) and not isinstance(ceiling, bool):
            note = f"{note}; Amdahl ceiling {ceiling}" if note else f"Amdahl ceiling {ceiling}"
        if modeled:
            note = (f"{weight_unit or 'static'} score share, not measured CPU work"
                    + (f"; {note}" if note else ""))
        out["attribution"].append(_att(
            "cpu", h.get("bare_name") or h.get("symbol") or "?", pct, "%", src,
            prov="modeled" if modeled else "measured",
            share=None if modeled else _share01(pct / 100.0), note=note))
        if isinstance(ceiling, (int, float)) and not isinstance(ceiling, bool) and ceiling > 1:
            # amdahl_max_ceiling is a whole-program speedup multiplier S=1/(1-p).
            # Emit it as speedup headroom: 1.0x today vs Sx if the function vanished.
            out["headroom"].append(_head(
                f"Amdahl ceiling {h.get('bare_name') or h.get('symbol')}",
                1.0, ceiling, "x program", src, prov="modeled",
                note=f"exclusive share {pct}%; cap if this function got infinitely fast"))
    for w in disc.get("warnings") or []:
        out["flags"].append(str(w))
    for key, label in (("static_weight", "static_weight"), ("mode", "mode"),
                       ("weight_unit", "weight_unit"), ("total_weight", "total_weight")):
        if disc.get(key) is not None:
            out["meta"][label] = disc[key]
    if modeled and not disc.get("warnings"):
        out["flags"].append("static discovery is a source scan; its shares rank candidate "
                            "functions, they are not measured CPU work")
    # Live receipts the producer writes next to the probe (its walkthrough emits
    # `live_compress_hc9` / `live_decode_l9`): their exec counters are real measurements
    # and the parser used to drop them whole.
    for key, rep in d.items():
        if not (str(key).startswith("live_") and isinstance(rep, dict)):
            continue
        tag = str(key)[len("live_"):]
        ec = rep.get("exec_counters") if isinstance(rep.get("exec_counters"), dict) else {}
        for ckey, label, unit2 in (("wall_ms", "wall", "ms"), ("cycles", "cycles", "cycles"),
                                   ("instructions", "instructions", "insns"),
                                   ("ipc", "IPC", "insns/cycle"), ("energy_mj", "energy", "mJ"),
                                   ("peak_rss_mb", "peak RSS", "MB")):
            v = ec.get(ckey)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v:
                out["attribution"].append(_att("cpu", f"{tag} {label}", v, unit2, src,
                                               note=f"exec counters over {ec.get('label') or '?'}"))
        if ec.get("pmu_ok") is False:
            out["flags"].append(f"{tag}: PMU counters unavailable in this run — wall time only")
        for h in _dicts(rep.get("hotspots"))[:4]:
            pct = h.get("exclusive_pct")
            if isinstance(pct, (int, float)) and not isinstance(pct, bool):
                out["attribution"].append(_att(
                    "cpu", f"{tag} {h.get('bare_name') or h.get('symbol') or '?'}", pct, "%", src,
                    share=_share01(pct / 100.0),
                    note=f"{h.get('source_location') or '?'}; live sampled share"))
        for w in rep.get("warnings") or []:
            out["flags"].append(f"{tag}: {w}")
    return out
