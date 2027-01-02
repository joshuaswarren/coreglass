"""CPU receipt analyzers for `coreglass xray`: cpu-xray text, pprof, engine stats, perf stat
text/csv/json, ring timelines and onedisp receipts.

Split out of ``xray.py`` (G14 modular vendor analyzers); ``coreglass.xray`` re-exports the
entry points."""

import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from coreglass.xray_common import (
    _att,
    _component,
    _counter,
    _diagnose_empty,
    _dicts,
    _finite,
    _fnum,
    _head,
    _positive,
    _share01,
    _src,
    _track_row,
    _union,
)

# ---------------------------------------------------------------------------
# cpu-xray
# ---------------------------------------------------------------------------

def _cpu_number(v):
    """A nonzero count or time. A bool is no number."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(v)


def _cpu_facts(d):
    """Parse step: each section of the receipt as the type that the next steps read."""
    def section(value):
        return value if isinstance(value, dict) else {}

    probe, disc = section(d.get("memory_probe")), section(d.get("static_discovery"))
    # `weight_unit` names what `exclusive_pct` is a share *of*. `static_score` is a
    # heuristic source scan: real ranking signal, but not measured CPU work.
    weight_unit = disc.get("weight_unit")
    return {"host": section(d.get("host")), "raw_probe": d.get("memory_probe"), "probe": probe,
            "gbs": _positive(probe.get("stream_read_gbs")), "disc": disc, "weight_unit": weight_unit,
            "modeled": weight_unit in ("static_score", "static_weight") or str(disc.get("mode") or "").startswith(
                ("static_scan", "static_entry")),
            # Live receipts the producer writes next to the probe (its walkthrough emits
            # `live_compress_hc9` / `live_decode_l9`): their exec counters are real measurements
            # and the parser used to drop them whole.
            "live": [(str(key)[len("live_"):], rep, section(rep.get("exec_counters")))
                     for key, rep in d.items() if str(key).startswith("live_") and isinstance(rep, dict)]}


def _cpu_host_rows(host, src):
    """Measure step: the host topology, its cores, memory and caches."""
    return [_att("host", label, host[key], unit, src, note=f"host-info: {host.get('os') or '?'}")
            for key, label, unit in (("p_cores", "P-cores", "cores"), ("e_cores", "E-cores", "cores"),
                                     ("affinity_cpus", "allowed CPUs", "cpus"),
                                     ("mem_bytes", "host memory", "B"),
                                     ("l3_bytes", "L3", "B"), ("p_l2_bytes", "P-core L2", "B"),
                                     ("cacheline_bytes", "cache line", "B"))
            if _cpu_number(host.get(key))]


def _cpu_mlp_rows(probe, src):
    """Measure step: the speedup of eight parallel pointer chains over one."""
    mlp = probe.get("mlp_probe") or {}
    if not mlp.get("mlp8_speedup"):
        return []
    size = f" at {mlp['size_kb']} KiB" if mlp.get("size_kb") else ""
    serial, parallel = mlp.get("serial_ns_per_load"), mlp.get("mlp8_effective_ns_per_load")
    latency = f": {serial} -> {parallel} ns/load" if serial is not None and parallel is not None else ""
    return [_att("cpu", "MLP-8 speedup", mlp["mlp8_speedup"], "x", src,
                 note=f"parallel-chain MSHR probe{size}{latency}")]


def _cpu_ladder_rows(probe, src):
    """Measure step: (latency row per tier, size in KiB of the slowest tier or None).

    The pointer-chase ladder is the measurement behind the MLP figure: one
    ns/load per tier, with the producer's own cliff annotation where a tier
    steps up >1.75x. Without it the receipt carries a speedup and no curve."""
    rows, peak = [], None
    for r in _dicts(probe.get("ladder")):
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
        rows.append(_att("cpu", f"latency at {r.get('size_kb')} KiB", ns, "ns/load", src,
                         note="; ".join(bits) or None))
        if isinstance(r.get("size_kb"), (int, float)) and (peak is None or ns >= peak[1]):
            peak = (r["size_kb"], ns)
    return rows, peak[0] if peak else None


def _cpu_hotspot_rows(facts, src):
    """Measure step: (attribution, Amdahl headroom) of the eight top functions of the discovery."""
    rows, headroom = [], []
    modeled = facts["modeled"]
    for h in _dicts(facts["disc"].get("hotspots"))[:8]:
        pct = h.get("exclusive_pct")
        if not _finite(pct):
            continue
        ceiling = h.get("amdahl_max_ceiling")
        has_ceiling = isinstance(ceiling, (int, float)) and not isinstance(ceiling, bool)
        note = h.get("source_location") or None
        if has_ceiling:
            note = f"{note}; Amdahl ceiling {ceiling}" if note else f"Amdahl ceiling {ceiling}"
        if modeled:
            note = (f"{facts['weight_unit'] or 'static'} score share, not measured CPU work"
                    + (f"; {note}" if note else ""))
        rows.append(_att(
            "cpu", h.get("bare_name") or h.get("symbol") or "?", pct, "%", src,
            prov="modeled" if modeled else "measured",
            share=None if modeled else _share01(pct / 100.0), note=note))
        if has_ceiling and ceiling > 1:
            # amdahl_max_ceiling is a whole-program speedup multiplier S=1/(1-p).
            # Emit it as speedup headroom: 1.0x today vs Sx if the function vanished.
            headroom.append(_head(
                f"Amdahl ceiling {h.get('bare_name') or h.get('symbol')}",
                1.0, ceiling, "x program", src, prov="modeled",
                note=f"exclusive share {pct}%; cap if this function got infinitely fast"))
    return rows, headroom


def _cpu_live_rows(live, src):
    """Measure step: the exec counters and sampled hotspots of each live run."""
    rows = []
    for tag, rep, ec in live:
        rows += [_att("cpu", f"{tag} {label}", ec[key], unit, src,
                      note=f"exec counters over {ec.get('label') or '?'}")
                 for key, label, unit in (("wall_ms", "wall", "ms"), ("cycles", "cycles", "cycles"),
                                          ("instructions", "instructions", "insns"),
                                          ("ipc", "IPC", "insns/cycle"), ("energy_mj", "energy", "mJ"),
                                          ("peak_rss_mb", "peak RSS", "MB"))
                 if _cpu_number(ec.get(key))]
        rows += [_att("cpu", f"{tag} {h.get('bare_name') or h.get('symbol') or '?'}", h["exclusive_pct"], "%", src,
                      share=_share01(h["exclusive_pct"] / 100.0),
                      note=f"{h.get('source_location') or '?'}; live sampled share")
                 for h in _dicts(rep.get("hotspots"))[:4] if _finite(h.get("exclusive_pct"))]
    return rows


_CPU_PMU = (("pmu_counters_available", "PMU hardware counters"),
            ("task_clock_available", "task-clock accounting"))


def _cpu_meta(facts, peak_kb):
    host, disc = facts["host"], facts["disc"]
    meta = {"host": host.get("brand")}
    meta.update((key, bool(host[key])) for key, _ in _CPU_PMU if host.get(key) is not None)
    if host.get("counter_source"):
        meta["counter_source"] = host["counter_source"]
    if peak_kb is not None:
        meta["latency_peak_tier_kb"] = peak_kb
    meta.update((key, disc[key]) for key in ("static_weight", "mode", "weight_unit", "total_weight")
                if disc.get(key) is not None)
    return meta


def _cpu_flags(facts):
    """Verdict step: what makes the numbers of this receipt weaker than they look."""
    host, raw_probe, probe, disc = facts["host"], facts["raw_probe"], facts["probe"], facts["disc"]
    flags = [f"{label} unavailable on this host — cycle/IPC numbers "
             "from a probe here are wall-clock estimates, not PMU counts"
             for key, label in _CPU_PMU if host.get(key) is False]
    # `quiet_for_timing` is the producer's own verdict on the load the probe ran under.
    if host.get("quiet_for_timing") is False:
        flags.append(f"host was not quiet for timing (load1 {host.get('loadavg_1m')}); "
                     "wall-clock comparisons on this receipt are contended")
    if raw_probe is not None and not isinstance(raw_probe, dict):
        flags.append(f"memory probe {raw_probe!r} is not an object; the probe is not reported")
    if probe.get("stream_read_gbs") is not None and facts["gbs"] is None:
        flags.append(f"memory probe stream_read_gbs {probe['stream_read_gbs']!r} is not a bandwidth above 0; "
                     "the probe is not reported")
    if probe.get("ok") is False:
        # a failed probe carries no stream_read_gbs, so this does not depend on the bandwidth
        flags.append(f"memory probe failed ({probe.get('error_kind') or '?'}): "
                     f"{str(probe.get('error') or 'no error text')[:160]}")
    warnings = disc.get("warnings") or []
    flags += [str(w) for w in warnings]
    if facts["modeled"] and not warnings:
        flags.append("static discovery is a source scan; its shares rank candidate "
                     "functions, they are not measured CPU work")
    for tag, rep, ec in facts["live"]:
        if ec.get("pmu_ok") is False:
            flags.append(f"{tag}: PMU counters unavailable in this run — wall time only")
        flags += [f"{tag}: {w}" for w in rep.get("warnings") or []]
    return flags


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
    facts = _cpu_facts(d)
    rows, headroom, peak_kb = _cpu_host_rows(facts["host"], src), [], None
    if facts["gbs"]:
        headroom.append(_head("stream read bandwidth", facts["gbs"], None, "GB/s", src,
                              note="no DRAM ceiling in the receipt; compare to the "
                                   "chip's spec by hand"))
        ladder, peak_kb = _cpu_ladder_rows(facts["probe"], src)
        rows += _cpu_mlp_rows(facts["probe"], src) + ladder
    hotspots, ceilings = _cpu_hotspot_rows(facts, src)
    out = {"tool": "cpu-xray", "kind": "live-receipt",
           "attribution": rows + hotspots + _cpu_live_rows(facts["live"], src),
           "headroom": headroom + ceilings, "flags": _cpu_flags(facts), "meta": _cpu_meta(facts, peak_kb)}
    _diagnose_empty(out, "no usable cpu-xray rows", ["host", "memory_probe", "static_discovery"])
    return out

# ---------------------------------------------------------------------------
# cpu-xray CLI text (`pprof` markdown report)
# ---------------------------------------------------------------------------

# cpu_xray.pprof.render_pprof: "# pprof: `src`" header, a sample-count line,
# then "| # | Function | Attributed % | Flat % | Cumulative % | Hot line |".
_PPROF_ROW = re.compile(
    r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
    r"\s*([0-9.]+)\s*\|\s*`([^`]*)`\s*\|")

def _cpuxray_pprof_text(text, path):
    """cpu-xray `pprof` markdown output: per-function attributed/flat/cumulative
    sample-percent table (discovery evidence, sampled)."""
    if "|" not in text:
        return None
    src = _src(path)
    rows = []
    for line in text.splitlines():
        if "|" not in line:
            continue
        m = _PPROF_ROW.match(line.strip())
        if not m:
            continue
        rows.append({"function": m.group(2), "attributed_pct": _fnum(m.group(3)),
                     "flat_pct": _fnum(m.group(4)), "cumulative_pct": _fnum(m.group(5)),
                     "where": m.group(6)})
    if not rows:
        return None
    out = {"tool": "cpu-xray", "kind": "pprof-text", "attribution": [], "headroom": [],
           "flags": ["sampled profile — discovery evidence only; confirm with abba"],
           "meta": {"functions": len(rows)}, "timeline": [], "compile": []}
    for r in rows[:16]:
        # flat% in the report is already the real share of all samples; do not
        # renormalize over the listed subset.
        out["attribution"].append(_att(
            "cpu", r["function"], r["flat_pct"], "%", src,
            share=_share01(r["flat_pct"] / 100.0) if r["flat_pct"] is not None else None,
            note=(f"{r['where']}; attributed {r['attributed_pct']}%, "
                  f"cumulative {r['cumulative_pct']}%") if r["where"] else
                 f"attributed {r['attributed_pct']}%, cumulative {r['cumulative_pct']}%"))
    return out

# ---------------------------------------------------------------------------
# Driver engine counters (producer contract: agx_stats / ane_stats sysfs dumps)
# ---------------------------------------------------------------------------

_KV_INT = re.compile(r"^([A-Za-z_][A-Za-z0-9_.-]*)\s+(-?\d+)\s*$")

# GPU+ANE overlap counters (docs/DESIGN.md "Producer contract"): the
# coordinating engine reports the overlap share and the host's fence-stall
# total; the ANE reports its transient bank budget and compiled prefix-block
# granularity.
_STATS_KEYS = ({"busy_ns", "jobs", "pstate", "power_mw",
                "gpu_busy_ns", "gpu_total_ns", "submit_count", "kick_count",
                "gpu_ane_overlap_pct", "host_fence_stall_ms",
                "transient_ane_bank_mib", "prefix_block_granularity",
                "dvfs_level", "boost_held"}
               | {f"util{i}" for i in range(1, 5)})

def _engine_stats(text, path):
    """Driver engine-counter dump: an `agx_stats` or `ane_stats` sysfs file, one
    `key value` integer pair per line. Keys `busy_ns`, `jobs`, `pstate`, `power_mw`
    and `util1..4` are the producer contract in docs/DESIGN.md; `gpu_busy_ns`,
    `gpu_total_ns`, `submit_count` and `kick_count` are the hawkeye probe's
    vocabulary and parse alongside them. omarchy-ane adds the gauges `dvfs_level`
    and `boost_held`. All are measured; a single dump carries
    no rate — `--diff` two dumps gives the raw since-boot deltas, and a busy
    fraction additionally needs the wall time between captures."""
    counters, kv_lines, other = {}, 0, 0
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = _KV_INT.match(ln) if ln[-1].isdigit() else None
        if m:
            counters[m.group(1)] = int(m.group(2))
            kv_lines += 1
        else:
            other += 1
    if kv_lines < 3 or not (set(counters) & _STATS_KEYS) or other > kv_lines:
        return None
    src = _src(path)
    gpu_hints = {"pstate", "power_mw", "gpu_busy_ns", "gpu_total_ns",
                 "submit_count", "kick_count"} | {f"util{i}" for i in range(1, 5)}
    ane_hints = {"transient_ane_bank_mib", "prefix_block_granularity", "dvfs_level", "boost_held"}
    if "ane_stats" in path.name:
        engine = "ane"
    elif "agx_stats" in path.name or set(counters) & gpu_hints:
        engine = "gpu"
    elif set(counters) & ane_hints:
        engine = "ane"
    else:
        engine = None  # busy_ns/jobs alone do not say which engine wrote them
    comp = engine or "host"
    kind = {"gpu": "agx-counters", "ane": "ane-counters"}.get(engine, "engine-counters")
    out = {"tool": "driver-stats", "kind": kind, "attribution": [], "headroom": [],
           "flags": [], "meta": {"engine": engine or "unknown", "counters": counters,
                                 "keys": len(counters)},
           "timeline": []}
    if engine is None:
        out["flags"].append("the shared counter keys name no engine: save the dump under "
                            "agx_stats or ane_stats so it lands on the right row")
    busy_ns, jobs = counters.get("busy_ns"), counters.get("jobs")
    if isinstance(busy_ns, int) and _finite(busy_ns):
        out["attribution"].append(_att(comp, "cumulative engine busy", round(busy_ns / 1e6, 3),
                                       "ms", src, note="counter since boot", monotonic=True))
    if isinstance(jobs, int):
        out["attribution"].append(_att(comp, "completed jobs", jobs, "jobs", src,
                                       note="counter since boot", monotonic=True))
    if busy_ns is not None or jobs is not None:
        out["flags"].append("single snapshot: a busy fraction needs a second dump and the "
                            "wall time between captures — `coreglass xray --diff` two captures "
                            "gives the raw since-boot deltas (e.g. delta ms and delta jobs), "
                            "not a fraction or a rate")
    gbusy, gtotal = counters.get("gpu_busy_ns"), counters.get("gpu_total_ns")
    if isinstance(gbusy, int) and _finite(gbusy):
        out["attribution"].append(_att(comp, "GPU busy in the sampled window",
                                       round(gbusy / 1e6, 3), "ms", src))
    if isinstance(gbusy, int) and _finite(gbusy) and isinstance(gtotal, int) and _finite(gtotal) and gtotal > 0:
        out["headroom"].append(_head("GPU busy fraction of the sampled window",
                                     round(100.0 * gbusy / gtotal, 1) if _finite(100.0 * gbusy / gtotal) else None,
                                     100.0, "%", src,
                                     prov="modeled", note="gpu_busy_ns / gpu_total_ns"))
    if isinstance(gtotal, int) and _finite(gtotal):
        out["attribution"].append(_att(comp, "sampled window", round(gtotal / 1e6, 3), "ms", src))
    for key, label, unit, mono in (("submit_count", "submissions", "submissions", True),
                                   ("kick_count", "kicks", "kicks", True),
                                   ("pstate", "performance state", "pstate", False),
                                   ("power_mw", "firmware average power", "mW", False)):
        v = counters.get(key)
        if isinstance(v, int):
            out["attribution"].append(_att(comp, label, v, unit, src, monotonic=mono))
    for i in range(1, 5):
        v = counters.get(f"util{i}")
        if isinstance(v, int):
            out["attribution"].append(_att(comp, f"firmware util{i}", v, "raw", src,
                                           note="unscaled firmware Utilization field"))
    overlap = counters.get("gpu_ane_overlap_pct")
    if isinstance(overlap, int):
        out["attribution"].append(_att(
            comp, "GPU/ANE busy overlap in the sampled window", overlap, "%", src,
            note="share of the window where both engines executed work; "
                 "a low share is the pipeline-bubble signal"))
        if 0 <= overlap <= 100:
            out["headroom"].append(_head(
                "GPU/ANE overlap of the sampled window", overlap, 100.0, "%", src,
                note="headroom_pct is the serial share: window where only one engine ran"))
        else:
            out["flags"].append(f"gpu_ane_overlap_pct {overlap} is outside 0-100")
    stall = counters.get("host_fence_stall_ms")
    if isinstance(stall, int):
        out["attribution"].append(_att(
            comp, "host blocked on engine fences", stall, "ms", src,
            note="counter since boot", monotonic=True))
    bank = counters.get("transient_ane_bank_mib")
    if isinstance(bank, int):
        out["attribution"].append(_att(
            comp, "transient ANE bank workspace", bank, "MiB", src,
            note="SRAM bank MiB held for transient intermediates"))
    gran = counters.get("prefix_block_granularity")
    if isinstance(gran, int):
        out["attribution"].append(_att(
            comp, "KV prefix block granularity", gran, "raw", src,
            note="prefix-cache block granularity the engine pipeline was built for "
                 "(driver-defined units)"))
    level = counters.get("dvfs_level")
    if isinstance(level, int) and level >= 0:
        out["attribution"].append(_att(
            comp, "clock level held", level, "level", src,
            note="the level the driver asked for when the file was read, not a measured clock; "
                 "ane_timeline has the level of each job"))
    elif level == -1:
        # The driver drops the level at every runtime suspend, so an idle ANE reads -1 after a run at level 5.
        out["flags"].append("dvfs_level -1: the driver held no clock level when the file was read, which is "
                            "also what an idle ANE reads; ane_timeline has the level of each job")
    elif isinstance(level, int):
        out["flags"].append(f"dvfs_level {level} is not a clock level")
    boost = counters.get("boost_held")
    if boost in (0, 1):
        out["attribution"].append(_att(
            comp, "CPU-cluster boost held", boost, "flag", src,
            note="1 = held when the file was read"))
    elif isinstance(boost, int):
        out["flags"].append(f"boost_held {boost} is not 0 or 1")
    return out

# ---------------------------------------------------------------------------
# perf stat (Linux CPU PMU counters): default text, -x CSV, -j JSON
# ---------------------------------------------------------------------------

# Hybrid core PMUs: drivers/perf/apple_m1_cpu_pmu.c (M1 icestorm/firestorm, M2 blizzard/avalanche)
# and Intel hybrid (tools/perf/Documentation/intel-hybrid.txt).
_PERF_CLUSTER = {"apple_icestorm_pmu": "E-cores", "apple_blizzard_pmu": "E-cores", "cpu_atom": "E-cores",
                 "apple_firestorm_pmu": "P-cores", "apple_avalanche_pmu": "P-cores", "cpu_core": "P-cores"}

_PERF_BAD = r"<not (?:counted|supported)>"

_PERF_TEXT = re.compile(rf"^\s*({_PERF_BAD}|\d[\d,.]*)\s+(?:(msec)\s+)?(\S+)(.*)$")

_PERF_CSV = re.compile(rf"^({_PERF_BAD}|\d[\d.]*)([,;|\t])")

_PERF_ELAPSED = re.compile(r"([\d.]+)(?:\s+\+-\s+[\d.]+)?\s+seconds time elapsed")

_PERF_CSV_FIRST = re.compile(r"^[\d<]", re.M)

# Arm C1-SME2 PMU. Issue queues may stall in the same cycle, so their counts are never added.
_SME_EVENTS = {
    "sme_inst_spec": ("SME speculative operations", "ops"),
    "cme_cycles": ("SME2 unit cycles", "cycles"),
    "cme_inst_retired": ("SME2 instructions retired", "instrs"),
    "cme_op_retired": ("SME2 micro-ops retired", "ops"),
    "cme_op_mmdp_issue": ("SME2 matrix multiply operations issued", "ops"),
    "cme_stall": ("SME2 stalls", "cycles"),
    "cme_stall_frontend": ("SME2 frontend stalls", "cycles"),
    "cme_stall_backend": ("SME2 backend stalls", "cycles"),
    **{f"cme_dispatch_stall_iq_{queue}": (f"SME2 dispatch stalls, {queue.upper()} queue full", "cycles")
       for queue in ("dp0", "dp1", "ld")},
}

_CME_LOAD = {
    "cme_cycles_per_load": ("SME2 unit cycles per load", "cycles/load"),
    **{f"cme_l1d_refill_{key}_per_load": (f"SME2 L1D refills per load, {label}", "refills/load")
       for key, label in (("inner", "inner"), ("outer", "outer"), ("rd", "read"), ("wr", "write"),
                          ("hwprf", "hardware prefetch"))},
}

def _cme_samples(table):
    """Best-of rows have a latency but no corresponding PMU sample."""
    samples = defaultdict(list)
    dropped = 0
    for row in table:
        mode = row.get("mode") or ""
        if not mode.startswith("cme-") or mode.endswith("-best"):
            continue
        if _fnum(row["perf_cov"]) != 1 or not _positive(_fnum(row["loads"])):
            dropped += 1
            continue
        scope = f"{row['mem']} {mode} {row['size_bytes']} B"
        for key in _CME_LOAD:
            value = _fnum(row.get(key))
            if value is not None and value >= 0:
                samples[scope, key].append(value)
    return samples, dropped

def _cme_latency(text, path):
    table = csv.DictReader(line for line in text.splitlines() if line and not line.startswith("#"))
    if not {"mem", "size_bytes", "mode", "loads", "cme_cycles_per_load", "perf_cov"} <= set(table.fieldnames or ()):
        return None
    samples, dropped = _cme_samples(table)
    src = _src(path)
    rows = []
    for (scope, key), values in samples.items():
        label, unit = _CME_LOAD[key]
        rows.append(_counter("cpu", key, label, statistics.median(values), unit, src, scope=scope,
                             prov="modeled" if len(values) > 1 else "measured",
                             note=f"Median of {len(values)} fully counted samples"))
    flags = [f"{dropped} SME2 samples without loads or full PMU coverage omitted"] if dropped else []
    return {"tool": "membench", "kind": "sme2-latency", "attribution": rows, "headroom": [], "flags": flags,
            "meta": {}}

def _perf_num(s):
    try:
        v = float(str(s).replace(",", ""))
    except (ValueError, TypeError, OverflowError):
        return None  # <not counted> / <not supported>
    return v if math.isfinite(v) else None  # a count too long for a float is no count

def _perf_row(value, event, pct, var=None):
    coverage = _perf_num(pct) if pct not in (None, "") else 100.0
    return {"value": _perf_num(value), "bad": str(value).startswith("<"), "event": event,
            "pct": coverage, "var": var}

def _perf_text_rows(text):
    """(rows, runs, elapsed s) of perf stat's default output, or None."""
    if "Performance counter stats for" not in text:
        return None
    rows = []
    for line in text.splitlines():
        m = _PERF_TEXT.match(line)
        if not m or m.group(3) == "seconds":
            continue
        rest = m.group(4)
        pct = re.search(r"\((\d+(?:\.\d+)?)%\)\s*$", rest)
        var = re.search(r"\(\s*\+-\s*([\d.]+)%\s*\)", rest)
        rows.append(_perf_row(m.group(1), m.group(3), pct and pct.group(1), var and var.group(1)))
    runs = re.search(r"\((\d+) runs\)", text)
    el = _PERF_ELAPSED.search(text)
    return rows, int(runs.group(1)) if runs else 1, _perf_num(el.group(1)) if el else None

def _perf_csv_rows(text):
    """perf stat -x<sep>: value, unit, event, [variance% with -r], runtime, pct, ..."""
    if not _PERF_CSV_FIRST.search(text):
        return None
    rows, var_seen = [], False
    for line in text.splitlines():
        if not (line[:1].isdigit() or line.startswith("<")):
            continue
        m = _PERF_CSV.match(line)
        f = line.split(m.group(2)) if m else []
        if len(f) < 5 or not re.search(r"[A-Za-z]", f[2]):
            continue
        var = f[3][:-1] if f[3].endswith("%") else None
        if var is not None and len(f) < 6:
            continue
        var_seen |= var is not None
        rows.append(_perf_row(f[0], f[2], f[5] if var is not None else f[4], var))
    # CSV and JSON do not print the run count; None = repeated (-r), count unknown
    if len(rows) >= 2 or (rows and _sme_key(_perf_split(rows[0]["event"])[1]) in _SME_EVENTS):
        return rows, None if var_seen else 1, None
    return None

def _perf_json_rows(records):
    rows = [_perf_row(r["counter-value"], r["event"], r.get("pcnt-running"),
                      f"{r['variance']:.2f}" if _finite(r.get("variance")) else None)
            for r in records if "counter-value" in r and isinstance(r.get("event"), str)]
    return rows, None if any(r["var"] for r in rows) else 1, None

def _perf_split(event):
    """`pmu/name/mod` or `name:mod` -> (pmu or None, name, mod)."""
    if "/" in event:
        pmu, name, mod = (event.split("/") + ["", ""])[:3]
    else:
        pmu, (name, _, mod) = None, event.partition(":")
    return pmu, {"cpu-cycles": "cycles"}.get(name, name), mod

def _sme_key(name):
    return name.lower().replace("-", "_")

def _sme_event(out, row, key, src):
    value = row["value"]
    pct = row["pct"]
    if value is None or value < 0 or pct is None or not 0 < pct <= 100:
        out["flags"].append(f"{row['event']}: no valid PMU count")
        return
    scope = row["pmu"] or "all CPUs"
    if row["mod"]:
        scope += ":" + row["mod"]
    label, unit = _SME_EVENTS[key]
    out["attribution"].append(_counter(
        "cpu", key, label, round(value), unit, src, scope=scope, prov="modeled" if pct < 100 else "measured",
        note=f"perf scaled estimate, counted {pct:g}% of the time" if pct < 100 else None))

def _perf_stat(parsed, path):
    rows, runs, elapsed_s = parsed
    src = _src(path)
    out = {"tool": "perf", "kind": "stat", "attribution": [], "headroom": [], "flags": [],
           "meta": {"runs": runs}}
    groups, order = {}, []
    for r in rows:
        pmu, name, mod = _perf_split(r["event"])
        r.update(pmu=pmu, name=name, mod=mod)
        key = _sme_key(name)
        if key in _SME_EVENTS:
            _sme_event(out, r, key, src)
            continue
        groups.setdefault(name, []).append(r)
        if pmu not in order:
            order.append(pmu)
        if name == "task-clock" and r["value"] is not None:
            out["attribution"].append(_att("cpu", "task-clock", r["value"], "ms", src))
    if elapsed_s is not None:
        out["attribution"].append(_att("host", "time elapsed", round(elapsed_s * 1000, 3), "ms", src))
    counts = {}  # (name, pmu) -> (raw count, prov, pct, var)
    for name in ("instructions", "cycles", "branches", "branch-misses"):
        grp = groups.get(name, [])
        pcts = [0.0 if r["bad"] else (r["pct"] if r["pct"] is not None else 100.0) for r in grp]
        # Each cluster's event only counts while the task runs there; perf scales it by
        # 1/(running share) as if multiplexed. Shares summing to 100% are a pure cluster
        # split, so count * share / 100 is the real count. -x/-j floor each share to an
        # integer (100 * run / ena on u64), so two clusters can sum to 98.
        split = len(grp) > 1 and abs(sum(pcts) - 100.0) <= 2.0
        for r, pct in zip(grp, pcts):
            if r["value"] is None:
                continue
            if split or pct >= 100.0:
                scaled = r["value"] * pct / 100.0
                if not _finite(scaled):
                    continue
                value = round(scaled)
                prov = "modeled" if runs != 1 and pct < 100.0 else "measured"
            else:
                value, prov = round(r["value"]), "modeled"
                out["flags"].append(f"{r['event']} counted {pct:.2f}% of the time (multiplexed): "
                                    "value is perf's scaled estimate")
            counts[(name, r["pmu"])] = (value, prov, pct, r["var"])
    if any(pct < 100.0 for (_, _, pct, _) in counts.values()) and len(order) > 1:
        out["flags"].append("perf scaled each cluster's counts by 1/(share of time on that cluster); "
                            "rows carry count x counted% / 100" + (" (approximate under -r: perf averages "
                                                                   "scaled counts)" if runs != 1 else ""))
    total_ins = sum(v[0] for (n, _), v in counts.items() if n == "instructions")
    for pmu in order:
        label = f"{_PERF_CLUSTER[pmu]} ({pmu})" if pmu in _PERF_CLUSTER else (pmu or "all CPUs")
        mine = [r for r in rows if r["pmu"] == pmu]
        if mine and all(r["bad"] for r in mine):
            out["flags"].append(f"{label}: not counted, no task time on that PMU")
            continue
        ins, cyc = counts.get(("instructions", pmu)), counts.get(("cycles", pmu))
        br, bm = counts.get(("branches", pmu)), counts.get(("branch-misses", pmu))
        if ins:
            bits = [f"{100.0 * ins[0] / total_ins:.1f}% of instructions retired"
                    if total_ins and _finite(total_ins) else None,
                    f"counted {ins[2]:.2f}% of task time" if ins[2] < 100.0 else None,
                    f"+-{ins[3]}% over {runs or 'repeated'} runs" if ins[3] else None]
            out["attribution"].append(_att("cpu", f"instructions, {label}", ins[0], "instrs", src,
                                           prov=ins[1], note="; ".join(b for b in bits if b) or None))
        if ins and cyc and cyc[0]:
            out["attribution"].append(_att("cpu", f"IPC, {label}", round(ins[0] / cyc[0], 4), "insn/cycle",
                                           src, prov=ins[1], note=f"{ins[0]} instructions / {cyc[0]} cycles"))
        if br and bm and br[0]:
            out["attribution"].append(_att("cpu", f"branch-miss rate, {label}", round(100.0 * bm[0] / br[0], 4),
                                           "%", src, prov=bm[1], note=f"{bm[0]} misses / {br[0]} branches"))
    if any(r["mod"] == "u" for r in rows):
        out["flags"].append("user-space only (:u): kernel work is not in these counts")
    return out

def _perf_stat_text(text, path):
    parsed = _perf_text_rows(text) or _perf_csv_rows(text)
    return _perf_stat(parsed, path) if parsed else None

# ---------------------------------------------------------------------------
# Detection and ingestion
# ---------------------------------------------------------------------------

# seq submit_ns start_ns end_ns [tasks [rc [tmst [aux [columns a later driver appends]]]]]
_RING_ROW = re.compile(r"^\s*(\d+) (\d+) (\d+) (\d+)(?: (\d+)(?: (\d+)(?: (\S+)(?: (\d+)((?: \S+)*))?)?)?)?\s*$")

def _ring_clock_levels(out, rows, src, wall):
    """Exec time per ANE clock level, from the aux column of an omarchy-ane ring: the level the driver held at
    submit + 1. The level is what the driver asked the power manager for, not a measured clock. 0 means it held
    none, never "level 0": ane.ko writes 0 when the level is turned off, refused or has no DVFS windows, and
    ane_t6021 always writes 0."""
    levels = {}
    for r in rows:
        levels.setdefault(r["aux"] - 1 if r["aux"] else None, []).append(r)
    if set(levels) == {None}:
        out["flags"].append(f"clock level not captured: the driver held none for all {len(rows)} jobs "
                            "(ane.ko: turned off, refused or no DVFS windows; ane_t6021 never reports one)")
        return {"none": len(rows)}
    ordered = sorted(levels.items(), key=lambda kv: -1 if kv[0] is None else kv[0], reverse=True)
    for level, jobs in ordered:
        where = "with no clock level held" if level is None else f"at clock level {level}"
        row = _track_row("ane", src, [max(r["end"] - r["start"], 0) for r in jobs],
                         _union([(r["start"], r["end"]) for r in jobs if r["end"] > r["start"]]), wall,
                         label=f"exec {where}")
        note = f"median exec {row['median_us']:g} us"
        if level is not None:
            note += "; the level the driver asked for, not a measured clock"
        # not "jobs": the totals of a diff add rows by unit, and ane_stats counts the same jobs since boot
        out["attribution"].append(_att("ane", f"jobs {where}", len(jobs), "ring-jobs", src, note=note))
        if len(ordered) > 1:
            out["timeline"].append(row)
    if len(ordered) > 1:
        out["flags"].append("jobs ran at different clock levels: compare exec times level by level, "
                            "not by the ring's median")
    return {"none" if level is None else str(level): len(jobs) for level, jobs in ordered}

def _ring_timeline(text, path):
    """Driver stats-ring dump (schema-less text): an `ane_timeline` or `agx_timeline` debugfs ring, lines
    `seq submit_ns start_ns end_ns tasks rc [tmst [aux]]`, newest submission first (DESIGN.md producer
    contract). Drivers only append columns: a ring that names itself may have more, and they are skipped.

    Contributes three timeline rows per ring: exec (start to end, the device busy span), dispatch
    (submit to start, the in-driver submit path), and host-gap (one submission's end to the next
    submit: completion signalling, the return to user space, the caller's own work, the next ioctl
    entry - a host-side interval, not driver time). An ANE ring with the aux column also splits exec by
    clock level. Flags rows out of newest-first ring order (a dump taken mid-wrap) and rc != 0
    submissions. Capture one device per dump: a glob that matches two rings concatenates them and
    reads as one wrapped ring."""
    lines = text.splitlines()
    head = next((ln for ln in lines if ln.startswith("#")), "")
    names = f"{head} {Path(path).name}"
    named = "agx_timeline" in names or "ane_timeline" in names
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = _RING_ROW.match(ln) if ln[0].isdigit() else None
        if not m or (m[9] and not named):
            return None  # a non-ring line: this file belongs to another parser
        rows.append({"seq": int(m[1]), "submit": int(m[2]), "start": int(m[3]), "end": int(m[4]),
                     "rc": int(m[6]) if m[6] else 0, "aux": int(m[8]) if m[8] else None})
    if len(rows) < 2:
        return None
    if "agx_timeline" in head or "agx_timeline" in path.name:
        track = "gpu"
    elif "ane_timeline" in head or "ane_timeline" in path.name:
        track = "ane"
    else:
        track = "ane"  # the omarchy-ane ring is the ABI-1 producer that exists today
    out = {"tool": "omarchy-ane" if track == "ane" else "omarchy-gpu", "kind": "ring-timeline",
           "attribution": [], "headroom": [], "flags": [], "meta": {}, "timeline": []}
    if not named:
        out["flags"].append("the dump names no ring device: classified as ane; an AGX ring "
                            "would read as ANE here")
    submits = [r["submit"] for r in rows]
    wraps = sum(1 for a, b in zip(submits, submits[1:]) if b > a)  # the ring reads newest-first
    if wraps:
        out["flags"].append(f"{wraps} rows out of newest-first ring order: the dump crossed a wrap")
    rows.sort(key=lambda r: r["submit"])
    rc_bad = sum(1 for r in rows if r["rc"])
    if rc_bad:
        out["flags"].append(f"{rc_bad} submissions report rc != 0: their exec time is suspect")
    src = _src(path)
    durs = [max(r["end"] - r["start"], 0) for r in rows]
    iv = [(r["start"], r["end"]) for r in rows if r["end"] > r["start"]]
    busy, wall = _union(iv), max(r["end"] for r in rows) - min(r["start"] for r in rows)
    if wall <= 0:
        out["flags"].append("the ring holds no timed rows")
        return out
    out["timeline"].append(_track_row(track, src, durs, busy, wall, label="exec"))
    dispatch = [max(r["start"] - r["submit"], 0) for r in rows]
    out["timeline"].append(_track_row(track, src, dispatch, sum(dispatch), sum(dispatch), label="dispatch"))
    gaps = [b["submit"] - a["end"] for a, b in zip(rows, rows[1:]) if b["submit"] > a["end"]]
    if gaps:
        out["timeline"].append(_track_row(track, src, gaps, sum(gaps), sum(gaps), label="host-gap"))
    comp = _component(track)
    out["headroom"].append(_head(f"{track} busy in the ring window", round(100.0 * busy / wall, 1), 100.0, "%",
                                 src, prov="modeled", note="exec spans / ring window"))
    call_cost = busy + sum(dispatch)
    if call_cost:
        out["headroom"].append(_head(f"{comp} dispatch share of a call", round(100.0 * sum(dispatch) / call_cost, 1),
                                     100.0, "%", src, prov="modeled",
                                     note="submit-to-start / submit-to-completion: the in-driver submit path's share"))
    out["meta"] = {"rows": len(rows), "out_of_order": wraps, "rc_failures": rc_bad}
    # aux is a driver-defined word: only omarchy-ane's meaning is known, so only a ring named as the ANE's is read
    no_aux = sum(r["aux"] is None for r in rows)
    if track == "ane" and named and no_aux < len(rows):
        if no_aux:
            out["flags"].append(f"clock level not captured: {no_aux} of {len(rows)} rows have no aux column")
        else:
            out["meta"]["clock_levels"] = _ring_clock_levels(out, rows, src, wall)
    return out

_ONEDISP_ROW = re.compile(r"^SDPA-ONEDISP refuse=(\S+)((?: +\w+=\S+)*)\s*$")

_ONEDISP_FIELD = re.compile(r"(\w+)=(\S+)")

def _onedisp_text(text, path):
    """omarchy-mlx SDPA-ONEDISP debug lines (omarchy-mlx#985): a stderr capture from a
    decode run under MLX_OMARCHY_SDPA_ONEDISP=1 + MLX_OMARCHY_SDPA_ONEDISP_DEBUG=1 prints
    `SDPA-ONEDISP refuse=<clause> <gate fields>` once per refused opt-in call. This
    receipt counts refusals by clause and keeps the distinct gate-value signatures, so
    the clause that vetoes real-decode shapes is visible without a debugger. An accepted
    call prints nothing: only refused clauses appear."""
    if "SDPA-ONEDISP" not in text:
        return None
    src = _src(path)
    per_reason = {}   # reason -> [count, {(fields minus refuse) signature: n}]
    refused = 0
    malformed = 0
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or "SDPA-ONEDISP" not in ln:
            continue
        m = _ONEDISP_ROW.match(ln)
        if not m:
            malformed += 1
            continue
        refused += 1
        reason, rest = m.group(1), m.group(2)
        fields = _ONEDISP_FIELD.findall(rest)
        sig = " ".join(f"{k}={v}" for k, v in fields)
        count, sigs = per_reason.setdefault(reason, [0, {}])
        count += 1
        sigs[sig] = sigs.get(sig, 0) + 1
        per_reason[reason][0] = count
    if not refused and not malformed:
        return None
    out = {"tool": "omarchy-mlx", "kind": "onedisp-trace", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    for reason, (count, sigs) in sorted(per_reason.items(), key=lambda kv: -kv[1][0]):
        top = sorted(sigs.items(), key=lambda kv: -kv[1])
        note = "; ".join(f"({n}x) {s}" for s, n in top[:4])
        out["attribution"].append(_att(
            "gpu", f"onedisp refusals on clause `{reason}`", count, "calls", src,
            share=round(count / refused, 4) if refused else None,
            note=note or None))
    out["attribution"].append(_att(
        "gpu", "onedisp refused opt-in calls", refused, "calls", src,
        note=f"{len(per_reason)} distinct clause(s): "
             + ", ".join(sorted(per_reason)) if per_reason else None))
    out["meta"] = {"refused_calls": refused, "reasons": sorted(per_reason),
                   "malformed_lines": malformed}
    if malformed:
        out["flags"].append(f"{malformed} SDPA-ONEDISP lines did not parse: "
                            "a changed debug format reads as absent refusals")
    out["flags"].append("only refused opt-in calls print: an accepted call (or a run with "
                        "MLX_OMARCHY_SDPA_ONEDISP_DEBUG unset) leaves no line")
    return out
