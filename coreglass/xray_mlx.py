"""Apple GPU MLX receipt analyzers for `coreglass xray`: optbench runs, GPU profile streams,
per-op attribution and timeline spans.

Split out of ``xray.py`` (G14 modular vendor analyzers); ``coreglass.xray`` re-exports the
entry points."""

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from coreglass import (
    exl3_kernels,
    matmul_rate,
)
from coreglass.xray_common import (
    _at_least,
    _att,
    _counter,
    _diagnose_empty,
    _finite,
    _head,
    _jsonl,
    _phase_counter_rows,
    _plural,
    _positive,
    _share01,
    _spans_record,
    _src,
)


def _is_optbench_row(r):
    ds = r.get("dataset")
    return (isinstance(ds, str) and "optbench" in ds.lower()
            and isinstance(r.get("task_id"), str)
            and ("solved" in r or "verdict" in r))

def _optbench_eval(records, bad, path):
    """OptBench eval receipt JSONL: one row per task attempt with solved/verdict, token
    spend and wall_s (optbench_apple_eval.py --out / optbench_v5_eval.py --out). Solve
    rate and per-tier cost go to attribution; the failed-task token share goes to
    headroom — the OptBench-Apple audit found runaway failures burn most of a run's
    budget, so that is the number worth ranking."""
    src = _src(path)
    out = {"tool": "optbench", "kind": "eval-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {}, "timeline": []}
    rows = [r for r in records if _is_optbench_row(r)]
    if not rows:
        return None
    def num(v):
        return v if _finite(v) else None
    solved = [r for r in rows if r.get("solved") is True or r.get("verdict") == "pass"]
    tot_tok = sum(num(r.get("total_tokens")) or 0 for r in rows)
    fail_tok = sum(num(r.get("total_tokens")) or 0 for r in rows
                   if r.get("solved") is not True and r.get("verdict") != "pass")
    wall_s = sum(num(r.get("wall_s")) or 0 for r in rows)
    out["meta"] = {"tasks": len(rows), "solved": len(solved),
                   "solve_pct": round(100.0 * len(solved) / len(rows), 1),
                   "total_tokens": tot_tok, "wall_s": round(wall_s, 3)}
    out["attribution"].append(_att("host", "solved", len(solved), "tasks", src,
                                   share=_share01(len(solved) / len(rows)),
                                   note=f"{len(rows)} tasks"))
    tiers = {}
    for r in rows:
        t = r.get("tier") or r.get("family") or "unlabeled"
        e = tiers.setdefault(t, {"tasks": 0, "solved": 0, "tok": 0, "wall_s": 0.0})
        e["tasks"] += 1
        e["solved"] += 1 if (r.get("solved") is True or r.get("verdict") == "pass") else 0
        e["tok"] += num(r.get("total_tokens")) or 0
        e["wall_s"] += num(r.get("wall_s")) or 0
    for tier, e in sorted(tiers.items(), key=lambda kv: -kv[1]["tok"]):
        out["attribution"].append(_att(
            "host", f"tokens · {tier}", e["tok"], "tokens", src,
            share=_share01(e["tok"] / tot_tok) if tot_tok and _finite(e["tok"]) and _finite(tot_tok) else None,
            note=f"{e['solved']}/{e['tasks']} solved · {round(e['wall_s'], 1)}s wall"))
    if tot_tok:
        out["headroom"].append(_head("failed-task token spend", fail_tok, tot_tok,
                                     "tokens", src,
                                     note="share of the run's tokens spent on unsolved tasks"))
    downgraded = [r["task_id"] for r in rows
                  if r.get("verdict") == "fail"
                  and isinstance(r.get("reason"), str)
                  and "speedup" in r["reason"].lower()]
    if downgraded:
        out["flags"].append(f"{len(downgraded)} task(s) parity-exact but below the "
                            f"speed floor: {', '.join(downgraded[:5])}")
    if bad:
        out["flags"].append(f"{bad} torn JSONL line(s) skipped")
    return out

_MLX_HOST = {"b": ("dur", "command-buffer begin"), "s": ("dur", "submit"),
             "j": ("wait", "join wait")}  # record kind -> (its host-cost field in ns, label)

def _unwrap(ticks, bits):
    """Device ticks as one increasing series; the counter wraps at 2^bits."""
    if not ticks or not 0 < bits < 64:
        return list(ticks)
    m, out = 1 << bits, [ticks[0]]
    for prev, raw in zip(ticks, ticks[1:]):
        d = (raw - prev) % m
        out.append(out[-1] + (d - m if d > m >> 1 else d))
    return out

def _mlx_gpu_spans(records, meta, names, period):
    """GPU spans by the rule of omarchy-mlx's own scripts/profile_analyze.py, their records in the same order, and each
    submission's last tick in ns.
    Submissions go in id order, records in the order written. On Honeykrisp the start stamp marks the stream start,
    not the dispatch's, so a dispatch that follows another timed dispatch in its submission runs from that one's end
    to its own end."""
    timed = [r for r in records if r.get("k") == "d" and _finite(r.get("t0")) and _finite(r.get("t1"))
             and _finite(r.get("s", 0))]
    chain_ends = any(key in (meta.get("device") or "").lower() for key in ("apple", "honeykrisp"))
    if not timed:  # buffer-level mode: one span per command buffer
        timed, chain_ends = [r for r in records if r.get("k") == "b" and _finite(r.get("t0"))
                             and _finite(r.get("t1")) and _finite(r.get("s", 0))], False
    subs = {}
    for r in timed:
        subs.setdefault(r.get("s", 0), []).append(r)
    ordered = [r for sid in sorted(subs) for r in subs[sid]]
    bits = meta.get("valid_bits")
    ticks = _unwrap([t for r in ordered for t in (r["t0"], r["t1"])],
                    int(bits) if _finite(bits) else 64)
    spans, prev, ends = [], (None, None), {}
    for r, t0, t1 in zip(ordered, ticks[0::2], ticks[1::2]):
        ends[r.get("s", 0)] = max(ends.get(r.get("s", 0), 0), t1 * period)
        start = min(prev[1] if chain_ends and prev[0] == r.get("s", 0) else t0, t1)
        e = r.get("e")
        name = "command buffer" if r["k"] == "b" else names[e] if isinstance(e, int) and 0 <= e < len(names) \
            else f"kernel {e}"
        spans.append(("gpu", name, start * period, (t1 - start) * period))
        prev = (r.get("s", 0), t1)
    return spans, ordered, ends

def _mlx_dispatches(spans, records, names=(), tickless=()):
    """The dispatches of a GPU profile for matmul_rate, with the gap before each submission's first one. A record
    without its two ticks (the producer writes them only while the query pool and the counter allow) kept its
    kernel, size and bindings: it is a dispatch with no measured time, not no dispatch."""
    found, last, end = [], None, None
    for (_, kernel, start, dur), r in zip(spans, records):
        if r.get("k") != "d":
            continue
        gap = None if r.get("s", 0) == last else start - end if end is not None else 0
        last, end = r.get("s", 0), start + dur
        binds = [b for b in r.get("b") or [] if isinstance(b, list) and len(b) == 3]
        found.append(matmul_rate.Dispatch(kernel, r.get("n") or 0, tuple(r.get(g) or 0 for g in ("gx", "gy", "gz")),
                                          binds, dur, gap))
    for r in tickless:
        e = r.get("e")
        kernel = names[e] if isinstance(e, int) and 0 <= e < len(names) else f"kernel {e}"
        binds = [b for b in r.get("b") or [] if isinstance(b, list) and len(b) == 3]
        found.append(matmul_rate.Dispatch(kernel, r.get("n") or 0, tuple(r.get(g) or 0 for g in ("gx", "gy", "gz")),
                                          binds, 0, None))
    return found

def _mlx_matmul_rates(out, src, dispatches, top=5):
    """FLOP rate of the prefill matmuls and weight bandwidth of the one-row matmuls. matmul_rate states the rules."""
    for name, (rows, left), size, unit in (
            ("prefill matmul", matmul_rate.prefill(dispatches), "flop", "GFLOP/s"),
            ("decode weight reads", matmul_rate.decode(dispatches), "bytes", "GB/s")):  # per ns
        ns, missing = sum(r["ns"] for r in rows), sum(left.values())
        if rows:
            total = {"label": f"all {'shapes' if size == 'flop' else 'kernels'}", "calls": sum(r["calls"] for r in rows),
                     "ns": ns, size: [sum(r[size][i] for r in rows) for i in (0, 1)]}
            for r in [total, *rows[:top]] if len(rows) > 1 else rows:
                if not (_finite(r["ns"]) and r["ns"] and all(_finite(x) for x in r[size])):
                    continue
                value, most, note = _at_least(*(x / r["ns"] for x in r[size]), unit)
                kernels = ", ".join(k for k, _ in r["kernels"].most_common(2)) if r.get("kernels") else ""
                out["attribution"].append(_att(
                    "gpu", f"{name}, {r['label']}", value, unit, src, prov="modeled", at_most=most,
                    note=f"{note}; {r['calls']} calls, {r['ns'] / 1e6:.3f} ms" + (f"; {kernels}" if kernels else "")))
        if missing and _finite(missing) and _finite(ns + missing):
            out["flags"].append(f"{name}: no rate for {missing / 1e6:.3f} of "
                                f"{(ns + missing) / 1e6:.3f} ms, because the "
                                f"record does not bound the shape: {', '.join(k for k, _ in left.most_common(3))}")

def _grid_note(workgroups, device):
    count = exl3_kernels.cores(device)
    return _plural(workgroups, "workgroup") + (
        f" on {count} compute units" if count else "; the number of compute units of this GPU is not known")

def _mlx_exl3(out, src, dispatches, device, top=5):
    """EXL3 GEMVs by the trellis that they read, and the fused sandwich RMSNorm. exl3_kernels states the rules."""
    rows, left = exl3_kernels.gemv(dispatches)
    names = ["EXL3 GEMV, " + (_plural(r["rows"], "row") + ", " if r["rows"] else "")
             + f"{r['outputs']} out, "
             + f"{r['bytes'][1] / 2 ** 20 if _finite(r['bytes'][1]) else math.nan:.4g} MiB" for r in rows]
    for name, r in zip(names[:top], rows, strict=False):
        if names.count(name) > 1:  # one profile holds two ways to read this trellis
            name += f", {r['way']}"
        if not (_finite(r["ns"]) and r["ns"] and all(_finite(x) for x in (*r["calls"], *r["bytes"]))):
            continue
        value, most, note = _at_least(*(calls * size / r["ns"] for calls, size in zip(r["calls"], r["bytes"])
                                        if _finite(calls * size)), "GB/s")
        calls = _plural(r["calls"][0], "call") if r["calls"][0] == r["calls"][1] else f"{r['calls'][0]} to {r['calls'][1]} calls"
        note += f"; {r['way']}, {calls}, {_plural(r['dispatches'], 'dispatch', 'dispatches')}, {r['ns'] / 1e6:.3f} ms"
        if r["way"] == "K-slabs" and r["calls"][0] == r["calls"][1] and r["calls"][0]:
            each = r["dispatches"] // r["calls"][0]
            if each and _finite(each):
                note += f"; {each} slabs of at most {math.ceil(r['bytes'][1] / each / 2 ** 20)} MiB"
        note += f"; {_grid_note(r['workgroups'], device)}"
        step = exl3_kernels.STEP
        if r["way"] == "single pass" and r["bytes"][1] > step["at"]:
            note += (f"; the loss above {step['at'] >> 20} MiB that K-slabs avoid was measured at {step['above']} to "
                     f"{step['below']} GB/s ({step['source']})")
        out["attribution"].append(_att("gpu", name, value, "GB/s", src, prov="modeled", at_most=most, note=note))
        peak = exl3_kernels.bandwidth(device) if r["bytes"][0] > exl3_kernels.UNCACHED else None
        if peak:
            out["headroom"].append(_head(f"{name}: trellis read rate", value, peak[0], "GB/s", src, prov="modeled",
                                         note=f"ceiling: read bandwidth measured on an {peak[1]}"))
    if left and _finite(left):
        out["flags"].append(f"EXL3 GEMV: no rate for {left / 1e6:.3f} ms, because a dispatch of the call has no measured "
                            "time or the record is incomplete")
    for r in exl3_kernels.sandwich(dispatches)[:top]:
        rate = r["ns"] / r["calls"] / 1e3 if _finite(r["ns"]) and _finite(r["calls"]) and r["calls"] else None
        out["attribution"].append(_att(
            "gpu", f"sandwich RMSNorm, {_plural(r['rows'], 'row')} x {r['width']}",
            round(rate, 3) if _finite(rate) else None,
            "us/boundary", src, note=f"{_plural(r['calls'], 'boundary', 'boundaries')}, "
                                     f"{r['ns'] / 1e6 if _finite(r['ns']) else math.nan:.3f} ms; "
                                     f"{_grid_note(r['rows'], device)}"))

def _mlx_grids(out, src, dispatches, device, top=3):
    """The GPU time of dispatches that are too small to give every compute unit a workgroup."""
    count = exl3_kernels.cores(device)
    if not count or not dispatches:
        return
    share, few = exl3_kernels.starved(dispatches, count)
    longest = ", ".join(f"{kernel} ({size})" for (kernel, size), _ in few.most_common(top))
    out["attribution"].append(_att(
        "gpu", "GPU time with fewer workgroups than compute units", round(100 * share, 1), "%", src, prov="modeled",
        note=f"{count} compute units" + (f"; the most time: {longest}" if few else "")))

def _mlx_untimed(out, src, dispatches, top=5):
    """Dispatches whose two stamps are the same tick. Their work ran, so the gap before them is not all idle time."""
    rows = matmul_rate.untimed(dispatches)
    if not rows:
        return
    count, first = sum(r["calls"] for r in rows), sum(d.ns <= 0 and d.gap_ns is not None for d in dispatches)
    out["flags"].append(f"{count} of {len(dispatches)} dispatches have no measured time, {first} of them the "
                        "first of a submission: their time is missing from the kernel totals and the busy share")
    for r in rows[:top]:
        notes = []
        if r["bytes"]:
            notes.append(f"each reads at least {r['bytes'] / 1e6:.1f} MB of weights")
        if r["timed"]:
            notes.append(f"{len(r['timed'])} timed calls of the same size took "
                         f"{statistics.median(r['timed']) / 1e6:.3f} ms (median)")
        if any(r["gaps"]):
            notes.append(f"the GPU looks idle for {statistics.median(r['gaps']) / 1e6:.3f} ms (median) before each, "
                         f"{sum(r['gaps']) / 1e6:.3f} ms in all")
        out["attribution"].append(_att("gpu", f"no measured time: {r['kernel']}", r["calls"], "dispatches", src,
                                       note="; ".join(notes) or "start tick = end tick"))

def _period(meta):
    """meta.period_ns (VkPhysicalDeviceLimits::timestampPeriod: ns per GPU tick) when it is a usable number. It
    differs per driver (RADV derives it from the kernel's GPU counter frequency, ANV from the timestamp
    frequency), so a missing one is never guessed."""
    p = meta.get("period_ns")
    ok = _positive(p) is not None
    return float(p) if ok else None

def _host_bounds(records):
    """Host-clock bounds on when each joined submission finished on the GPU: not before the host entered
    vkQueueSubmit (k=q queue_t0, else the k=s submit start), not after its join returned (k=j t + wait; the join
    completes the encoder's newest submission). A late join only widens the bound, it never moves it."""
    start, out = {}, {}
    for r in records:
        sid = r.get("s")
        if not isinstance(sid, (str, int, float, bool, type(None))):
            continue  # an unhashable submission id cannot key a bound
        if r.get("k") == "q" and _finite(r.get("queue_t0")):
            start[sid] = r["queue_t0"]
        elif r.get("k") == "s" and _finite(r.get("t")):
            dur = r.get("dur")
            start.setdefault(sid, r["t"] - (dur if _finite(dur) else 0))
    for r in records:
        sid = r.get("s")
        if not isinstance(sid, (str, int, float, bool, type(None))):
            continue
        if r.get("k") == "j" and _finite(r.get("t")) and sid in start:
            wait = r.get("wait")
            out.setdefault(sid, (start[sid], r["t"] + (wait if _finite(wait) else 0)))
    return out

def _gpu_clock(ends, bounds, period):
    """GPU ticks checked against the host clock. Between the first and the last joined submission, the time between
    their last GPU ticks (ticks x period_ns) must fall inside what the host clock allows: from the later one's submit
    minus the earlier one's join return, to the later one's join return minus the earlier one's submit. Queued or
    late-joined work only widens that window, so it never fails a correct period; a wrong tick unit is off by the
    period itself (10x for a 10 ns counter) and fails once the window is tighter than 2x. Returns None when the trace
    cannot tell."""
    common = sorted(s for s in ends if s in bounds)
    if len(common) < 2:
        return None
    a, z = common[0], common[-1]
    lo, hi, dev = bounds[z][0] - bounds[a][1], bounds[z][1] - bounds[a][0], ends[z] - ends[a]
    if hi < 1e6:
        return None
    mid = (max(lo, 0) + hi) / 2
    ratio = dev / mid
    return {"joined_submissions": [a, z], "host_min_ms": round(lo / 1e6, 3), "host_max_ms": round(hi / 1e6, 3),
            "device_ms": round(dev / 1e6, 3), "ratio": round(ratio, 4), "period_ns": period,
            "implied_period_ns": round(period / ratio, 4) if ratio > 0 else None,
            "ok": 0.5 * lo <= dev <= 2.0 * hi}

def _tick_flags(out, records, raw_period, period, ends, host_wall):
    """The tick-unit checks of a GPU profile, as flags a lane must read first; records the clock check in meta."""
    if not period:
        return [f"meta.period_ns is {raw_period!r}, not a positive number: GPU ticks cannot become time, so the GPU "
                "spans are left out"]
    flags = []
    gpu = next((t for t in out["timeline"] if t["track"] == "gpu"), None)
    if gpu and host_wall and gpu["busy_ms"] * 1e6 > 1.05 * host_wall:
        flags.append(f"GPU busy {gpu['busy_ms']} ms exceeds the {host_wall / 1e6:.3f} ms the host profiled: "
                     f"impossible, so period_ns {period} is too large")
    clock = _gpu_clock(ends, _host_bounds(records), period)
    if clock:
        out["meta"]["gpu_clock"] = clock
        a, z = clock["joined_submissions"]
        if not clock["ok"]:
            implied = (f"the host clock implies about {clock['implied_period_ns']} ns per tick, so every GPU time "
                       "in this record is off by that factor" if clock["implied_period_ns"]
                       else "the GPU ticks did not advance with the host clock")
            flags.append(f"GPU clock check FAILED: {clock['device_ms']} ms of GPU ticks between the ends of joined "
                         f"submissions {a} and {z}, where the host clock allows {clock['host_min_ms']} to "
                         f"{clock['host_max_ms']} ms (x{clock['ratio']}); period_ns {period} looks wrong, {implied}")
    return flags

_MLX_PHASE_MARKS = ("prefill_start", "prefill_done", "decode_start", "decode_done")

def _mlx_phase_bounds(path):
    records, bad = _jsonl(Path(path).read_text(encoding="utf-8"))
    times = [r.get("t") for r in records]
    if bad or any(type(t) is not int or not _finite(t) or t < 0 for t in times) or times != sorted(times):
        raise ValueError("MLX markers must be JSONL with ordered monotonic nanosecond timestamps")
    boundaries = [(r.get("p"), r["t"]) for r in records if r.get("p") in _MLX_PHASE_MARKS]
    names = tuple(p for p, _ in boundaries)
    if not names or names != _MLX_PHASE_MARKS[:len(names)]:
        raise ValueError("MLX markers must describe one run beginning at prefill_start")
    marks = dict(boundaries)
    windows = {p: (marks[f"{p}_start"], marks.get(f"{p}_done"))
               for p in ("prefill", "decode") if f"{p}_start" in marks}
    return windows, [r["t"] for r in records if r.get("p") == "tok"]

def _mlx_phase_at(windows, t):
    if _finite(t):
        for phase, (start, end) in windows.items():
            if start <= t and (end is None or t < end):
                return phase
    return None

def _mlx_host_intervals(records, flags):
    """gpu_profiler.h: begin/submit stamp return, join stamps entry, q stamps both queue boundaries."""
    def ns(v):
        return type(v) is int and 0 <= v < 1 << 64

    reversed_pairs = 0
    for r in records:
        kind, t = r.get("k"), r.get("t")
        if kind == "q":
            close, start, end = (r.get(k) for k in ("close", "queue_t0", "queue_t1"))
            # The producer leaves unrecorded boundaries at zero.
            if ns(start) and start:
                if ns(close) and close:
                    if close <= start:
                        yield "cpu", "vk_close_to_queue_ms", "close to queue", close, start
                    else:
                        reversed_pairs += 1
                if ns(end) and end:
                    if start <= end:
                        yield "cpu", "vk_queue_submit_ms", "queue submit", start, end
                    else:
                        reversed_pairs += 1
        elif kind == "j" and ns(t) and ns(r.get("wait")):
            waited = t + r["wait"]
            if ns(waited):
                yield "cpu", "vk_wait_ms", "join wait", t, waited
                if ns(r.get("inval")) and ns(waited + r["inval"]):
                    yield "cpu", "vk_invalidate_ms", "invalidate", waited, waited + r["inval"]
        elif kind in ("b", "s") and ns(t) and ns(r.get("dur")) and r["dur"] <= t:
            key = "vk_submit_ms" if kind == "s" else "vk_begin_ms"
            yield "cpu", key, _MLX_HOST[kind][1], t - r["dur"], t
    if reversed_pairs:
        flags.append(f"{reversed_pairs} reversed queue timing interval(s) omitted from phase counters")

def _mlx_phase_costs(windows, records, timed, spans):
    kernels = defaultdict(Counter)
    submits = {r["s"]: _mlx_phase_at(windows, r.get("t")) for r in records
               if r.get("k") == "s" and type(r.get("s")) is int}
    for r, (_, name, _, ns) in zip(timed, spans):
        if _finite(ns) and ns >= 0:
            kernels[submits.get(r.get("s"))][name] += ns
    return kernels

def _mlx_phase_cost_rows(phase, window, intervals, kernels, src):
    rows = _phase_counter_rows(phase, window, intervals, src)
    total = kernels.total()
    rows.extend(_att("gpu", f"{phase}: {name}", ns / 1e6, "ms", src,
                     share=_share01(ns / total) if total else None, note="share of phase's recorded GPU time")
                for name, ns in kernels.most_common(5))
    return rows

def _mlx_phase_rows(out, records, timed, spans, src, markers):
    windows, tokens = _mlx_phase_bounds(markers)
    kernels = _mlx_phase_costs(windows, records, timed, spans)
    rows, flags = out["attribution"], out["flags"]
    intervals = list(_mlx_host_intervals(records, flags))
    if kernels.pop(None, None):
        flags.append("GPU work without a submit in a named phase is not attributed to prefill or decode")
    matched = False
    flags.append("phases use host submit times, not GPU-clock alignment; pipelined decode may start during prefill")

    for phase, (start, end) in windows.items():
        if end is None:
            flags.append(f"{phase} did not close: only observed work is shown; cause unknown")
        elif phase == "prefill":
            rows.append(_counter("host", "ttft_ms", "time to first token", (end - start) / 1e6,
                                 "ms", str(markers), scope=phase))
        else:
            rows.append(_att("host", f"{phase}: marker window", (end - start) / 1e6, "ms", str(markers)))
        costs = _mlx_phase_cost_rows(phase, (start, end), intervals, kernels[phase], src)
        matched |= bool(costs)
        rows.extend(costs)
    if not matched:
        flags.append("no trace work matched the markers; check that they came from the same run")
    decode = [t for t in tokens if _mlx_phase_at(windows, t) == "decode"]
    if decode and (elapsed := decode[-1] - decode[0]) > 0:
        rows.append(_att("host", "decode: emitted token rate",
                         (len(decode) - 1) * 1e9 / elapsed, "tok/s", str(markers)))

def _mlx_memory_rows(out, path):
    # qualify_backend_context.py stores the baseline minus the sampled low-water mark.
    receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError("MLX memory input must be an omarchy-mlx context qualification receipt")  # noqa: TRY004 - the CLI reports ValueError as bad input
    context, baseline, footprint = (receipt.get(k) for k in
                                    ("tokens", "mem_available_kb_baseline", "pair_peak_footprint_kb"))
    if not all(type(x) is int and _finite(x) for x in (context, baseline, footprint)) \
            or context <= 0 or baseline < 0 or footprint > baseline:
        raise ValueError("MLX memory receipt needs tokens, baseline MemAvailable and sampled peak footprint")
    label = f"{context}-token cap"
    rows = out["attribution"]
    for name, kb in (("baseline system MemAvailable", baseline),
                     ("sampled system MemAvailable minimum", baseline - footprint)):
        rows.append(_att("mem", f"{label}: {name}", kb / 1024, "MiB", str(path)))
    steps = receipt.get("steps")
    near = steps.get("needle_near_cap") if isinstance(steps, dict) else None
    if isinstance(near, dict) and type(near.get("http")) is int and 100 <= near["http"] <= 599:
        rows.append(_att("mem", f"{label}: near-cap request HTTP status", near["http"], "status", str(path)))
    out["flags"].append("memory receipt is not phase-aligned; sampled system MemAvailable is not a Vulkan heap budget or proof of OOM")

def ingest_mlx_phases(path, markers, memory=None, **report_options):
    records, bad = _jsonl(Path(path).read_text(encoding="utf-8"))
    if not _is_mlx_gpu_profile(records) or sum(r.get("k") == "meta" for r in records) != 1:
        raise ValueError("MLX phase analysis needs one raw omarchy-mlx GPU profile run")
    out = _mlx_gpu_profile(records, bad, path, markers=markers)
    if memory is None:
        out["flags"].append("memory pressure unknown: no context qualification receipt supplied")
    else:
        _mlx_memory_rows(out, memory)
    from coreglass.xray import build_report  # xray.py imports this module at the top
    return build_report([out], [], **report_options)

def _is_mlx_wave(row):
    return {"phase", "target", "clients", "initial_memory", "samples", "results"} <= row.keys()

def _mlx_wave_decode(results):
    first, last, tokens = [], [], []
    for row in results:
        a, b = row.get("first"), row.get("last")
        usage = row.get("usage")
        n = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if not (all(map(_finite, (a, b, n))) and 0 <= a <= b and type(n) is int and n > 0):
            return None
        first.append(a)
        last.append(b)
        tokens.append(n - 1)
    span = max(last) - min(first)
    return sum(tokens) / span if span and any(tokens) else None

def _mlx_wave_memory(wave, label, src):
    initial = wave.get("initial_memory")
    metrics = (
        ("initial system MemAvailable", initial.get("MemAvailable") if isinstance(initial, dict) else None),
        ("sampled system MemAvailable minimum", wave.get("min_available")),
        ("sampled system SwapFree minimum", wave.get("min_swap_free")),
        ("sampled cgroup memory peak", wave.get("peak_cgroup")),
    )
    return [_att("mem", f"{label}: {name}", value / 1024**3, "GiB", src)
            for name, value in metrics if _finite(value) and value >= 0]

def _mlx_wave_timing(results, label, src, rows, flags):
    failures = sum("error" in r for r in results)
    rows.append(_att("host", f"{label}: failed requests", failures, "requests", src))
    if failures:
        generation_failed = sum(r.get("error") == "generation_failed" for r in results)
        flags.append(f"{label}: {failures}/{len(results)} requests failed "
                     f"({generation_failed} generation_failed); wave TTFT and decode not reported")
        return
    ttft = [r.get("ttft") for r in results]
    if all(_finite(t) and t >= 0 for t in ttft):
        rows.append(_att("host", f"{label}: median TTFT", statistics.median(ttft) * 1000, "ms", src))
    if (rate := _mlx_wave_decode(results)) is not None:
        rows.append(_att("host", f"{label}: aggregate decode", rate, "tok/s", src,
                         note="excludes each first token; earliest first to latest last token across the wave"))

def _valid_mlx_wave(target, clients, results):
    return (type(target) is type(clients) is int and min(target, clients) > 0
            and isinstance(results, list) and len(results) == clients
            and all(isinstance(r, dict) for r in results))

def _mlx_waves(records, bad, path):
    """Stock Vulkan serving handoff: one bench.py row per concurrent wave."""
    src = _src(path)
    out = _spans_record("omarchy-mlx", "serving-waves", src, [])
    rows, flags = out["attribution"], out["flags"]
    for wave in records:
        if wave.get("phase") != "timing":
            continue
        target, clients, results = (wave.get(k) for k in ("target", "clients", "results"))
        if not _valid_mlx_wave(target, clients, results):
            flags.append("unreadable MLX timing wave skipped")
            continue
        context = f"{target // 1024}K" if target % 1024 == 0 else str(target)
        label = f"{context}/{clients}"
        rows.extend(_mlx_wave_memory(wave, label, src))
        _mlx_wave_timing(results, label, src, rows, flags)
    flags.append("memory samples bracket the wave, not its phases; system and cgroup pressure are not proof of Vulkan OOM")
    if bad:
        flags.append(f"{bad} unreadable lines skipped")
    return out

def _is_mlx_gpu_profile(records):
    return records and records[0].get("k") == "meta" and ("period_ns" in records[0] or "valid_bits" in records[0])

def _mlx_gpu_profile(records, bad, path, *, markers=None):
    """omarchy-mlx GPU profiler stream (overlay/mlx/backend/omarchy/gpu_profiler.h). GPU ticks times
    meta.period_ns are nanoseconds; host costs are host-clock nanoseconds."""
    src = _src(path)
    meta = next((r for r in records if r.get("k") == "meta"), {})
    names = next((r.get("names") for r in records if r.get("k") == "kn"), None) or []
    period = _period(meta)
    spans, timed, ends = _mlx_gpu_spans(records, meta, names, period) if period else ([], [], {})
    host, record, end, floor = {}, [], {}, None
    for r in records:
        k = r.get("k")
        if k in _MLX_HOST:
            key, label = _MLX_HOST[k]
            if _finite(r.get(key)):
                host[label] = host.get(label, 0) + r[key]
        elif k == "d" and _finite(r.get("h")):
            record.append(r["h"])
        if k == "end":
            end = r
        elif k == "cal":
            floor = r.get("floor_ns")
    out = _spans_record("omarchy-mlx", "gpu-profile", src, spans)
    host_wall = end["t"] - meta["host_t0"] if _finite(end.get("t")) and _finite(meta.get("host_t0")) else 0
    for label, ns in host.items():
        if ns and _finite(ns):
            # Each host cost is summed over the window's records, so on a short or
            # misaligned window the sum can pass the window itself (a 5 ms
            # command-buffer begin inside a 4 ms host window, say). That is a
            # broken receipt, not a 1250% share: `_share01` drops the share
            # instead of letting it skew a ranking, and the overflow is flagged.
            share = _share01(ns / host_wall) if host_wall and _finite(host_wall) else None
            if host_wall and _finite(host_wall) and share is None:
                out["flags"].append(
                    f"host {label} {round(ns / 1e6, 3)} ms exceeds the "
                    f"{round(host_wall / 1e6, 3)} ms host window: the receipt's host "
                    f"timestamps do not line up, so its host shares are left out")
            out["attribution"].append(_att(
                "host", label, round(ns / 1e6, 3), "ms", src, share=share,
                note="share of the process's profiled host time"
                     + ("; includes waiting for the GPU" if label == "join wait" else "")))
    if record:  # a deferred dispatch reports queue-to-record time, and those overlap: a sum is not wall time
        out["attribution"].append(_att("host", "dispatch record, median", round(statistics.median(record) / 1e3, 1),
                                       "us/dispatch", src, note="host time from queueing a dispatch to recording it"))
    tickless = [r for r in records if r.get("k") == "d" and not (_finite(r.get("t0")) and _finite(r.get("t1")))]
    dispatches = _mlx_dispatches(spans, timed, names, tickless)
    _mlx_matmul_rates(out, src, dispatches)
    _mlx_untimed(out, src, dispatches)
    _mlx_exl3(out, src, dispatches, meta.get("device"))
    _mlx_grids(out, src, dispatches, meta.get("device"))
    out["meta"] = {"device": meta.get("device"), "wheel": meta.get("wheel"), "label": meta.get("label") or None,
                   "dispatches": end.get("dispatches"), "submissions": end.get("submissions"),
                   "barriers": end.get("barriers"), "barriers_skipped": end.get("barriers_skipped"),
                   "submit_floor_ns": floor, "period_ns": period}
    out["flags"] = _tick_flags(out, records, meta.get("period_ns"), period, ends, host_wall) + out["flags"]
    if any(r.get("k") == "d" for r in records):
        out["flags"].append("per-dispatch profile: two timestamps and a barrier per dispatch perturb scheduling; "
                            "these timings are not release performance")
    if end.get("dropped"):
        out["flags"].append(f"{end['dropped']} dispatch records dropped: per-kernel totals undercount")
    if not end:
        out["flags"].append("no end record: the process did not exit cleanly, the trace may be cut short")
    if bad:
        out["flags"].append(f"{bad} unreadable lines skipped")
    if markers is not None:
        _mlx_phase_rows(out, records, timed, spans, src, markers)
    return out

def _sushi_timeline(records, bad, path):
    """metal-xray `sushi.timeline.v1`: a GPU dispatch is named by its kernel, every other event by its event name.

    Metal 4 dispatches carry MTL4CounterHeap hardware timing plus per-dispatch
    counter metadata — `meta.grid`/`meta.tg` (dispatch and threadgroup dims),
    `pso_max_threads`/`pso_tg_bytes` (what the pipeline allows), `fc_flags`/
    `fc_ints` (live function constants), and `dropped_dispatches` on pass
    records (counter records the heap lost). That evidence is surfaced here:
    a dispatch whose threadgroup exceeds the pipeline cap flags, and dropped
    counter records flag because per-kernel totals then undercount."""
    spans = []
    dispatches = 0
    counter_meta = 0
    dropped = 0
    badrec = 0
    capped = {}
    for r in records:
        if "ts_ns" not in r or not r.get("event"):
            continue
        meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
        kernel = meta.get("kernel") if r["event"] == "gpu.dispatch" else None
        dur = r.get("dur_ns")
        # a record whose declared numbers are not numbers skips like a torn
        # line — it must not forfeit the whole trace to "parser failed"
        if not _finite(r["ts_ns"]) or (dur is not None and not _finite(dur)):
            badrec += 1
            continue
        spans.append((str(r.get("lane") or "?").lower(), str(kernel or r["event"]), int(r["ts_ns"]),
                      int(dur or 0)))
        d = meta.get("dropped_dispatches")
        if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0:
            dropped += d
        if r["event"] != "gpu.dispatch":
            continue
        dispatches += 1
        if meta.get("pso_max_threads") is not None or meta.get("fc_flags") or meta.get("fc_ints"):
            counter_meta += 1
        tg = meta.get("tg")
        pso_max = meta.get("pso_max_threads")
        if isinstance(tg, list) and len(tg) == 3 and isinstance(pso_max, (int, float)) \
                and not isinstance(pso_max, bool) and pso_max:
            try:
                threads = int(tg[0]) * int(tg[1]) * int(tg[2])
            except (TypeError, ValueError):
                threads = 0
            if threads > pso_max:
                name = str(meta.get("kernel") or "?")
                capped[name] = max(capped.get(name, (0, 0))[0], threads), pso_max
    out = _spans_record("metal-xray", "timeline", _src(path), spans)
    if dispatches:
        out["meta"]["dispatches"] = dispatches
        out["meta"]["counter_meta_dispatches"] = counter_meta
        if 0 < counter_meta < dispatches:
            out["flags"].append(f"{dispatches - counter_meta} of {dispatches} dispatches carry no "
                                f"MTL4 counter metadata: per-dispatch evidence is partial, not absent")
    for name, (threads, pso_max) in capped.items():
        out["flags"].append(f"{name}: dispatch asks {threads} threads/threadgroup against "
                            f"pso_max_threads={int(pso_max)} — the pipeline caps the threadgroup")
    if dropped:
        out["flags"].append(f"{dropped} dispatch counter records dropped: per-kernel totals undercount")
    if bad:
        out["flags"].append(f"{bad} unreadable lines skipped")
    if badrec:
        out["flags"].append(f"{badrec} record(s) skipped: a declared time was not a number")
    return out

# ---------------------------------------------------------------------------
# omarchy-mlx per-op census (analysis-*.json)
# ---------------------------------------------------------------------------

def _omarchy_census(d, path):
    src = _src(path)
    out = {"tool": "omarchy-mlx", "kind": "op-census", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    steady = d.get("steady") or {}
    top = d.get("top_kernels_by_gpu_ms") or []
    total_ms = steady.get("gpu_ms_total") or sum(t[1] for t in top if len(t) > 1 and _finite(t[1]))
    if _finite(total_ms) and total_ms:
        for name, ms, *rest in top[:12]:
            if not _finite(ms):
                continue
            count = rest[0] if rest else None
            share = ms / total_ms
            out["attribution"].append(_att(
                "gpu", name, round(ms, 3), "gpu-ms", src,
                share=round(share, 4) if share else None,
                note=f"{count} dispatches" if count else None))
    busy = steady.get("gpu_busy_fraction")
    if _finite(busy):
        out["headroom"].append(_head("GPU busy fraction", busy * 100, 100.0, "%", src,
                                     note=f"steady tok/s {steady.get('tok_s_from_wall')}, "
                                          f"{steady.get('dispatches_per_token_median')} dispatches/token"))
    wall = steady.get("wall_ms_median")
    gpu = steady.get("gpu_ms_median")
    if wall and gpu and _finite(wall) and _finite(gpu):
        share = (wall - gpu) / wall if _finite(wall - gpu) else None
        out["attribution"].append(_att(
            "host", "host+submit share per token", round(wall - gpu, 3), "ms", src,
            prov="modeled", share=round(share, 4) if _finite(share) else None,
            note="wall median minus GPU median; rule: steady window"))
    out["meta"].update({"tok_s": steady.get("tok_s_from_wall"),
                        "tokens": d.get("tokens")})
    _diagnose_empty(out, "no usable op-census counters", ["steady", "top_kernels_by_gpu_ms"])
    return out
