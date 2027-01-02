"""Honeykrisp frame anatomy analyzer for `coreglass xray`: the submits, streams and programs of an
HK_FRAME_ANATOMY log.

Split out of ``xray_metal.py`` (G12); ``coreglass.xray`` re-exports the entry points."""

import re

from coreglass import kernel_counters, vulkan_stats
from coreglass.xray_common import _att, _comp, _counter, _head, _spans_record, _src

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


def _hk_stream(m, ln):
    """The fields that compute and render records share: identity, stage times, stamps and programs."""
    ts = _HKFA_TSNS.search(ln)
    us = {k: float(v) for k, v in _HKFA_US.findall(ln)}
    return {"s": int(m[1]), "cb": int(m[2]), "i": int(m[3]), "us": us,
            "ts": [int(t) for t in ts[1].split(",")] if ts else [], "progs": _HKFA_PROG.findall(ln)}


def _hk_parse(text):
    """Parse step: the records of the log as typed fields, or None when this is no anatomy log."""
    if " s=" not in text and "hk frame anatomy" not in text:
        return None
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
            submits.append({"s": int(m[1]), "dropped": int(m[6]), "result": int(m[8])})
            continue
        m = _HKFA_COMPUTE.match(ln) if c0 == "C" else None
        if m:
            # precompute programs are a real counter surface but unmodeled —
            # record their dispatch counts verbatim as observations.
            for prog, d, t in _HKFA_PRE.findall(ln):
                observations.append(
                    {"what": "precompute dispatch",
                     "stream": f"s{m[1]}.{m[2]}.{m[3]}",
                     "values": [f"program {prog}: {d} dispatch(es)"
                                + (f", {t} threads" if t else ", indirect")]})
            stream = _hk_stream(m, ln)
            streams.append({**stream, "kind": "C", "dispatches": int(m[4]), "matrix": m[10] == "1",
                            "dur_us": stream["us"].get("dur_us")})
            continue
        m = _HKFA_RENDER.match(ln) if c0 == "R" else None
        if m:
            # render stamps are vtx start, vtx end, frag start, frag end
            stream = _hk_stream(m, ln)
            streams.append({**stream, "kind": "R", "matrix": False, "dur_us": stream["us"].get("total_us")})
    if not header and len(streams) + len(submits) < 2:
        return None
    return {"header": header, "end": end, "submits": submits, "streams": streams,
            "observations": observations, "unmodeled": unmodeled}


def _hk_spans(streams):
    """Measure step: (timed spans, ns in NAX streams, number of timed NAX streams).

    ts_ns stamps write 0 for "not written" — a stage with a missing stamp is
    dropped from the range, never read as epoch 0."""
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
        if st["matrix"]:
            name += " [NAX]"
            nax_ns += t[1] - t[0]
            nax_timed += 1
        spans.append(("gpu", name, ranges[0][0], ranges[-1][1] - ranges[0][0]))
    return spans, nax_ns, nax_timed


def _hk_programs(streams):
    """Measure step: one entry per program, the one with the most instructions first.

    Matrix use belongs to the stream. Its flag does not identify the program that used NAX."""
    progs = {}
    for st in streams:
        for kind, h, d, i, g, t, sp, sc, ss, n, w, x in st["progs"]:
            entry = progs.setdefault((kind, h), {"kind": kind, "hash": h, "instrs": int(i),
                                                 "gprs": int(g), "threads": int(t),
                                                 "spill": int(sp),
                                                 "scratch": int(sc) if sc != "" else None,
                                                 "ss": None, "n": None, "w": None,
                                                 "x": None,
                                                 "draws": 0, "streams": 0, "matrix": False})
            entry["draws"] += int(d)
            entry["streams"] += 1
            entry["matrix"] = entry["matrix"] or st["matrix"]
            # Per-occurrence launch fields aggregate across streams — the same
            # binary can be dispatched with different geometry each time.
            if ss != "":
                entry["ss"] = max(entry["ss"] or 0, int(ss))
            for key, val in (("n", n), ("w", w), ("x", x)):
                if val != "":
                    entry[key] = (entry[key] or 0) + int(val)
    return sorted(progs.values(), key=lambda p: -p["instrs"])


def _hk_scratch(p):
    return f"{p['scratch']} B scratch" if p["scratch"] is not None else "scratch not reported"


def _hk_program_rows(progs, src):
    """Measure step: (attribution rows, kernel counters) of the programs."""
    rows, kernels = [], []
    for p in progs:
        label = f"{p['kind']} program {p['hash']}"
        nax = ", on a NAX stream" if p["matrix"] else ""
        extra = (f", {p['n']} thr x {p['w']} grp, indirect x{p['x']}" if p["n"] is not None
                 else (f", sample-shading x{p['ss']}" if p["ss"] else ""))
        rows.append(_att(
            "gpu", label, p["instrs"], "instrs", src,
            note=f"{p['gprs']} gprs, {p['threads']} threads, {p['spill']} spill-ops, "
                 f"{_hk_scratch(p)}, {p['draws']} draws{nax}{extra}"))
        resources = vulkan_stats.shader_resources("agx", p, p["spill"]) if p["kind"] == "cs" else None
        kernels.extend(kernel_counters.kernel(
            label, src, ident=p["hash"], registers=p["gprs"], max_threads=p["threads"],
            spill_ops=p["spill"], scratch_bytes=p["scratch"], instructions=p["instrs"], resources=resources))
    return rows, kernels


def _hk_flags(log, progs):
    """Verdict step: spilling programs, NAX use, failed submits and lost records."""
    flags = [f"{p['kind']} program {p['hash']}: {p['spill']} spill-ops, "
             f"{_hk_scratch(p)} — register pressure spills to memory" for p in progs if p["spill"]]
    matrix = [s for s in log["streams"] if s["matrix"]]
    if matrix:
        flags.append(f"{len(matrix)} compute stream(s) use the NAX matrix engine "
                     f"({sum(s['dispatches'] for s in matrix)} dispatches)")
    for s in log["submits"]:
        if s["result"]:
            flags.append(f"submit s={s['s']} finished result={s['result']}")
        if s["dropped"]:
            flags.append(f"submit s={s['s']} dropped {s['dropped']} anatomy record(s)")
    end = log["end"]
    if end and (end[3] != "0" or end[4] != "0" or end[5] != "0"):
        flags.append(f"anatomy ring lost records: unretired={end[3]} notes={end[4]} dropped={end[5]}")
    return flags


def _hk_evidence(log, progs):
    """What the log names and this reader does not model (#14477), or None.

    vs programs emit no :sc tail, so their scratch bytes are an explicit
    unknown, never a silent zero."""
    unknowns = []
    if log["unmodeled"]:
        unknowns.append({"what": "unmodeled anatomy record fields",
                         "values": sorted(log["unmodeled"])})
    no_scratch = sorted(p["hash"] for p in progs if p["scratch"] is None)
    if no_scratch:
        unknowns.append({"what": "program scratch bytes not emitted",
                         "values": no_scratch})
    if not log["observations"] and not unknowns:
        return None
    return {"observations": log["observations"], "unknowns": unknowns,
            "limitations": [("vs= program tails carry no :sc "
                             "scratch counter; sync/barrier and "
                             "render-pass fields are named but "
                             "not interpreted")]}


def _hk_anatomy(text, path):
    """An HK_FRAME_ANATOMY log: Honeykrisp's sampled-submit profiler (the
    Borealis lane's capture). Compute records flag NAX (cooperative-matrix)
    streams and bind each program's instr/gpr/thread/spill counters to the
    dispatch that ran it; render records do the same per stage."""
    log = _hk_parse(text)
    if log is None:
        return None
    src = _src(path)
    header, end, streams = log["header"], log["end"], log["streams"]
    # Timed spans go through the shared decode: per-track busy share and the
    # top stream names as attribution, in the usual (track, name, ts, dur) ns.
    spans, nax_ns, nax_timed = _hk_spans(streams)
    out = _spans_record("honeykrisp", "frame-anatomy", src, spans)
    if header:
        out["meta"].update({"chip": header[1], "chip_id": f"0x{header[2]}",
                            "ts_hz": int(header[3]), "every": int(header[4]),
                            "ts_mode": header[5]})
    progs = _hk_programs(streams)
    rows, kernels = _hk_program_rows(progs, src)
    out["attribution"].extend(rows)
    if kernels:
        out["kernels"] = kernels
    out["flags"].extend(_hk_flags(log, progs))
    compute = [s for s in streams if s["kind"] == "C"]
    matrix = [s for s in compute if s["matrix"]]
    if nax_timed:
        out["attribution"].append(_counter(
            "gpu", "nax_stream_time_ns", "Time in NAX streams", nax_ns, "ns", src,
            note=f"Sum of {nax_timed} of {len(matrix)} sampled matrix streams with both GPU timestamps"))
    if compute:
        out["attribution"].append(_counter(
            "gpu", "nax_stream_dispatches", "Dispatches in NAX streams",
            sum(s["dispatches"] for s in matrix), "dispatches", src,
            note="All dispatches on sampled matrix=1 streams, including any non-matrix work"))
        out["headroom"].append(_head(
            "NAX matrix stream share", round(100.0 * len(matrix) / len(compute), 1), 100.0, "%", src,
            prov="measured", note=f"{len(matrix)} of {len(compute)} compute streams carry the "
                                  "matrix=1 flag (DRM_ASAHI_COMPUTE_USES_MATRIX)"))
    if progs:
        spill_free = sum(1 for p in progs if not p["spill"])
        out["headroom"].append(_head(
            "spill-free program share", round(100.0 * spill_free / len(progs), 1), 100.0, "%", src,
            prov="modeled", note=f"{spill_free} of {len(progs)} unique programs show zero spill-ops"))
    total_us = sum(s["dur_us"] for s in streams if s["dur_us"] is not None)
    out["meta"].update({"submits": len(log["submits"]), "streams": len(streams),
                        "compute_streams": len(compute), "render_streams": len(streams) - len(compute),
                        "matrix_streams": len(matrix), "programs": len(progs),
                        "dispatches": sum(s["dispatches"] for s in compute),
                        "stream_time_us": round(total_us, 1) if total_us else None,
                        "sampled": int(end[2]) if end else None,
                        "unretired": int(end[3]) if end else None})
    out["compile"] = [_comp("gpu", label, value, unit, src) for label, value, unit in (
        ("sampled submits", len(log["submits"]), "submits"),
        ("stream records", len(streams), "streams"),
        ("NAX (matrix) compute streams", len(matrix), "streams"),
        ("unique programs", len(progs), "programs"),
        ("program spill ops", sum(p["spill"] for p in progs), "ops"),
        ("largest program gpr count", max((p["gprs"] for p in progs), default=0), "gprs"),
        ("total stream time", round(total_us, 1), "us")) if value or unit in ("streams", "submits")]
    evidence = _hk_evidence(log, progs)
    if evidence:
        out["evidence"] = evidence
    return out
