#!/usr/bin/env python3
"""ABBA benchmark: multi-capture report ingest, serial dict-pass pipeline vs the shipped path.

A = `_ref_load` — the pre-change chain kept verbatim below: each capture's
`_records` parse ran once for `capture()` and again inside `phases()`, both
functions re-scanned the sample list once per row/field, and `model.load`
merged captures one at a time.

B = `build.load(items)` — stat-fingerprint memos mean a capture's JSON is
parsed once per file version for every consumer, one transposing pass feeds
every row/stat column, span slicing is a bisect over sample times, and the
captures themselves parse in a fork pool (the ordered merge is unchanged).

Rounds run A B B A so cache warmth and clock drift land on both sides evenly.
Every round asserts the merged bundles are identical — a report that reads
different counters is not a report.

Usage: tools/bench_report_ingest.py [captures = 4] [samples per capture = 12000] [rounds = 3]
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import build, model, remote

_REF_COLS = 320


def _ref_bins(values, cols):  # unchanged ingest._bins, kept here so the chain stands alone
    n = len(values)
    if n <= cols:
        return values
    return [sum(values[n * i // cols:n * (i + 1) // cols]) / max(n * (i + 1) // cols - n * i // cols, 1)
            for i in range(cols)]


def _ref_records(capture):  # verbatim pre-change remote._records
    name = Path(capture).name
    try:
        lines = [json.loads(ln) for ln in Path(capture).read_text().splitlines() if ln.strip()]
    except OSError as e:
        raise SystemExit(f"{name}: {e.strerror}") from None
    except ValueError:
        raise SystemExit(f"{name}: not a capture, or a damaged one: a line is no JSON") from None
    lines = [m for m in lines if isinstance(m, dict)]
    if not any(isinstance(m.get("meta"), dict) for m in lines):
        raise SystemExit(f"{name}: not a capture: no meta line")
    return lines


def _ref_phases(capture):  # verbatim pre-change remote.phases
    lines = _ref_records(capture)
    meta = next(m["meta"] for m in lines if "meta" in m)
    samples = [m for m in lines if "cpu" in m]
    if not samples:
        raise SystemExit(f"{Path(capture).name}: no samples, the recording ended before the first one")
    tokens = {m["tokens"]["label"]: m["tokens"]["t"] for m in lines if "tokens" in m}
    manifest = Path(capture).with_suffix(".run.json")
    steps = json.loads(manifest.read_text())["steps"] if manifest.exists() else []
    if steps:
        spans = [(s["label"], s["t_start"], s["t_end"]) for s in steps]
    else:
        marks = [m for m in lines if "mark" in m]
        ends = [m["t"] for m in marks[1:]] + [samples[-1]["t"]]
        spans = [(m["mark"], m["t"], z) for m, z in zip(marks, ends) if m["mark"] != "idle"]
    p_cpus, e_cpus = remote.cpu_split(meta)
    rail = next((r for r in meta["rails"] if "heatpipe" in r.lower()), None)
    system = next((r for key in ("total system", "ac input", "heatpipe") for r in meta["rails"] if key in r.lower()), None)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 3) if xs else None

    def within(a, z, pad=0.5):
        return [s for s in samples if a + pad < s["t"] < z - pad]

    def summarize(label, a, z):
        ss = within(a, z)
        sy = lambda k: mean([s.get("sys", {}).get(k) for s in ss])
        pr = lambda k: mean([s.get("proc", {}).get(k) for s in ss])
        row = {"phase": label, "n": len(ss), "seconds": round(z - a, 1),
               "p_busy": mean([mean([s["cpu"][i] for i in p_cpus]) for s in ss]),
               "e_busy": mean([mean([s["cpu"][i] for i in e_cpus]) for s in ss]) if e_cpus else None,
               "gpu_fw_irq_s": mean([s["irq"].get("gpu_fw", 0.0) for s in ss]) if "gpu_fw" in meta["irq"] else None,
               "heatpipe_w": mean([s["w"].get(rail) for s in ss]) if rail else None,
               "ctx_s": sy("ctx_s"), "run_q": sy("run"), "disk_rd_mb_s": sy("rd_mb_s"), "majflt_s": sy("majflt_s"),
               "proc_cpu": pr("cpu"), "proc_wait": pr("wait")}
        for e in meta.get("engines", []):
            row[f"{e}_busy"] = mean([s.get("eng", {}).get(e, {}).get("busy", 0.0) for s in ss])
            row[f"{e}_jobs_s"] = mean([s.get("eng", {}).get(e, {}).get("jobs_s", 0.0) for s in ss])
        if not any(e.startswith("gpu") for e in meta.get("engines", [])) and meta.get("gpus"):
            gvals = [max((s["gpu"][g]["busy_pct"] / 100 for g in meta["gpus"]
                          if s.get("gpu", {}).get(g, {}).get("busy_pct") is not None), default=None) for s in ss]
            row["gpu_busy"] = mean(gvals)
        return row

    results = []
    for s in steps:
        if "result" not in s:
            continue
        r, t = dict(s["result"]), tokens.get(s["label"], [])
        dec = within(t[1], t[-1], pad=0) if len(t) > 2 else []
        tps = r.get("decode_tok_s") or 0
        watts = mean([x["w"].get(system) for x in dec]) if system else None
        cpu = mean([x.get("proc", {}).get("cpu") for x in dec])
        r.update({"label": s["label"], "kernel_warnings": len(s.get("kernel", [])), "decode_samples": len(dec),
                  "system_w": watts, "j_per_token": round(watts / tps, 3) if watts and tps else None,
                  "host_cpu_ms_per_token": round(cpu / tps * 1000, 2) if cpu is not None and tps else None,
                  "weights_gb_s_modeled": round(r["weights_gb"] * tps, 1) if r.get("weights_gb") and tps else None,
                  "token_gap_ms_p50_p99": None if r.get("stream_chunks", len(t)) < 0.9 * r.get("gen_tokens", len(t))
                  else remote._pcts([(b - a) * 1000 for a, b in zip(t[1:], t[2:])])})
        results.append(r)
    first = spans[0][1] if spans else samples[-1]["t"]
    return {"host": meta["host"], "engines": meta.get("engines", []), "gpus": meta.get("gpus", []),
            "system_rail": system,
            "phases": [summarize("idle", samples[0]["t"], first)] + [summarize(*s) for s in spans],
            "results": results}


def _ref_capture(path, cols=_REF_COLS):  # verbatim pre-change ingest.capture
    lines = _ref_records(path)
    meta = next(m["meta"] for m in lines if "meta" in m)
    samples = [m for m in lines if "cpu" in m]
    if not samples:
        raise SystemExit(f"{path}: no samples")
    rows = []
    for c in sorted(meta["clusters"], key=lambda c: -c["max_khz"]):
        rows += [{"label": f"{c['label']}·{cpu}", "group": c["label"], "lane": "cpu",
                  "values": _ref_bins([s["cpu"][cpu] for s in samples], cols)} for cpu in c["cpus"]]
    k = max(round(meta["hz"]), 1)
    engines = meta.get("engines", [])
    for e in engines:
        rows.append({"label": f"{e.upper()} busy", "group": e.upper(), "lane": e,
                     "values": _ref_bins([s.get("eng", {}).get(e, {}).get("busy", 0.0) for s in samples], cols)})
    for g in meta.get("gpus", []):
        vals = [s.get("gpu", {}).get(g, {}).get("busy_pct") for s in samples]
        present = [v / 100 for v in vals if v is not None]
        if present:
            rows.append({"label": f"{g} busy", "group": "GPU", "lane": "gpu",
                         "values": _ref_bins(present, cols)})
    for name in meta["irq"]:
        if name == "gpu_fw" and any(e.startswith("gpu") for e in engines):
            continue
        raw = [s["irq"].get(name, 0.0) for s in samples]
        rate = [sum(raw[max(0, i - k + 1):i + 1]) / len(raw[max(0, i - k + 1):i + 1]) for i in range(len(raw))]
        top = max(sorted(rate)[int(0.95 * (len(rate) - 1))], 30.0)
        rows.append({"label": "GPU fw" if name == "gpu_fw" else name, "group": "GPU" if name == "gpu_fw" else "ANE",
                     "lane": "gpu" if name == "gpu_fw" else "ane",
                     "values": _ref_bins([min(r / top, 1.0) for r in rate], cols), "p95_per_s": top})
    tot = {}
    for s in samples:
        for tid, name, busy, _ in s.get("proc", {}).get("threads", []):
            tot[(tid, name)] = tot.get((tid, name), 0.0) + busy
    for tid, name in sorted(tot, key=lambda k: -tot[k])[:3]:
        rows.append({"label": f"host·{name}", "group": "HOST", "lane": "queue", "values": _ref_bins(
            [next((b for t, _, b, _ in s.get("proc", {}).get("threads", []) if t == tid), 0.0) for s in samples],
            cols)})
    toks = [t for m in lines if "tokens" in m for t in m["tokens"]["t"]]
    if toks:
        span = (samples[-1]["t"] - samples[0]["t"]) / cols
        hist = [0] * cols
        for t in toks:
            hist[min(cols - 1, max(0, int((t - samples[0]["t"]) / span)))] += 1
        top = max(hist)
        rows.append({"label": "tokens", "group": "TOKENS", "lane": "sync",
                     "values": [round(h / top, 3) for h in hist]})
    t0 = samples[0]["t"]
    src = Path(path).name
    step = max(len(samples) // 300, 1)
    rails = [r for r in meta["rails"] if any(s["w"].get(r, 0.0) > 0 for s in samples)][:4]
    watts = {r: [(s["t"], s["w"][r]) for s in samples if r in s["w"]] for r in rails}
    power = [{"label": f"{rail} · {meta['host']}", "component": "soc", "unit": "W",
              "metric": "hwmon power (live capture)", "host": meta["host"],
              "series": [[round(t - t0, 2), w] for t, w in watts[rail][::step]],
              "prov": "measured", "src": src} for rail in rails]

    def peak(series):
        sm = [sum(series[max(0, i - k + 1):i + 1]) / len(series[max(0, i - k + 1):i + 1]) for i in range(len(series))]
        return round(max(sm), 3)

    p_cpus, e_cpus = remote.cpu_split(meta)
    mean = lambda s, cs: sum(s["cpu"][c] for c in cs) / len(cs)
    geng = [e for e in engines if e.startswith("gpu")]
    gpu_busy = [max((s.get("eng", {}).get(e, {}).get("busy", 0.0) for e in geng), default=0.0)
                for s in samples] if geng else []
    gpu_busy += [s["gpu"][g]["busy_pct"] / 100
                 for g in meta.get("gpus", []) for s in samples
                 if s.get("gpu", {}).get(g, {}).get("busy_pct") is not None]
    stats = {
        "p_busy": peak([mean(s, p_cpus) for s in samples]) if p_cpus else None,
        "e_busy": peak([mean(s, e_cpus) for s in samples]) if e_cpus else None,
        "gpu_irq": peak([s["irq"].get("gpu_fw", 0.0) for s in samples]) if "gpu_fw" in meta["irq"] else None,
        "gpu_busy": peak(gpu_busy) if gpu_busy else None,
        "ane_busy": peak([max((s.get("eng", {}).get(e, {}).get("busy", 0.0)
                              for e in engines if e.startswith("ane")), default=0.0)
                          for s in samples]) if any(e.startswith("ane") for e in engines)
        else None,
        "rails": {r: peak([w for _, w in watts[r]]) for r in rails},
        "temp_max": max((v for s in samples for v in s["c"].values()), default=None),
    }
    clockable = [c for c in sorted(meta["clusters"], key=lambda c: -c["max_khz"])[:4] if c["max_khz"]]
    return {"schema": "coreglass/v1", "power": power, "sources": [src], "capture": {
        "host": meta["host"], "model": meta.get("model", ""), "kernel": meta["kernel"], "hz": meta["hz"],
        "seconds": round(samples[-1]["t"] - t0, 1), "n": len(samples), "rows": rows, "stats": stats,
        "clocks": {c["label"]: _ref_bins([s["khz"].get(c["label"], 0) / 1e6 for s in samples], cols)
                   for c in clockable},
        "max_ghz": max(c["max_khz"] for c in clockable) / 1e6 if clockable else None,
        "marks": [{"t": round(m["t"] - t0, 2), "label": m["mark"]} for m in lines if "mark" in m],
        "run": _ref_phases(path), "prov": "measured", "src": src}}


def _ref_resolve(item):
    return _ref_capture(item) if str(item).endswith(".jsonl") else item


def _ref_load(items):  # the pre-change build.load: resolve each input serially, then merge
    return model.merge(model.load_part(_ref_resolve(i)) for i in items)


def gen_capture(path, n=12000, hz=10, seed=7, steps=8):
    """A synthetic `coreglass live` capture + .run.json manifest with the sampler's shape."""
    rng = random.Random(seed)
    clusters = [{"name": "policy0", "label": "E", "cpus": [0, 1, 2, 3], "max_khz": 2000000},
                {"name": "policy4", "label": "P", "cpus": [4, 5, 6, 7], "max_khz": 3200000}]
    rails = ["heatpipe", "total system", "AC input", "battery"]
    irqs = ["gpu_fw", "ane0", "ane1"]
    engines, gpus = ["gpu", "ane"], ["card0"]
    meta = {"meta": {"host": f"lab-{seed}", "system": "Linux", "kernel": "6.12.0", "model": "Mac", "hz": hz,
                     "ncpu": 8, "clusters": clusters, "rails": rails, "temps": ["soc", "gpu"], "irq": irqs,
                     "engines": engines, "gpus": gpus, "started": 0.0, "accel": []}}
    marks = [("idle", 0, n // (steps + 2))] + [(f"step{i}", (i + 1) * n // (steps + 2), (i + 2) * n // (steps + 2))
                                             for i in range(steps)]
    lines = [json.dumps(meta)]
    for i in range(n):
        t = i / hz
        s = {"t": round(t, 3), "cpu": [round(rng.random(), 3) for _ in range(8)],
             "khz": {"E": rng.randint(1000000, 2000000), "P": rng.randint(1500000, 3200000)},
             "w": {r: round(rng.uniform(2, 40), 2) for r in rails},
             "c": {"soc": round(rng.uniform(30, 60), 1), "gpu": round(rng.uniform(30, 70), 1)},
             "irq": {k: round(rng.uniform(0, 5000), 1) for k in irqs},
             "psi": {"some": 0.1}, "mem_gb": 12.3,
             "sys": {"ctx_s": rng.uniform(0, 2000), "run": rng.uniform(0, 20),
                     "rd_mb_s": rng.uniform(0, 500), "majflt_s": rng.uniform(0, 10)},
             "eng": {e: {"busy": round(rng.random(), 3), "jobs_s": round(rng.uniform(0, 20), 1)} for e in engines},
             "gpu": {"card0": {"busy_pct": round(rng.uniform(0, 100), 1)}},
             "proc": {"pid": 1, "name": "llm", "cpu": round(rng.uniform(0, 4), 2), "wait": 0.1, "nthreads": 8,
                      "threads": [[tid, f"thr{tid}", round(rng.uniform(0, 1), 2), 0.0] for tid in range(20)]}}
        lines.append(json.dumps(s))
    for lb, a, _ in marks[1:]:
        lines.append(json.dumps({"t": a / hz, "mark": lb}))
    lines.append(json.dumps({"tokens": {"label": "step3",
                                        "t": [3 * n / (steps + 2) / hz + i * 0.05 for i in range(400)]}}))
    Path(path).write_text("\n".join(lines) + "\n")
    Path(path).with_suffix(".run.json").write_text(json.dumps({"steps": [
        {"label": lb, "t_start": a / hz, "t_end": z / hz,
         "result": {"decode_tok_s": 12.5, "gen_tokens": 100, "stream_chunks": 100}}
        for lb, a, z in marks[1:]]}))
    return path


def main():
    ncap = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    tmp = Path("/tmp/coreglass-bench-report")
    tmp.mkdir(exist_ok=True)
    items = [str(gen_capture(tmp / f"cap{i}.jsonl", n=n, seed=10 + i)) for i in range(ncap)]
    print(f"{ncap} captures x {n} samples -> {tmp}")

    def arm_a():
        return _ref_load(items)

    def arm_b():
        remote._RECORDS_MEMO.clear()
        remote._PHASES_MEMO.clear()
        return build.load(items)

    ta, tb = [], []
    for r in range(rounds):
        ref = new = None
        for arm, acc in ((arm_a, ta), (arm_b, tb), (arm_b, tb), (arm_a, ta)):
            t0 = time.perf_counter()
            got = arm()
            acc.append(time.perf_counter() - t0)
            if acc is ta:
                ref = got
            else:
                new = got
            if ref is not None and new is not None:
                assert ref == new, f"round {r}: merged bundles differ"
    ma, mb = statistics.median(ta), statistics.median(tb)
    print(f"serial  : {ma * 1000:.0f} ms median / {ncap}-capture load  ({[f'{x:.1f}s' for x in ta]})")
    print(f"pooled  : {mb * 1000:.0f} ms median / {ncap}-capture load  ({[f'{x:.1f}s' for x in tb]})")
    print(f"speedup : {ma / mb:.2f}x")


if __name__ == "__main__":
    main()
