"""Adapters: receipts -> coreglass/v1 bundle (prov "measured").

Formats parsed (all real, see docs/DESIGN.md):
  HostProfile run dir   hp-<label>.json, host-split.json, staircase.jsonl
  GemvBw window dir     <op>.ndjson ("pat" records: null_* vs contiguous_* arms), env.txt
  ANE run dir           enc-*.log lines "exec ms over N calls: min .. median .. max .."
  Live capture          captures/*.jsonl written by `coreglass live` (sampler.py lines)
"""

import json
import math
import os
import re
import statistics
from pathlib import Path

from . import remote


def _finite(value: str) -> float | None:
    """A torn log line must not kill the ingest: reject what float refuses or
    what parses to nan/inf (a torn "1.23.45" would raise; "nan"/"1e400" would
    poison every downstream median and series)."""
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _finite_row(line: str) -> list[float] | None:
    """A power-tsv row needs at least two finite columns; anything else is a
    torn write and is skipped whole."""
    parts = line.split()
    if len(parts) < 2:
        return None
    row = [_finite(part) for part in parts]
    if None in row:
        return None
    return row

LAB_ROOT_ENV = "COREGLASS_LAB_ROOT"


def newest(root, pattern):
    hits = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime)
    return hits[-1].parent if hits else None


def _bins(values, cols):
    n = len(values)
    if n <= cols:
        return values
    return [sum(values[n * i // cols:n * (i + 1) // cols]) / max(n * (i + 1) // cols - n * i // cols, 1)
            for i in range(cols)]


def _slide_mean(series, k):
    """Per-index mean of the last k values (window [i-k+1, i]), the sampler's smoothing."""
    out = []
    for i in range(len(series)):
        a = max(0, i - k + 1)
        out.append(sum(series[a:i + 1]) / (i + 1 - a))
    return out


def capture(path, cols=320):
    """A `coreglass live` capture -> measured per-core rows, marks, and power series."""
    lines = remote._records(path)
    meta, samples, marks, toks = None, [], [], []
    for m in lines:  # one bucketing pass instead of one scan per record kind;
        # a line may carry several kinds, so the tests are independent ifs
        if "cpu" in m:
            samples.append(m)
        if "meta" in m and meta is None:
            meta = m["meta"]
        if "mark" in m:
            marks.append(m)
        if "tokens" in m:
            toks += m["tokens"]["t"]
    if not samples:
        raise SystemExit(f"{path}: no samples")
    engines = meta.get("engines", [])
    gpus = meta.get("gpus", [])
    cluster_cpus = sorted({cpu for c in meta["clusters"] for cpu in c["cpus"]})
    # One pass transposes every counter the rows and stats need; each column keeps sample order.
    cpu_cols = {cpu: [] for cpu in cluster_cpus}
    khz_cols = {c["label"]: [] for c in meta["clusters"]}
    watts = {r: [] for r in meta["rails"]}
    irq_cols = {name: [] for name in meta["irq"]}
    eng_busy = {e: [] for e in engines}
    gpu_cols = {g: [] for g in gpus}
    p_cpus, e_cpus = remote.cpu_split(meta)
    pb_col, eb_col = [], []
    temp_max, tot, ts = None, {}, []
    for s in samples:
        ts.append(s["t"])
        cpu = s["cpu"]
        for c in cluster_cpus:
            cpu_cols[c].append(cpu[c])
        if p_cpus:
            pb_col.append(sum(cpu[c] for c in p_cpus) / len(p_cpus))
        if e_cpus:
            eb_col.append(sum(cpu[c] for c in e_cpus) / len(e_cpus))
        khz = s["khz"]
        for label in khz_cols:
            khz_cols[label].append(khz.get(label, 0) / 1e6)
        w = s["w"]
        for r in watts:
            if r in w:
                watts[r].append((s["t"], w[r]))
        for v in s["c"].values():
            temp_max = v if temp_max is None or v > temp_max else temp_max
        irq = s["irq"]
        for name in irq_cols:
            irq_cols[name].append(irq.get(name, 0.0))
        eng = s.get("eng", {})
        for e in eng_busy:
            eng_busy[e].append(eng.get(e, {}).get("busy", 0.0))
        gpu = s.get("gpu", {})
        for g in gpu_cols:
            gpu_cols[g].append(gpu.get(g, {}).get("busy_pct"))
        for tid, name, busy, _ in s.get("proc", {}).get("threads", []):
            tot[(tid, name)] = tot.get((tid, name), 0.0) + busy
    rows = []
    for c in sorted(meta["clusters"], key=lambda c: -c["max_khz"]):
        rows += [{"label": f"{c['label']}·{cpu}", "group": c["label"], "lane": "cpu",
                  "values": _bins(cpu_cols[cpu], cols)} for cpu in c["cpus"]]
    k = max(round(meta["hz"]), 1)
    for e in engines:
        rows.append({"label": f"{e.upper()} busy", "group": e.upper(), "lane": e,
                     "values": _bins(eng_busy[e], cols)})
    for g in gpus:
        # Cards without a busy counter (xe/i915/nouveau sysfs) emit no busy_pct;
        # absent stays absent — a missing counter is not a measured 0%.
        present = [v / 100 for v in gpu_cols[g] if v is not None]
        if present:
            rows.append({"label": f"{g} busy", "group": "GPU", "lane": "gpu",
                         "values": _bins(present, cols)})
    for name in meta["irq"]:
        if name == "gpu_fw" and any(e.startswith("gpu") for e in engines):
            continue
        rate = _slide_mean(irq_cols[name], k)
        top = max(sorted(rate)[int(0.95 * (len(rate) - 1))], 30.0)
        rows.append({"label": "GPU fw" if name == "gpu_fw" else name, "group": "GPU" if name == "gpu_fw" else "ANE",
                     "lane": "gpu" if name == "gpu_fw" else "ane",
                     "values": _bins([min(r / top, 1.0) for r in rate], cols), "p95_per_s": top})
    top_threads = sorted(tot, key=lambda k: -tot[k])[:3]
    thr_cols = {tid: [] for tid, _ in top_threads}
    for s in samples:  # one {tid: busy} lookup per sample, not one scan per tracked thread
        busy_of = {t: b for t, _, b, _ in s.get("proc", {}).get("threads", [])}
        for tid, _ in top_threads:
            thr_cols[tid].append(busy_of.get(tid, 0.0))
    for tid, name in top_threads:
        rows.append({"label": f"host·{name}", "group": "HOST", "lane": "queue",
                     "values": _bins(thr_cols[tid], cols)})
    if toks:
        span = (ts[-1] - ts[0]) / cols
        hist = [0] * cols
        for t in toks:
            hist[min(cols - 1, max(0, int((t - ts[0]) / span)))] += 1
        top = max(hist)
        rows.append({"label": "tokens", "group": "TOKENS", "lane": "sync", "values": [round(h / top, 3) for h in hist]})
    t0 = ts[0]
    src = Path(path).name
    step = max(len(samples) // 300, 1)
    rails = [r for r in meta["rails"] if any(w > 0 for _, w in watts[r])][:4]
    # A sample without a rail has no reading of it. Absent stays absent, as for a card's busy counter above.
    watts = {r: watts[r] for r in rails}
    power = [{"label": f"{rail} · {meta['host']}", "component": "soc", "unit": "W",
              "metric": "hwmon power (live capture)", "host": meta["host"],
              "series": [[round(t - t0, 2), w] for t, w in watts[rail][::step]],
              "prov": "measured", "src": src} for rail in rails]

    def peak(series):
        return round(max(_slide_mean(series, k)), 3)

    n, geng = len(samples), [e for e in engines if e.startswith("gpu")]
    gpu_busy = [max((eng_busy[e][i] for e in geng), default=0.0) for i in range(n)] if geng else []
    gpu_busy += [v / 100 for g in gpus for v in gpu_cols[g] if v is not None]
    stats = {
        "p_busy": peak(pb_col) if p_cpus else None,
        "e_busy": peak(eb_col) if e_cpus else None,
        "gpu_irq": peak(irq_cols["gpu_fw"]) if "gpu_fw" in meta["irq"] else None,
        "gpu_busy": peak(gpu_busy) if gpu_busy else None,
        "ane_busy": peak([max((eng_busy[e][i] for e in engines if e.startswith("ane")), default=0.0)
                          for i in range(n)]) if any(e.startswith("ane") for e in engines)
        else None,
        "rails": {r: peak([w for _, w in watts[r]]) for r in rails},
        "temp_max": temp_max,
    }
    # Clusters with max_khz 0 (the macOS pseudo-cluster) have an unknown clock,
    # not a 0 GHz one: emit no clock series and no max rather than divide by zero downstream.
    clockable = [c for c in sorted(meta["clusters"], key=lambda c: -c["max_khz"])[:4] if c["max_khz"]]
    return {"schema": "coreglass/v1", "power": power, "sources": [src], "capture": {
        "host": meta["host"], "model": meta.get("model", ""), "kernel": meta["kernel"], "hz": meta["hz"],
        "seconds": round(samples[-1]["t"] - t0, 1), "n": len(samples), "rows": rows, "stats": stats,
        "clocks": {c["label"]: _bins(khz_cols[c["label"]], cols) for c in clockable},
        "max_ghz": max(c["max_khz"] for c in clockable) / 1e6 if clockable else None,
        "marks": [{"t": round(m["t"] - t0, 2), "label": m["mark"]} for m in marks],
        "run": remote.phases(path), "prov": "measured", "src": src}}


def host_profile(run, root):
    out, src = {}, str(run.relative_to(root))
    hp = run / "hp-sanity.json"
    if not hp.exists():
        hp = max(run.glob("hp-*.json"), key=lambda p: p.stat().st_size, default=None)
    if hp:
        d = json.loads(hp.read_text())
        p = d["per_prompt"][0]
        corpus = Path(d["protocol"]["prompts_file"]).stem.replace("-prompts", "")
        out["host"] = {"kernel": d["meta"].get("kernel", ""), "runtime": d["meta"].get("mlx_dist_version", "")}
        out["request"] = {
            "label": f"{corpus} · {p['prompt_tokens']} prompt tok · {p['generated_tokens']} new tok ({d['meta']['label']})",
            "caption": "end to end",
            "phases": [
                {"name": "prefill + first token", "lane": "gpu", "ms": p["ttft_s"] * 1000, "prov": "measured",
                 "note": f"{p['ttft_tok_rate']:.0f} tok/s"},
                {"name": f"decode {p['generated_tokens']} tok", "lane": "gpu", "ms": p["decode_s"] * 1000,
                 "prov": "measured", "note": f"{p['decode_tok_rate']:.1f} tok/s"},
            ],
            "src": f"{src}/{hp.name}",
        }
    split = run / "host-split.json"
    if split.exists():
        s = json.loads(split.read_text())
        out["token"] = {
            "label": f"{run.parent.name} {run.name}", "total_ms": s["token_ms"], "n": s["n"],
            "parts": [{"name": "build", "lane": "cpu", "ms": s["build_ms"]},
                      {"name": "submit", "lane": "queue", "ms": s["submit_ms"]},
                      {"name": "GPU wait", "lane": "gpu", "ms": s["wait_ms"]}],
            "prov": "measured", "src": f"{src}/host-split.json",
        }
    stair = run / "staircase.jsonl"
    if stair.exists():
        out["staircase"] = [{"d1_ms": r["d1_ms"], "token_ms": r["token_ms"], "prov": "measured",
                             "src": f"{src}/staircase.jsonl"}
                            for r in map(json.loads, stair.read_text().splitlines()) if r]
    return out


def gemv_window(win, root):
    src = str(win.relative_to(root))
    kernels = []
    for f in sorted(win.glob("*.ndjson")):
        arms = {}
        for rec in map(json.loads, filter(None, f.read_text().splitlines())):
            if rec.get("k") == "pat":
                arms["null" if rec["arm"].startswith("null") else "contig"] = rec["med_wall_gb_s"]
        if "null" in arms and "contig" in arms:
            ratio = arms["contig"] / arms["null"]
            kernels.append({"op": f.stem, "null_gbs": arms["null"], "contig_gbs": arms["contig"],
                            "bound": "row geometry" if ratio > 1.15 else "near contiguous",
                            "prov": "measured", "src": f"{src}/{f.name}"})
    limits = []
    env = win / "env.txt"
    if env.exists():
        loads = [v for v in (_finite(m) for m in re.findall(r"load1=([\d.]+)", env.read_text())) if v is not None]
        psi = [v for v in (_finite(m) for m in re.findall(r"psi_cpu_avg10=([\d.]+)", env.read_text())) if v is not None]
        if loads:
            limits.append({"label": "Quiet-box load1 (max)", "value": max(loads), "limit": 0.5, "unit": "",
                           "prov": "measured", "src": f"{src}/env.txt"})
        if psi:
            limits.append({"label": "PSI cpu avg10 (max)", "value": max(psi), "limit": 1.0, "unit": "",
                           "prov": "measured", "src": f"{src}/env.txt"})
    return {"kernels": kernels, "limits": limits}


EXEC = re.compile(r"exec ms over (\d+) calls: .*?median ([\d.]+)")


def ane_run(run, root, macos_ms, label, host, rec_id=None):
    medians = [v for v in (_finite(m.group(2)) for f in sorted(run.glob("enc-*.log"))
               for m in EXEC.finditer(f.read_text())) if v is not None]
    if not medians:
        raise SystemExit(f"{run}: no 'exec ms over N calls' lines in enc-*.log")
    src = str(run.relative_to(root))
    power = []
    for f in sorted(run.glob("power-*.tsv")):
        rows = [row for row in (_finite_row(ln) for ln in f.read_text().splitlines() if ln.strip())
                if row is not None]
        if rows:
            step = max(len(rows) // 200, 1)
            power.append({"label": f.stem.removeprefix("power-"), "component": "soc",
                          "series": [[round(r[0] - rows[0][0], 3), round(r[1] / 1e6, 3)] for r in rows[::step]],
                          "unit": "W", "metric": "hwmon total power", "host": host,
                          "prov": "measured", "src": f"{src}/{f.name}"})
    return {"paired": [{"id": rec_id or f"ane.{run.name}", "component": "ane", "host": host, "label": label,
                        "linux_ms": round(statistics.median(medians), 3), "macos_ms": macos_ms,
                        "note": f"median of {len(medians)} run medians; macOS {macos_ms:g} ms from --ane-macos-ms",
                        "prov": "measured", "src": f"{src}/enc-*.log"}],
            "power": power}


def ingest(root=None, host_profile_dir=None, gemv_dir=None, ane_dir=None,
           ane_macos_ms=None, ane_label="ANE encoder", ane_host="?", ane_id=None):
    root = root or os.environ.get(LAB_ROOT_ENV)
    if not root:
        raise SystemExit(f"ingest-lab needs --root <artifacts dir> or ${LAB_ROOT_ENV}")
    root = Path(root).expanduser().resolve()  # inputs are resolved before relative_to(root)
    hp = Path(host_profile_dir) if host_profile_dir else newest(root, "*HostProfile*/*/host-split.json")
    gw = Path(gemv_dir) if gemv_dir else newest(root, "*GemvBw*/**/q.ndjson")
    bundle = {"schema": "coreglass/v1", "sources": []}
    for found, part in ((hp, lambda d: host_profile(d, root)), (gw, lambda d: gemv_window(d, root))):
        if found:
            for key, value in part(found.resolve()).items():
                bundle[key] = bundle.get(key, []) + value if isinstance(value, list) else value
            bundle["sources"].append(str(found.resolve().relative_to(root)))
    if ane_dir:
        if ane_macos_ms is None:
            raise SystemExit("--ane needs --ane-macos-ms: a Linux latency is only a gap next to its macOS pair")
        if not math.isfinite(ane_macos_ms) or ane_macos_ms <= 0:
            raise SystemExit("--ane-macos-ms must be a measured time above 0 ms")
        bundle.update(ane_run(Path(ane_dir).resolve(), root, ane_macos_ms, ane_label, ane_host, ane_id))
        bundle["sources"].append(str(Path(ane_dir).resolve().relative_to(root)))
    return bundle
