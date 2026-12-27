#!/usr/bin/env python3
"""Benchmark: parse-cache on the xray report path vs a full re-parse.

The CI diff gate diffs the same before/after receipt pair on every push while
other rows evolve; each run paid two full ingest chains (raw receipt -> rows).
With the parse cache the first caller still parses, and everyone after pays
one blake2b-128 over the receipt bytes plus a small JSON read.

Method: a synthetic but structurally real chrome-trace receipt (N GPU
dispatch events with the fields `_chrome_trace` consumes) is written once;
then

  A  load_report(path)              — the uncached parse (today's path)
  B  load_report(path, cache_dir=)  — first call parses and fills the cache,
                                      later calls are cache hits

The two reports must be identical (== on the dicts; the cached copy is the
same object graph json round-tripped). Rounds run A B B A so clock drift and
FS warmth land on both sides. The second half measures the *diff* loop the
gate actually runs: two reports, diff twice, cache on vs off.

Usage: tools/bench_xray_report_cache.py [trace events = 20000] [rounds = 4]
"""
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import xray


def _build_trace(events, seed=17):
    """A chrome-trace-shaped dispatch capture: per-event ts/dur/name/tid/pid
    with the args `_chrome_trace` reads (kernel names, queue, dispatch ids).
    Structure mirrors `xcounters`-style GPU timelines: a few thousand real
    dispatches, not a toy list."""
    import random
    rng = random.Random(seed)
    kernels = ["qmm_coopmat_m16", "kslab_copy_page", "rope_phase_fused",
               "sdpa_kvarn_k4v2", "moe_gate_topk", "kv_downshift_pack"]
    evs = []
    t_us = 1_000_000
    for i in range(events):
        k = kernels[i % len(kernels)]
        dur = rng.randrange(4, 400)
        evs.append({"ph": "X", "name": k, "cat": "gpu_op", "pid": 1, "tid": 1 + i % 8,
                    "ts": t_us, "dur": dur,
                    "args": {"queue": i % 3, "seq": i, "grid": [rng.randrange(64, 4096), 1, 1],
                             "wg": 64, "bytes_read": dur * 97, "bytes_written": dur * 31}})
        t_us += dur + rng.randrange(1, 30)
    return {"traceEvents": evs, "displayTimeUnit": "ns", "meta_cpu-count": 16}


def _write_receipt(folder, name, doc):
    p = Path(folder) / name
    p.write_text(json.dumps(doc))
    return p


def _median(fn, rounds):
    times = []
    value = None
    for _ in range(rounds):
        t0 = time.perf_counter()
        value = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), value


def main():
    events = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    with tempfile.TemporaryDirectory(prefix="xray-cache-bench-") as td:
        folder = Path(td)
        receipt = _write_receipt(folder, "dispatch-trace.json", _build_trace(events))
        size_kb = receipt.stat().st_size // 1024

        # Fill the cache once outside timing: the first cached call pays the parse.
        warm = xray.load_report(receipt, cache_dir=folder / "cache")
        direct = xray.load_report(receipt)
        if warm != direct:
            sys.exit("cache-hit report differs from the direct parse — not a benchmark, a bug")

        # ABBA-ish alternation: A=uncached parse, B=cached load.
        a, b = [], []
        for r in range(rounds):
            t0 = time.perf_counter(); _ = xray.load_report(receipt); a.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); _ = xray.load_report(receipt, cache_dir=folder / "cache"); b.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); _ = xray.load_report(receipt, cache_dir=folder / "cache"); b.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); _ = xray.load_report(receipt); a.append(time.perf_counter() - t0)

        am = statistics.median(a); bm = statistics.median(b)
        print(f"receipt: chrome-trace, {events} events, {size_kb} KiB")
        print(f"uncached parse : {am*1000:8.1f} ms (median of {len(a)})")
        print(f"cached load    : {bm*1000:8.1f} ms (median of {len(b)})")
        print(f"speedup        : {am/bm:8.1f}x")

        # The gate's actual loop: diff two reports twice, cache on vs off.
        before_p = _write_receipt(folder, "before-trace.json", _build_trace(events, seed=41))
        after_p = receipt
        before_c = xray.load_report(before_p, cache_dir=folder / "cache")
        after_c = xray.load_report(after_p, cache_dir=folder / "cache")
        before_u = xray.load_report(before_p)
        after_u = xray.load_report(after_p)
        t0 = time.perf_counter(); d1 = xray.diff(before_u, after_u, 10); t_uncached = time.perf_counter() - t0
        t0 = time.perf_counter(); d2 = xray.diff(before_c, after_c, 10); t_cached = time.perf_counter() - t0
        d2.pop("gate", None)
        if {k: v for k, v in d1.items()} != {k: v for k, v in d2.items()}:
            sys.exit("diff over cached reports differs from diff over parsed reports")
        print(f"diff pair (both receipts loaded): uncached {t_uncached*1000:.1f} ms, cached-side {t_cached*1000:.1f} ms")
        print(f"cache dir bytes: {sum(p.stat().st_size for p in (folder / 'cache').glob('*')) // 1024} KiB")


if __name__ == "__main__":
    main()
