#!/usr/bin/env python3
"""Matched A/B for ledger.compare: per-row filter-and-sort against one grouped pass.

Synthetic ledgers only. This measures how the two formulations scale with the row count on this host; it is not
a measurement of a production ledger, whose size is whatever docs/ledger.json happens to hold.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coreglass import ledger

CFG = {"models": [{"label": "M"}], "engines": [{"label": "E"}]}


def baseline_compare(rows, cfg):
    """The formulation compare() replaced, so both arms answer the same question."""
    out = []
    for r in rows:
        earlier = sorted((x for x in rows if (x["chip"], x["stack"]) == (r["chip"], r["stack"])
                          and x["date"] < r["date"] and not x.get("contaminated") and not x.get("noisy")),
                         key=lambda x: x["date"])
        prev = earlier[-1] if earlier else None
        cells, regressions = {}, []
        for name in ledger.metric_names(cfg):
            m = r["metrics"].get(name)
            if not m or m.get("median") is None:
                continue
            v = m["median"]
            past = [x["metrics"][name]["median"] for x in earlier if name in x["metrics"]]
            best = (min if name.endswith(ledger.LOWER_IS_BETTER) else max)(past) if past else None
            p = prev["metrics"].get(name) if prev else None
            d_prev = ledger.pct(v, p["median"], name) if p else None
            cells[name] = (v, d_prev, ledger.pct(v, best, name) if best is not None else None)
            spread = max(m.get("max", v) - m.get("min", v), p.get("max", 0) - p.get("min", 0)) if p else 0
            if (d_prev is not None and d_prev < -ledger.FLAG_PCT
                    and abs(v - p["median"]) > 2 * spread and not r.get("noisy")):
                regressions.append((name, d_prev))
        out.append((r, prev, cells, regressions))
    return out


def synthetic(rows: int, groups: int) -> list[dict]:
    names = ledger.metric_names(CFG)
    out = []
    for i in range(rows):
        g, d = i % groups, i // groups
        metrics = {name: {"median": 100.0 + g + d * 0.5 + j, "min": 99.0 + g + j, "max": 101.0 + g + j}
                   for j, name in enumerate(names)}
        out.append({"date": f"2026-{(d // 28) + 1:02d}-{(d % 28) + 1:02d}", "chip": f"C{g}", "stack": "s",
                    "wheel": "0+a", "driver": "x", "kernel_id": "k", "os": "linux", "metrics": metrics})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, nargs="+", default=[200, 1000, 4000])
    ap.add_argument("--groups", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()

    results = []
    for n in a.rows:
        rows = synthetic(n, a.groups)
        base, grouped = [], []
        for _ in range(a.rounds):
            for arm in ("A", "B", "B", "A"):  # ABBA cancels a drifting host
                fn, sink = (baseline_compare, base) if arm == "A" else (ledger.compare, grouped)
                t0 = time.perf_counter()
                out = fn(rows, CFG)
                sink.append(time.perf_counter() - t0)
                if len(out) != n:
                    raise SystemExit(f"arm {arm} returned {len(out)} rows for {n}")
        b, g = statistics.median(base), statistics.median(grouped)
        results.append({"rows": n, "groups": a.groups, "baseline_s": round(b, 6), "grouped_s": round(g, 6),
                        "speedup": round(b / g, 2) if g else None})
    print(json.dumps({"note": "synthetic ledgers; host A/B of the two formulations, not a production ledger",
                      "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
