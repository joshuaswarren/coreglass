#!/usr/bin/env python3
"""Benchmark: bundle merge in model.load — the pre-change per-part rebuild
vs the one-pass set-probe merge.

Merging N parts where a later part replaces an earlier record with the same
id used to rebuild the whole accumulated list per part
(`[v for v in old if _identity(v) not in new_ids] + value`), recomputing
every surviving record's identity each time: O(N^2 K) identity calls and
list rebuilds for N parts of K records. The one-pass form builds the
replacement set from the incoming part alone and filters the merged list
once per part: O(N K) with set probes.

The fixture mirrors the app's real merge: a fixed reference bundle plus a
growing tail of capture bundles that each replace one earlier record and add
new ones. Every round asserts the merged ids, provs, and replacement values
are identical between the two implementations — a merge that changes
semantics is not a benchmark.

Usage: tools/bench_model_merge.py [parts = 40] [records per part = 5000] [rounds = 3]
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import model

SCHEMA = "coreglass/v1"


def _ref_bundle(metrics=2000):
    return {"schema": SCHEMA,
            "metrics": [{"id": f"ref-{i}", "value": float(i), "prov": "measured"} for i in range(metrics)],
            "paired": [{"id": f"pair-{i}", "component": "gpu", "label": f"p{i}",
                        "linux_ms": float(i), "macos_ms": float(i) / 2, "prov": "measured"}
                       for i in range(metrics // 2)]}


def _capture_bundles(n_parts, per_part, ref_n):
    parts = []
    for p in range(n_parts):
        metrics = [{"id": f"ref-{(p * 7) % ref_n}", "value": float(p * 1000 + i),
                    "prov": "measured"} for i in range(per_part // 5)]
        metrics += [{"id": f"cap-{p}-{i}", "value": float(i), "prov": "measured"}
                    for i in range(per_part - per_part // 5)]
        parts.append({"schema": SCHEMA, "metrics": metrics})
    return parts


def _old_merge(parts):
    """The pre-change merge, verbatim semantics INCLUDING the whole-document
    prov re-walk the old code paid after every part."""
    merged = {"schema": SCHEMA}
    for part in parts:
        for key, value in part.items():
            if key in ("metrics", "paired", "queues", "ablations", "limits", "power", "staircase", "sources", "kernels"):
                old = merged.setdefault(key, [])
                new_ids = {model._identity(v) for v in value} - {None}
                merged[key] = [v for v in old if model._identity(v) not in new_ids] + value
            elif key == "host":
                merged["host"] = {**merged.get("host", {}), **value}
            else:
                merged[key] = value
        model._check_prov(merged)  # the old code walked the whole accumulated doc per part
    for key in ("metrics", "paired", "queues", "ablations", "limits", "power", "staircase", "sources", "kernels"):
        merged.setdefault(key, [])
    return merged


def _summary(merged):
    """A semantics fingerprint of the merge result."""
    return {k: [(model._identity(v), json.dumps(v, sort_keys=True)) for v in merged[k]]
            for k in ("metrics", "paired")}


def main():
    n_parts = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    per_part = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    parts = [_ref_bundle()] + _capture_bundles(n_parts, per_part, ref_n=2000)
    total = sum(len(p["metrics"]) for p in parts)

    a, b = [], []
    for _ in range(rounds):
        t0 = time.perf_counter(); old = _old_merge(parts); a.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); new = model.load(parts); b.append(time.perf_counter() - t0)
        if _summary(old) != {k: v for k, v in _summary(new).items() if k in _summary(old)}:
            sys.exit("the one-pass merge changed merge semantics — not a benchmark, a bug")
        t0 = time.perf_counter(); _old_merge(parts); a.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); model.load(parts); b.append(time.perf_counter() - t0)

    am = statistics.median(a); bm = statistics.median(b)
    print(f"merge: {n_parts + 1} parts, {total} metric records total")
    print(f"per-part rebuild : {am * 1000:9.1f} ms (median of {len(a)})")
    print(f"one-pass merge   : {bm * 1000:9.1f} ms (median of {len(b)})")
    print(f"speedup          : {am / bm:9.1f}x")


if __name__ == "__main__":
    main()
