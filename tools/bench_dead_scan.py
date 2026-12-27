#!/usr/bin/env python3
"""Matched A/B for dead-scan: dead_scan._scan_full (decode every element, the
loop before the change) against dead_scan._scan_prefix (decode only as much of
a row as decides it).

Both arms scan the same in-memory tensor bytes, arms are interleaved ABBA, and
every case checks that the two result dicts are equal before its timing is
reported. `routed` is the arm dead_scan._scan_tensor picks for that width.

    python3 tools/bench_dead_scan.py            # table
    python3 tools/bench_dead_scan.py --json     # one JSON document
    python3 tools/bench_dead_scan.py --model model.safetensors   # the whole report, end to end

`--model` runs the dead-scan report on a real file or model directory twice per
ABBA block: once with every tensor forced through the full decode, once as
shipped. The two reports must be identical.
"""

import argparse
import io
import json
import random
import statistics
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coreglass import dead_scan


def encode(values, dtype):
    """Little-endian tensor bytes; BF16 keeps the top half of the float32."""
    if dtype == "F32":
        return struct.pack(f"<{len(values)}f", *values)
    if dtype == "F16":
        return struct.pack(f"<{len(values)}e", *values)
    words = struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    return struct.pack(f"<{len(values)}H", *(w >> 16 for w in words))


def build(kind, rows, cols, rng):
    """Row values for one case. Weights are N(0, 0.02), an ordinary init scale."""
    values = []
    for r in range(rows):
        if kind == "half-dead" and r % 2:
            values.extend([0.0] * cols)
        elif kind == "half-negzero" and r % 2:
            values.extend([-0.0] * cols)
        elif kind == "near-zero":
            values.extend(rng.uniform(-2e-5, 2e-5) for _ in range(cols))
        else:
            values.extend(rng.gauss(0.0, 0.02) for _ in range(cols))
    return values


CASES = [
    # name, kind, rows, cols
    ("linear 256x4096", "weights", 256, 4096),
    ("embedding 4096x256", "weights", 4096, 256),
    ("half-dead 256x4096", "half-dead", 256, 4096),
    ("half-negzero 256x4096", "half-negzero", 256, 4096),
    ("near-zero 256x4096", "near-zero", 256, 4096),
    ("narrow 65536x16", "weights", 65536, 16),
    ("narrow 131072x8", "weights", 131072, 8),
    ("narrow 262144x4", "weights", 262144, 4),
    ("narrow 524288x2", "weights", 524288, 2),
]


def bench_model(path, rounds, near_rms):
    """End-to-end dead_scan.inspect on real weights: all-full against as-shipped."""
    shipped = dead_scan._PREFIX_MIN_COLS
    cpu, wall, reports = {"A": [], "B": []}, {"A": [], "B": []}, {}
    try:
        for _ in range(rounds):
            for arm in ("A", "B", "B", "A"):
                dead_scan._PREFIX_MIN_COLS = float("inf") if arm == "A" else shipped
                c0, w0 = time.process_time(), time.perf_counter()
                reports[arm] = dead_scan.inspect(path, near_rms=near_rms)
                cpu[arm].append(time.process_time() - c0)
                wall[arm].append(time.perf_counter() - w0)
    finally:
        dead_scan._PREFIX_MIN_COLS = shipped
    if reports["A"] != reports["B"]:
        print("PARITY FAILURE: the two reports differ", file=sys.stderr)
        return None
    report = reports["B"]
    tensors = report["tensors"]
    full_cpu, new_cpu = statistics.median(cpu["A"]), statistics.median(cpu["B"])
    return {"model": str(path), "tensors_scanned": len(tensors),
            "elements": sum(t["rows"] * t["cols"] for t in tensors),
            "rows": report["totals"]["rows"], "dead_rows": report["totals"]["dead_rows"],
            "near_zero_rows": report["totals"]["near_zero_rows"],
            "full_cpu_s": round(full_cpu, 3), "shipped_cpu_s": round(new_cpu, 3),
            "full_wall_s": round(statistics.median(wall["A"]), 3),
            "shipped_wall_s": round(statistics.median(wall["B"]), 3),
            "speedup_cpu": round(full_cpu / new_cpu, 2), "reports_identical": True}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, help="a .safetensors file or model directory to scan end to end")
    ap.add_argument("--dtypes", default="BF16,F32,F16")
    ap.add_argument("--rounds", type=int, default=2, help="ABBA blocks per case")
    ap.add_argument("--near-rms", type=float, default=dead_scan.DEFAULT_NEAR_RMS)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.model:
        result = bench_model(a.model, a.rounds, a.near_rms)
        if result is None:
            return 1
        print(json.dumps({"tool": "bench_dead_scan", "rounds": a.rounds, "near_rms": a.near_rms, **result},
                         indent=2))
        return 0

    rng = random.Random(389)
    results = []
    for name, kind, rows, cols in CASES:
        values = build(kind, rows, cols, rng)
        for dtype in a.dtypes.split(","):
            blob = encode(values, dtype)
            base_t, new_t, outs = [], [], {}
            for _ in range(a.rounds):
                for arm in ("A", "B", "B", "A"):  # ABBA cancels a drifting host
                    fn, sink = ((dead_scan._scan_full, base_t) if arm == "A"
                                else (dead_scan._scan_prefix, new_t))
                    f = io.BytesIO(blob)
                    t0 = time.process_time()
                    outs[arm] = fn(f, 0, len(blob), dtype, rows, cols, a.near_rms)
                    sink.append(time.process_time() - t0)
            if outs["A"] != outs["B"]:
                print(f"PARITY FAILURE {name} {dtype}: {outs['A']} != {outs['B']}", file=sys.stderr)
                return 1
            b, n = statistics.median(base_t), statistics.median(new_t)
            results.append({"case": name, "dtype": dtype, "elements": rows * cols,
                            "routed": "full" if cols < dead_scan._PREFIX_MIN_COLS else "prefix",
                            "full_s": round(b, 6), "prefix_s": round(n, 6),
                            "speedup": round(b / n, 2) if n else None,
                            "dead_rows": outs["B"]["dead_rows"],
                            "near_zero_rows": outs["B"]["near_zero_rows"]})

    if a.json:
        print(json.dumps({"tool": "bench_dead_scan", "timer": "process_time",
                          "rounds": a.rounds, "near_rms": a.near_rms, "results": results}, indent=2))
    else:
        print(f"{'case':24} {'dtype':5} {'elements':>9} {'full':>10} {'prefix':>10} {'speedup':>8}"
              f" {'routed':>7} {'dead':>6} {'near0':>6}")
        for r in results:
            print(f"{r['case']:24} {r['dtype']:5} {r['elements']:>9} {r['full_s']:>9.4f}s"
                  f" {r['prefix_s']:>9.4f}s {r['speedup']:>7.2f}x {r['routed']:>7}"
                  f" {r['dead_rows']:>6} {r['near_zero_rows']:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
