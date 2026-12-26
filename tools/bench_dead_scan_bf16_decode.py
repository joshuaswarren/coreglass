#!/usr/bin/env python3
"""Matched ABBA laps for the dead-scan BF16 decode: the shipped array-shift
_decode (new) against the struct.pack-per-element loop it replaced (old).

Both arms scan the same in-memory tensor bytes through the same scan path,
arms are interleaved ABBA per case, and every case checks that the per-row
counts are equal before its timing is reported. The near-zero case forces a
full decode of every element; the random case exercises the prefix path.

    python3 tools/bench_dead_scan_bf16_decode.py
    python3 tools/bench_dead_scan_bf16_decode.py --json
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


def decode_old(buf, dtype="BF16"):
    """The BF16 arm _decode shipped before the change."""
    if dtype == "BF16":
        words = struct.unpack(f"<{len(buf) // 2}H", buf)
        return struct.unpack(f"<{len(words)}f",
                             b"".join(struct.pack("<I", w << 16)
                                     for w in words))
    return dead_scan._decode(buf, dtype)


def tensor_bytes(rows, cols, kind, rng):
    flat = []
    for _ in range(rows):
        for _ in range(cols):
            if kind == "near-zero":
                pick = rng.random()
                if pick < 0.9:
                    flat.append(rng.uniform(-1e-5, 1e-5))
                elif pick < 0.95:
                    flat.append(0.0 if rng.random() < 0.5 else -0.0)
                else:
                    flat.append(rng.gauss(0.0, 0.02))
            else:
                flat.append(rng.gauss(0.0, 0.02))
    words = struct.unpack(f"<{len(flat)}I", struct.pack(f"<{len(flat)}f", *flat))
    return struct.pack(f"<{len(flat)}H", *(w >> 16 for w in words))


def run(blob, rows, cols, path):
    scan = dead_scan._scan_prefix if cols >= dead_scan._PREFIX_MIN_COLS else dead_scan._scan_full
    return scan(io.BytesIO(blob), 0, len(blob), "BF16", rows, cols, 1e-4)


CASES = [("near-zero full-decode", "near-zero", 1 << 14, 128),
         ("live prefix path", "live", 1 << 14, 128)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rng = random.Random(20261226)
    out = []
    for label, kind, rows, cols in CASES:
        blob = tensor_bytes(rows, cols, kind, rng)
        laps = []
        # parity first: the two arms must agree on every count
        new_result = run(blob, rows, cols, None)
        with _swap():
            old_result = run(blob, rows, cols, None)
        assert old_result == new_result, f"{label}: arms disagree"
        for _ in range(10):                      # ABBA blocks
            times = {}
            for arm in ("new", "old", "old", "new"):
                with (_swap() if arm == "old" else _null()):
                    t = time.perf_counter()
                    run(blob, rows, cols, None)
                    times[arm] = time.perf_counter() - t
            laps.append(times)
        # the best lap of each arm: the machine is shared, so the fastest
        # observed run is the honest number and the median goes beside it
        new_best = min(l["new"] for l in laps)
        old_best = min(l["old"] for l in laps)
        new_med = statistics.median([l["new"] for l in laps])
        old_med = statistics.median([l["old"] for l in laps])
        out.append({"case": label, "rows": rows, "cols": cols,
                    "mib": len(blob) / (1 << 20),
                    "old_best_s": round(old_best, 4), "new_best_s": round(new_best, 4),
                    "old_median_s": round(old_med, 4), "new_median_s": round(new_med, 4),
                    "speedup": round(old_best / new_best, 2),
                    "speedup_median": round(old_med / new_med, 2)})
    if args.json:
        print(json.dumps(out, indent=1))
    else:
        for r in out:
            print(f"{r['case']}: {r['mib']:.1f} MiB  old best {r['old_best_s']}s  "
                  f"new best {r['new_best_s']}s  speedup {r['speedup']}x "
                  f"(median {r['speedup_median']}x)")


class _null:
    """A context manager that changes nothing, for the new arm."""

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


class _swap:
    """Temporarily route _decode to the old implementation."""

    def __enter__(self):
        self._saved = dead_scan._decode
        dead_scan._decode = decode_old

    def __exit__(self, *exc):
        dead_scan._decode = self._saved


if __name__ == "__main__":
    main()
