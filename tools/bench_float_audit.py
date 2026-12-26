#!/usr/bin/env python3
"""Matched A/B for `coreglass xray --stream-float-audit`: float_audit.audit
from an earlier revision against the working tree, on the same files.

    git show <base>:coreglass/float_audit.py > /tmp/float_audit_before.py
    python3 tools/bench_float_audit.py --baseline /tmp/float_audit_before.py
    python3 tools/bench_float_audit.py --baseline /tmp/float_audit_before.py \\
        --model model.safetensors            # a real shard or model directory

Both arms run the whole report (header, per-tensor SHA-256, bit audit,
Merkle root) on the same file, interleaved ABBA so a drifting host cancels,
timed with process_time. The two reports must be identical or the case
fails. Without --model the cases are synthetic safetensors files written to
a temporary directory; `hash only` is the SHA-256 pass alone, the part of
the report this change does not touch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coreglass import float_audit

ROWS, COLS = 1024, 1024

# name, dtype, shape, kind
CASES = (
    ("bf16 weights 1024x1024", "BF16", (ROWS, COLS), "weights"),
    ("f16 weights 1024x1024", "F16", (ROWS, COLS), "weights"),
    ("f16 small weights 1024x1024", "F16", (ROWS, COLS), "small"),
    ("bf16 30% zeros 1024x1024", "BF16", (ROWS, COLS), "pruned"),
    ("f16 sparse subnormal rows", "F16", (ROWS, COLS), "sparse_sub"),
    ("bf16 all zero 1024x1024", "BF16", (ROWS, COLS), "zeros"),
    ("bf16 conv 256x256x4x4", "BF16", (256, 256, 4, 4), "weights"),
    ("f16 narrow 131072x8", "F16", (131072, 8), "small"),
    ("f16 all subnormal 262144x1", "F16", (262144, 1), "subs"),
)


def _bits(f16, value):
    if f16:
        return struct.unpack("<H", struct.pack("<e", value))[0]
    return struct.unpack("<I", struct.pack("<f", value))[0] >> 16


def build(dtype, shape, kind, rng):
    """Raw little-endian tensor bytes of one synthetic case."""
    f16 = dtype == "F16"
    n = 1
    for d in shape:
        n *= d
    if kind == "zeros":
        return bytes(2 * n)
    if kind == "subs":
        return struct.pack(f"<{n}H", *rng.choices((0x0001, 0x0002, 0x8001, 0x01FF), k=n))
    if kind == "sparse_sub":
        vals = [0] * n
        for _ in range(n // 400):
            vals[rng.randrange(n)] = rng.choice((0x0001, 0x8001, 0x0002, 0x01FF))
        return struct.pack(f"<{n}H", *vals)
    sigma = 6e-4 if kind == "small" else 0.02
    pool = [_bits(f16, rng.gauss(0.0, sigma)) for _ in range(1 << 16)]
    vals = rng.choices(pool, k=n)
    if kind == "pruned":
        for i in rng.sample(range(n), (n * 3) // 10):
            vals[i] = 0
    return struct.pack(f"<{n}H", *vals)


def write_shard(path, dtype, shape, raw):
    header = json.dumps({"t.weight": {"dtype": dtype, "shape": list(shape),
                                      "data_offsets": [0, len(raw)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + raw)


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("float_audit_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["float_audit_before"] = module
    spec.loader.exec_module(module)
    return module


def abba(before, after, target, rounds):
    """Median process time of each arm over `rounds` ABBA blocks."""
    times = {"A": [], "B": []}
    reports = {}
    for _ in range(rounds):
        for arm in ("A", "B", "B", "A"):
            mod = before if arm == "A" else after
            t0 = time.process_time()
            report = mod.audit(target)
            times[arm].append(time.process_time() - t0)
            reports[arm] = json.dumps(report)
    if reports["A"] != reports["B"]:
        raise SystemExit(f"{target}: the two reports differ")
    return statistics.median(times["A"]), statistics.median(times["B"]), json.loads(reports["B"])


def hash_only(target):
    """Process time of the per-tensor SHA-256 pass alone."""
    p = Path(target)
    shards = sorted(x for x in p.iterdir() if x.suffix == ".safetensors") if p.is_dir() else [p]
    t0 = time.process_time()
    for shard in shards:
        data_start, meta = float_audit.safetensors_header(shard)
        with shard.open("rb") as f:
            for name in sorted(meta):
                begin, end = meta[name]["data_offsets"]
                float_audit._sha_stream(f, begin + data_start, end + data_start)
    return time.process_time() - t0


def summarize(name, a, b, report, sha):
    audited = [t for t in report["tensors"] if t["audited"]]
    return {"case": name, "before_s": round(a, 4), "after_s": round(b, 4),
            "speedup": round(a / b, 2) if b else None, "hash_only_s": round(sha, 4),
            "audited_elements": report["audited_elements"], "tensors": len(audited),
            "subnormals": sum(t["counts"]["sub_pos"] + t["counts"]["sub_neg"] for t in audited),
            "zeros": sum(t["counts"]["zero_pos"] + t["counts"]["zero_neg"] for t in audited),
            "rows_with_sub": sum(t["rows_with_sub"] for t in audited),
            "flagged_rows": sum(t["flagged_rows"] for t in audited),
            "findings": len(report["findings"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline", type=Path, required=True,
                    help="an earlier revision of coreglass/float_audit.py (the A arm)")
    ap.add_argument("--model", type=Path, action="append", default=[],
                    help="a .safetensors file or model directory; repeatable")
    ap.add_argument("--rounds", type=int, default=2, help="ABBA blocks per case")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    before = load_baseline(args.baseline)

    rows = []
    if args.model:
        for target in args.model:
            a, b, report = abba(before, float_audit, target, args.rounds)
            rows.append(summarize(target.name, a, b, report, hash_only(target)))
    else:
        rng = random.Random(206)
        with tempfile.TemporaryDirectory() as tmp:
            for name, dtype, shape, kind in CASES:
                shard = Path(tmp) / "case.safetensors"
                write_shard(shard, dtype, shape, build(dtype, shape, kind, rng))
                a, b, report = abba(before, float_audit, shard, args.rounds)
                rows.append(summarize(name, a, b, report, hash_only(shard)))

    if args.json:
        print(json.dumps({"tool": "bench_float_audit", "timer": "process_time",
                          "rounds": args.rounds, "cases": rows}, indent=1))
        return
    print(f"{'case':<32}{'before s':>10}{'after s':>10}{'speedup':>9}{'hash only s':>13}"
          f"{'elements':>12}{'subnormals':>12}{'zeros':>10}{'flagged':>9}")
    for r in rows:
        print(f"{r['case']:<32}{r['before_s']:>10.3f}{r['after_s']:>10.3f}{r['speedup']:>8.1f}x"
              f"{r['hash_only_s']:>13.3f}{r['audited_elements']:>12}{r['subnormals']:>12}"
              f"{r['zeros']:>10}{r['flagged_rows']:>9}")


if __name__ == "__main__":
    main()
