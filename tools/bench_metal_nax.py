#!/usr/bin/env python3
"""Matched ABBA for a metallib census (synthetic wrapped AIR, or --library PATH)."""

import argparse
import importlib
import json
import random
import runpy
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASELINE = "d539c34fa6edadfcf90ed946face5c05c767f854"
SYMBOLS = (b"\x00gemm_splitk_nax\x00air64_v28-apple-macosx26.2.0\x00"
           b"__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32\x00"
           b"matmul2d_descriptorELi8ELi32ELi128E\x00metal20execution_simdgroups\x00"
           b"air.simdgroup_matrix_8x8_load.v64f32\x00")


def synthetic(path, modules, payload_bytes, symbol_copies):
    rng = random.Random(77)
    with path.open("wb") as out:
        out.write(struct.pack("<4sHHQQQ", b"MTLB", 0x8001, 2, 0x1234, 0, 0x60).ljust(0x60, b"\0"))
        for i in range(modules):
            symbols = SYMBOLS * symbol_copies if i % 4 == 0 else b""
            opaque = rng.randbytes(payload_bytes)
            out.write(struct.pack("<IIIII", 0x0B17C0DE, 0, 20, 4 + len(opaque) + len(symbols), 0xFFFFFFFF))
            out.write(b"BC\xc0\xde" + opaque + symbols)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--modules", type=int, default=384)
    parser.add_argument("--payload-bytes", type=int, default=65536)
    parser.add_argument("--symbol-copies", type=int, default=4, help="copies per symbol-bearing module")
    args = parser.parse_args()
    source = subprocess.check_output(["git", "show", f"{args.baseline_ref}:coreglass/metal_nax.py"], cwd=ROOT)
    with TemporaryDirectory() as tmp:
        baseline = Path(tmp) / "baseline.py"
        baseline.write_bytes(source)
        scans = runpy.run_path(str(baseline))["scan"], importlib.import_module("coreglass.metal_nax").scan
        path = args.library or Path(tmp) / "synthetic.metallib"
        if args.library is None:
            synthetic(path, args.modules, args.payload_bytes, args.symbol_copies)
        expected = json.dumps(scans[0](path))
        assert json.dumps(scans[1](path)) == expected
        print(f"{'supplied file' if args.library else 'synthetic'}: {path.stat().st_size:,} bytes, "
              f"{json.loads(expected)['modules']['wrapped_bitcode']:,} modules; {args.blocks} ABBA blocks")
        timings = [[], []]
        for _ in range(args.blocks):
            for arm in (0, 1, 1, 0):
                wall, cpu = time.perf_counter(), time.process_time()
                report = scans[arm](path)
                timings[arm].append((time.process_time() - cpu, time.perf_counter() - wall))
                assert json.dumps(report) == expected, f"census differs on arm {'AB'[arm]}"
    for i, label in enumerate(("CPU", "wall")):
        a, b = [[sample[i] for sample in leg] for leg in timings]
        ratios = [sum(a[j:j + 2]) / sum(b[j:j + 2]) for j in range(0, len(a), 2)]
        blocks = ", ".join(f"{r:.2f}x" for r in ratios)
        print(f"{label}: A={statistics.median(a) * 1e3:.2f} ms, B={statistics.median(b) * 1e3:.2f} ms, "
              f"paired {statistics.median(ratios):.2f}x [{blocks}]; exact report parity")


if __name__ == "__main__":
    main()
