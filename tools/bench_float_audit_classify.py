#!/usr/bin/env python3
"""ABBA timings for the float-audit segment classifier (`xray --stream-float-audit`).

Run `python3 tools/bench_float_audit_classify.py`. The deterministic input models
one streamed 8 MiB chunk (``CHUNK_BYTES``) of BF16/F16 tensor data: mostly
normal values with a sprinkling of zeros, subnormals, infinities and NaNs, so
the subnormal run-length path is exercised too. Report parity is checked after
every timed call.
"""

import argparse
import importlib.util
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import float_audit

BASELINE = "origin/main"


def _baseline(ref):
    source = subprocess.check_output(["git", "show", f"{ref}:coreglass/float_audit.py"], cwd=ROOT)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "float_audit.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("coreglass._bench_float_audit_baseline", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _chunk(rng, f16, count):
    """One element tuple that looks like real checkpoint data."""
    vals = []
    for _ in range(count):
        r = rng.random()
        if r < 0.004:
            vals.append(rng.randrange(0, 4))                      # zeros, smallest subnormals
        elif r < 0.006:
            vals.append(rng.choice([0x0001, 0x8001, 0x0080, 0x8000, 0]))  # subnormals + zero
        elif r < 0.007:
            vals.append(rng.choice([0x7C00, 0xFC00, 0x7E00, 0xFF80]))     # inf / nan
        elif r < 0.008:
            vals.append(rng.randrange(1, 1 << 16))                # arbitrary raw pattern
        else:
            lo, hi = (0x0400, 0x7BFF) if f16 else (0x0080, 0x7F80)
            vals.append(rng.randrange(lo, hi))                    # normal values
    return tuple(vals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=1 << 19)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--baseline-ref", default=BASELINE)
    args = parser.parse_args()
    rng = random.Random(207)
    base = _baseline(args.baseline_ref)
    run = (base._audit_segment, float_audit._audit_segment)
    wall, cpu = [[], []], [[], []]
    for f16 in (True, False):
        chunks = [_chunk(rng, f16, args.elements) for _ in range(2)]
        counts_a = {k: 0 for k in float_audit._COUNTS}
        counts_b = {k: 0 for k in float_audit._COUNTS}
        expected = [[run[0](f16, c, counts_a) for c in chunks],
                    [run[1](f16, c, counts_b) for c in chunks]]
        if counts_a != counts_b:
            raise SystemExit(f"class counts diverged on warmup (f16={f16})")
        for _ in range(args.rounds):
            for arm in (0, 1, 1, 0):
                got = [run[arm](f16, c, {k: 0 for k in float_audit._COUNTS}) for c in chunks]
                if got != expected[arm]:
                    raise SystemExit(f"segment diverged on arm {'AB'[arm]} (f16={f16})")
                del got
        counts_a = {k: 0 for k in float_audit._COUNTS}
        for _ in range(args.rounds):
            for arm in (0, 1, 1, 0):
                start_wall, start_cpu = time.perf_counter(), time.process_time()
                got = [run[arm](f16, c, counts_a) for c in chunks]
                cpu[arm].append(time.process_time() - start_cpu)
                wall[arm].append(time.perf_counter() - start_wall)
                if got != expected[arm]:
                    raise SystemExit(f"segment diverged on arm {'AB'[arm]} (f16={f16})")
                del got
    speed = statistics.median(wall[0]) / statistics.median(wall[1])
    print(f"{args.elements:,} elements x 2 chunks x 2 formats, {args.rounds} ABBA blocks; "
          f"exact segment parity; base {statistics.median(wall[0]):.3f}s vs head "
          f"{statistics.median(wall[1]):.3f}s wall (cpu {statistics.median(cpu[0]):.3f} vs "
          f"{statistics.median(cpu[1]):.3f}) -> {speed:.2f}x")


if __name__ == "__main__":
    main()
