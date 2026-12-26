#!/usr/bin/env python3
"""Matched ABBA on complete X-Ray reports from a synthetic GPU dispatch log.

The log repeats two Qwen3-4B-sized quantized matrices per layer across prefill
chunks, interleaved with softmax. Use --chunks 1 for a short, non-repeating log.
No GPU or model is required. Both arms read the same file through X-Ray.
"""

import argparse
import json
import runpy
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "279c01d7e8b359db0d9b12ea265fa613216dbe85"
LAYERS = 36


def _allocated(size):
    step = 4096 if size <= 1 << 20 else 1 << (size.bit_length() - 4)
    return -(-size // step) * step


def _capture(path, chunks):
    names = ["QmmPrefillCoopmatBF16Xbf16FullN", "QmmPrefillCoopmatM16BF16Xbf16FullN", "Softmax"]
    tick = 100
    with path.open("w", encoding="utf-8") as out:
        def emit(record):
            out.write(json.dumps(record) + "\n")

        emit({"k": "meta", "device": "synthetic Vulkan GPU", "period_ns": 0.625, "valid_bits": 64})
        emit({"k": "kn", "names": names})
        for sub in range(chunks):
            rows = (63, 64, 128, 64)[sub % 4]
            for layer in range(LAYERS):
                for index, (inputs, outputs, tile_m) in enumerate(((2560, 9728, 32), (9728, 2560, 16))):
                    size = inputs * outputs
                    base = layer * 10 + index * 5
                    sizes = (2 * rows * inputs, size // 2, size // 32, size // 32, 2 * rows * outputs)
                    binds = [[base + i, 0, _allocated(b)] for i, b in enumerate(sizes)]
                    duration = 20_000 + (layer + sub) % 13
                    emit({"k": "d", "s": sub, "e": index, "n": rows * outputs, "gx": -(-outputs // 32),
                          "gy": -(-rows // tile_m), "gz": 1, "t0": tick, "t1": tick + duration, "b": binds})
                    tick += duration
                emit({"k": "d", "s": sub, "e": 2, "t0": tick, "t1": tick + 500})
                tick += 500


def _same_report(expected, report):
    if json.dumps(report, allow_nan=False) != expected:
        raise ValueError("X-Ray report diverged from baseline")


def _check_control(expected, report):
    _same_report(expected, report)
    rows = report["attribution"]
    damaged = {**report, "attribution": [r for r in rows if r["label"] != "prefill matmul, all shapes"]}
    try:
        _same_report(expected, damaged)
    except ValueError:
        print("parity control: original report accepted; missing matmul row rejected")
        return
    raise SystemExit("parity control failed to catch a missing matmul row")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--chunks", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    if min(args.chunks, args.rounds) < 1:
        parser.error("--chunks and --rounds must be positive")

    sys.path.insert(0, str(ROOT))
    from coreglass import matmul_rate, xray

    source = subprocess.check_output(["git", "show", f"{args.baseline_ref}:coreglass/matmul_rate.py"], cwd=ROOT)
    wall, cpu = [[], []], [[], []]
    with TemporaryDirectory() as tmp:
        baseline = Path(tmp) / "matmul_rate.py"
        baseline.write_bytes(source)
        candidate = matmul_rate.prefill
        arms = (runpy.run_path(str(baseline))["prefill"], candidate)
        capture = Path(tmp) / "gpu.ndjson"
        _capture(capture, args.chunks)

        def report():
            return xray.build_report([xray.parse(capture)], [])

        try:
            matmul_rate.prefill = arms[0]
            first = report()
            total = [r for r in first["attribution"] if r["label"] == "prefill matmul, all shapes"]
            if len(total) != 1 or f"; {args.chunks * LAYERS * 2} calls," not in total[0]["note"]:
                raise SystemExit("fixture did not produce the expected prefill call count")
            expected = json.dumps(first, allow_nan=False)
            if args.negative_control:
                _check_control(expected, first)
            matmul_rate.prefill = arms[1]
            _same_report(expected, report())
            for _ in range(args.rounds):
                for arm in (0, 1, 1, 0):
                    matmul_rate.prefill = arms[arm]
                    start_wall, start_cpu = time.perf_counter(), time.process_time()
                    result = report()
                    cpu[arm].append(time.process_time() - start_cpu)
                    wall[arm].append(time.perf_counter() - start_wall)
                    _same_report(expected, result)
                    del result
        finally:
            matmul_rate.prefill = candidate

    print(f"{args.chunks * LAYERS * 3:,} dispatches; {args.rounds} ABBA blocks; exact JSON report parity")
    for name, (a, b) in (("CPU", cpu), ("wall", wall)):
        ratios = [statistics.mean(a[i:i + 2]) / statistics.mean(b[i:i + 2]) for i in range(0, len(a), 2)]
        print(f"{name}: A {statistics.median(a) * 1e3:.3f} ms, B {statistics.median(b) * 1e3:.3f} ms; "
              f"paired median {statistics.median(ratios):.3f}x "
              f"({', '.join(f'{r:.3f}x' for r in ratios)})")


if __name__ == "__main__":
    main()
