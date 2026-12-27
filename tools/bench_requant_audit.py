#!/usr/bin/env python3
"""Matched ABBA on coreglass requant-audit (GGUF model audit and receipt audit).

Loads the baseline `coreglass/requant_audit.py` from git (`--baseline-ref`),
runs interleaved ABBA blocks against the working-tree module on identical
synthetic GGUF and receipt workloads, and checks exact JSON report parity on
every timed run outside the timer.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "4087ef6e2b83c546228eee2e02550e57eac68c48"

Q8_0, Q4_K, IQ4_NL, IQ4_XS = 8, 12, 20, 23
IQ4_TABLE = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _nearest(x: float) -> int:
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def _quantize(values: list[float], bits: int) -> tuple[list[int], float]:
    top = (1 << (bits - 1)) - 1
    scale = (max(abs(v) for v in values) or 1.0) / top
    return [_nearest(v / scale) for v in values], scale


def _requantize(values: list[float], source_bits: int, bits: int = 8) -> list[int]:
    codes, scale = _quantize(values, source_bits)
    return _quantize([c * scale for c in codes], bits)[0]


def _rescale(values: list[float], ratio: float, bits: int = 8) -> list[int]:
    top = (1 << (bits - 1)) - 1
    return [max(-top, min(top, _nearest(c * ratio))) for c in _quantize(values, bits)[0]]


def _q8_0_raw(blocks: list[list[int]]) -> bytes:
    return b"".join(struct.pack("<e32b", 0.01, *block) for block in blocks)


def _write_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]]) -> Path:
    out = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 0))
    data = bytearray()
    for name, dims, kind, raw in tensors:
        out += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
        out += b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", kind, len(data))
        data += raw + b"\0" * (-len(raw) % 32)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(bytes(out + data))
    return path


def _build_gguf(path: Path, layers: int, blocks_per_tensor: int) -> Path:
    rng = random.Random(18128)
    n_k = max(1, blocks_per_tensor // 8)
    wide_blocks = blocks_per_tensor * 3
    tensors = []
    for layer in range(layers):
        # Generate independent random weights for every layer so no tensor repeats across layers.
        q8_honest = _q8_0_raw([_quantize([rng.gauss(0, 1) for _ in range(32)], 8)[0] for _ in range(blocks_per_tensor)])
        q8_req4 = _q8_0_raw([_requantize([rng.gauss(0, 1) for _ in range(32)], 4) for _ in range(blocks_per_tensor)])
        q8_iq4 = _q8_0_raw([
            _quantize([float(rng.choice(IQ4_TABLE)) for _ in range(32)], 8)[0] for _ in range(blocks_per_tensor)
        ])
        q8_wide = _q8_0_raw([_quantize([rng.gauss(0, 1) for _ in range(32)], 8)[0] for _ in range(wide_blocks)])
        q4k_honest = b"".join(bytes(16) + rng.randbytes(128) for _ in range(n_k))
        q4k_coarse = b"".join(
            bytes(16) + bytes(rng.choice((0, 5, 10, 15)) | (rng.choice((0, 5, 10, 15)) << 4) for _ in range(128))
            for _ in range(n_k)
        )
        iq4xs_honest = b"".join(bytes(8) + rng.randbytes(128) for _ in range(n_k))
        iq4xs_coarse = b"".join(
            bytes(8) + bytes(rng.choice((0, 4, 8, 12, 15)) | (rng.choice((0, 4, 8, 12, 15)) << 4) for _ in range(128))
            for _ in range(n_k)
        )
        iq4nl_honest = b"".join(bytes(2) + rng.randbytes(16) for _ in range(blocks_per_tensor))
        tensors.extend([
            (f"blk.{layer}.attn_q.weight", [blocks_per_tensor * 32], Q8_0, q8_honest),
            (f"blk.{layer}.attn_k.weight", [blocks_per_tensor * 32], Q8_0, q8_req4),
            (f"blk.{layer}.attn_v.weight", [blocks_per_tensor * 32], Q8_0, q8_iq4),
            (f"blk.{layer}.attn_o.weight", [wide_blocks * 32], Q8_0, q8_wide),
            (f"blk.{layer}.ffn_gate.weight", [n_k * 256], Q4_K, q4k_honest),
            (f"blk.{layer}.ffn_up.weight", [n_k * 256], Q4_K, q4k_coarse),
            (f"blk.{layer}.ffn_down.weight", [n_k * 256], IQ4_XS, iq4xs_honest),
            (f"blk.{layer}.ffn_exp.weight", [n_k * 256], IQ4_XS, iq4xs_coarse),
            (f"blk.{layer}.norm_proj.weight", [blocks_per_tensor * 32], IQ4_NL, iq4nl_honest),
        ])
    return _write_gguf(path, tensors)


def _build_receipt(schema: str, groups: int) -> dict:
    rng = random.Random(18129)
    t_honest = [_quantize([rng.gauss(0, 1) for _ in range(64)], 8)[0] for _ in range(groups)]
    t_rescale = [_rescale([rng.gauss(0, 1) for _ in range(64)], 1.15, 8) for _ in range(groups)]
    t_coarse = [_requantize([rng.gauss(0, 1) for _ in range(32)], 4, 8) for _ in range(groups)]
    return {
        "schema": schema,
        "tensors": [
            {"id": "honest", "bits": 8, "groups": t_honest},
            {"id": "rescaled", "bits": 8, "groups": t_rescale},
            {"id": "from_4bit", "bits": 8, "groups": t_coarse},
        ],
    }


def _load_baseline(ref: str, tmp: Path):
    source = subprocess.check_output(["git", "show", f"{ref}:coreglass/requant_audit.py"], cwd=ROOT)
    mod_path = tmp / "requant_audit_baseline.py"
    mod_path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("coreglass._requant_audit_baseline", mod_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _same_report(expected: str, report: dict) -> None:
    if json.dumps(report, allow_nan=False) != expected:
        raise ValueError("requant-audit report diverged from baseline")


def _build_honest_gguf(path: Path, layers: int, blocks_per_tensor: int) -> Path:
    rng = random.Random(18130)
    n_k = max(1, blocks_per_tensor // 8)
    wide_blocks = blocks_per_tensor * 3
    tensors = []
    for layer in range(layers):
        q8_a = _q8_0_raw([_quantize([rng.gauss(0, 1) for _ in range(32)], 8)[0] for _ in range(blocks_per_tensor)])
        q8_wide = _q8_0_raw([_quantize([rng.gauss(0, 1) for _ in range(32)], 8)[0] for _ in range(wide_blocks)])
        q4k_a = b"".join(bytes(16) + rng.randbytes(128) for _ in range(n_k))
        q4k_b = b"".join(bytes(16) + rng.randbytes(128) for _ in range(n_k))
        iq4xs = b"".join(bytes(8) + rng.randbytes(128) for _ in range(n_k))
        iq4nl = b"".join(bytes(2) + rng.randbytes(16) for _ in range(blocks_per_tensor))
        tensors.extend([
            (f"blk.{layer}.attn_q.weight", [blocks_per_tensor * 32], Q8_0, q8_a),
            (f"blk.{layer}.attn_o.weight", [wide_blocks * 32], Q8_0, q8_wide),
            (f"blk.{layer}.ffn_gate.weight", [n_k * 256], Q4_K, q4k_a),
            (f"blk.{layer}.ffn_up.weight", [n_k * 256], Q4_K, q4k_b),
            (f"blk.{layer}.ffn_down.weight", [n_k * 256], IQ4_XS, iq4xs),
            (f"blk.{layer}.norm_proj.weight", [blocks_per_tensor * 32], IQ4_NL, iq4nl),
        ])
    return _write_gguf(path, tensors)


def _check_control(label: str, expected: str, report: dict) -> None:
    _same_report(expected, report)
    if report["findings"]:
        damaged = {**report, "findings": report["findings"][1:]}
        what = "dropped finding"
    else:
        damaged = {**report, "tensors": report["tensors"][1:]}
        what = "dropped tensor row"
    try:
        _same_report(expected, damaged)
    except ValueError:
        print(f"parity control ({label}): intact report accepted; {what} rejected")
        return
    raise SystemExit(f"parity control ({label}) failed to catch {what}")


def _clear_caches(mod) -> None:
    for name in ("_spread", "_lattice_plain_mask_coarse", "_lattice_4bit_plain", "_lattice_table_mask"):
        fn = getattr(mod, name, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()


def _run_abba(label: str, mod_a, call_a, mod_b, call_b, rounds: int, negative_control: bool) -> dict:
    _clear_caches(mod_a)
    first = call_a()
    expected = json.dumps(first, allow_nan=False)
    if negative_control:
        _check_control(label, expected, first)
    _clear_caches(mod_b)
    _same_report(expected, call_b())

    wall, cpu = [[], []], [[], []]
    arms = ((mod_a, call_a), (mod_b, call_b))
    for _ in range(rounds):
        for arm in (0, 1, 1, 0):
            mod, fn = arms[arm]
            _clear_caches(mod)
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            result = fn()
            cpu[arm].append(time.process_time() - start_cpu)
            wall[arm].append(time.perf_counter() - start_wall)
            _same_report(expected, result)
            del result

    cpu_ratios = [statistics.mean(cpu[0][i:i + 2]) / statistics.mean(cpu[1][i:i + 2]) for i in range(0, len(cpu[0]), 2)]
    wall_ratios = [
        statistics.mean(wall[0][i:i + 2]) / statistics.mean(wall[1][i:i + 2]) for i in range(0, len(wall[0]), 2)
    ]
    return {
        "label": label,
        "rounds": rounds,
        "tensors": len(first["tensors"]),
        "findings": len(first["findings"]),
        "cpu_a_ms": statistics.median(cpu[0]) * 1e3,
        "cpu_b_ms": statistics.median(cpu[1]) * 1e3,
        "cpu_paired_median": statistics.median(cpu_ratios),
        "cpu_ratios": cpu_ratios,
        "wall_a_ms": statistics.median(wall[0]) * 1e3,
        "wall_b_ms": statistics.median(wall[1]) * 1e3,
        "wall_paired_median": statistics.median(wall_ratios),
        "wall_ratios": wall_ratios,
    }


def _print_row(row: dict) -> None:
    print(f"\n[{row['label']}] {row['tensors']} tensors, {row['findings']} findings, {row['rounds']} ABBA blocks; "
          f"exact JSON parity")
    print(f"  CPU:  A {row['cpu_a_ms']:.3f} ms, B {row['cpu_b_ms']:.3f} ms; "
          f"paired median {row['cpu_paired_median']:.3f}x "
          f"({', '.join(f'{r:.3f}x' for r in row['cpu_ratios'])})")
    print(f"  wall: A {row['wall_a_ms']:.3f} ms, B {row['wall_b_ms']:.3f} ms; "
          f"paired median {row['wall_paired_median']:.3f}x "
          f"({', '.join(f'{r:.3f}x' for r in row['wall_ratios'])})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=1024)
    parser.add_argument("--receipt-groups", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--no-pin", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if min(args.layers, args.blocks, args.receipt_groups, args.rounds) < 1:
        parser.error("counts and --rounds must be positive")

    if not args.no_pin and hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if cpus:
            os.sched_setaffinity(0, {cpus[0]})

    sys.path.insert(0, str(ROOT))
    from coreglass import requant_audit as candidate

    with TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        baseline = _load_baseline(args.baseline_ref, tmp)
        gguf_path = _build_gguf(tmp / "model.gguf", args.layers, max(args.blocks + 176, 1200))
        honest_gguf = _build_honest_gguf(tmp / "honest.gguf", args.layers, max(args.blocks + 176, 1200))
        rec = _build_receipt(candidate.SCHEMA, args.receipt_groups)

        results = [
            _run_abba(
                f"gguf honest ({args.layers * 6} tensors, blocks={args.blocks})",
                baseline,
                lambda: baseline.audit_gguf(honest_gguf, blocks=args.blocks),
                candidate,
                lambda: candidate.audit_gguf(honest_gguf, blocks=args.blocks),
                args.rounds,
                args.negative_control,
            ),
            _run_abba(
                f"gguf mixed ({args.layers * 9} tensors, blocks={args.blocks})",
                baseline,
                lambda: baseline.audit_gguf(gguf_path, blocks=args.blocks),
                candidate,
                lambda: candidate.audit_gguf(gguf_path, blocks=args.blocks),
                args.rounds,
                args.negative_control,
            ),
            _run_abba(
                f"receipt (3 tensors, {args.receipt_groups} groups/tensor)",
                baseline,
                lambda: baseline.check(rec),
                candidate,
                lambda: candidate.check(rec),
                args.rounds,
                args.negative_control,
            ),
        ]

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for row in results:
            _print_row(row)


if __name__ == "__main__":
    main()
