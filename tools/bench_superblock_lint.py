#!/usr/bin/env python3
"""Matched ABBA timings for `coreglass xray --superblock-lint`.

  git worktree add --detach /tmp/coreglass-base HEAD^
  python3 tools/bench_superblock_lint.py --baseline /tmp/coreglass-base

Runs `weight_axes.superblock_lint` from both the baseline checkout and the
working tree over the same synthetic GGUF files in interleaved ABBA blocks,
asserting exact report parity on every run.
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import statistics
import struct
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns, process_time_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coreglass import weight_axes

IQ3_XXS, IQ4_XS = 18, 23


def load_baseline(baseline_path: Path):
    target = baseline_path / "coreglass" / "weight_axes.py" if baseline_path.is_dir() else baseline_path
    spec = importlib.util.spec_from_file_location("coreglass._weight_axes_baseline", target)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "coreglass"
    spec.loader.exec_module(module)
    return module.superblock_lint


def write_gguf(path: Path, tensors):
    infos, parts, off = [], [], 0
    for name, dims, tid, data in tensors:
        pad = (-len(data)) % 32
        infos.append((name, dims, tid, off))
        parts.append(data + b"\x00" * pad)
        off += len(parts[-1])
    out = bytearray()
    out += struct.pack("<IIQQ", 0x46554747, 3, len(infos), 0)
    for name, dims, tid, o in infos:
        nb = name.encode()
        out += struct.pack("<Q", len(nb)) + nb
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", tid, o)
    out += b"\x00" * ((-len(out)) % 32)
    out += b"".join(parts)
    path.write_bytes(bytes(out))
    return path


def build_cases(tmp: Path, blocks: int):
    rng = random.Random(209)
    d_pos = struct.pack("<e", 0.125)
    d_zero = struct.pack("<e", 0.0)
    d_neg = struct.pack("<e", -0.25)
    d_inf = struct.pack("<e", float("inf"))
    d_sub = struct.pack("<H", 0x0001)
    good_scales = struct.pack("<H", 0x1234) + b"\x01\x02\x03\x04"
    flat_scales = b"\xaa\xaa\x00\x00\x00\x00"
    q_rand = rng.randbytes(128)
    q_sig = b"\x55" * 40 + flat_scales + b"\x55" * (128 - 46)

    cases = []

    # 1. Clean IQ4_XS (varied healthy positive f16 scales and random sub-scales)
    pool_iq4 = [
        struct.pack("<e", 0.01 + 0.005 * (i % 64))
        + struct.pack("<H", (i * 257) & 0xFFFF)
        + bytes((i + j) & 0xFF for j in range(4))
        + rng.randbytes(128)
        for i in range(256)
    ]
    clean_iq4 = b"".join(pool_iq4[i & 255] for i in range(blocks))
    cases.append((
        "clean IQ4_XS",
        write_gguf(tmp / "clean_iq4.gguf", [("blk.0.ffn_down.weight", [blocks * 256, 1], IQ4_XS, clean_iq4)]),
    ))

    # 2. Clean IQ3_XXS (varied healthy positive f16 scales)
    pool_iq3 = [
        struct.pack("<e", 0.01 + 0.005 * (i % 64)) + rng.randbytes(96)
        for i in range(256)
    ]
    clean_iq3 = b"".join(pool_iq3[i & 255] for i in range(blocks))
    cases.append((
        "clean IQ3_XXS",
        write_gguf(tmp / "clean_iq3.gguf", [("blk.0.ffn_gate.weight", [blocks * 256, 1], IQ3_XXS, clean_iq3)]),
    ))

    # 3. Sparse-bad IQ4_XS (~1% defective blocks across all finding kinds)
    sparse = bytearray(clean_iq4)
    for idx in range(0, blocks, 100):
        base = idx * 136
        kind = (idx // 100) % 5
        if kind == 0:
            sparse[base:base + 2] = d_zero
        elif kind == 1:
            sparse[base:base + 2] = d_neg
        elif kind == 2:
            sparse[base:base + 2] = d_inf
        elif kind == 3:
            sparse[base:base + 2] = d_sub
        else:
            sparse[base + 2:base + 8] = flat_scales
    cases.append((
        "sparse-bad IQ4_XS (1%)",
        write_gguf(tmp / "sparse_iq4.gguf", [("blk.0.attn_q.weight", [blocks * 256, 1], IQ4_XS, bytes(sparse))]),
    ))

    # 4. Dense-bad IQ4_XS (every block has non-healthy d)
    bad_pat = (
        (d_zero + good_scales + q_rand)
        + (d_neg + good_scales + q_rand)
        + (d_inf + good_scales + q_rand)
        + (d_sub + good_scales + q_rand)
    )
    dense_bad = (bad_pat * ((blocks + 3) // 4))[:blocks * 136]
    cases.append((
        "dense-bad IQ4_XS (100% d-slowpath)",
        write_gguf(tmp / "dense_bad.gguf", [("blk.0.attn_k.weight", [blocks * 256, 1], IQ4_XS, dense_bad)]),
    ))

    # 5. Adversarial payload signatures (every block contains flat_scales in qs)
    adv_sig = (d_pos + good_scales + q_sig) * blocks
    cases.append((
        "adversarial payload-sig IQ4_XS",
        write_gguf(tmp / "adv_sig.gguf", [("blk.0.attn_v.weight", [blocks * 256, 1], IQ4_XS, adv_sig)]),
    ))

    # 6. Adversarial scales_h low-byte match (100% s0==0xAA prefilter hits, live scales)
    adv_s0 = (d_pos + struct.pack("<H", 0x00AA) + b"\x00\x00\x00\x00" + q_rand) * blocks
    cases.append((
        "adversarial scales_h-0xAA IQ4_XS",
        write_gguf(tmp / "adv_s0.gguf", [("blk.0.attn_o.weight", [blocks * 256, 1], IQ4_XS, adv_s0)]),
    ))

    return cases


def measure(before, path: Path, rounds: int):
    expected = before(path)
    if weight_axes.superblock_lint(path) != expected:
        raise SystemExit(f"{path.name}: warm-up parity failed")
    arms = (("baseline", before), ("candidate", weight_axes.superblock_lint))
    cpu_samples = {name: [] for name, _ in arms}
    wall_samples = {name: [] for name, _ in arms}
    cpu_ratios = []
    for r in range(1, rounds + 1):
        cpu_round = {name: [] for name, _ in arms}
        for name, fn in (*arms, *reversed(arms)):
            w0, c0 = perf_counter_ns(), process_time_ns()
            result = fn(path)
            dc, dw = process_time_ns() - c0, perf_counter_ns() - w0
            if result != expected:
                raise SystemExit(f"{path.name}: round {r} {name} parity failed")
            cpu_round[name].append(dc)
            cpu_samples[name].append(dc)
            wall_samples[name].append(dw)
        cpu_ratios.append(sum(cpu_round["baseline"]) / sum(cpu_round["candidate"]))
    return (
        statistics.median(cpu_samples["baseline"]) / 1e6,
        statistics.median(cpu_samples["candidate"]) / 1e6,
        statistics.median(cpu_ratios),
        cpu_ratios,
        statistics.median(wall_samples["baseline"]) / 1e6,
        statistics.median(wall_samples["candidate"]) / 1e6,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline", type=Path, required=True,
                    help="baseline checkout dir or coreglass/weight_axes.py file")
    ap.add_argument("--blocks", type=int, default=65_536,
                    help="superblocks per synthetic tensor (default 65536)")
    ap.add_argument("--rounds", type=int, default=5,
                    help="matched ABBA blocks per case (default 5)")
    args = ap.parse_args()
    if min(args.blocks, args.rounds) < 1:
        ap.error("--blocks and --rounds must be positive")
    before = load_baseline(args.baseline)
    with tempfile.TemporaryDirectory() as td:
        for label, path in build_cases(Path(td), args.blocks):
            a_cpu, b_cpu, med_ratio, ratios, a_wall, b_wall = measure(before, path, args.rounds)
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"{label} ({args.blocks:,} blocks, {size_mb:.2f} MiB, {args.rounds} ABBA rounds):")
            print(f"  CPU:  baseline {a_cpu:.2f} ms, candidate {b_cpu:.2f} ms, matched speedup {med_ratio:.2f}x")
            print(f"  wall: baseline {a_wall:.2f} ms, candidate {b_wall:.2f} ms ({a_wall / b_wall:.2f}x)")
            print("  CPU block ratios: " + ", ".join(f"{r:.2f}x" for r in ratios))
    print("identical superblock_lint report on every run")


if __name__ == "__main__":
    main()
