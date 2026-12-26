#!/usr/bin/env python3
"""Matched ABBA on Vulkan compiler stats (synthetic mixed logs or --log PATH)."""

import argparse
import importlib
import json
import runpy
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASELINE = "d539c34fa6edadfcf90ed946face5c05c767f854"


def compiler_log(shaders, disasm_lines, unique_disasm):
    def disasm(base):
        return "".join(f"  s_waitcnt vmcnt(0) ; compiler IR offset {4 * (base + i):#06x}\n"
                       for i in range(disasm_lines))

    shared_disasm = disasm(0)
    blocks = []
    for i in range(shaders):
        if i % 4 == 0:
            blocks.append(f"CS SIMD32 shader: {1054 + i} instrs, 12656 code size, 33 sends, "
                          "6:6 spills:fills, 1024 scratch memory size, 128 grf registers\n")
        else:
            blocks.append(f"Shader Stats for cs_{i}\nCode Size: 1164 bytes\nLDS: 0\nScratch: 0\n"
                          f"SGPRS: 104\nVGPRS: {24 + i % 32}\nSpilled SGPRs: 0\nSpilled VGPRs: 0\n"
                          "WaveSize: 64\nMax Waves: 12\n")
        blocks.append(disasm(i * disasm_lines) if unique_disasm else shared_disasm)
        if i % 64 == 0:
            blocks.append("layers: VALIDATION WARNING: [VUID-example] synthetic diagnostic\n")
        blocks.append("\n")
    return "".join(blocks)


def compare(label, arms, input_value, blocks):
    expected = json.dumps(arms[0](input_value))
    assert json.dumps(arms[1](input_value)) == expected
    timings = [[], []]
    for _ in range(blocks):
        for arm in (0, 1, 1, 0):
            wall, cpu = time.perf_counter(), time.process_time()
            result = arms[arm](input_value)
            timings[arm].append((time.process_time() - cpu, time.perf_counter() - wall))
            assert json.dumps(result) == expected, f"{label}: output differs on arm {'AB'[arm]}"
    for i, clock in enumerate(("CPU", "wall")):
        a, b = [[leg[i] for leg in arm] for arm in timings]
        ratios = [sum(a[j:j + 2]) / sum(b[j:j + 2]) for j in range(0, len(a), 2)]
        ratios_text = ", ".join(f"{r:.2f}x" for r in ratios)
        print(f"{label} {clock}: A={statistics.median(a) * 1e3:.2f} ms, B={statistics.median(b) * 1e3:.2f} ms, "
              f"paired {statistics.median(ratios):.2f}x [{ratios_text}]; exact parity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--shaders", type=int, default=2400)
    parser.add_argument("--disasm-lines", type=int, default=64, help="per shader; set to 0 for a dense log")
    parser.add_argument("--unique-disasm", action="store_true", help="do not repeat the same disassembly across shaders")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    source = subprocess.check_output(["git", "show", f"{args.baseline_ref}:coreglass/vulkan_stats.py"], cwd=ROOT)
    candidate = importlib.import_module("coreglass.vulkan_stats")
    with TemporaryDirectory() as tmp:
        baseline_path = Path(tmp) / "baseline.py"
        baseline_path.write_bytes(source)
        baseline = runpy.run_path(str(baseline_path))
        log = args.log or Path(tmp) / "compiler.log"
        if args.log is None:
            log.write_text(compiler_log(args.shaders, args.disasm_lines, args.unique_disasm), encoding="utf-8")
        text = log.read_text(errors="replace")
        print(f"{'supplied log' if args.log else 'synthetic'}: {log.stat().st_size:,} bytes, "
              f"{len(text.splitlines()):,} lines; {args.blocks} ABBA blocks")
        compare("parser", (baseline["parse_shaderstats"], candidate.parse_shaderstats), text, args.blocks)
        compare("audit", (baseline["audit"], candidate.audit), [log], args.blocks)


if __name__ == "__main__":
    main()
