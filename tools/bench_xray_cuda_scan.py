#!/usr/bin/env python3
"""ABBA benchmark: gated per-line ptxas/SASS scan vs the retired regex loops.

A = `_reference` — the pre-change `cuda_resources` per-line regex battery plus
the pre-change `cuobjdump_local_zero_gate` line walk (both kept verbatim
below). B = the shipped pair `coreglass.xray.cuda_resources` +
`coreglass.bench_gates.cuobjdump_local_zero_gate`, where each line pays a
substring prefilter before any regex.

Rounds run A B B A so cache warmth and clock drift land on both sides evenly.
Every round asserts identical kernels dicts and identical gate verdicts — a
win that reads different counters is not a win.

Usage: tools/bench_xray_cuda_scan.py [SASS instructions per round = 120000] [rounds = 4]
"""
import random
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import bench_gates, xray

_REF_COMPILING = re.compile(r"Compiling entry function\s+'([^']+)'(?:\s+for\s+'([^']+)')?",
                            re.IGNORECASE)
_REF_PROPS = re.compile(r"Function properties for\s+(\S+)", re.IGNORECASE)
_REF_REGS = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_REF_BARRIERS = re.compile(r"used\s+(\d+)\s+barriers", re.IGNORECASE)
_REF_BYTES = re.compile(r"(\d+)\s+bytes\s+(smem|lmem|stack frame|spill stores|spill loads)",
                        re.IGNORECASE)
_REF_CMEM = re.compile(r"(\d+)\s+bytes\s+cmem(?:\[\d+\])?", re.IGNORECASE)
_REF_CTIME = re.compile(r"Compile time\s*=\s*([0-9.]+)\s*ms", re.IGNORECASE)
_REF_SASS_FN = re.compile(r"^\s*Function\s*:\s*(\S+)")
_REF_SASS_LINE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)")
_REF_SASS_ARCH = re.compile(r"\barch\s*=\s*(sm_\S+)", re.IGNORECASE)

_REF_RESOURCE_ROW = re.compile(
    r"^\s*(?:REG|STACK|SHARED|LOCAL|CONSTANT\[[0-9]+\]|TEXTURE|SURFACE|SAMPLER)\s*:", re.I)
_REF_RESOURCE_FUNCTION = re.compile(r"^\s*Function\s+(\S+)\s*:\s*$", re.I)
_REF_SECTION = re.compile(r"^\s*(?:Fatbin\b|arch\s*=|Function\s*:|ptxas\b|Resource usage:)", re.I)
_REF_CU_LOCAL = re.compile(r"(?<!\S)LOCAL[ \t]*:[ \t]*([^ \t]*)", re.I)


def _ref_resource_lines(text):
    """The pre-change `cuobjdump_resource_lines`, verbatim."""
    scope = None
    for line_no, line in enumerate(text.splitlines(), 1):
        if match := _REF_RESOURCE_FUNCTION.match(line):
            scope = (line_no, match[1])
            yield line_no, scope, None
        elif _REF_SECTION.match(line):
            scope = None
        elif _REF_RESOURCE_ROW.match(line):
            yield line_no, scope, line


def _ref_local_gate(text):
    """The pre-change `cuobjdump_local_zero_gate` body over `_ref_resource_lines`."""
    reasons = []
    named_blocks = {}
    nonzero = set()
    bad_blocks = set()
    observed = False
    for line_no, scope, line in _ref_resource_lines(text):
        if line is None:
            named_blocks[scope] = False
            continue
        for match in _REF_CU_LOCAL.finditer(line):
            observed = True
            if scope is not None:
                named_blocks[scope] = True
            token = match[1]
            digits = token.lstrip("0") or "0"
            if not token.isascii() or not token.isdecimal() or len(digits) > 20 or int(digits) >= 2**64:
                reasons.append(f"cuobjdump line {line_no}: invalid LOCAL count {token[:40]!r}")
                continue
            if value := int(digits):
                nonzero.add(value)
                bad_blocks.add(scope if scope is not None else (line_no, None))
    for (_, name), has_local in named_blocks.items():
        if not has_local:
            reasons.append(f"cuobjdump {name}: missing LOCAL count")
    if nonzero:
        reasons.append(f"cuobjdump LOCAL != 0 on {len(bad_blocks)} function(s) "
                       f"(values include {sorted(nonzero)[:5]})")
    return (False if reasons else True if observed else None), reasons


def _reference(text):
    """The pre-change `cuda_resources` loop, verbatim."""
    kernels = {}
    cur = ptxas_arch = sass_arch = None
    for number, line in enumerate(text.splitlines(), 1):
        if a := _REF_SASS_ARCH.search(line):
            sass_arch = a.group(1)
            cur = None
            continue
        if m := _REF_COMPILING.search(line):
            ptxas_arch = m.group(2)
            cur = (m.group(1), ptxas_arch)
        elif m := _REF_PROPS.search(line):
            cur = (m.group(1), ptxas_arch)
        elif m := _REF_SASS_FN.match(line):
            cur = (m.group(1), sass_arch)
        if m:
            if cur not in kernels:
                kernels[cur] = {"line": number, "sass_instrs": 0, "sass_local_ops": 0,
                                "sass_barriers": 0}
            continue
        if cur is None:
            continue
        k = kernels[cur]
        if m := _REF_REGS.search(line):
            k["registers"] = max(k.get("registers", 0), int(m.group(1)))
        if m := _REF_BARRIERS.search(line):
            k["barriers"] = max(k.get("barriers", 0), int(m.group(1)))
        for num, key in _REF_BYTES.findall(line):
            key = key.lower().replace(" ", "_")
            k[key] = max(k.get(key, 0), int(num))
        for num in _REF_CMEM.findall(line):
            k["cmem"] = max(k.get("cmem", 0), int(num))
        if m := _REF_CTIME.search(line):
            k["compile_ms"] = float(m.group(1))
        if m := _REF_SASS_LINE.match(line):
            op = m.group(1)
            k["sass_instrs"] += 1
            if op.startswith("LDL") or op.startswith("STL"):
                k["sass_local_ops"] += 1
            elif op.startswith("BAR"):
                k["sass_barriers"] += 1
            elif op.startswith("TCGEN05"):
                k["sass_tcgen05"] = k.get("sass_tcgen05", 0) + 1
            else:
                k.setdefault("unmodeled_ops", []).append(op)
    return kernels


def _gen_dump(rng, instrs, kernels=3):
    """A representative nvcc/ptxas + cuobjdump log of `kernels` functions and
    `instrs` SASS lines each: section headers, resource rows, debug noise."""
    ops = ["LDG.E.128 R0, [R4] ;", "STG.E.64 [R8], R10 ;", "FFMA R12, R14, R16, R12 ;",
           "LDL R2, [R4.16] ;", "STL [R6], R20 ;", "BAR.SYNC 0x0 ;", "@P0 BRA 0x340 ;",
           "TCGEN05.MMA R0, R4, R8 ;", "IMAD.WIDE R4, R6, R8, R4 ;", "EXIT ;"]
    out = ["nvcc -O3 -arch=sm_90a -Xptxas=-v kernel.cu\n"]
    for k in range(kernels):
        name = f"_Z5gemm_{k}i"
        out += [f"ptxas info    : Compiling entry function '{name}' for 'sm_90a'\n",
                f"ptxas info    : Function properties for {name}\n",
                "    40 bytes stack frame, 40 bytes spill stores, 40 bytes spill loads\n",
                "ptxas info    : Used 168 registers, 96 bytes cmem[0], used 2 barriers\n",
                "ptxas info    : Compile time = 12.3456 ms\n",
                f"Function {name}:\n    REG:168    SHARED:0    LOCAL:{64 if k == 2 else 0}\n",
                "cuobjdump --dump-sass kernel.cubin\n",
                "Fatbin elf code:\n================\narch = sm_90a\n\n",
                f"        Function : {name}\n"]
        for i in range(instrs):
            pred = "@!P1 " if rng.random() < 0.05 else ""
            out.append(f"        /*{i * 0x10:04x}*/ {pred}{rng.choice(ops)}\n")
        out.append("        .section .debug_info\n")
    return "".join(out)


def main():
    instrs = int(sys.argv[1]) if len(sys.argv) > 1 else 120_000
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    text = _gen_dump(random.Random(7), instrs)
    mb = len(text) / 1e6
    print(f"corpus: {mb:.1f} MB, {text.count(chr(10)):,} lines, 3 kernels", flush=True)
    sides = {"ref": [], "tok": []}
    expected = None
    for r in range(rounds):
        for arm in ("ref", "tok", "tok", "ref"):  # ABBA
            t0 = time.perf_counter()
            if arm == "ref":
                got = (_reference(text), _ref_local_gate(text))
            else:
                got = (xray.cuda_resources(text), bench_gates.cuobjdump_local_zero_gate(text))
            sides[arm].append(time.perf_counter() - t0)
            if expected is None:
                expected = got
            assert got == expected, f"{arm} output diverged from reference"
    a, b = statistics.median(sides["ref"]), statistics.median(sides["tok"])
    print(f"ref loops: {a * 1e3:8.1f} ms median")
    print(f"gated    : {b * 1e3:8.1f} ms median")
    print(f"speedup  : {a / b:.2f}x")
    if b == 0 or a / b < 3.0:
        print("BELOW the >=3x target", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
