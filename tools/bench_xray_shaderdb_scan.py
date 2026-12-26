#!/usr/bin/env python3
"""ABBA benchmark: gated shader-stats scans vs the retired per-line loops.

A = `_reference` — the pre-change `xray.parse_shaderdb_text` loop, kept
verbatim below (a regex battery on every line). B = the shipped gated
version, which jumps the cursor to the next "shader"/"SHADER" line with
`str.find` so the disassembly body never reaches a regex.

The corpus is a realistic shaderdb capture: per compiled shader, one stats
row or RADV stats block amid a few thousand lines of disassembly listing —
the shape `AGX_MESA_DEBUG=shaderdb`, `RADV_DEBUG=shaderstats` and
`INTEL_DEBUG=cs` actually emit. Rounds run A B B A so cache warmth and clock
drift land on both sides evenly. Every round asserts identical rows — a win
that reads different lines is not a win.

Usage: tools/bench_xray_shaderdb_scan.py [shaders = 400] [disasm lines per shader = 600] [rounds = 4]
"""
import random
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import pipeline_stats, xray

# --- the retired parse_shaderdb_text, verbatim ---
_REF_SHADER_LINE = re.compile(r"^(CS SIMD(?:8|16|32)|[A-Za-z][A-Za-z0-9]{0,7})\s+shader:\s*(.*)$")
_REF_SHADER_NAME = re.compile(r"^(?:--|shaderdb)\s+(\S.*?):?\s+(?=(?:CS SIMD(?:8|16|32)|[A-Z]{2,3})\s+shader:)")
_REF_NUM_LABEL = re.compile(r"(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _/-]*?)(?=,|$)")
_REF_SPILLS_FILLS = re.compile(r"(\d+):(\d+)\s+spills:fills")
_REF_RADV_NAME = re.compile(r"^(\S[^:]*):\s*$")
_REF_RADV_OPEN = re.compile(r"^\*+\s*SHADER STATS\s*\*+\s*$")
_REF_RADV_CLOSE = re.compile(r"^\*{5,}\s*$")
_REF_RADV_FIELD = re.compile(r"^([A-Za-z][A-Za-z0-9 _-]*?):\s*(.+?)\s*$")
_REF_RADV_KEY = pipeline_stats.KEYS["amd"]
_REF_RADV_HEADER_NUM = {"num_ssbos": "num_ssbos"}
_REF_BRW_GRF = re.compile(r"GRF registers:\s*(\d+)")
_REF_BRW_COMPACT = re.compile(r"Compacted (\d+) to (\d+) bytes")
_REF_BRW_PROMOTED = re.compile(r"Promoted (\d+) constants")


def _ref_radv_stage(header):
    ms = (header.get("shader") or "").removeprefix("MESA_SHADER_").lower()
    return f"{ms} shader" if ms else "shader"


def _ref_brw_fields(rest):
    fields = {}
    for pat, key, group in ((_REF_BRW_GRF, "grf", 1), (_REF_BRW_COMPACT, "code_size", 2),
                            (_REF_BRW_PROMOTED, "promoted_constants", 1)):
        m = pat.search(rest)
        if m:
            fields[key] = int(m.group(group))
            rest = rest[:m.start()] + rest[m.end():]
    for seg in re.split(r"\.\s*", rest):
        m = _REF_SPILLS_FILLS.search(seg)
        if m:
            fields["spills"] = int(m.group(1))
            fields["fills"] = int(m.group(2))
        for num, label in re.findall(r"(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _-]*?)(?=,|\.|$)", seg):
            key = label.strip().lower().replace(" ", "_")
            if key in ("spills:fills",):
                continue
            fields.setdefault(key, int(num.replace(",", "")))
    return fields


def _ref_shaderdb(text, path):
    rows = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if _REF_RADV_OPEN.match(stripped):
            name, header = "", {}
            j = i - 1
            while j >= 0 and i - j <= 6:
                prev = lines[j].strip()
                nm = _REF_RADV_NAME.match(prev)
                fm = _REF_RADV_FIELD.match(prev)
                if nm:
                    name = name or nm.group(1).strip().lower()
                elif fm:
                    header[fm.group(1).strip().lower()] = fm.group(2)
                else:
                    break
                j -= 1
            fields = {}
            j = i + 1
            while j < len(lines) and not _REF_RADV_CLOSE.match(lines[j].strip()):
                fm = _REF_RADV_FIELD.match(lines[j].strip())
                if fm and fm.group(1) in _REF_RADV_KEY:
                    try:
                        fields[_REF_RADV_KEY[fm.group(1)]] = int(fm.group(2).replace(",", ""))
                    except ValueError:
                        pass
                j += 1
            if fields:
                if "valu" in fields or "salu" in fields:
                    fields["alu"] = fields.get("valu", 0) + fields.get("salu", 0)
                for hk, fk in _REF_RADV_HEADER_NUM.items():
                    try:
                        fields[fk] = int(header[hk])
                    except (KeyError, ValueError):
                        pass
                stage = name or _ref_radv_stage(header)
                row = {"stage": stage, "isa": "amd", "fields": fields,
                       "raw": f"{stage}: SHADER STATS"}
                for hk in ("workgroup_size", "source_blake3"):
                    if header.get(hk):
                        row[hk] = header[hk]
                rows.append(row)
            i = j + 1
            continue
        i += 1
        named = _REF_SHADER_NAME.match(stripped)
        m = _REF_SHADER_LINE.match(stripped[named.end():] if named else stripped)
        if not m:
            continue
        stage, rest = m.group(1), m.group(2)
        fields = {}
        rest2 = _REF_SPILLS_FILLS.sub(lambda mm: f"{mm.group(1)} spills, {mm.group(2)} fills", rest)
        for num, label in _REF_NUM_LABEL.findall(rest2):
            key = label.strip().lower().replace(" ", "_")
            fields[key] = int(num.replace(",", ""))
        isa = "agx"
        if stage.startswith("CS SIMD"):
            isa = "intel"
            for key, name in (("grf_registers", "grf"), ("scratch_memory_size", "scratch")):
                if key in fields:
                    fields[name] = fields.pop(key)
        elif ". " in rest or stage.upper().startswith("SIMD"):
            bf = _ref_brw_fields(rest)
            if len(bf) > len(fields):
                fields, isa = bf, "intel"
        if not fields:
            continue
        rows.append({"stage": named[1] if named else stage, "isa": isa, "fields": fields, "raw": stripped})
    return rows


def _reference(text):
    return _ref_shaderdb(text, "bench.log")


_OPS = ["v_add_f32 v{0}, v{1}, v{2}", "s_load_dwordx4 s[{0}:{3}], s[{1}:{2}], 0x0",
        "global_store_dword v[{0}:{1}], v{2}", "s_waitcnt vmcnt(0)",
        "        /* {4:#06x} */ LDS.32 R{0}, [R{1}] ;", "MAD.F32 R{0}, R{1}, R{2}, R{3}",
        "exp DONE m{0}, m{1}", "BRA {4:#x} ;", "uniform load imm16 {4:#x}",
        "flat_load_dwordx2 v[{0}:{1}], v[{2}:{3}]"]


def _gen_dump(rng, shaders, disasm_per):
    """One realistic shaderdb capture: per shader a stat row/block, a header,
    a source listing and a disassembly listing — the shape real debug dumps
    emit."""
    out = ["RADV_DEBUG=shaderstats INTEL_DEBUG=cs AGX_MESA_DEBUG=shaderdb\n"]
    for k in range(shaders):
        name = f"kernel_{k}"
        out.append(f"-- {name}: CS shader: {rng.randrange(3000)} instrs, "
                   f"{rng.randrange(2000)} alu, {rng.randrange(30000)} code size, "
                   f"{rng.randrange(128)} gprs, {rng.randrange(4)}:{rng.randrange(4)} spills:fills, "
                   f"{rng.randrange(300)} preamble inst\n")
        out.append(f"shader: MESA_SHADER_COMPUTE\nworkgroup_size: {rng.choice([32, 64, 128])}\n"
                   f"*** SHADER STATS ***\nNum Vgprs: {rng.randrange(256)}\n"
                   f"Num Sgprs: {rng.randrange(96)}\nCode Size: {rng.randrange(4096)}\n"
                   f"LDS: {rng.randrange(1024)}\nScratch Size: {rng.randrange(256)}\n"
                   f"Waves: {rng.randrange(32)}\nMax Waves: {rng.randrange(16)}\n"
                   f"VALU: {rng.randrange(2000)}\nSALU: {rng.randrange(200)}\n*****\n")
        out.append(f"CS SIMD32 shader: {rng.randrange(4000)} instrs, "
                   f"{rng.randrange(60000)} code size, {rng.randrange(64)} sends, "
                   f"{rng.randrange(6)}:{rng.randrange(6)} spills:fills, "
                   f"{rng.randrange(200)} scratch memory size, {rng.randrange(256)} grf registers\n")
        out.append(f"Shader: fs\nVGPRs: {rng.randrange(256)}\nSGPRs: {rng.randrange(96)}\n"
                   f"Scratch: {rng.randrange(256)}\nCode Size: {rng.randrange(8192)}\n\n")
        out.append(f"// source for {name}\n")
        for i in range(disasm_per):
            out.append(_OPS[rng.randrange(len(_OPS))].format(
                rng.randrange(64), rng.randrange(64), rng.randrange(64), rng.randrange(64),
                rng.randrange(0x10000)) + "\n")
        if rng.random() < 0.3:
            out.append(f"Validation Warning: [ VUID-{name}-x ] message {k}\n")
    return "".join(out)


def main():
    shaders = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    disasm_per = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    text = _gen_dump(random.Random(7), shaders, disasm_per)
    mb = len(text) / 1e6
    print(f"corpus: {mb:.1f} MB, {text.count(chr(10)):,} lines, {shaders} shaders", flush=True)
    sides = {"ref": [], "gate": []}
    expected = None
    for _ in range(rounds):
        for arm in ("ref", "gate", "gate", "ref"):  # ABBA
            t0 = time.perf_counter()
            got = _reference(text) if arm == "ref" else xray.parse_shaderdb_text(text, "bench.log")
            sides[arm].append(time.perf_counter() - t0)
            if expected is None:
                expected = got
            assert got == expected, f"{arm} output diverged from reference"
    a, b = statistics.median(sides["ref"]), statistics.median(sides["gate"])
    print(f"ref loops: {a * 1e3:8.1f} ms median")
    print(f"gated    : {b * 1e3:8.1f} ms median")
    print(f"speedup  : {a / b:.2f}x")
    if b == 0 or a / b < 3.0:
        print("BELOW the >=3x target", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
