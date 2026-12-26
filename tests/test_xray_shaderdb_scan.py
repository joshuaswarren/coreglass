"""Parity of the gated shader-stats scans with the retired per-line regex loops.

`_ref_shaderdb` is the pre-change `xray.parse_shaderdb_text` kept verbatim:
every test runs both sides and
requires identical rows. The gate set is load-bearing — a token that does not
cover a regex's anchor class shows up as a dropped row here, not in a commit
message.
"""

import random
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import xray

# --- the retired parse_shaderdb_text, verbatim (regexes on every line) ---
_REF_SHADER_LINE = re.compile(r"^(CS SIMD(?:8|16|32)|[A-Za-z][A-Za-z0-9]{0,7})\s+shader:\s*(.*)$")
_REF_SHADER_NAME = re.compile(r"^(?:--|shaderdb)\s+(\S.*?):?\s+(?=(?:CS SIMD(?:8|16|32)|[A-Z]{2,3})\s+shader:)")
_REF_NUM_LABEL = re.compile(r"(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _/-]*?)(?=,|$)")
_REF_SPILLS_FILLS = re.compile(r"(\d+):(\d+)\s+spills:fills")
_REF_RADV_NAME = re.compile(r"^(\S[^:]*):\s*$")
_REF_RADV_OPEN = re.compile(r"^\*+\s*SHADER STATS\s*\*+\s*$")
_REF_RADV_CLOSE = re.compile(r"^\*{5,}\s*$")
_REF_RADV_FIELD = re.compile(r"^([A-Za-z][A-Za-z0-9 _-]*?):\s*(.+?)\s*$")

from coreglass import pipeline_stats  # noqa: E402
_REF_RADV_KEY = pipeline_stats.KEYS["amd"]
_REF_RADV_HEADER_NUM = {"num_ssbos": "num_ssbos"}


def _ref_radv_stage(header):
    ms = (header.get("shader") or "").removeprefix("MESA_SHADER_").lower()
    return f"{ms} shader" if ms else "shader"


_REF_BRW_GRF = re.compile(r"GRF registers:\s*(\d+)")
_REF_BRW_COMPACT = re.compile(r"Compacted (\d+) to (\d+) bytes")
_REF_BRW_PROMOTED = re.compile(r"Promoted (\d+) constants")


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


# --- line generators covering every consumed shape ---
def agx_line(rng):
    return (f"{rng.choice(['CS', 'VS', 'FS', 'GS'])} shader: {rng.randrange(4000)} instrs, "
            f"{rng.randrange(3000)} alu, {rng.randrange(2000)} fscib, {rng.randrange(200)} ic, "
            f"{rng.randrange(30000)} code size, {rng.randrange(120)} gprs, "
            f"{rng.randrange(500)} uniforms, {rng.randrange(200)} scratch, "
            f"{rng.choice([512, 896, 1024])} threads, {rng.randrange(4)} loops, "
            f"{rng.randrange(3)}:{rng.randrange(3)} spills:fills, {rng.randrange(300)} preamble inst")


def radv_block(rng):
    head = rng.choice(["", "gemm_shader:\n", "shader: MESA_SHADER_COMPUTE\n"])
    n = rng.randrange(3, 9)
    stats = "".join(f"{k}: {rng.randrange(4096)}\n" for k in rng.sample(
        ["Num Vgprs", "Num Sgprs", "Code Size", "LDS", "Scratch Size", "Num Spilled Vgprs",
         "Waves", "Max Waves", "Instruction Count", "VALU", "SALU"], n))
    return f"{head}*** SHADER STATS ***\n{stats}*****\n"


def xe_line(rng):
    return (f"CS SIMD{rng.choice([8, 16, 32])} shader: {rng.randrange(4000)} instrs, "
            f"{rng.randrange(30000)} code size, {rng.randrange(40)} sends, "
            f"{rng.randrange(3)}:{rng.randrange(3)} spills:fills, "
            f"{rng.randrange(200)} scratch memory size, {rng.randrange(256)} grf registers")


def kv_block(rng):
    head = rng.choice(["Shader: vs\n", "shader stats for fs\n", "Shader stage: compute\n"])
    stats = "".join(f"{k}: {rng.randrange(512)}\n" for k in rng.sample(
        ["VGPRs", "SGPRs", "LDS", "Scratch", "Spilled VGPRs", "Code Size", "wave64",
         "waves per cu", "max waves"], rng.randrange(2, 6)))
    return head + stats + "\n"


def disasm(rng, n):
    ops = ["v_add_f32 v1, v2, v3", "s_load_dwordx4 s[4:7], s[0:1], 0x0", "global_store_dword v[4:5], v6",
           "s_waitcnt vmcnt(0)", "  /* 0x0040 */ LDS.32 R4, [R5] ;", "MAD.F32 R8, R9, R10, R11",
           "nop", "  mul64.out w0, w1, w2", "BRA 0x180 ;", "uniform load imm16 0x3f800000"]
    return "".join(f"{rng.choice(ops)}\n" for _ in range(n))


def validation_line(rng):
    return (f"Validation {rng.choice(['Error', 'Warning', 'Performance'])}: "
            f"[ {rng.choice(['VUID-vkCmdDispatch', 'VUID-VkShaderModuleCreateInfo', 'VUID-None'])}-xxx ] "
            f"message {rng.randrange(9999)}")


class Parity(unittest.TestCase):
    def test_stats_only_fixture_text(self):
        text = (Path(__file__).resolve().parent / "fixtures" / "xray" / "shaderdb-agx.log").read_text()
        self.assertEqual(_ref_shaderdb(text, "t.log"), xray.parse_shaderdb_text(text, "t.log"))

    def test_named_rows(self):
        text = "-- lse_base: CS shader: 630 instrs, 410 alu, 49 gprs, 0:0 spills:fills\n"
        self.assertEqual(_ref_shaderdb(text, "t"), xray.parse_shaderdb_text(text, "t"))

    def test_radv_block_with_headers(self):
        text = ("gemm:\nshader: MESA_SHADER_COMPUTE\nworkgroup_size: 64\nsource_blake3: {ab12,cd34}\n"
                "num_ssbos: 2\n*** SHADER STATS ***\nNum Vgprs: 40\nCode Size: 1024\nVALU: 33\n"
                "SALU: 7\nNum Spilled Vgprs: 0\n*****\n")
        self.assertEqual(_ref_shaderdb(text, "t"), xray.parse_shaderdb_text(text, "t"))

    def test_lines_that_look_close_but_are_not_rows(self):
        text = ("shaderdb tools version 9\nSHADERDB dump follows\n"
                "note: this shader: was not a stats row\n"
                "shader: something without stats\n"
                "a line about SHADER modules and stages\n"
                "Shader Stats follows\n*** not stats ***\n")
        self.assertEqual(_ref_shaderdb(text, "t"), xray.parse_shaderdb_text(text, "t"))



class DifferentialFuzz(unittest.TestCase):
    def test_seeded_random_dumps_identical(self):
        rng = random.Random(20261226)
        for trial in range(80):
            parts = []
            for _ in range(rng.randrange(1, 8)):
                kind = rng.randrange(6)
                if kind == 0:
                    parts.append(agx_line(rng) + "\n")
                elif kind == 1:
                    parts.append(radv_block(rng))
                elif kind == 2:
                    parts.append(xe_line(rng) + "\n")
                elif kind == 3:
                    parts.append(kv_block(rng))
                elif kind == 4:
                    parts.append(validation_line(rng) + "\n")
                else:
                    parts.append(disasm(rng, rng.randrange(0, 12)))
            text = "".join(parts)
            with self.subTest(trial=trial):
                self.assertEqual(_ref_shaderdb(text, "t"), xray.parse_shaderdb_text(text, "t"))


if __name__ == "__main__":
    unittest.main()
