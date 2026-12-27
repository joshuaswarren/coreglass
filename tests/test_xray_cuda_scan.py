"""Parity of the gated per-line ptxas/SASS scan with the retired regex loops.

`_reference`/`_ref_local_gate` are the pre-change `cuda_resources` and
`cuobjdump_local_zero_gate` implementations kept verbatim: every test runs
both and requires identical kernel records and identical gate verdicts.
"""

from pathlib import Path
import random
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import bench_gates, xray

# --- the retired per-line implementations, verbatim (regexes per line) ---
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


def _reference(text):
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


def _ref_resource_lines(text):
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


def compile_entry(name, arch=None):
    target = f" for '{arch}'" if arch else ""
    return f"ptxas info    : Compiling entry function '{name}'{target}\n"


def properties(name, registers, spill=0):
    return (f"ptxas info    : Function properties for {name}\n"
            f"    0 bytes stack frame, {spill} bytes spill stores, 0 bytes spill loads\n"
            f"ptxas info    : Used {registers} registers\n")


def sass(name, arch=None, ops=("LDL R1, [R2] ;",)):
    section = f"Fatbin elf code:\n================\narch = {arch}\n" if arch else ""
    body = "".join(f"        /*{i * 0x10:04x}*/ {op}\n" for i, op in enumerate(ops))
    return section + f"        Function : {name}\n" + body


def parity(text):
    return (_reference(text), xray.cuda_resources(text))


class ScanParity(unittest.TestCase):
    def test_multi_token_counter_line(self):
        # ptxas packs several counters on one line: search kinds take their
        # first match, findall kinds take every match (and fold into a max).
        text = (compile_entry("k", "sm_90") + properties("k", 0)[:-1]
                + ", 96 bytes cmem[0]\n"
                + "ptxas info    : Used 12 registers, 8 registers, 16 bytes smem, "
                + "3 bytes cmem[2], used 4 barriers\n")
        ref, new = parity(text)
        self.assertEqual(new, ref)
        k = new[("k", "sm_90")]
        self.assertEqual((k["registers"], k["barriers"], k["cmem"], k["smem"]), (12, 4, 96, 16))

    def test_structural_line_suppresses_counters(self):
        # A line matching a structural pattern never runs counter checks: the
        # 99-byte smem beside `arch =` is dropped, while the mid-line
        # `Function :` on a counters line is no header.
        text = (compile_entry("k", "sm_90")
                + "    arch = sm_100    99 bytes smem\n"
                + properties("k", 40)
                + "    7 bytes smem  Function : other\n")
        ref, new = parity(text)
        self.assertEqual(new, ref)
        k = new[("k", "sm_90")]
        self.assertEqual((k["registers"], k["smem"]), (40, 7))
        self.assertNotIn(("other", "sm_100"), new)  # counters line is not a Function header

    def test_check_order_beats_position(self):
        # arch wins over compiling wherever it sits on the line.
        text = "    Compiling entry function 'k' for 'sm_80'   arch = sm_90\n" \
               + properties("k", 5)
        ref, new = parity(text)
        self.assertEqual(new, ref)
        self.assertEqual(new[("k", None)]["registers"], 5)

    def test_gate_tokens_inside_a_sass_line_still_gate(self):
        # An op string that happens to spell a gate keyword (`USED`) must not
        # hide a counter later on the line: gates run on the whole lowered
        # line, never on a post-op tail.
        text = sass("k", "sm_80", ("MUFU.RCP R0, R1 ;",))
        text += "        /*00f0*/ MOV R2, R3 ;   Used 33 registers\n"
        ref, new = parity(text)
        self.assertEqual(new, ref)
        k = new[("k", "sm_80")]
        self.assertEqual((k["sass_instrs"], k["registers"]), (2, 33))

    def test_sass_and_counter_kinds_share_a_line(self):
        text = sass("k", "sm_80", ("LDG.E R0, [R4] ;",))
        text += "        /*00f0*/ STL R8, [R2] ;   Used 33 registers\n"
        ref, new = parity(text)
        self.assertEqual(new, ref)
        k = new[("k", "sm_80")]
        self.assertEqual((k["sass_instrs"], k["sass_local_ops"], k["registers"]), (2, 1, 33))

    def test_line_number_pinned(self):
        text = "\n\nnoise\nnoise\n" + sass("k", "sm_80")
        _, new = parity(text)
        self.assertEqual(new[("k", "sm_80")]["line"], 8)

    def test_trailing_line_without_newline(self):
        text = compile_entry("k", "sm_80") + "ptxas info    : Used 7 registers"
        ref, new = parity(text)
        self.assertEqual(new, ref)
        self.assertEqual(new[("k", "sm_80")]["registers"], 7)


class ResourceLinesParity(unittest.TestCase):
    """`cuobjdump_resource_lines` yields the same stream as the ungated walk,
    and the gate built on it returns identical verdicts."""

    def streams(self, text):
        return list(_ref_resource_lines(text)), list(bench_gates.cuobjdump_resource_lines(text))

    def test_scoped_rows_and_headers(self):
        text = ("Function k1:\n    REG:32    SHARED:0    LOCAL:0\n"
                "Resource usage:\nFunction k2:\n    LOCAL:64    CONSTANT[0]:128\n")
        ref, new = self.streams(text)
        self.assertEqual(new, ref)
        self.assertEqual(len(new), 4)
        self.assertEqual(new[0], (1, (1, "k1"), None))
        self.assertEqual(new[3][1], (4, "k2"))
        ok, reasons = bench_gates.cuobjdump_local_zero_gate(text)
        self.assertEqual((ok, reasons), _ref_local_gate(text))
        self.assertFalse(ok)

    def test_section_resets_scope(self):
        text = ("Function k1:\n    LOCAL:0\narch = sm_90\n    LOCAL:8\n")
        ref, new = self.streams(text)
        self.assertEqual(new, ref)
        self.assertIsNone(new[-1][1])  # LOCAL row after the arch section has no scope

    def test_gate_verdicts(self):
        self.assertEqual(bench_gates.cuobjdump_local_zero_gate(
            "Function k:\n    REG:8    LOCAL:0\n")[0], True)
        self.assertIsNone(bench_gates.cuobjdump_local_zero_gate(
            "arch = sm_90\n    REG:8\n")[0])  # SASS-only: no LOCAL evidence
        ok, reasons = bench_gates.cuobjdump_local_zero_gate("Function k:\n    REG:8\n")
        self.assertFalse(ok)  # named block without a LOCAL count
        self.assertEqual((ok, reasons),
                         _ref_local_gate("Function k:\n    REG:8\n"))


class DifferentialFuzz(unittest.TestCase):
    def test_seeded_random_logs_identical(self):
        rng = random.Random(20261226)
        for trial in range(60):
            parts = []
            for _ in range(rng.randrange(1, 6)):
                parts.append(compile_entry(rng.choice(["k", "k2", "_Z3foov"]),
                                           rng.choice(["sm_80", "sm_90", None])))
                parts.append(properties(rng.choice(["k", "helper", "_Z3foov"]),
                                        rng.randrange(0, 200), rng.randrange(0, 64)))
            for _ in range(rng.randrange(1, 4)):
                ops = tuple(rng.choice(["LDL R1, [R2] ;", "BAR.SYNC 0x0 ;",
                                        "TCGEN05.MMA R0, R1, R2 ;", "FMUL R3, R4, R5 ;",
                                        "NOP ;"])
                            for _ in range(rng.randrange(0, 8)))
                parts.append(sass(rng.choice(["k", "helper"]), rng.choice(["sm_80", "sm_90", None]), ops))
            for _ in range(rng.randrange(0, 3)):
                parts.append(f"Function blk{rng.randrange(3)}:\n"
                             f"    REG:{rng.randrange(0, 200)}    LOCAL:{rng.randrange(0, 3) * 8}\n")
            parts.append("garbage line with no tokens\n" * rng.randrange(0, 4))
            text = "".join(parts)
            with self.subTest(trial=trial):
                self.assertEqual(_reference(text), xray.cuda_resources(text))
                self.assertEqual(list(_ref_resource_lines(text)),
                                 list(bench_gates.cuobjdump_resource_lines(text)))
                self.assertEqual(_ref_local_gate(text),
                                 bench_gates.cuobjdump_local_zero_gate(text))


class PairBucketing(unittest.TestCase):
    def test_duplicate_name_equal_counters_pair_first_match(self):
        from coreglass import kernel_counters
        shared = {"registers": 32, "instructions": 10}
        before = [{"kernel": "gemm", "tool_kind": "cu", "counters": dict(shared)},
                  {"kernel": "gemm", "tool_kind": "cu", "counters": {"registers": 40}}]
        after = [{"kernel": "gemm", "tool_kind": "cu", "counters": {"registers": 40}},
                 {"kernel": "gemm", "tool_kind": "cu", "counters": dict(shared)}]
        block = kernel_counters.compare({"kernels": before}, {"kernels": after})
        self.assertEqual(block["compared"], 2)
        self.assertFalse(any(r["kernel"] == "gemm" and r["counter"] == "registers"
                             for r in block["rows"]))

    def test_duplicate_name_unpaired_remainder_ordered(self):
        from coreglass import kernel_counters
        mk = lambda regs: {"kernel": "gemm", "tool_kind": "cu", "counters": {"registers": regs}}
        block = kernel_counters.compare({"kernels": [mk(10), mk(20), mk(30)]},
                                        {"kernels": [mk(20), mk(30), mk(99)]})
        # mk(20) and mk(30) match by equal counters; mk(10) vs mk(99) pair in order.
        self.assertEqual(block["compared"], 3)
        reg = next(r for r in block["rows"] if r["counter"] == "registers")
        self.assertEqual((reg["before"], reg["after"], reg["paired_by"]), (10, 99, "order"))


if __name__ == "__main__":
    unittest.main()
