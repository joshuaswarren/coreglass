"""Static SPV_KHR_cooperative_matrix sites and dense-GEMM tile padding, without a GPU."""

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import __main__ as cli
from coreglass import xray, xray_schema, xray_term

FIXTURE = Path(__file__).parent / "fixtures" / "receipts" / "coopmat.spvasm"
ASM = FIXTURE.read_text()
MMA = "%d = OpCooperativeMatrixMulAddKHR %C %a %b %initial"


def binary(order):
    # Numeric IDs, in wire order. No SPIRV-Tools dependency on the test host.
    words = [0x07230203, 0x00010500, 0, 64, 0]

    def op(code, *args):
        words.extend([((len(args) + 1) << 16) | code, *args])

    op(15, 5, 30, 0x6d6d6567, 0, 40)  # GLCompute, "gemm", interface
    op(21, 1, 32, 0)
    op(22, 2, 16)
    op(22, 3, 32)
    for i, value in enumerate((0, 1, 2, 3, 4, 8, 16), 4):
        op(43, 1, i, value)
    op(4456, 11, 2, 7, 9, 8, 4)   # A
    op(4456, 12, 2, 7, 8, 10, 5)  # B
    op(4456, 13, 3, 7, 9, 10, 6)  # C
    op(44, 13, 14, 15)
    op(54, 23, 30, 0, 24)
    op(248, 31)
    op(4460, 1, 16, 13)
    op(4457, 11, 17, 40, 4, 8)
    op(4457, 12, 18, 41, 4, 10)
    op(4459, 13, 19, 17, 18, 14, 0)
    op(4458, 42, 19, 4, 10)
    op(253)
    op(56)
    return struct.pack(f"{order}{len(words)}I", *words)


class Coopmat(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, data):
        if isinstance(data, bytes):
            path = self.root / "shader.spv"
            path.write_bytes(data)
        else:
            path = self.root / "shader.txt"
            path.write_text(data)
        return path

    def report(self, data: str | bytes = ASM, shape=None):
        path = self.write(data)
        report = xray.ingest([path], matrix_shape=shape)
        self.assertEqual(report["skipped"], [])
        self.assertEqual(report["tools"], ["vulkan:spirv-coopmat"])
        self.assertEqual(report["sources"], [str(path)])
        self.assertEqual(xray_schema.report_findings(report), [])
        return report

    @staticmethod
    def rows(report, entry="gemm"):
        return {r["counter"]: r for r in report["attribution"] if r["scope"] == entry}

    def test_static_mix_and_nonsquare_tile_without_problem_size(self):
        report = xray.ingest([FIXTURE])
        self.assertFalse(report["skipped"])
        rows = self.rows(report)
        self.assertEqual({key: row["value"] for key, row in rows.items()}, {
            "coopmat_load": 2, "coopmat_store": 1, "coopmat_mul_add": 1, "coopmat_length": 1,
            "coopmat_mma_pct": 20, "coopmat_tile": 1, "coopmat_macs": 512,
        })
        self.assertEqual(rows["coopmat_tile"]["tile_mnk"], [8, 16, 4])
        self.assertEqual([(r["label"], r["value"]) for r in report["compile"]], [("OpTypeCooperativeMatrixKHR", 3)])
        self.assertEqual(rows["coopmat_mul_add"]["prov"], "measured")
        self.assertEqual(rows["coopmat_macs"]["prov"], "modeled")
        self.assertEqual(rows["coopmat_mma_pct"]["prov"], "modeled")
        self.assertFalse(any("share" in r for r in rows.values()))
        self.assertIn("OpCooperativeMatrixMulAddKHR", xray.markdown(report))
        self.assertIn("8x16x4", xray_term.render(report))
        self.assertIn("--matrix-shape", xray.markdown(report))

    def test_raw_ids_hex_literals_and_binary_orders_match_disassembly(self):
        expected = self.rows(self.report(shape=[9, 17, 5]))
        for data in (ASM.replace("%m ", "%99 ").replace("%uint 8", "%uint 0x8"), binary("<"), binary(">")):
            with self.subTest(data=str(data)[:20]):
                actual = self.rows(self.report(data, [9, 17, 5]))
                self.assertEqual({k: (v["label"], v["value"]) for k, v in actual.items()},
                                 {k: (v["label"], v["value"]) for k, v in expected.items()})

    def test_padding_counts_m_n_and_k_and_only_once_per_shape(self):
        twice = ASM.replace(MMA, MMA + "\n%e = OpCooperativeMatrixMulAddKHR %C %a %b %d None")
        for shape, padded in (([9, 17, 5], [16, 32, 8]), ([8, 32, 8], [8, 32, 8]), ([1, 16, 4], [8, 16, 4])):
            with self.subTest(shape=shape):
                report = self.report(twice, shape)
                rows = self.rows(report)
                self.assertEqual(rows["coopmat_tile"]["value"], 2)
                self.assertAlmostEqual(rows["coopmat_mma_pct"]["value"], 100 / 3)
                self.assertEqual(rows["coopmat_macs"]["value"], 1024)
                util = rows["coopmat_tile_utilization_pct"]
                self.assertEqual((util["prov"], util["unit"]), ("modeled", "%"))
                self.assertEqual(util["padded_mnk"], padded)
                self.assertEqual(util["problem_mnk"], shape)
                self.assertAlmostEqual(util["value"], 100 * shape[0]*shape[1]*shape[2] / (padded[0]*padded[1]*padded[2]), places=2)
                self.assertIn("tile utilization", xray_term.render(report))
                self.assertNotIn("--matrix-shape", xray.markdown(report))

    def test_loads_and_lengths_do_not_imply_matrix_arithmetic(self):
        report = self.report(ASM.replace(MMA, "").replace("OpCooperativeMatrixStoreKHR %pc %d %zero %n", ""))
        rows = self.rows(report)
        self.assertEqual(rows["coopmat_mma_pct"]["value"], 0)
        self.assertNotIn("coopmat_macs", rows)
        self.assertIn("no OpCooperativeMatrixMulAddKHR", " ".join(report["flags"]))

    def test_entry_reachability_not_call_frequency_or_unrelated_functions(self):
        extra = '''
%other = OpFunction %void None %fn
%l = OpLabel
%call = OpFunctionCall %void %empty
OpReturn
OpFunctionEnd
%empty = OpFunction %void None %fn
%el = OpLabel
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %fn
%h = OpLabel
%q = OpCooperativeMatrixLengthKHR %uint %A
OpReturn
OpFunctionEnd
%dead = OpFunction %void None %fn
%u = OpLabel
%unused = OpCooperativeMatrixLengthKHR %uint %A
OpReturn
OpFunctionEnd
'''
        calls = "%r = OpFunctionCall %void %helper\n%s = OpFunctionCall %void %helper\n"
        asm = 'OpEntryPoint GLCompute %other "no mma"\n' + ASM.replace(MMA, calls + MMA) + extra
        report = self.report(asm)
        self.assertEqual(self.rows(report)["coopmat_length"]["value"], 2)
        self.assertAlmostEqual(self.rows(report)["coopmat_mma_pct"]["value"], 100 / 6)
        self.assertEqual(self.rows(report, "no mma")["coopmat_mul_add"]["value"], 0)
        self.assertNotIn("coopmat_mma_pct", self.rows(report, "no mma"))
        self.assertIn("no mma", " ".join(report["flags"]))

    def test_distinct_tiles_not_inferred_from_first_declaration(self):
        decl = '''%A2 = OpTypeCooperativeMatrixKHR %half %subgroup %m %n %zero
%B2 = OpTypeCooperativeMatrixKHR %half %subgroup %n %n %one
'''
        ops = '''%a2 = OpCooperativeMatrixLoadKHR %A2 %pa %zero %n
%b2 = OpCooperativeMatrixLoadKHR %B2 %pb %zero %n
%e = OpCooperativeMatrixMulAddKHR %C %a2 %b2 %d'''
        asm = ASM.replace("%initial =", decl + "%initial =").replace(MMA, MMA + "\n" + ops)
        report = self.report(asm, [8, 16, 4])
        tiles = {tuple(r["tile_mnk"]): r["value"] for r in report["attribution"]
                 if r["counter"] == "coopmat_tile_utilization_pct"}
        self.assertEqual(tiles, {(8, 16, 4): 100, (8, 16, 16): 25})

    def test_zero_use_can_be_a_null_constant(self):
        asm = ASM.replace("%zero = OpConstant %uint 0", "%zero = OpConstantNull %uint")
        self.assertEqual(self.rows(self.report(asm))["coopmat_tile"]["tile_mnk"], [8, 16, 4])

    def test_unresolved_or_inconsistent_types_keep_sites_not_work(self):
        for old, new in (("%k = OpConstant", "%k = OpSpecConstant"), ("%uint 4", "%uint 0"),
                         ("%k %n %one", "%m %n %one"), ("%m %n %two", "%m %n %zero"),
                         ("%uint 8", "%uint 0"), ("%uint 16", "%uint 0"), ("%uint 4", "%uint 4294967296"),
                         ("%subgroup %k %n", "%two %k %n"), ("%a %b %initial", "%a %b %unknown"),
                         ("%m = OpConstant", "%m = OpSpecConstant"), ("%C %a %b", "%missing %a %b")):
            with self.subTest(new=new):
                report = self.report(ASM.replace(old, new), [16, 16, 16])
                rows = self.rows(report)
                self.assertEqual(rows["coopmat_mul_add"]["value"], 1)
                self.assertNotIn("coopmat_tile_utilization_pct", rows)
                self.assertNotIn("coopmat_macs", rows)
                self.assertIn("unresolved", " ".join(report["flags"]))

    def test_comments_debug_strings_non_khr_and_non_compute_do_not_count(self):
        debug = '; ' + MMA + '\nOpSource GLSL 460 %file "a; b\n' + MMA + '\n"\n'
        self.assertEqual(self.rows(self.report(debug + ASM))["coopmat_mul_add"]["value"], 1)
        mixed = 'OpEntryPoint Fragment %other "frag"\n' + ASM
        self.assertEqual({r["scope"] for r in self.report(mixed)["attribution"]}, {"gemm"})
        for text in (debug, debug + ASM.replace("KHR", "NV"), binary("<")[:44], ASM.replace("GLCompute", "Fragment"),
                     '{"name":"OpEntryPoint OpCooperativeMatrixMulAddKHR"}', "// coopmat WMMA"):
            with self.subTest(text=text[:25]):
                # the general SPIR-V reader may take it, and needs spirv-dis for a binary; the op mix never does
                with mock.patch("coreglass.spirv.disassemble", return_value=None):
                    self.assertNotEqual((xray.parse(self.write(text)) or {}).get("kind"), "spirv-coopmat")

    def test_broken_receipt_does_not_sink_good_shader(self):
        bad_name = binary("<")[:32] + b"x" * 12 + binary("<")[44:]
        self.assertIsNone(xray.parse(self.write(b"bad!" + binary("<")[4:])))  # no SPIR-V module at all
        for data in (binary("<")[:4], binary("<")[:-1], binary("<")[:-8],
                     binary("<") + bytes(4), bad_name, binary("<")[:24],
                     ASM + '"', ASM + "%bad", ASM + "bad", ASM + "OpFunctionEnd", ASM + MMA,
                     ASM + "%main = OpFunction %void None %fn", ASM.replace("%main = OpFunction", "%x = OpFunction"),
                     ASM.replace("OpFunctionEnd", ""), ASM.replace(MMA, MMA.split(" %b")[0])):
            with self.subTest(data=str(data)[-20:]):
                report = xray.ingest([self.write(data), FIXTURE])
                self.assertEqual(report["tools"], ["vulkan:spirv-coopmat"])
                self.assertEqual(len(report["skipped"]), 1)
                self.assertIn("SPIR-V", report["skipped"][0]["error"])

    def test_static_counts_diff_without_runtime_gate(self):
        before = self.report()
        after = self.report(ASM.replace(MMA, MMA + "\n%next = OpCooperativeMatrixMulAddKHR %C %a %b %d"))
        diff = xray.diff(before, after)
        row = next(r for r in diff["deltas"] if r["counter"] == "coopmat_mul_add")
        self.assertEqual((row["delta"], row["direction"]), (1, "changed"))
        self.assertFalse(xray.diff_gate(diff))

    def test_cli_and_saved_json(self):
        out = self.root / "report.json"
        cli.main(["xray", str(FIXTURE), "--matrix-shape", "9", "17", "5", "--json", "-o", str(out)])
        report = json.loads(out.read_text())
        self.assertEqual(xray.load_report(out), report)
        self.assertEqual(xray_schema.report_findings(report), [])
        self.assertIn("16x32x8", xray.markdown(report))
        self.assertIn("not runtime", xray.markdown(report))
        self.assertEqual(self.rows(report)["coopmat_tile_utilization_pct"]["padded_mnk"], [16, 32, 8])

    def test_bad_shape_or_input_rejected(self):
        for paths, shape in (([FIXTURE], [0, 2, 3]), ([FIXTURE], [1, True, 2]), ([FIXTURE], [1, 2]),
                             ([FIXTURE], "123"), ([FIXTURE], [1, 2**32, 3]),
                             ([FIXTURE, FIXTURE], [1, 2, 3]), ([self.write("CS shader: 42 instrs")], [1, 2, 3])):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "matrix-shape"):
                xray.ingest(paths, matrix_shape=shape)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli.main(["xray", str(FIXTURE), "--matrix-shape", "8", "-1", "4"])
        self.assertEqual(raised.exception.code, 2)
