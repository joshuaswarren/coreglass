"""Textual Metal AIR: compare instruction sites, not runtime GPU work."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import metal_air_cert, xray, xray_schema
from coreglass.__main__ import main

AIR = Path(__file__).parents[1] / "fixtures" / "receipts" / "metal-air.ll"
RUN = "call void @__tensorops_impl_matmul2d_op_run_cooperative_f16_f16_f32()"


def cli(*args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        main(["xray", *map(str, args)])
    return out.getvalue()


class MetalAirMix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "shader.txt"
        self.text = AIR.read_text()

    def test_counts_sites_not_lanes_calls_or_unused_definitions(self):
        report = json.loads(cli(AIR, "--json"))
        self.assertEqual(report["tools"], ["metal:air-mix"])
        self.assertEqual(xray_schema.report_findings(report), [])
        self.assertEqual(report["sources"], [str(AIR)])
        self.assertEqual({k["kernel"]: k["counters"] for k in report["kernels"]}, {
            "tile": {"air_loads": 1, "air_stores": 1, "air_fp_ops": 1, "air_multiply_adds": 1,
                     "air_simd_mma": 1, "air_matmul2d": 0},
            "tensor": {"air_loads": 0, "air_stores": 0, "air_fp_ops": 0, "air_multiply_adds": 1,
                       "air_simd_mma": 0, "air_matmul2d": 1},
        })
        self.assertEqual({row["prov"] for row in report["compile"]}, {"modeled"})
        self.assertFalse(report["attribution"])
        self.assertIn("1 site | tile: SIMD-group 8x8 MMA", cli(AIR))
        term = cli(AIR, "--term")
        self.assertIn("tensor: Metal 4 matmul2d", term)
        self.assertIn("static", term.lower())

    def test_entry_without_helpers_or_selected_ops_has_explicit_zeros(self):
        self.path.write_text("define void @empty() {\n  ret void\n}\n!air.kernel = !{!0}\n!0 = !{ptr @empty}\n")
        report = xray.ingest([self.path])
        self.assertEqual(len(report["compile"]), 6)
        self.assertEqual({(r["value"], r["unit"]) for r in report["compile"]}, {(0, "sites")})

    def test_matrix_path_switch_is_visible_but_not_a_regression(self):
        self.path.write_text(self.text.replace(RUN, "call void @epilogue()", 1).replace(
            "define void @tensor() {", "define void @tensor() {\n  call void @tile(ptr addrspace(1) null)"))
        block = json.loads(cli("--diff", AIR, self.path, "--counter-gate", 0))["kernel_counters"]
        self.assertEqual((block["compared"], block["unchanged"], block["worse"]), (2, 1, 0))
        changes = {(r["kernel"], r["counter"], r["delta"], r["change"]) for r in block["rows"]}
        self.assertEqual(changes, {("tensor", key, delta, "changed") for key, delta in (
            ("air_matmul2d", -1), ("air_simd_mma", 1), ("air_loads", 1), ("air_stores", 1), ("air_fp_ops", 1))})

    def test_typed_pointers_quoted_names_and_lookalikes(self):
        self.path.write_text('''define void @"sum tile"() {
  ; call void @__tensorops_impl_matmul2d_op_run_f16_f16_f32()
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init()
  call void @__tensorops_impl_matmul2d_op_run_dv_i8_dv_i8_dv_i32()
  call void @__tensorops_impl_matmul2d_op_run_bad()
  call void @air.simdgroup_matrix_8x8_multiply_accumulate_extra()
  tail call void @"helper two"()
  ret void
}
define internal void @"helper two"() {
  %"some value" = fadd float 1.0, 2.0
  %x = call float @llvm.fmuladd.f32(float 1.0, float 2.0, float 3.0)
  %y = fcmp oeq float %x, 2.0
  ret void
}
!air.kernel = !{!0}
!0 = !{void ()* @"sum tile", !1, !2}
''')
        kernel, = xray.ingest([self.path])["kernels"]
        self.assertEqual(kernel["kernel"], "sum tile")
        self.assertEqual(kernel["counters"], {"air_loads": 0, "air_stores": 0, "air_fp_ops": 1,
                                             "air_multiply_adds": 1, "air_simd_mma": 0, "air_matmul2d": 1})

    def test_indented_and_wrapped_metadata_preserves_certification_entries(self):
        text = self.text.replace("!air.kernel = !{!0, !1}", "  !air.kernel = !{ !0,\n    !1 } ; !99")
        text = text.replace("!0 = !{ptr @tile}", "  !0 = !{\n  ptr @tile\n}")
        self.path.write_text(text)
        self.assertEqual(metal_air_cert.audit_ir(text)["kernels"], ["tile", "tensor"])
        self.assertEqual([k["kernel"] for k in xray.ingest([self.path])["kernels"]], ["tile", "tensor"])

    def test_certification_keeps_the_kernels_that_a_partial_list_still_names(self):
        # the receipt refuses such a list whole; certification checks every function and loses no name that resolves
        for entries, names in (("!{!0, !0}", ["tile", "tile"]), ("!{!0, !9}", ["tile"]), ("!{!0, null}", ["tile"]),
                               ("!{!0, !9", ["tile"]), ("!{!0", ["tile"])):
            with self.subTest(entries=entries):
                text = self.text.replace("!{!0, !1}", entries)
                audit = metal_air_cert.audit_ir(text)
                self.assertEqual(audit["kernels"], names)
                self.assertEqual(set(audit["instruction_mix"]), {"tile"})
                self.path.write_text(text)
                self.assertEqual(xray.ingest([self.path])["tools"], [])

    def test_direct_invoke_reaches_a_helper(self):
        self.path.write_text(self.text.replace("call void @epilogue()",
                                               "invoke void @epilogue() to label %ok unwind label %failure"))
        self.assertEqual([k["counters"]["air_multiply_adds"] for k in xray.ingest([self.path])["kernels"]], [1, 1])

    def test_versioned_runs_and_non_matrix_arithmetic(self):
        ops = ["%x = fneg float 1.0", "%y = fsub float %x, %x", "%z = fdiv float %x, %x", "%w = frem float %x, %x",
               "call float @air.fma.f32(float %x, float %x, float %x)",
               "call float @air.fast_fma.f32(float %x, float %x, float %x)",
               RUN.replace("f16_f16_f32", "dv_fp8e4m3_tg_fp8e5m2_f32_v2"),
               RUN.replace("f16_f16_f32", "f16_f16_f32_debug")]
        self.path.write_text(self.text.replace(RUN, "\n  ".join(ops), 1))
        counts = xray.ingest([self.path])["kernels"][1]["counters"]
        self.assertEqual((counts["air_fp_ops"], counts["air_multiply_adds"], counts["air_matmul2d"]), (4, 3, 1))

    def test_no_partial_or_invented_report_for_unrelated_or_incomplete_input(self):
        for text in (self.text.replace("!air.kernel", "!other"), self.text.replace("!air.kernel", "; !air.kernel"),
                     self.text.replace("ptr @tile", "ptr @missing"), self.text.replace("!1 =", "!2 ="),
                     self.text.replace("!1 = !{ptr @tensor}", '!1 = !{!"@tensor"}'),
                     self.text.replace("!{ptr @tile}", "!{ptr @tile,"),
                     self.text.replace("!{!0, !1}", "!{!0, !1"),
                     self.text.replace("!{!0, !1}", "!{!0, !0}"),
                     self.text.replace("!{!0, !1}", "!{}"),
                     self.text.replace("@unused()", "@tile()"),
                     self.text.replace("ret void\n}\n\ndefine internal", "ret void\n\ndefine internal", 1),
                     self.text.replace("  " + RUN + "\n  ret void\n}", "entry:\n  ; no body\n\n}"),
                     self.text.replace("ret void\n}", "ret void", 1),
                     self.text + "define void @cut() {\n  %x = load i32, ptr %p\n"):
            with self.subTest(text=text[-120:]):
                self.path.write_text(text)
                report = xray.ingest([self.path])
                self.assertEqual(report["tools"], [])
                self.assertEqual(report["compile"], [])
                self.assertEqual(report["skipped"][0]["src"], str(self.path))
