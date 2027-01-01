"""Static Metal AIR metrics, from both textual IR and metal-xray profiles."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import metal_air_cert, xray, xray_schema

AIR = """\
define void @tile(ptr %p) {
entry:
  %v = load float, ptr %p
  %a = fadd float %v, %v
  %b = tail call float @llvm.fma.f32(float %a, float %v, float %v)
  call void @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32()
  call void @air.wg.barrier(i32 1, i32 1)
  call void @helper()
  call void @helper()
  store float %b, ptr %p
  ret void
}
define void @helper() {
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32()
  call void @air.wg.barrier(i32 2, i32 1)
  ret void
}
define void @copy() {
  call void @air.simdgroup_matrix_8x8_load.v64f32()
  call void @air.simdgroup_matrix_8x8_store.v64f32()
  ret void
}
declare float @llvm.fma.f32(float, float, float)
declare void @air.wg.barrier(i32, i32)
declare void @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32()
declare void @air.simdgroup_matrix_8x8_load.v64f32()
declare void @air.simdgroup_matrix_8x8_store.v64f32()
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32()
!air.kernel = !{!0, !1}
!0 = !{ptr @tile}
!1 = !{ptr @copy}
!air.compile_options = !{!2}
!2 = !{!"air.compile.fast_math_disable"}
"""


class TextualAIR(unittest.TestCase):
    def test_cli_counts_reachable_sites_once_without_changing_certification(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel.ll"
            path.write_text(AIR)
            with contextlib.redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as exit_:
                cli.main(["xray", "--metal-air-cert", str(path), "--json"])
            self.assertEqual(exit_.exception.code, 0)
            report = json.loads(output.getvalue())
        mix = report["units"][0]["instruction_mix"]
        self.assertEqual(set(mix), {"tile", "copy"})
        self.assertEqual(mix["tile"], {
            "prov": "modeled", "simdgroup_matrix_ops": 1, "tensor_ops": 1,
            "simdgroup_matrix_density": 0.25, "tensor_op_density": 0.25,
            "threadgroup_barrier_stall_sites": 2, "alu_ops": 2, "memory_ops": 2,
            "alu_to_memory_ratio": 1.0,
        })
        copy = mix["copy"]
        self.assertEqual(copy["memory_ops"], 2)
        self.assertEqual(copy["alu_to_memory_ratio"], 0)
        self.assertIsNone(copy["simdgroup_matrix_density"])
        self.assertIsNone(copy["tensor_op_density"])
        text = metal_air_cert.audit_text(report)
        for part in ("tile", "simdgroup_matrix", "25.0%", "tensor", "2 potential threadgroup barrier stalls",
                     "ALU/memory=1", "not captured", "no findings"):
            self.assertIn(part, text)

    def tile(self, body):
        text = AIR[:AIR.index("entry:")] + body + "\n  ret void\n" + AIR[AIR.index("}\n"):]
        return metal_air_cert.audit_ir(text)["instruction_mix"]["tile"]

    def test_no_setup_declarations_comments_or_other_sync_as_compute_or_stalls(self):
        mix = self.tile("""
  ; call void @air.wg.barrier(i32 2, i32 1)
  call void @air.simdgroup_barrier()
  call void @air.wg.barrier_extra()
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init()
  call void @__tensorops_impl_matmul2d_op_run_bad()
  call void @air.simdgroup_matrix_8x8_multiply_accumulate_extra()
  %i = add nsw i32 1, 2
  %j = xor i32 %i, 3
  %f = fmul <2 x half> undef, undef
""")
        self.assertEqual(mix["threadgroup_barrier_stall_sites"], 0)
        self.assertEqual(mix["alu_ops"], 3)
        self.assertEqual(mix["simdgroup_matrix_density"], 0)
        self.assertEqual(mix["tensor_op_density"], 0)
        self.assertIsNone(mix["alu_to_memory_ratio"])

    def test_matrix_multiply_without_shape_and_threadgroup_only_sync(self):
        mix = self.tile("""
  call void @air.simdgroup_matrix_multiply_accumulate.v64f16()
  call void @air.simdgroup_matrix_8x8_multiply.v64f16()
  call void @air.threadgroup_barrier()
  call void @air.simdgroup.barrier()
  call void @air.fast_fma.f32()
  call void @air.dot.v4f32()
""")
        self.assertEqual(mix["simdgroup_matrix_ops"], 2)
        self.assertEqual(mix["simdgroup_matrix_density"], 0.5)
        self.assertEqual(mix["threadgroup_barrier_stall_sites"], 1)

    def test_recursive_edge_atomics_and_tensor_only_compute(self):
        mix = self.tile("""
  call void @tile(ptr %p)
  call void @__tensorops_impl_matmul2d_op_run_single_thread_th_f16_dv_ui8_th_f32_v2()
  %x = atomicrmw add ptr %p, i32 1 monotonic
  %y = cmpxchg ptr %p, i32 1, i32 2 monotonic monotonic
  call void @air.atomic.global.add.i32()
""")
        self.assertEqual(mix["memory_ops"], 3)
        self.assertEqual(mix["tensor_op_density"], 1)
        self.assertEqual(mix["alu_to_memory_ratio"], 0)

    def test_quoted_names_and_an_indirect_call_with_a_comment(self):
        text = AIR.replace("@tile", '@"tile one"').replace("@helper", '@"helper two"')
        text = text.replace("%v", '%"a value"').replace("@llvm.fma.f32", '@"llvm.fma.f32"')
        text = text.replace("  store", "  call void %fn() ; @air.wg.barrier()\n  store")
        mix = metal_air_cert.audit_ir(text)["instruction_mix"]["tile one"]
        self.assertEqual((mix["threadgroup_barrier_stall_sites"], mix["alu_ops"], mix["memory_ops"]), (2, 2, 2))

    def test_incomplete_or_duplicate_definitions_do_not_report_zero_sites(self):
        header = "!air.kernel = !{!0}\n!0 = !{ptr @cut}\ndefine void @cut() {\nentry:\n"
        for body in ("", "}\n", "  ret void\n}\ndefine void @cut() {\n  ret void\n}\n",
                     "define void @other() {\n  ret void\n}\n"):
            with self.subTest(body=body):
                self.assertFalse(metal_air_cert.audit_ir(header + body)["instruction_mix"])

    def test_missing_kernel_is_not_a_zero_and_fast_math_still_fails(self):
        result = metal_air_cert.audit_ir(AIR.replace("ptr @tile", "ptr @missing").replace("fadd ", "fadd fast "))
        self.assertFalse(result["ok"])
        self.assertNotIn("missing", result["instruction_mix"])
        self.assertEqual(result["findings"][0]["kind"], "fast_math_flag")


PROFILE = Path(__file__).parents[1] / "fixtures/xray-counters/metal-analyze-counters.json"
MATRIX = "simdgroup_matrix density"
TENSOR = "Metal 4 tensor-op density"
STALLS = "potential threadgroup barrier stalls"
RATIO = "loop ALU-to-memory ratio"


class AIRProfile(unittest.TestCase):
    def rows(self, **updates):
        data = json.loads(PROFILE.read_text())
        data["air_profile"].update(metal_std="metal4.0", **updates)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps(data))
            report = xray.ingest([path])
        return {r["label"].removeprefix("fixture_moe_gemm: "): r for r in report["compile"]}

    def test_static_rows_in_text_json_and_evidence(self):
        report = xray.ingest([PROFILE])
        self.assertEqual(xray_schema.report_findings(report), [])
        text = xray.markdown(report)
        inferred = {row["label"] for row in report["evidence"]["inferences"]}
        for metric in (MATRIX, TENSOR, STALLS, RATIO):
            self.assertIn(metric, text)
            self.assertIn(f"fixture_moe_gemm: {metric}", inferred)
        self.assertIn("not measured", text)

    def test_kernel_vs_loop_scopes_and_overlapping_counts(self):
        rows = self.rows()
        # Metal 4 is already included in mma_ops. A device fence is also a WG barrier.
        self.assertEqual(rows[MATRIX]["value"], (32 - 4) / 14)
        self.assertEqual(rows[TENSOR]["unit"], "ops/block")
        self.assertAlmostEqual(rows[TENSOR]["value"], 4 / 14)
        self.assertEqual(rows[STALLS]["value"], 7)
        self.assertIn("3 in loops", rows[STALLS]["note"])
        # Five weighted ALU classes divided by global and TG accesses, no outer ops or bytes.
        self.assertAlmostEqual(rows[RATIO]["value"], 182 / (18 + 4 + 2 + 5 + 4 + 22 + 8))

    def test_explicit_zero_and_missing_denominators(self):
        rows = self.rows(mma_ops=0, metal4_tensor_ops=0, barriers_total=0, barriers_in_loop=0,
                         loop_fp32_ops=0, loop_fp16_bf16_ops=0, loop_int_bitops=0,
                         loop_fdiv_transcendentals=0, loop_dtype_conversions=0)
        for metric in (MATRIX, TENSOR, STALLS, RATIO):
            self.assertEqual(rows[metric]["value"], 0)
        rows = self.rows(num_basic_blocks=0, loop_vec_coalesced_loads=0, loop_scalar_coalesced_loads=0,
                         loop_strided_or_gather_loads=0, loop_uniform_loads=0, loop_global_stores=0,
                         loop_tg_loads=0, loop_tg_stores=0)
        self.assertTrue({MATRIX, TENSOR, RATIO}.isdisjoint(rows))
        self.assertIn(STALLS, rows)

    def test_partial_invalid_or_unavailable_counts_do_not_become_ratios(self):
        for value in (None, True, -1, 1.5, "3", 2**64):
            with self.subTest(value=value):
                rows = self.rows(metal4_tensor_ops=value, barriers_total=value, loop_fp32_ops=value)
                self.assertTrue({MATRIX, TENSOR, STALLS, RATIO}.isdisjoint(rows))
        self.assertNotIn(RATIO, self.rows(loop_tg_loads=None))
        self.assertNotIn(RATIO, self.rows(field_evidence={"loop_global_stores": "unavailable"}))
        self.assertNotIn(MATRIX, self.rows(mma_ops=2))
        self.assertNotIn("8 in loops", self.rows(barriers_in_loop=8)[STALLS]["note"])

    def test_profile_labels_call_expansion_and_matrix_staging(self):
        rows = self.rows(called_helpers_analyzed=["helper"])
        for metric in (MATRIX, TENSOR):
            self.assertIn("per call", rows[metric]["note"])
            self.assertIn("staging", rows[metric]["note"])

    def test_tensor_rate_needs_no_subtraction_if_mma_is_missing(self):
        rows = self.rows(mma_ops=None)
        self.assertNotIn(MATRIX, rows)
        self.assertAlmostEqual(rows[TENSOR]["value"], 4 / 14)

    def test_tensor_only_and_inner_loop_boundaries(self):
        rows = self.rows(mma_ops=4, metal4_tensor_ops=4, barriers_in_loop=7)
        self.assertEqual(rows[MATRIX]["value"], 0)
        self.assertIn("7 in loops", rows[STALLS]["note"])
        self.assertNotIn("in loops", self.rows(barriers_in_loop=None)[STALLS]["note"])

    def test_no_new_mix_from_source_fallback(self):
        for update in ({"compile_provenance": {"compile_succeeded": False}}, {"evidence_kind": "source_fallback"},
                       {"available": False}):
            with self.subTest(update=update):
                self.assertTrue({MATRIX, TENSOR, STALLS, RATIO}.isdisjoint(self.rows(**update)))
