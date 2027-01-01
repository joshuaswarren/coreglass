"""Static Vulkan shader diagnostics through the same paths as captured receipts."""

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from coreglass import honeykrisp_bottleneck, xray, xray_schema
from coreglass.__main__ import main

FIXTURE = Path(__file__).with_name("fixtures") / "receipts" / "reduce.spvasm"
ASM = FIXTURE.read_text()


class Spirv(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "shader"

    def report(self, text):
        self.path.write_text(text)
        report = xray.ingest([self.path])
        self.assertEqual(report["skipped"], [])
        self.assertEqual(xray_schema.report_findings(report), [])
        return report

    def test_static_does_not_claim_measured_occupancy_or_assume_a_wave_size(self):
        report = self.report(ASM)
        self.assertEqual(report["tools"], ["vulkan:spirv"])
        kernel, = report["kernels"]
        self.assertEqual(kernel["kernel"], "reduce")
        occ = kernel["occupancy"]
        self.assertEqual((occ["prov"], occ["local_size"], occ["threads_per_workgroup"]), ("modeled", [24, 2, 1], 48))
        self.assertNotIn("pct", occ)
        self.assertNotIn("wave_size", occ)
        self.assertEqual([(m["wave_size"], m["subgroups_per_workgroup"], m["lane_fill_pct"]) for m in occ["scenarios"]],
                         [(32, 2, 75), (64, 1, 75)])
        self.assertFalse(report["attribution"] or report["headroom"])
        self.assertTrue(all(row["prov"] == "modeled" for row in report["compile"]))
        self.assertIn("1 workgroup, 0 subgroup", xray.markdown(report))

    def test_counts_instructions_not_capabilities_comments_or_strings(self):
        text = ASM.replace("OpMemoryModel", '; OpControlBarrier\nOpMemoryModel')
        text = text.replace("OpDecorate", 'OpName %main "fake; OpMemoryBarrier OpGroupNonUniformIAdd"\nOpDecorate')
        text = text.replace("OpReturn", "OpControlBarrier %sg %wg %sem ; OpMemoryBarrier\nOpReturn")
        c = self.report(text)["kernels"][0]["counters"]
        self.assertEqual(c["subgroup_ops"], 1)
        self.assertEqual((c["barriers"], c["control_barriers"], c["memory_barriers"]), (3, 2, 1))
        self.assertEqual((c["workgroup_barriers"], c["subgroup_barriers"]), (1, 1))

    def test_pressure_is_liveness_not_result_count_or_hardware_registers(self):
        kernel, = self.report(ASM)["kernels"]
        self.assertNotIn("registers", kernel["counters"])
        pressure = kernel["register_pressure"]
        self.assertEqual((pressure["prov"], pressure["peak_live_ids"], pressure["live_across_barrier"]), ("modeled", 2, 2))
        self.assertIn("live-across-barrier", kernel["warnings"])
        moved = ASM.replace("OpControlBarrier %wg %wg %sem\n", "").replace("OpReturn", "OpControlBarrier %wg %wg %sem\nOpReturn")
        kernel, = self.report(moved)["kernels"]
        self.assertEqual(kernel["register_pressure"]["live_across_barrier"], 0)
        self.assertNotIn("live-across-barrier", kernel.get("warnings", []))

    def test_compiler_receipt_keeps_timings_and_uses_pipeline_subgroup_size(self):
        pipeline = {"stage": "compute", "module": "tile.spv", "compile_ms": 7, "spirv": ASM, "subgroup_size": 16}
        report = self.report(json.dumps({"schema": "vulkan-compile-stats/1", "pipelines": [pipeline]}))
        self.assertEqual(report["tools"], ["vulkan:compile-stats"])
        self.assertEqual(report["attribution"][0]["value"], 7)
        kernel, = report["kernels"]
        self.assertIn("tile.spv", kernel["kernel"])
        occ = kernel["occupancy"]
        self.assertEqual((occ["wave_size"], occ["subgroups_per_workgroup"], occ["lane_fill_pct"]), (16, 3, 100))
        self.assertNotIn("scenarios", occ)

    def test_constant_ids_and_explicit_width_report_partial_subgroup(self):
        text = ASM.replace("OpExecutionMode %main LocalSize 24 2 1",
                           "OpExecutionModeId %main LocalSizeId %sg %wg %wg\nOpExecutionMode %main SubgroupSize 8")
        report = self.report(text)
        kernel, = report["kernels"]
        occ = kernel["occupancy"]
        self.assertEqual(occ["local_size"], [3, 2, 2])
        self.assertEqual((occ["subgroups_per_workgroup"], occ["lane_fill_pct"]), (2, 75))
        self.assertIn("partial-subgroup", kernel["warnings"])
        self.assertIn("partial subgroup", xray.markdown(report))

    def test_full_and_single_lane_subgroups(self):
        for width, groups, fill in ((1, 48, 100), (128, 1, 37.5)):
            text = ASM.replace("OpDecorate", f"OpExecutionMode %main SubgroupSize {width}\nOpDecorate")
            occ = self.report(text)["kernels"][0]["occupancy"]
            self.assertEqual((occ["wave_size"], occ["subgroups_per_workgroup"], occ["lane_fill_pct"]),
                             (width, groups, fill))

    def test_branch_targets_and_debug_source_are_not_live_temporaries(self):
        text = ASM.replace("OpDecorate", 'OpSource GLSL 450 %src "void main() {\nOpMemoryBarrier\n}"\nOpDecorate')
        text = text.replace("OpReturn", "OpBranch %next\n%next = OpLabel\nOpReturn")
        kernel, = self.report(text)["kernels"]
        self.assertEqual(kernel["register_pressure"]["peak_live_ids"], 2)
        self.assertEqual(kernel["counters"]["memory_barriers"], 1)

    def test_workgroup_builtin_overrides_literal_and_specialization_is_unknown(self):
        text = ASM.replace("OpDecorate %index", "OpDecorate %size BuiltIn WorkgroupSize\nOpDecorate %index")
        text = text.replace("%main = OpFunction", "%size = OpConstantComposite %v3 %sg %wg %wg\n%main = OpFunction")
        self.assertEqual(self.report(text)["kernels"][0]["occupancy"]["threads_per_workgroup"], 12)
        for dynamic in (text.replace("OpConstantComposite", "OpSpecConstantComposite"),
                        text.replace("%sg = OpConstant", "%sg = OpSpecConstant")):
            report = self.report(dynamic)
            self.assertNotIn("occupancy", report["kernels"][0])
            self.assertIn("specialized dimensions", xray.markdown(report))

    def test_multi_entry_specialization_does_not_override_another_entry(self):
        text = ASM.replace("OpExecutionMode", 'OpEntryPoint GLCompute %other "copy"\nOpExecutionMode')
        text = text.replace("OpDecorate", "OpDecorate %size BuiltIn WorkgroupSize\nOpDecorate")
        text = text.replace("%main = OpFunction", "%size = OpSpecConstantComposite %v3 %sg %wg %wg\n%main = OpFunction")
        text += """
%other = OpFunction %void None %fn
%block2 = OpLabel
%dim = OpCompositeExtract %uint %size 0
OpReturn
OpFunctionEnd
"""
        reduce, copy = self.report(text)["kernels"]
        self.assertEqual(reduce["occupancy"]["threads_per_workgroup"], 48)
        self.assertNotIn("occupancy", copy)
        reduce, copy = self.report(text.replace("OpSpecConstantComposite", "OpConstantComposite"))["kernels"]
        self.assertEqual(copy["occupancy"]["threads_per_workgroup"], 12)
        ambiguous = text.replace("OpDecorate %size", "OpDecorate %otherSize BuiltIn WorkgroupSize\nOpDecorate %size")
        ambiguous = ambiguous.replace("%dim =", "%x = OpCopyObject %v3 %otherSize\n%dim =")
        self.assertNotIn("occupancy", self.report(ambiguous)["kernels"][1])

    def test_branch_liveness_is_not_reported_as_an_exact_barrier_hazard(self):
        text = ASM.replace("OpControlBarrier", "OpBranch %sync\n%sync = OpLabel\nOpControlBarrier")
        report = self.report(text)
        self.assertIn("ignores control flow", xray.markdown(report))
        self.assertFalse(any("live across" in flag and "estimate" not in flag for flag in report["flags"]))

    def test_no_geometry_from_invalid_or_missing_size(self):
        for size in ("0 1 1", "1 2", "-1 1 2", "9" * 5000 + " 1 1", "4294967296 1 1"):
            with self.subTest(size=size[:10]):
                report = self.report(ASM.replace("24 2 1", size))
                self.assertNotIn("occupancy", report["kernels"][0])

    def test_ambiguous_scope_is_not_a_zero_and_memory_is_not_control(self):
        kernel, = self.report(ASM.replace("%wg = OpConstant", "%wg = OpSpecConstant"))["kernels"]
        self.assertNotIn("workgroup_barriers", kernel["counters"])
        self.assertEqual(kernel["counters"]["control_barriers"], 1)
        kernel, = self.report(ASM.replace("OpControlBarrier %wg %wg %sem", "OpMemoryBarrier %wg %sem"))["kernels"]
        self.assertEqual(kernel["counters"]["control_barriers"], 0)
        self.assertEqual(kernel["counters"]["memory_barriers"], 2)
        self.assertEqual(kernel["register_pressure"]["live_across_barrier"], 0)

    def test_entry_points_only_count_reachable_sites_once(self):
        text = ASM.replace("OpExecutionMode", 'OpEntryPoint GLCompute %other "copy"\nOpExecutionMode')
        text = text.replace("OpReturn", "%a = OpFunctionCall %void %helper\n%b = OpFunctionCall %void %helper\nOpReturn")
        text += """
%other = OpFunction %void None %fn
%copy = OpLabel
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %fn
%h = OpLabel
OpControlBarrier %sg %wg %sem
OpReturn
OpFunctionEnd
"""
        reduce, copy = self.report(text)["kernels"]
        self.assertEqual((reduce["kernel"], reduce["counters"]["barriers"]), ("reduce", 3))
        self.assertEqual((copy["kernel"], copy["counters"]["barriers"]), ("copy", 0))
        self.assertEqual(copy["register_pressure"]["peak_live_ids"], 0)
        self.assertNotIn("occupancy", copy)

    def test_bad_inline_shader_does_not_hide_timings_or_other_pipelines(self):
        rows = [{"compile_ms": 1, "spirv": bad} for bad in (42, None, "shader.spv", ASM[:-20])]
        rows += [{"compile_ms": 1, "spirv": ASM, "subgroup_size": bad} for bad in (0, True, 15, 256, "32")]
        for i, row in enumerate(rows):
            row["module"] = f"shader{i}"
        report = self.report(json.dumps({"schema": "vulkan-compile-stats/1", "pipelines": rows}))
        self.assertEqual(len(report["attribution"]), len(rows))
        self.assertEqual(len(report["kernels"]), 5)
        self.assertTrue(all("wave_size" not in k["occupancy"] for k in report["kernels"]))
        self.assertIn("static analysis skipped", xray.markdown(report))

    def test_truncated_or_non_compute_is_not_a_shader_receipt(self):
        for bad in (ASM.replace("GLCompute", "Fragment"), ASM[:-20], ASM.split("%main =")[0],
                    ASM.replace("OpControlBarrier %wg", "OpControlBarrier"),
                    ASM.replace("OpMemoryBarrier %wg", "OpMemoryBarrier"),
                    ASM.replace('"reduce"', '"reduce'), ASM.replace("OpReturn", "OpFunction"),
                    ASM.replace("OpReturn", "OpFunctionEnd"), "not SPIR-V\n" + ASM,
                    ASM.replace("%block = OpLabel", "block = OpLabel"),
                    ASM.replace("OpReturn", "%nested = OpFunction %void None %fn"),
                    ASM.replace("%block = ", "%block + "), ASM.replace("OpReturn", "%a = OpFunctionCall %void"),
                    ASM + "OpFunction %void None %fn\nOpReturn\nOpFunctionEnd", ASM + ASM):
            self.path.write_text(bad)
            self.assertIsNone(xray.parse(self.path))

    def test_binary_uses_disassembler_only_for_spirv_and_explains_failures(self):
        path = self.path.with_suffix(".spv")
        path.write_bytes(b"\x03\x02\x23\x07" + bytes(16))
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, ASM.encode())) as dis:
            binary = xray.load_report(path)
            self.assertEqual(binary["kernels"][0]["counters"], self.report(ASM)["kernels"][0]["counters"])
            self.assertEqual(dis.call_args.args[0][0], "spirv-dis")
            self.assertEqual(dis.call_args.kwargs["input"], path.read_bytes())
            self.assertTrue(dis.call_args.kwargs["capture_output"])
            self.assertTrue(dis.call_args.kwargs["check"])
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("spirv-dis", 10),
                      subprocess.CalledProcessError(1, "spirv-dis")):
            with patch("subprocess.run", side_effect=error):
                self.assertIn("spirv-dis", xray.ingest([path])["skipped"][0]["error"])
                self.assertIn("spirv-dis", honeykrisp_bottleneck._collect_inputs([path])["skipped"][0]["error"])
        path.write_text("not a module")
        with patch("subprocess.run") as dis:
            self.assertIsNone(xray.parse(path))
            dis.assert_not_called()

    def test_barrier_diff_is_informational_not_an_occupancy_regression(self):
        before = self.report(ASM)
        after = self.report(ASM.replace("OpReturn", "OpMemoryBarrier %wg %sem\nOpReturn"))
        diff = xray.diff(before, after)["kernel_counters"]
        self.assertEqual({r["counter"] for r in diff["rows"]}, {"barriers", "memory_barriers"})
        self.assertEqual(diff["worse"], 0)

    def test_cli_json_markdown_and_terminal(self):
        def run(*options):
            with redirect_stdout(io.StringIO()) as stdout:
                main(["xray", str(FIXTURE), *options])
            return stdout.getvalue()

        report = json.loads(run("--json"))
        self.assertEqual(report["kernels"][0]["counters"]["barriers"], 2)
        self.assertEqual(report["sources"], [str(FIXTURE)])
        for output in (run(), run("--term")):
            for phrase in ("reduce", "subgroup ops", "control barriers", "memory barriers", "register pressure",
                           "lane fill", "not measured occupancy", "1 workgroup, 0 subgroup"):
                self.assertIn(phrase, output)
