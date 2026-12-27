"""Real compiler output, plus edits that isolate missing and positive counters."""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import vulkan_stats, xray, xray_schema


FIX = Path(__file__).with_name("fixtures")
# Mesa RADV 22.3.6 for NAVI21, exported in both formats (see test_pipeline_stats).
RADV = FIX / "xray" / "pipeline-stats-fossilize.csv"
LLAMA = FIX / "xray" / "pipeline-stats-llama.log"
# Selected fields from metal-xray analyze --chip m5_10c --offline, Metal 4.0 AIR.
# 256 threads transpose a 4096-float threadgroup tile and sum 16 values per output.
AIR = FIX / "xray-counters" / "metal4-reduce.json"
DISPATCH = FIX / "xray" / "metal-dispatch-profile.json"


class KernelResources(unittest.TestCase):
    def report(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dump"
            path.write_text(data if isinstance(data, str) else json.dumps(data))
            report = xray.ingest([path])
            self.assertEqual(report["skipped"], [])
            self.assertFalse(xray_schema.has_errors(xray_schema.report_findings(report)))
            return report

    def test_radv_driver_subgroups_and_lds(self):
        report = xray.ingest([RADV])
        add, soft_max, norm = report["kernels"]
        occ = soft_max["occupancy"]
        self.assertEqual((occ["subgroups_per_simd"], occ["wave_size"]), (32, 64))
        self.assertEqual((occ["pct"], occ["prov"]), (100.0, "modeled"))
        self.assertEqual(add["shared_memory"]["bytes"], 0)
        self.assertEqual(norm["shared_memory"], {"space": "LDS", "bytes": 4096, "prov": "measured"})
        self.assertNotIn("warnings", norm)
        self.assertNotIn("wave_size", xray.ingest([LLAMA])["kernels"][0]["occupancy"])
        self.assertIn("32 subgroups/SIMD", xray.markdown(report))
        peak, = [r for r in report["compile"] if r["label"] == "largest shared memory"]
        self.assertEqual((peak["value"], peak["unit"]), (4096, "B"))
        self.assertIn(norm["kernel"], peak["note"])

    def test_radv_shaderstats_and_audit_agree_without_blank_separators(self):
        text = ("tile:\n*** SHADER STATS ***\nSGPRs: 80\nVGPRs: 44\nLDS size: 32768\n"
                "Subgroups per SIMD: 4\nSpilled SGPRs: 2\nScratch size: 96\n********************\n"
                "other:\n*** SHADER STATS ***\nSGPRs: 32\nVGPRs: 16\nScratch size: 64\n********************\n")
        report = self.report(text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stats.log"
            path.write_text(text)
            audit = vulkan_stats.audit([path])
        tile, other = audit["shaders"]
        self.assertEqual((tile["stage"], other["stage"]), ("tile", "other"))
        for key in ("occupancy", "shared_memory", "warnings"):
            self.assertEqual(tile[key], report["kernels"][0][key])
        self.assertEqual(tile["occupancy"]["pct"], 25)
        self.assertEqual(tile["shared_memory"]["bytes"], 32768)
        self.assertEqual(tile["warnings"], ["register-spill"])
        self.assertNotIn("spilled_total", tile)
        self.assertIn("at least 2 spilled regs", vulkan_stats.audit_text(audit))
        self.assertNotIn("spilled_registers", report["kernels"][0]["counters"])
        self.assertNotIn("spill and fill ops, all shaders", [c["label"] for c in report["compile"]])
        self.assertNotIn("warnings", other)
        self.assertNotIn("shared_memory", other)
        self.assertIn("4 subgroups/SIMD", vulkan_stats.audit_text(audit))
        self.assertIn("Spilled=?", vulkan_stats.audit_text(audit))
        self.assertNotIn("0 spilled VGPRs", xray.markdown(report))

    def test_spill_share_only_counts_complete_pairs(self):
        text = ("part:\n*** SHADER STATS ***\nVGPRs: 44\nSpilled VGPRs: 3\n********************\n"
                "full:\n*** SHADER STATS ***\nVGPRs: 16\nSpilled SGPRs: 0\nSpilled VGPRs: 0\n********************\n")
        report = self.report(text)
        share, = [h for h in report["headroom"] if h["label"] == "spill-free shader share"]
        self.assertEqual(share["value"], 100)
        self.assertIn("3 spilled VGPRs / ? spilled SGPRs", xray.markdown(report))
        self.assertNotIn("spill and fill ops, all shaders", [c["label"] for c in report["compile"]])

    def test_metal4_air_reports_modeled_occupancy_and_static_memory(self):
        report = xray.ingest([AIR])
        kernel, = report["kernels"]
        occ = kernel["occupancy"]
        self.assertEqual((occ["pct"], occ["prov"], occ["subgroups_per_workgroup"]), (50.0, "modeled", 8))
        self.assertEqual(kernel["shared_memory"], {"space": "threadgroup", "bytes": 16384, "prov": "modeled"})
        self.assertNotIn("spill_bytes", kernel["counters"])
        self.assertNotIn("warnings", kernel)
        self.assertIn("8 subgroups/workgroup", xray.markdown(report))
        self.assertIn("50.0 %", xray.markdown(report))

    def test_worst_metal_workload_keeps_its_own_partial_subgroup(self):
        data = json.loads(AIR.read_text())
        data["cost_estimate"]["workload_costs"].extend([
            {"occupancy_factor": 0.25, "threads_per_tg": 48},
            {"occupancy_factor": False, "threads_per_tg": 32},
            {"occupancy_factor": -0.1, "threads_per_tg": 32},
        ])
        occ = self.report(data)["kernels"][0]["occupancy"]
        self.assertEqual((occ["pct"], occ["subgroups_per_workgroup"], occ["lane_fill_pct"]), (25, 2, 75))

    def test_metal_reflection_and_spill_bytes_reach_the_diff(self):
        data = json.loads(AIR.read_text())
        data["cost_estimate"]["workload_costs"] = []
        air = data["air_profile"]
        air.update(pso_static_tg_bytes=0, pso_max_threads_per_tg=512, private_alloca_bytes=256, spill_bytes=0)
        before = self.report(data)
        k, = before["kernels"]
        self.assertNotIn("occupancy", k)
        self.assertNotIn("warnings", k)
        self.assertEqual((k["shared_memory"]["prov"], k["counters"]["shared_bytes"]), ("reflection", 0))
        del air["spill_bytes"]
        air["spill_stores"] = 24
        partial, = self.report(data)["kernels"]
        self.assertNotIn("spill_bytes", partial["counters"])
        self.assertNotIn("warnings", partial)
        air["spill_loads"] = 8
        after = self.report(data)
        self.assertEqual(after["kernels"][0]["warnings"], ["register-spill"])
        delta, = xray.diff(before, after)["kernel_counters"]["rows"]
        self.assertEqual((delta["counter"], delta["after"], delta["change"]), ("spill_bytes", 32, "worse"))

    def test_dispatch_reports_lane_fill_and_memory_budget_past_the_display_limit(self):
        data = json.loads(DISPATCH.read_text())
        sample = data["kernels"][0]
        data["kernels"] = [dict(sample, name=f"k{i}") for i in range(13)]
        data["kernels"][-1].update(sample_tg={"x": 17, "y": 2, "z": 1}, spill_bytes=16)
        report = self.report(data)
        k = report["kernels"][-1]
        self.assertEqual(k["kernel"], "k12")
        self.assertEqual(k["occupancy"]["lane_fill_pct"], 53.1)
        self.assertNotIn("pct", k["occupancy"])
        self.assertEqual(k["shared_memory"]["pct_of_limit"], 12.5)
        self.assertEqual(k["warnings"], ["register-spill"])
        self.assertTrue(any("k12" in f and "spill" in f for f in report["flags"]))

    def test_bad_metal_total_does_not_hide_two_valid_spill_counts(self):
        data = json.loads(AIR.read_text())
        data["air_profile"].update(spill_bytes=-1, spill_stores=10, spill_loads=5)
        k, = self.report(data)["kernels"]
        self.assertEqual(k["counters"]["spill_bytes"], 15)
        self.assertEqual(k["warnings"], ["register-spill"])

    def test_dispatch_limit_is_reflected_and_over_budget_is_reportable(self):
        data = json.loads(DISPATCH.read_text())
        data["kernels"][0]["static_tg_bytes"] = 40960
        report = self.report(data)
        memory = report["kernels"][0]["shared_memory"]
        self.assertEqual((memory["prov"], memory["pct_of_limit"]), ("reflection", 125))
        memory["limit_bytes"] = 0
        memory["pct_of_limit"] = -1
        paths = {f["path"] for f in xray_schema.report_findings(report)}
        self.assertEqual(paths, {"$.kernels[0].shared_memory.limit_bytes", "$.kernels[0].shared_memory.pct_of_limit"})

    def test_missing_spill_component_and_invalid_counts_are_not_zero(self):
        text = ("ggml_vulkan: pipeline stats for norm:\n"
                "ggml_vulkan:   SGPRs: 32\n"
                "ggml_vulkan:   VGPRs: 0.5\n"
                "ggml_vulkan:   Spilled SGPRs: 0\n"
                "ggml_vulkan:   Spilled VGPRs: -1\n"
                "ggml_vulkan:   LDS size: -128\n")
        report = self.report(text)
        k, = report["kernels"]
        self.assertEqual(k["counters"], {"scalar_registers": 32})
        self.assertNotIn("occupancy", k)
        self.assertNotIn("shared_memory", k)
        self.assertNotIn("warnings", k)
        self.assertNotIn("spill-free shaders", [c["label"] for c in report["compile"]])

    def test_saved_report_validation_rejects_bad_resource_units_and_percentages(self):
        report = xray.ingest([AIR])
        k, = report["kernels"]
        k["occupancy"]["pct"] = 105
        k["shared_memory"]["bytes"] = -4
        k["warnings"] = "register-spill"
        paths = {f["path"] for f in xray_schema.report_findings(report)}
        self.assertEqual(paths, {"$.kernels[0].occupancy.pct", "$.kernels[0].shared_memory.bytes",
                                 "$.kernels[0].warnings"})

    def test_vulkan_spill_beyond_the_display_limit_warns_without_claiming_scratch(self):
        text = "".join(f"-- k{i}: CS shader: 80 gprs, 0:0 spills:fills\n" for i in range(16))
        report = self.report(text + "-- tail: CS shader: 12 gprs, 1:0 spills:fills\n")
        self.assertEqual(report["kernels"][-1]["warnings"], ["register-spill"])
        self.assertTrue(any("tail" in f and "spill" in f for f in report["flags"]))
        self.assertNotIn("0 B scratch", xray.markdown(report))
