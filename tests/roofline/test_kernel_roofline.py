import json
import tempfile
import unittest
from pathlib import Path

from coreglass import kernel_roofline, xray


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DEMO = json.loads((FIXTURES / "receipts" / "kernel-roofline.json").read_text(encoding="utf-8"))


def inspect(doc, folder):
    path = Path(folder) / "capture.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return kernel_roofline.inspect(path)


class KernelRooflineTest(unittest.TestCase):
    def test_one_dispatch_crosses_ridge_without_gaining_occupancy(self):
        report = kernel_roofline.analyze(DEMO)
        self.assertEqual(report["ridge_flops_per_byte"], 10)
        a, b = report["dispatches"]
        self.assertEqual((a["ideal_roof"], b["ideal_roof"]), ("dram", "compute"))
        self.assertEqual((a["intensity_flops_per_byte"], b["intensity_flops_per_byte"]), (6, 24))
        self.assertEqual((a["achieved_gflops"], b["achieved_gflops"]), (1200, 3000))
        self.assertAlmostEqual(a["roof_gflops"], 3600)
        self.assertEqual(b["roof_floor_us"], 4)
        self.assertEqual(a["occupancy_gap_points"], 20)
        self.assertEqual(a["residency"]["binding"], ["registers"])
        self.assertEqual(a["residency"]["register_only_room"], 2)
        self.assertEqual(a["stalls"]["ranked"][0], {"reason": "memory dependency", "value": 40})
        self.assertEqual(a["stalls"]["unit"], "% sampled issue cycles")
        pair, = report["comparisons"]
        self.assertEqual((pair["gpu_speedup"], pair["occupancy_pct_delta"], pair["registers_per_thread_delta"]), (2.5, -5, 8))
        self.assertEqual(pair["dram_bytes_delta"], -3_000_000)

    def test_tied_caps_are_not_a_register_only_opportunity(self):
        a = DEMO["dispatches"][0]
        tied = {**a, "residency": {"unit": "workgroups/CU", "limits": {"registers": 2, "barriers": 2}}}
        residency = kernel_roofline.analyze({**DEMO, "dispatches": [tied]})["dispatches"][0]["residency"]
        self.assertEqual(residency["binding"], ["barriers", "registers"])
        self.assertIsNone(residency["register_only_room"])

    def test_an_unmeasured_dram_path_is_not_a_cache_hit(self):
        a = {k: v for k, v in DEMO["dispatches"][0].items() if k != "dram_bytes"}
        first, second = kernel_roofline.analyze({**DEMO, "dispatches": [a, {**a, "name": "cached", "dram_bytes": 0}]})["dispatches"]
        self.assertEqual(first["ideal_roof"], "unmeasured")
        self.assertIsNone(first["roof_floor_us"])
        self.assertIsNone(first["achieved_dram_gbps"])
        self.assertEqual(second["ideal_roof"], "compute")
        self.assertEqual(second["achieved_dram_gbps"], 0)

    def test_speedup_requires_a_common_workload_and_work_count(self):
        a, b = DEMO["dispatches"]
        for extra in ({"workload": "different problem"}, {"work_flops": a["work_flops"] - 1}):
            report = kernel_roofline.analyze({**DEMO, "dispatches": [a, {**b, **extra}]})
            self.assertEqual(report["comparisons"], [])

    def test_real_rtx5070_launches_based_on_public_capture_and_calibration(self):
        # See fixtures/ncu-rtx5070-NOTICE.txt. The upstream run_ncu_profile.ps1
        # profiles FP32 GEMM at 2048^3; peaks.csv provides the measured roofs.
        doc = {"schema": kernel_roofline.SCHEMA, "backend": "cuda", "device": "RTX 5070", "precision": "fp32",
               "prov": "measured", "baseline": "naive", "calibration": {"prov": "measured", "source": "upstream peaks.csv",
               "peak_gflops": 33739.1197715976, "dram_gbps": 590.0613936383}, "dispatches": [
                   {"name": name, "workload": "gemm 2048^3", "work_flops": 2 * 2048**3,
                    "ncu_csv": str(FIXTURES / "receipts" / f"ncu-rtx5070-{name}.csv")}
                   for name in ("naive", "register-blocked")]}
        with tempfile.TemporaryDirectory() as tmp:
            report = inspect(doc, tmp)
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps({**report, "dispatches": []}), encoding="utf-8")
            capture = xray.parse(path)
        a, b = report["dispatches"]
        self.assertAlmostEqual(a["gpu_us"], 9589.248)
        self.assertAlmostEqual(b["gpu_us"], 2970.912)
        self.assertEqual((a["dram_bytes"], b["dram_bytes"]), (80_808_960, 44_429_312))
        self.assertEqual(b["shared_bank_conflicts"], 134_541_413)
        self.assertNotIn("residency", b)  # this capture did not collect launch limits
        self.assertNotIn("stalls", b)
        self.assertAlmostEqual(report["comparisons"][0]["gpu_speedup"], 9589.248 / 2970.912)
        self.assertAlmostEqual(report["comparisons"][0]["occupancy_pct_delta"], -3.91)
        self.assertEqual(capture["kind"], "kernel-roofline")
        self.assertEqual(len(capture["headroom"]), 2)  # uses raw capture evidence, not the edited result rows

    def test_native_ncu_launch_limits_and_stalls_are_not_percentages(self):
        # Simulated extension of the native export with optional launch metrics.
        with tempfile.TemporaryDirectory() as tmp:
            counter_file = Path(tmp) / "single.csv"
            counter_file.write_text(
                "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
                "0,matmul,gpu__time_duration.sum,ns,20000\n"
                "0,matmul,dram__bytes_read.sum,byte,4000000\n"
                "0,matmul,launch__registers_per_thread,register/thread,128\n"
                "0,matmul,launch__occupancy_limit_registers,block,2\n"
                "0,matmul,launch__occupancy_limit_shared_mem,block,5\n"
                "0,matmul,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,,7.2\n"
                "0,matmul,smsp__average_warps_issue_stalled_selected_per_issue_active.ratio,,1\n",
                encoding="utf-8")
            doc = {**DEMO, "backend": "cuda", "dispatches": [
                {"name": "untiled", "workload": "demo", "work_flops": 24e6, "ncu_csv": counter_file.name}]}
            row, = inspect(doc, tmp)["dispatches"]
        self.assertEqual((row["gpu_us"], row["registers_per_thread"]), (20, 128))
        self.assertEqual(row["residency"]["register_only_room"], 3)
        self.assertEqual(row["stalls"]["unit"], "warp cycles/issue-active cycle")
        self.assertEqual(row["stalls"]["ranked"], [{"reason": "long_scoreboard", "value": 7.2}])
        self.assertIsNone(row["dram_floor_us"])  # a read count alone is not total traffic

    def test_native_metal_keeps_target_and_pressure_separate_from_occupancy_ceiling(self):
        # Exercise the counter mapping, not a claim that this frame timed one launch.
        doc = {**DEMO, "backend": "metal", "device": "Apple M5 Ultra", "precision": "nax",
               "baseline": "nax sample", "dispatches": [{"name": "nax sample", "workload": "mapping only",
               "work_flops": 0, "isolated_metal_json": str(FIXTURES / "xray" / "metal-counters-gpudebug.json")}]}
        with tempfile.TemporaryDirectory() as tmp:
            row, = inspect(doc, tmp)["dispatches"]
        self.assertAlmostEqual(row["gpu_us"], 530206.4)
        self.assertEqual((row["occupancy_pct"], row["occupancy_target_pct"], row["register_pressure_pct"]), (17.09, 18.32, 0))
        self.assertEqual((row["temp_registers"], row["uniform_registers"], row["spilled_bytes"]), (126, 92, 352))
        self.assertNotIn("occupancy_gap_points", row)
        self.assertIsNone(row["roof_floor_us"])
        self.assertIn("1 sampled / 80 total", row["source"])
        stalls = {s["reason"]: s["value"] for s in row["stalls"]["ranked"]}
        self.assertAlmostEqual(stalls["neural_accelerator"], 1.56)
