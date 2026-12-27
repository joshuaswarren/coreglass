"""Native Nsight Compute CSV: measured RTX 5070 launches and WarpStateStats semantics."""

import csv
import io
import tempfile
import unittest
from pathlib import Path

from coreglass import ncu_counters, xray, xray_schema

RECEIPTS = Path(__file__).parent / "fixtures" / "receipts"
NAIVE = RECEIPTS / "ncu-rtx5070-naive.csv"
BLOCKED = RECEIPTS / "ncu-rtx5070-register-blocked.csv"
STALL = "smsp__average_warps_issue_stalled_{}_per_issue_active.ratio"


def table(report):
    return {row["label"]: row for row in report["attribution"]}


class NcuCounters(unittest.TestCase):
    def test_measured_rtx5070_gemm_launches(self):
        # Public capture excerpts, with their original counters and units. The
        # faster kernel used fewer DRAM bytes despite lower occupancy and more
        # bank conflicts; no single utilization counter ranks the two kernels.
        report = xray.ingest([NAIVE, BLOCKED])
        self.assertEqual(report["skipped"], [])
        self.assertEqual(set(report["tools"]), {"nsight-compute:ncu-counters"})
        findings = xray_schema.report_findings(report)
        self.assertEqual(findings, [], findings)
        for path, counts in ((NAIVE, (9.589248, 97.32, 66.61, 80_808_960, 0)),
                             (BLOCKED, (2.970912, 80.80, 62.70, 44_429_312, 134_541_413))):
            with self.subTest(path=path.name):
                rows = {label.rsplit(" · ", 1)[1]: row for label, row in table(report).items()
                        if row["src"] == str(path)}
                ms, sm, occupancy, dram, conflicts = counts
                self.assertAlmostEqual(rows["Kernel duration"]["value"], ms)
                self.assertEqual(rows["Kernel duration"]["unit"], "ms")
                self.assertIn("CC 12.0", rows["Kernel duration"]["note"])
                self.assertEqual(rows["SM throughput"]["value"], sm)
                self.assertEqual(rows["Achieved occupancy"]["value"], occupancy)
                self.assertEqual(rows["DRAM bytes"]["value"], dram)
                self.assertAlmostEqual(rows["Achieved DRAM bandwidth"]["value"], dram / (ms * 1e6))
                self.assertEqual(rows["Shared-memory bank conflicts"]["value"], conflicts)
                self.assertNotIn("DRAM throughput", rows)  # % of peak was not collected
                self.assertTrue(all(row["prov"] == "measured" and "share" not in row for row in rows.values()))

    def parse_export(self, metrics):
        # Additional metric selections in the same native CSV shape. These
        # values exercise arithmetic and grouping, not a claimed GPU run.
        text = io.StringIO()
        text.write("\ufeff==PROF== Connected to process\nbenchmark stdout\n")
        writer = csv.writer(text, quoting=csv.QUOTE_ALL)
        writer.writerow(("ID", "Kernel Name", "Device", "Metric Name", "Metric Unit", "Metric Value"))
        for device, ident, name, unit, value in metrics:
            writer.writerow((ident, "gemv<float, 32>", device, name, unit, value))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ncu.csv"
            path.write_text(text.getvalue(), encoding="utf-8")
            return xray.parse(path)

    def test_scheduler_ratios_and_register_limited_residency(self):
        report = self.parse_export([
            (0, 7, "gpu__time_duration.sum", "us", 5),
            (0, 7, "sm__throughput.avg.pct_of_peak_sustained_elapsed", "%", 49),
            (0, 7, "dram__throughput.avg.pct_of_peak_sustained_elapsed", "%", 21),
            (0, 7, "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed", "%", 40),
            (0, 7, "smsp__issue_active.avg.pct_of_peak_sustained_active", "%", 35),
            (0, 7, "launch__registers_per_thread", "register/thread", 128),
            (0, 7, "launch__occupancy_limit_registers", "block", 2),
            (0, 7, "launch__occupancy_limit_shared_mem", "block", 6),
            (0, 7, "launch__occupancy_limit_warps", "block", 8),
            (0, 7, "launch__occupancy_limit_blocks", "block", 16),
            (0, 7, "sm__maximum_warps_per_active_cycle_pct", "%", 25),
            (0, 7, "sm__warps_active.avg.pct_of_peak_sustained_active", "%", 23.4),
            (0, 7, STALL.format("long_scoreboard"), "", 7.2),
            (0, 7, STALL.format("math_pipe_throttle"), "", 0.4),
            (0, 7, STALL.format("selected"), "", 1),
            (0, 7, "smsp__pcsamp_warps_issue_stalled_long_scoreboard", "sample", 420),
            (0, 7, "dram__bytes.sum", "Mbyte", 2.5),
        ])
        rows = {label.rsplit(" · ", 1)[1]: row for label, row in table(report).items()}
        for label, value in (("SM throughput", 49), ("DRAM throughput", 21), ("ALU throughput", 40),
                             ("Scheduler issue utilization", 35), ("Achieved occupancy", 23.4)):
            self.assertEqual((rows[label]["value"], rows[label]["unit"], rows[label]["prov"]),
                             (value, "%", "measured"))
        self.assertEqual((rows["Registers per thread"]["value"], rows["Registers per thread"]["prov"]), (128, "measured"))
        self.assertEqual(rows["Theoretical occupancy"]["prov"], "modeled")
        limit = rows["Block limit: registers"]
        self.assertEqual((limit["value"], limit["unit"], limit["note"]),
                         (2., "blocks/SM", "Lowest reported block limit: registers"))
        self.assertAlmostEqual(rows["Achieved DRAM bandwidth"]["value"], 500.)
        stalls = {label: (row["value"], row["unit"]) for label, row in rows.items() if label.startswith("Warp state:")}
        self.assertEqual(stalls, {"Warp state: long_scoreboard": (7.2, "warp cycles/issue-active cycle"),
                                  "Warp state: math_pipe_throttle": (0.4, "warp cycles/issue-active cycle")})
        self.assertNotIn("share", rows["Warp state: long_scoreboard"])
        self.assertNotIn("timeline", report)

    def test_barriers_can_tie_or_beat_the_register_residency_cap(self):
        for barriers, expected in ((1, "barriers"), (2, "registers + barriers")):
            with self.subTest(barriers=barriers):
                report = self.parse_export([
                    (0, 0, "launch__occupancy_limit_registers", "block", 2),
                    (0, 0, "launch__occupancy_limit_barriers", "block", barriers),
                ])
                rows = table(report)
                row = rows["gemv<float, 32> · Block limit: barriers"]
                self.assertEqual((row["value"], row["note"]),
                                 (barriers, f"Lowest reported block limit: {expected}"))
                registers = rows["gemv<float, 32> · Block limit: registers"]
                self.assertEqual(registers.get("note"), row["note"] if barriers == 2 else None)

    def test_repeated_header_rebinds_columns_without_rekeying_blank_identity(self):
        launches = ncu_counters.parse(
            '"ID","Kernel Name","Device","Grid Size","Metric Name","Metric Unit","Metric Value"\n'
            '"0","gemv<float, 32>","","(8, 1, 1)","gpu__time_duration.sum","us","12"\n'
            '"Metric Name","Metric Value","Kernel Name","Metric Unit","ID"\n'
            '"gpu__time_duration.sum","15","gemv<float, 32>","us","0"\n'
            '"dram__bytes.sum","1,024","gemv<float, 32>","byte","0"\n'
            '"Metric Name","Metric Value","Kernel Name","Metric Unit","ID","Device","CC"\n'
            '"gpu__time_duration.sum","24","gemv<float, 32>","us","0","1","12.0"\n'
        )
        self.assertEqual(len(launches), 2)
        self.assertEqual(launches[0].metrics, {
            "gpu__time_duration.sum": (12., "us"), "dram__bytes.sum": (1024., "byte"),
        })
        self.assertEqual((launches[0].grid, launches[0].cc), ("(8, 1, 1)", ""))
        self.assertEqual(launches[1].metrics, {"gpu__time_duration.sum": (24., "us")})
        self.assertEqual((launches[1].grid, launches[1].cc), ("", "12.0"))

    def test_repeated_kernel_keeps_launches_and_device_ids_separate(self):
        report = self.parse_export([
            (0, 0, "gpu__time_duration.sum", "usecond", 10),
            (1, 0, "gpu__time_duration.sum", "ns", "25,000"),
            (0, 1, "gpu__time_duration.sum", "ns", "12,000"),
            (1, 0, "dram__bytes_write.sum", "byte", "800"),
            (0, 0, "dram__bytes_read.sum", "byte", "1,200"),
            (0, 1, STALL.format("short_scoreboard"), "", 3.5),
        ])
        rows = table(report)
        label = "gemv<float, 32>"
        self.assertEqual(report["meta"]["launches"], 3)
        for i, duration in enumerate((0.01, 0.025, 0.012), start=1):
            self.assertAlmostEqual(rows[f"{label} [#{i}] · Kernel duration"]["value"], duration)
        self.assertIn(f"{label} [#1] · DRAM bytes read", rows)
        self.assertIn(f"{label} [#2] · DRAM bytes write", rows)
        self.assertEqual(rows[f"{label} [#3] · Warp state: short_scoreboard"]["value"], 3.5)
        self.assertFalse(any("Achieved DRAM bandwidth" in name for name in rows))


if __name__ == "__main__":
    unittest.main()
