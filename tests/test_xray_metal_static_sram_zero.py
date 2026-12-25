"""A reported zero-byte threadgroup reservation is a baseline, not a gap."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from coreglass import xray, xray_schema


class MetalStaticSramZero(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def receipt(self, name, **fields):
        path = self.folder / f"{name}.json"
        path.write_text(json.dumps({
            "chip": "m2", "backend": "metal",
            "cost_estimate": {"function_name": "gelu_tile", "family": "pointwise"},
            "air_profile": {"function_name": "gelu_tile", "est_live_regs_32b": 32, **fields},
        }), encoding="utf-8")
        return path

    def test_air_zero_remains_a_modeled_row_and_a_shared_counter(self):
        for zero in (0, 0.0):
            with self.subTest(zero=zero):
                path = self.receipt("zero", static_tg_bytes=zero)
                report = xray.ingest([path])
                self.assertEqual(report["skipped"], [])
                row, = [r for r in report["attribution"] if r["label"] == "static threadgroup"]
                self.assertEqual((row["kernel"], row["value"], row["prov"]), ("gelu_tile", 0, "modeled"))
                self.assertEqual(report["kernels"][0]["counters"]["shared_bytes"], 0)
                self.assertFalse(xray_schema.has_errors(xray_schema.report_findings(report)))

    def test_zero_to_cliff_is_gated_for_both_air_and_reflection(self):
        for field, label in (("static_tg_bytes", "static threadgroup"),
                             ("pso_static_tg_bytes", "PSO static threadgroup")):
            with self.subTest(field=field):
                b = self.receipt("before", **{field: 0})
                a = self.receipt("after", **{field: 8193})
                d = xray.diff(xray.ingest([b]), xray.ingest([a]), top=1)
                alarm, = d["alarms"]
                self.assertEqual((alarm["alarm"], alarm["label"], alarm["before"], alarm["after"]),
                                 ("tg_residency_cliff", label, 0, 8193))
                self.assertIn("4 -> 3 TGs/core", alarm["note"])
                pct, worst = xray.diff_gate(d)
                self.assertEqual((pct, worst["kernel"], worst["direction"]), (math.inf, "gelu_tile", "regression"))

    def test_zero_to_inclusive_first_tier_is_not_a_cliff(self):
        b = self.receipt("before", static_tg_bytes=0)
        a = self.receipt("after", static_tg_bytes=8192)
        d = xray.diff(xray.ingest([b]), xray.ingest([a]))
        self.assertFalse(d.get("alarms"))
        self.assertIsNone(xray.diff_gate(d))
        self.assertEqual(d["deltas"][0]["direction"], "changed")

    def test_missing_and_invalid_counts_are_not_zero_or_a_cliff(self):
        after = xray.ingest([self.receipt("after", static_tg_bytes=12288, pso_static_tg_bytes=12288)])
        inputs = [{}] + [dict(static_tg_bytes=v, pso_static_tg_bytes=v) for v in (
            None, False, True, -1, 0.25, "0", float("nan"), float("inf"), 10**400,
        )]
        for fields in inputs:
            with self.subTest(fields=fields):
                baseline = xray.ingest([self.receipt("baseline", **fields)])
                self.assertEqual(baseline["skipped"], [])
                self.assertEqual([r["label"] for r in baseline["attribution"]], ["live registers (AIR proxy)"])
                self.assertNotIn("shared_bytes", baseline["kernels"][0]["counters"])
                d = xray.diff(baseline, after)
                self.assertFalse(d.get("alarms"))
                self.assertIsNone(xray.diff_gate(d))

    def test_diff_does_not_assign_a_tier_to_fractional_bytes_in_saved_reports(self):
        b = xray.ingest([self.receipt("before", static_tg_bytes=8192)])
        a = xray.ingest([self.receipt("after", static_tg_bytes=8193)])
        # Older reports could carry fractional values already past ingestion.
        row, = [r for r in b["attribution"] if r["label"] == "static threadgroup"]
        row["value"] = 8191.5
        d = xray.diff(b, a)
        self.assertFalse(d.get("alarms"))
        self.assertIsNone(xray.diff_gate(d))

    def test_cli_exits_with_gate_failure_for_zero_air_baseline(self):
        b = self.receipt("clean", static_tg_bytes=0)
        a = self.receipt("regressed", static_tg_bytes=12_288)
        proc = subprocess.run(
            [sys.executable, "-m", "coreglass", "xray", "--diff", str(b), str(a), "--ci-gate", "5"],
            capture_output=True, text=True, check=False, timeout=20,
        )
        self.assertEqual(proc.returncode, 3, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["gate_worst"]["row"]["before"], 0)
        self.assertIn("static threadgroup [gelu_tile]", proc.stderr)
