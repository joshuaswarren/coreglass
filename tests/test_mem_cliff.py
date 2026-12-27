"""Offline regression cases for the DRAM saturation and L2/SLC hit-rate model."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import __main__ as cli
from coreglass import mem_cliff as mc, xray, xray_schema

SAMPLE = Path(__file__).parent / "fixtures" / "receipts" / "mem-trace.json"

PEAK = 800_000_000_000  # 800 GB/s


def profile(**sections):
    return {"schema": mc.SCHEMA, "peak_bytes_per_s": PEAK, **sections}


def row(**values):
    return {"name": "k", "duration_us": 100.0, "demand_bytes": 1_000_000, "dram_bytes": 500_000, **values}


class Rows(unittest.TestCase):
    def test_achieved_and_saturation_come_from_the_dram_side(self):
        r = mc.analyze(profile(rows=[row()]))["rows"][0]
        # 500 KB of DRAM traffic in 100 us is 5 GB/s of the 800 GB/s roof.
        self.assertEqual(r["achieved_bytes_per_s"], 5_000_000_000)
        self.assertEqual(r["saturation"], 5_000_000_000 / PEAK)

    def test_the_hit_rate_is_the_share_the_cache_served(self):
        r = mc.analyze(profile(rows=[row(dram_bytes=250_000)]))["rows"][0]
        self.assertEqual((r["hit_rate"], r["hit_rate_prov"]), (0.75, "estimated"))

    def test_dram_over_demand_means_the_cache_served_nothing(self):
        # Write allocate, dirty evictions, and other engines put more on DRAM than the kernel asked for.
        r = mc.analyze(profile(rows=[row(dram_bytes=1_200_000)]))["rows"][0]
        self.assertEqual(r["hit_rate"], 0.0)

    def test_a_measured_hit_rate_wins_over_the_estimate(self):
        r = mc.analyze(profile(rows=[row(hit_rate=0.6)]))["rows"][0]
        self.assertEqual((r["hit_rate"], r["hit_rate_prov"]), (0.6, "measured"))

    def test_a_percentage_is_not_a_fraction(self):
        with self.assertRaises(ValueError):
            mc.analyze(profile(rows=[row(hit_rate=62)]))

    def test_zero_dram_traffic_is_a_zero_not_a_refusal(self):
        r = mc.analyze(profile(rows=[row(dram_bytes=0)]))["rows"][0]
        self.assertEqual((r["achieved_bytes_per_s"], r["saturation"], r["hit_rate"]), (0, 0, 1.0))


class Status(unittest.TestCase):
    def status(self, **values):
        return mc.analyze(profile(rows=[row(**values)]))["rows"][0]["status"]

    def test_over_the_roof_is_a_counter_problem(self):
        self.assertEqual(self.status(dram_bytes=900_000_000, duration_us=1000.0), "above-roof")

    def test_at_the_roof_is_saturated(self):
        # 680 GB/s of an 800 GB/s roof.
        self.assertEqual(self.status(dram_bytes=680_000_000, duration_us=1000.0), "saturated")

    def test_a_high_hit_rate_below_the_roof_is_rescued(self):
        self.assertEqual(self.status(dram_bytes=100_000), "cache-rescued")

    def test_neither_wall_is_memory_light(self):
        # 80% of demand misses the cache but only 100 GB/s reaches DRAM.
        self.assertEqual(self.status(dram_bytes=800_000, duration_us=8.0), "memory-light")


class Cliff(unittest.TestCase):
    def sweep(self, *hits):
        return [row(name=f"ws-{i}", working_bytes=1 << (20 + i), duration_us=100.0,
                    demand_bytes=1_000_000, dram_bytes=int(1_000_000 * (1 - h)))
                for i, h in enumerate(hits)]

    def test_the_first_collapse_is_the_cliff(self):
        r = mc.analyze(profile(rows=self.sweep(0.9, 0.8, 0.3, 0.05)))
        self.assertEqual((r["cache_cliff_at"]["name"], r["cache_cliff_at"]["working_bytes"]), ("ws-2", 1 << 22))
        self.assertEqual(r["cache_capacity_est_bytes"], 1 << 21)

    def test_holding_through_the_sweep_names_no_cliff(self):
        r = mc.analyze(profile(rows=self.sweep(0.9, 0.8, 0.7)))
        self.assertIsNone(r["cache_cliff_at"])
        self.assertEqual(r["cache_capacity_est_bytes"], 1 << 22)

    def test_a_sweep_that_never_fit_has_no_before(self):
        r = mc.analyze(profile(rows=self.sweep(0.1, 0.1, 0.1)))
        self.assertIsNone(r["cache_cliff_at"])
        self.assertIsNone(r["cache_capacity_est_bytes"])

    def test_a_small_dip_is_not_the_cliff(self):
        r = mc.analyze(profile(rows=self.sweep(0.9, 0.75, 0.6)))
        self.assertIsNone(r["cache_cliff_at"])

    def test_rows_without_a_working_set_do_not_sweep(self):
        r = mc.analyze(profile(rows=[row(name="a"), row(name="b", dram_bytes=900_000)]))
        self.assertIsNone(r["cache_cliff_at"])

    def test_the_cliff_is_a_finding(self):
        r = mc.analyze(profile(rows=self.sweep(0.9, 0.1)))
        self.assertFalse(r["ok"])
        self.assertIn("ws-1: cache-cliff", r["findings"][-1])


class Contract(unittest.TestCase):
    def test_names_must_be_distinct(self):
        with self.assertRaises(ValueError):
            mc.analyze(profile(rows=[row(name="dup"), row(name="dup")]))

    def test_rows_must_be_present(self):
        for rows in (None, [], "x"):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    mc.analyze(profile(rows=rows))

    def test_every_numeric_field_is_named_in_the_refusal(self):
        for field in ("peak_bytes_per_s", "duration_us", "demand_bytes", "dram_bytes", "hit_rate"):
            with self.subTest(field=field):
                doc = profile(rows=[row()])
                holder = doc if field == "peak_bytes_per_s" else doc["rows"][0]
                holder[field] = float("nan")
                with self.assertRaisesRegex(ValueError, field):
                    mc.analyze(doc)


class Cli(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main(list(argv))
            except SystemExit as stop:
                return stop.code or 0, out.getvalue(), err.getvalue()
        return 0, out.getvalue(), err.getvalue()

    def test_the_fixture_finds_the_cliff_and_the_saturation(self):
        code, out, _ = self.run_cli("mem-cliff", str(SAMPLE), "--json")
        self.assertEqual(code, 1)
        report = json.loads(out)
        self.assertEqual(report["schema"], mc.REPORT_SCHEMA)
        self.assertEqual(report["cache_cliff_at"]["name"], "ws-64mb")
        self.assertEqual(report["cache_capacity_est_bytes"], 1 << 24)
        self.assertEqual(report["rows"][-1]["status"], "saturated")

    def test_emit_feeds_xray(self):
        with tempfile.TemporaryDirectory() as folder:
            emit = Path(folder) / "report.json"
            code, _, _ = self.run_cli("mem-cliff", str(SAMPLE), "--emit", str(emit))
            self.assertEqual(code, 1)
            receipt = xray.parse(emit)
        self.assertEqual(receipt["kind"], "mem-cliff")
        self.assertTrue(receipt["attribution"])
        self.assertFalse(xray_schema.has_errors(xray_schema.receipt_findings(receipt)))


if __name__ == "__main__":
    unittest.main()
