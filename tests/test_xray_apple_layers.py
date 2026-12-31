"""Compare device dispatches only within an explicitly matched layer."""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import xray, xray_schema, xray_term

FIXTURE = Path(__file__).parent / "fixtures" / "receipts" / "apple-layers.json"


def ingest(doc):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "layers.json"
        path.write_text(json.dumps(doc))
        return xray.ingest([path])


class AppleLayers(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(FIXTURE.read_text())
        self.first, self.second = self.doc["layers"]

    def test_dispatches_compare_each_gpu_with_its_own_layer_even_when_the_winner_changes(self):
        report = xray.ingest([FIXTURE])
        self.assertEqual(report["skipped"], [])
        self.assertEqual(xray_schema.report_findings(report), [])
        rows = report["attribution"]
        self.assertEqual([(r["layer"], r["backend"], r["value"]) for r in rows], [
            ("block.0.attn", "metal", 12), ("block.0.attn", "vulkan", 4), ("block.0.attn", "ane", 8),
            ("block.1.attn", "metal", 6), ("block.1.attn", "ane", 6)])
        self.assertEqual([(r["model"]["gpu_over_ane"], r["model"]["delta_us"]) for r in rows
                          if r["component"] == "gpu"], [(1.5, 4), (0.5, -4), (1, 0)])
        self.assertNotIn("gpu_over_ane", rows[2]["model"])
        self.assertEqual({r["prov"] for r in rows + report["headroom"]}, {"demo"})
        self.assertEqual({r["model"]["prov"] for r in rows}, {"demo"})

    def test_limits_are_risk_indicators_not_proof_of_a_spill(self):
        self.doc["prov"] = "measured"
        report = ingest(self.doc)
        metal, vk, ane, other, large = report["attribution"]
        self.assertEqual((metal["prov"], metal["model"]["prov"]), ("measured", "modeled"))
        self.assertEqual(metal["model"]["sram_risk"], "within limit")
        self.assertEqual(metal["model"]["register_risk"], "over limit")
        self.assertEqual(metal["counters"]["spill_bytes"], 0)
        self.assertEqual(vk["model"]["register_risk"], "within limit")
        self.assertIn("128 B spilled", vk["note"])
        self.assertEqual(ane["model"]["sram_risk"], "at limit")
        self.assertNotIn("register_risk", ane["model"])
        self.assertEqual(large["model"]["sram_risk"], "over limit")
        self.assertEqual(other["model"]["register_risk"], "unknown")
        self.assertNotIn("spill_bytes", other["counters"])

    def test_decimal_bandwidth_and_transfer_floor_keep_the_engine_in_the_bundle(self):
        self.doc["prov"] = "replay"
        report = ingest(self.doc)
        self.assertEqual([r["prov"] for r in report["attribution"]], ["replay"] * 5)
        self.assertEqual([(h["backend"], h["value"], h["ceiling"], h["dram_floor_us"], h["utilization_pct"])
                          for h in report["headroom"]], [("metal", 50, 100, 6, 50), ("vulkan", 80, 100, 3.2, 80),
                                                          ("ane", 40, 80, 4, 50)])
        self.assertEqual({h["prov"] for h in report["headroom"]}, {"modeled"})
        self.assertEqual([m["component"] for m in xray.to_bundle(report)["metrics"]], ["gpu", "gpu", "ane"])

    def test_unmatched_layers_never_borrow_timings_or_limits(self):
        del self.first["ane"]
        del self.second["metal"]
        self.first["metal"]["dram_bytes"] = 0
        del self.first["vulkan"]["dram_gbps"]
        del self.first["metal"]["register_limit_per_thread"]
        report = ingest(self.doc)
        metal, vk, ane = report["attribution"]
        for row in (metal, vk, ane):
            self.assertNotIn("gpu_over_ane", row["model"])
        self.assertEqual(metal["model"]["register_risk"], "unknown")
        zero, no_limit = report["headroom"]
        self.assertEqual((zero["value"], zero["dram_floor_us"], zero["factor"]), (0, 0, None))
        self.assertEqual((no_limit["value"], no_limit["ceiling"]), (80, None))
        self.assertNotIn("dram_floor_us", no_limit)
        self.assertIn("ANE not captured", xray.markdown(report))
        self.assertIn("no ceiling", xray.markdown(report))

    def test_over_roof_warns_without_clamping_the_observation(self):
        self.first["metal"]["dram_gbps"] = 25
        report = ingest(self.doc)
        self.assertEqual(report["headroom"][0]["utilization_pct"], 200)
        self.assertIn("above", " ".join(report["flags"]))

    def test_markdown_and_terminal_show_the_comparison_and_pressure_together(self):
        report = xray.ingest([FIXTURE])
        terminal = xray_term.render(report, width=80)
        self.assertLessEqual(max(map(len, terminal.splitlines())), 80)
        headroom = terminal.split("HEADROOM")[1].split("CAVEATS")[0]
        for backend in ("metal", "vulkan", "ane"):
            self.assertIn(backend, headroom)
        for text in (xray.markdown(report), terminal):
            for part in ("block.0.attn", "1.5x ANE", "0.5x ANE", "SRAM", "registers/thread", "128 B spilled",
                         "6 us floor", "demo"):
                self.assertIn(part, " ".join(text.split()))

    def test_unrepresentable_gpu_ane_ratio_is_skipped(self):
        self.first["ane"]["dispatch_us"] = 1e-320
        report = ingest(self.doc)
        self.assertEqual(report["attribution"], [])
        self.assertIn("dispatch_us ratio", report["skipped"][0]["error"])

    def test_malformed_or_ambiguous_capture_never_yields_a_partial_comparison(self):
        for field, bad in (("dispatch_us", 0), ("dispatch_us", True), ("dispatch_us", float("nan")),
                           ("dispatch_us", 1e-320), ("dram_bytes", -1), ("dram_bytes", 0.5),
                           ("dram_gbps", 0), ("sram_limit_bytes", -1), ("register_limit_per_thread", 0),
                           ("spill_bytes", False), ("spill_bytes", 2**64), ("source", ""), ("dram_byte", 1024)):
            with self.subTest(field=field, bad=bad):
                self.second["metal"] = {**self.first["metal"], field: bad}
                report = ingest(self.doc)
                self.assertEqual(report["attribution"], [])
                self.assertIn(field, report["skipped"][0]["error"])

    def test_invalid_identity_or_empty_profile_is_skipped(self):
        for override in ({"layers": []}, {"layers": [self.first, self.first]}, {"layers": [None]},
                         {"layers": [{"name": "a", "cuda": self.first["metal"]}]},
                         {"workload": " "}, {"device": None}, {"prov": "guess"}):
            with self.subTest(override=override):
                report = ingest({**self.doc, **override})
                self.assertEqual(report["tools"], [])
                self.assertIn("parser failed", report["skipped"][0]["error"])
