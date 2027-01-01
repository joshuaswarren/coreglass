"""G26: accounting for exactly one capture-to-Apply window."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from coreglass import action_footprint as fp
from coreglass.action_footprint import Sample


class Counters(unittest.TestCase):
    def test_short_lived_child_peak_and_actual_cpu_intervals(self):
        samples = [Sample(0, 90_000, 100, 110),
                   Sample(100_000_000, 240_000, 200, 290),
                   Sample(300_000_000, 300_000, 120, 290)]
        result = fp._summary(samples, cpus=2)
        self.assertEqual((result["ram_source"], result["peak_ram_bytes"]), ("memory.peak", 290))
        self.assertEqual(result["cpu_pct"], 70)
        self.assertEqual(result["peak_cpu_pct"], 150)
        self.assertEqual(result["peak_cpu_window_ms"], 100)
        # A tick crossing the sample boundary cannot imply a second CPU on a uniprocessor.
        single = fp._summary(samples, cpus=1)
        self.assertEqual((single["peak_cpu_pct"], single["peak_cpu_ms"]), (100, 150))

    def test_no_browser_startup_peak_or_short_tail_spike(self):
        for high in (900, None):
            samples = [Sample(0, 0, 100, high), Sample(100_000_000, 50_000, 200, high),
                       Sample(110_000_000, 66_000, 100, high)]
            result = fp._summary(samples, cpus=2)
            self.assertEqual(result["peak_ram_bytes"], 200)
            self.assertIn("sampled", result["ram_source"])
            self.assertEqual(result["peak_cpu_pct"], 60)

    def test_missing_memory_or_decreasing_cpu_is_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpu.stat").write_text("usage_usec 20\n")
            with self.assertRaisesRegex(ValueError, "memory.current"):
                fp._read(root)
            (root / "memory.current").write_text("0\n")
            self.assertEqual(fp._read(root).ram_bytes, 0)
        with self.assertRaisesRegex(ValueError, "non-monotonic"):
            fp._summary([Sample(0, 20, 100, None), Sample(100, 19, 100, None)], cpus=1)


class Machine(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_shared_groups_are_rejected_before_spawn(self):
        (self.root / "self").mkdir()
        (self.root / "self/cgroup").write_text("0::/loop\n")
        scope = self.root / "loop"
        scope.mkdir()
        (scope / "cgroup.procs").write_text(f"{os.getpid()}\n")
        self.assertEqual(fp.own_scope(self.root, self.root), scope)
        (scope / "cgroup.procs").write_text(f"1\n{os.getpid()}\n")
        with self.assertRaisesRegex(ValueError, "dedicated cgroup"):
            fp.own_scope(self.root, self.root)

    def test_usable_ram_is_not_rounded_into_a_hardware_claim(self):
        (self.root / "meminfo").write_text("MemTotal: 8209136 kB\n")
        (self.root / "cmdline").write_text("mem=8G root=/private/path")
        (self.root / "cpuinfo").write_text("vendor_id : GenuineIntel\n")
        host = fp.machine(self.root)
        self.assertEqual(host["mem_total_bytes"], 8209136 * 1024)
        self.assertNotIn("configured_ram_bytes", host)
        (self.root / "cpuinfo").write_text("vendor_id : User Mode Linux\n")
        guest = fp.machine(self.root)
        self.assertEqual(guest["configured_ram_bytes"], 8 << 30)
        self.assertNotIn("private", json.dumps(guest))


class FootprintReceipt(unittest.TestCase):
    def test_measured_capture_to_apply_on_8_gib_guest(self):
        path = Path(__file__).parent / "fixtures/action-loop/browser/footprint.json"
        receipt = json.loads(path.read_text())
        self.assertEqual(receipt["schema"], "coreglass/action-loop/v1")
        self.assertEqual((receipt["prov"], receipt["surface"], receipt["text"]),
                         ("measured", "browser", "Apply"))
        self.assertEqual(receipt["match"]["text"], "Apply")
        x, y, w, h = receipt["match"]["box"]
        point = [receipt["region"][0] + x + w // 2, receipt["region"][1] + y + h // 2]
        self.assertEqual(receipt["click"], {"x": point[0], "y": point[1], "verified": point,
                                            "target": "apply", "trusted": True})
        stages = receipt["stages_ms"]
        self.assertEqual(list(stages), ["capture", "ocr", "decide", "click"])
        self.assertGreater(min(stages.values()), 0)
        self.assertAlmostEqual(receipt["total_ms"], sum(stages.values()), delta=0.5)
        self.assertEqual(receipt["ok"], receipt["total_ms"] < receipt["budget_ms"])

        usage = receipt["footprint"]
        machine = usage["machine"]
        self.assertEqual(machine["configured_ram_bytes"], 8 * 1024**3)
        self.assertEqual((machine["vm"], machine["ram_source"]), ("User Mode Linux", "mem=8G"))
        self.assertTrue(7 * 1024**3 < machine["mem_total_bytes"] <= machine["configured_ram_bytes"])
        self.assertEqual(usage["ram_source"], "memory.peak")
        self.assertTrue(0 < usage["prior_high_water_bytes"] < usage["peak_ram_bytes"]
                        < machine["mem_total_bytes"])
        self.assertGreater(usage["samples"], 2)
        self.assertAlmostEqual(usage["wall_ms"], receipt["total_ms"], delta=usage["interval_ms"])
        limit = 100 * machine["logical_cpus"]
        self.assertTrue(0 < usage["cpu_pct"] <= usage["peak_cpu_pct"] <= limit)
        for prefix in ("", "peak_"):
            wall = usage["peak_cpu_window_ms"] if prefix else usage["wall_ms"]
            expected = min(limit, 100 * usage[prefix + "cpu_ms"] / wall)
            self.assertAlmostEqual(usage[prefix + "cpu_pct"], expected, places=2)
