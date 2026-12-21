"""Apple Silicon ANE + Vulkan power-efficiency regression coverage.

The structured summary is the existing ``coreglass xray --summary`` output
(``coreglass/xray-summary/v1``). These tests pin the power boundary: ANE driver
gauges keep their measured mW value in that JSON, a Vulkan trace contributes GPU
timeline/headroom rows but never invents watts, and a power-only delta is not a
performance regression for ``--ci-gate``.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import xray

ANE_STATS = """busy_ns 92345678901
jobs 18022
pstate 2
power_mw 1800
util1 55
"""

VULKAN_TRACE = {
    "schema": "vulkan-trace/1",
    "device": "Apple M5 Max (Honeykrisp)",
    "layer": "VK_LAYER_COREGLASS_trace",
    "spans": [
        {"track": "gpu", "name": "vkQueueSubmit matmul", "ts_ns": 0, "dur_ns": 1000},
        {"track": "gpu", "name": "vkQueueSubmit rmsnorm", "ts_ns": 2000, "dur_ns": 1000},
    ],
}


def write(tmp, name, obj):
    path = Path(tmp) / name
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return path


def summary_json(paths, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.main(["xray", *(str(p) for p in paths), "--summary", *extra])
    return json.loads(buf.getvalue())


def rows(summary, label):
    return [r for r in summary["bottlenecks"] if r["label"] == label]


class AppleSiliconPowerEfficiency(unittest.TestCase):
    def test_ane_power_gauge_survives_json_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = summary_json([write(tmp, "ane_stats", ANE_STATS)])
        self.assertEqual(summary["schema"], "coreglass/xray-summary/v1")
        self.assertEqual(summary["tools"], ["driver-stats:ane-counters"])
        (power,) = rows(summary, "firmware average power")
        self.assertEqual((power["component"], power["value"], power["unit"]),
                         ("ane", 1800, "mW"))
        self.assertEqual(power["prov"], "measured")
        self.assertIsNone(power["share"])
        self.assertTrue(any("single snapshot" in c for c in summary["caveats"]))

    def test_vulkan_trace_contributes_gpu_rows_but_never_power(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = summary_json([write(tmp, "vk.json", VULKAN_TRACE)])
        self.assertEqual(summary["tools"], ["vulkan:timeline"])
        self.assertFalse([r for r in summary["bottlenecks"]
                          if r.get("unit") in ("mW", "W") or "power" in r["label"]])
        (gpu,) = [t for t in summary["tracks"] if t["track"] == "gpu"]
        self.assertEqual(gpu["tool"], "vulkan")
        self.assertEqual(gpu["busy_pct"], 66.7)  # 2000 ns busy / 3000 ns window

    def test_ane_and_vulkan_share_one_structured_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [write(tmp, "ane_stats", ANE_STATS), write(tmp, "vk.json", VULKAN_TRACE)]
            summary = summary_json(paths, "--top", "20")
        self.assertEqual(summary["counts"]["receipts"], 2)
        self.assertEqual(set(summary["tools"]),
                         {"driver-stats:ane-counters", "vulkan:timeline"})
        (power,) = rows(summary, "firmware average power")
        self.assertEqual((power["component"], power["tool"], power["value"]),
                         ("ane", "driver-stats:ane-counters", 1800))
        # A Vulkan GPU row must never inherit the ANE power gauge.
        self.assertTrue(all(r["component"] == "ane" and r["tool_name"] == "driver-stats"
                            for r in summary["bottlenecks"] if r.get("unit") == "mW"))
        self.assertTrue(any(t["track"] == "gpu" and t["tool"] == "vulkan"
                            for t in summary["tracks"]))

    def test_ane_power_delta_is_visible_but_not_a_perf_regression(self):
        before = ANE_STATS
        after = ANE_STATS.replace("power_mw 1800", "power_mw 2400")
        with tempfile.TemporaryDirectory() as tmp:
            a, b = write(tmp, "ane_stats.before", before), write(tmp, "ane_stats.after", after)
            report_a, report_b = xray.parse(a), xray.parse(b)
        d = xray.diff(report_a, report_b)
        (power,) = [r for r in d["deltas"] if r["label"] == "firmware average power"]
        self.assertEqual((power["before"], power["after"], power["delta"]),
                         (1800, 2400, 600))
        self.assertEqual(power["direction"], "changed")
        self.assertIsNone(d["gate_worst"])
        self.assertIsNone(xray.diff_gate(d))


if __name__ == "__main__":
    unittest.main()
