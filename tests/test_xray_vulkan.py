"""`coreglass xray` ingests Vulkan receipts: timeline traces and compile statistics.

Regression coverage for the unified dispatch (JOSHUA #12799/#12812/#12826): on Apple Silicon
Linux the GPU work runs through Vulkan/Honeykrisp, so its timeline (schema "vulkan-trace/1")
and per-pipeline compile stats (schema "vulkan-compile-stats/1") must land in the same report
as metal-xray, cuda-xray and cpu-xray receipts.
"""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import xray

VULKAN_TRACE = {
    "schema": "vulkan-trace/1",
    "device": "Apple M5 Max (Honeykrisp)",
    "layer": "VK_LAYER_COREGLASS_trace",
    "api_version": "1.3.296",
    "spans": [
        {"track": "gpu", "name": "vkQueueSubmit matmul", "ts_ns": 1000, "dur_ns": 500},
        {"track": "gpu", "name": "vkQueueSubmit rmsnorm", "ts_ns": 1600, "dur_ns": 100},
        {"track": "gpu", "name": "vkQueueSubmit matmul", "ts_ns": 2000, "dur_ns": 500},
        {"track": "cpu", "name": "vkCreateComputePipelines", "ts_ns": 0, "dur_ns": 900},
    ],
}

VULKAN_COMPILE = {
    "schema": "vulkan-compile-stats/1",
    "device": "Apple M5 Max (Honeykrisp)",
    "pipelines": [
        {"stage": "compute", "module": "matmul_fp16", "compile_ms": 42.0, "cache_hit": False},
        {"stage": "compute", "module": "rmsnorm", "compile_ms": 3.5, "cache_hit": True},
        {"stage": "fragment", "module": "blit", "compile_ms": 1.5, "cache_hit": True},
        {"stage": "compute", "module": "matmul_fp16", "compile_ms": 0.2, "cache_hit": True},
    ],
}

CPU_XRAY = {
    "host": {"brand": "m5-linux"},
    "memory_probe": {"stream_read_gbs": 180.0, "mlp_probe": {"mlp8_speedup": 3.1}},
    "static_discovery": {"hotspots": []},
}


def write(tmp, name, obj):
    path = Path(tmp) / name
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return path


class VulkanTrace(unittest.TestCase):
    def test_trace_decodes_to_spans_and_track_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "vk.json", VULKAN_TRACE))
        self.assertEqual((rec["tool"], rec["kind"]), ("vulkan", "timeline"))
        self.assertEqual(rec["meta"]["device"], "Apple M5 Max (Honeykrisp)")
        tracks = {t["track"]: t for t in rec["timeline"]}
        self.assertEqual(set(tracks), {"gpu", "cpu"})
        gpu = tracks["gpu"]
        self.assertEqual((gpu["spans"], gpu["busy_ms"]), (3, 0.0011))  # [1000,1500]+[1600,1700]+[2000,2500] ns
        self.assertEqual(gpu["wall_ms"], 0.0015)                      # 1000 ns .. 2500 ns
        self.assertAlmostEqual(gpu["busy_pct"], round(100.0 * 1100 / 1500, 1))
        # top gpu span by span-time is the matmul, with share of the track's total span time
        top = next(a for a in rec["attribution"] if a["component"] == "gpu" and "matmul" in a["label"])
        self.assertEqual(top["value"], 0.001)  # 1000 ns in ms
        self.assertAlmostEqual(top["share"], round(1000 / 1100, 4))
        self.assertTrue(any(h["label"] == "gpu busy in the trace window" for h in rec["headroom"]))

    def test_empty_spans_flag_instead_of_silent_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "vk.json", {**VULKAN_TRACE, "spans": []}))
        self.assertEqual(rec["timeline"], [])
        self.assertIn("the trace holds no timed spans", rec["flags"])

    def test_a_span_with_a_non_numeric_timestamp_skips_not_sinks(self):
        # one malformed span used to raise int() and forfeit the whole receipt
        spans = VULKAN_TRACE["spans"] + [{"track": "gpu", "name": "lost", "ts_ns": "never", "dur_ns": 100},
                                       {"track": "gpu", "name": "also lost", "ts_ns": 5, "dur_ns": [1]}]
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "vk.json", {**VULKAN_TRACE, "spans": spans}))
        tracks = {t["track"]: t for t in rec["timeline"]}
        self.assertEqual(tracks["gpu"]["spans"], 3)  # the well-formed gpu spans still landed
        # w71 round 2: the dropped spans must be named, not silent
        self.assertEqual(rec["flags"], ["2 record(s) skipped: a declared time was not a number"])


class VulkanCompileStats(unittest.TestCase):
    def test_compile_rows_cache_share_and_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "vkc.json", VULKAN_COMPILE))
        self.assertEqual((rec["tool"], rec["kind"]), ("vulkan", "compile-stats"))
        self.assertEqual(rec["meta"]["pipelines"], 4)
        self.assertEqual(rec["meta"]["cache_hits"], 3)
        self.assertEqual(rec["meta"]["total_compile_ms"], 47.2)
        stages = {c["label"]: c for c in rec["compile"]}
        self.assertEqual(stages["compute compiles"]["value"], 3)
        self.assertEqual(stages["fragment compiles"]["value"], 1)
        (head,) = rec["headroom"]
        self.assertEqual((head["label"], head["value"], head["prov"]), ("pipeline cache hit share", 75.0, "modeled"))
        top = rec["attribution"][0]
        self.assertEqual((top["label"], top["value"], top["unit"]), ("compute compile matmul_fp16", 42.0, "ms"))
        self.assertIsNone(top.get("note"))
        self.assertEqual(rec["attribution"][1]["note"], "cache hit")

    def test_empty_receipt_is_flagged_not_filled(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "vkc.json", {**VULKAN_COMPILE, "pipelines": []}))
        self.assertEqual(rec["compile"], [])
        self.assertIn("no pipeline rows in the receipt", rec["flags"])

    def test_a_non_numeric_compile_ms_reads_as_zero_not_a_crash(self):
        rows = VULKAN_COMPILE["pipelines"] + [{"stage": "compute", "module": "bad", "compile_ms": "soon"}]
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "vkc.json", {**VULKAN_COMPILE, "pipelines": rows}))
        self.assertEqual(rec["meta"]["pipelines"], 5)
        self.assertEqual(rec["meta"]["total_compile_ms"], 47.2)  # the stray row adds nothing
        # w71 round 2: the zero-counted row is named in the flags
        self.assertEqual(rec["flags"], ["1 pipeline row(s) with an unreadable compile_ms counted as 0"])

    def test_attribution_cap_preserves_ties_and_counts_all_pipelines(self):
        rows = [
            {"stage": "compute", "module": f"shader_{i}", "compile_ms": 2, "cache_hit": i >= 12}
            for i in range(14)
        ] + [
            {"stage": "fragment", "module": "zero", "compile_ms": 0},
            {"stage": "fragment", "module": "bad_bool", "compile_ms": True},
            {"stage": "fragment", "module": "bad_range", "compile_ms": 10**400},
            None,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "vkc.json", {**VULKAN_COMPILE, "pipelines": rows}))
        self.assertEqual([r["label"] for r in rec["attribution"]],
                         [f"compute compile shader_{i}" for i in range(12)])
        self.assertEqual(rec["attribution"][-1]["share"], 0.0714)
        self.assertEqual([(r["label"], r["value"], r["note"]) for r in rec["compile"]],
                         [("compute compiles", 14, "28.0 ms total"),
                          ("fragment compiles", 3, "0.0 ms total")])
        self.assertEqual((rec["meta"]["pipelines"], rec["meta"]["cache_hits"]), (17, 2))
        self.assertEqual(rec["flags"], ["2 pipeline row(s) with an unreadable compile_ms counted as 0"])

    def test_zero_durations_do_not_hide_negative_rows(self):
        rows = [{"stage": "compute", "compile_ms": 0}] * 20
        rows += [{"stage": "compute", "module": "negative", "compile_ms": -2}]
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "vkc.json", {**VULKAN_COMPILE, "pipelines": rows}))
        self.assertEqual([(r["label"], r["value"]) for r in rec["attribution"]],
                         [("compute compile negative", -2.0)])


class UnifiedDispatch(unittest.TestCase):
    def test_vulkan_mixes_with_cpu_xray_and_skips_garbage(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [write(tmp, "vk.json", VULKAN_TRACE),
                     write(tmp, "vkc.json", VULKAN_COMPILE),
                     write(tmp, "cpu.json", CPU_XRAY),
                     write(tmp, "junk.txt", "not a receipt\n")]
            report = xray.ingest(paths)
        self.assertIn("vulkan:timeline", report["tools"])
        self.assertIn("vulkan:compile-stats", report["tools"])
        self.assertTrue(any(t.startswith("cpu-xray:") for t in report["tools"]))
        self.assertEqual(len(report["skipped"]), 1)
        self.assertTrue(report["skipped"][0]["src"].endswith("junk.txt"))
        self.assertEqual(report["skipped"][0]["error"], "unrecognized receipt format")

    def test_cli_xray_json_dispatches_vulkan_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "vk.json", VULKAN_TRACE)
            out = Path(tmp) / "report.json"
            cli.main(["xray", str(p), "--json", "-o", str(out)])
            report = json.loads(out.read_text())
        self.assertEqual(report["schema"], xray.REPORT_SCHEMA)
        self.assertIn("vulkan", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
