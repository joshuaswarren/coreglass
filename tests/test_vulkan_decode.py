import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass.__main__ import main


def call(index, name, result=None, **args):
    function = {"name": name, "args": args}
    if result is not None:
        function["return"] = result
    return {"index": index, "function": function}


def submit(index, buffers, result="VK_SUCCESS"):
    return call(index, "vkQueueSubmit", result, submitCount=1,
                pSubmits=[{"commandBufferCount": len(buffers), "pCommandBuffers": buffers}])


class VulkanDecodeTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.manifest = self.root / "run.json"
        self.runs = [
            {"engine": "omarchy-mlx", "decode_tokens": 759, "decode_seconds": 100,
             "trace": {"file": "decode.jsonl", "submit_blocks": [10, 15]},
             "bandwidth": {"dram_bytes": 5_000_000_000_000, "peak_gbps": 200}},
            {"engine": "SandRunes", "decode_tokens": 5348, "decode_seconds": 100},
            {"engine": "TensorFold", "decode_tokens": 20, "decode_seconds": 0.5},
        ]

    def trace(self, *rows):
        (self.root / "decode.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def run_cli(self, *extra):
        self.manifest.write_text(json.dumps({"workload": "demo", "runs": self.runs}), encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                main(["xray", "--vulkan-decode", str(self.manifest), *extra])
            except SystemExit as exc:
                if exc.code:
                    raise
        return out.getvalue()

    def test_compares_executed_commands_and_bandwidth(self):
        self.trace(
            {"header": {"vulkan-version": "1.3.280"}},
            call(0, "vkBeginCommandBuffer", "VK_SUCCESS", commandBuffer="0xc"),
            call(2, "vkCmdDispatchIndirect", commandBuffer=12),
            call(3, "vkCmdPipelineBarrier2KHR", commandBuffer=12),
            call(4, "vkEndCommandBuffer", "VK_SUCCESS", commandBuffer=12),
            call(5, "vkBeginCommandBuffer", "VK_SUCCESS", commandBuffer=10),
            call(6, "vkCmdDispatch", commandBuffer=10),
            call(7, "vkCmdExecuteCommands", commandBuffer=10, commandBufferCount=2, pCommandBuffers=[12, 12]),
            call(8, "vkEndCommandBuffer", "VK_SUCCESS", commandBuffer=10),
            submit(9, [10]),  # prefill
            submit(10, [10, 10]),
            call(12, "vkBeginCommandBuffer", "VK_SUCCESS", commandBuffer=10),
            call(13, "vkCmdDispatchBaseKHR", commandBuffer=10),
            call(14, "vkEndCommandBuffer", "VK_SUCCESS", commandBuffer=10),
            call(15, "vkQueueSubmit2KHR", "VK_SUCCESS", submitCount=1, pSubmits=[{
                "commandBufferInfoCount": 1, "pCommandBufferInfos": [{"commandBuffer": 10}],
            }]),
            submit(16, [999]),  # outside decode
        )
        baseline, sand, fold = json.loads(self.run_cli("--json"))["runs"]
        self.assertAlmostEqual(baseline["decode_tok_s"], 7.59)
        self.assertAlmostEqual(baseline["decode_ms_per_token"], 100_000 / 759)
        self.assertEqual(baseline["dispatches"], 7)
        self.assertEqual(baseline["barriers"], 4)
        self.assertAlmostEqual(baseline["dispatches_per_token"], 7 / 759)
        self.assertAlmostEqual(baseline["barriers_per_token"], 4 / 759)
        self.assertAlmostEqual(baseline["dram_gbps"], 50)
        self.assertAlmostEqual(baseline["bandwidth_efficiency_pct"], 25)
        self.assertAlmostEqual(sand["speedup_vs_baseline"], 53.48 / 7.59)
        self.assertIsNone(sand["barriers"])
        self.assertIsNone(fold["bandwidth_efficiency_pct"])
        self.assertEqual(fold["decode_tok_s"], 40)
        text = self.run_cli()
        for value in ("omarchy-mlx", "53.48", "7.59", "not captured"):
            self.assertIn(value, text)

    def test_incomplete_window_is_not_a_zero_count(self):
        for rows, message in (
            ([submit(10, [99]), submit(15, [99])], "command buffer 99"),
            ([submit(10, [])], "submit block 15"),
            ([submit(10, []), submit(15, [], "VK_ERROR_DEVICE_LOST")], "submit block 15"),
            ([submit(10, []), submit(10, []), submit(15, [])], "strictly increasing"),
        ):
            with self.subTest(message=message):
                self.trace(*rows)
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                    self.run_cli("--json")
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(message, stderr.getvalue())

    def test_zero_counts_are_distinct_from_a_missing_capture(self):
        self.runs = self.runs[:2]
        self.runs[0]["trace"]["submit_blocks"] = [10, 10]
        self.trace(
            call(10, "vkQueueSubmit", "VK_SUCCESS", submitCount=2, pSubmits=[
                {"commandBufferCount": 0, "pCommandBuffers": None},
                {"commandBufferCount": 0, "pCommandBuffers": []},
            ]),
            "not a trace block",  # outside the requested window
        )
        baseline, sand = json.loads(self.run_cli("--json"))["runs"]
        self.assertEqual((baseline["dispatches"], baseline["barriers"]), (0, 0))
        self.assertIsNone(sand["dispatches"])

    def test_bad_array_and_unknown_dispatch_cannot_report_zero(self):
        self.runs[0]["trace"]["submit_blocks"] = [10, 10]
        for cmd, queue, expected in (
            ("vkCmdDispatch", call(10, "vkQueueSubmit", "VK_SUCCESS", submitCount=1, pSubmits=None),
             "pSubmits must contain 1 entries"),
            ("vkCmdDispatchGraphAMDX", submit(10, [1]), "unsupported Vulkan dispatch"),
            ("vkCmdDispatch", submit(10, [0]), "commandBuffer must be an integer >= 1"),
        ):
            with self.subTest(expected=expected):
                self.trace(call(1, "vkBeginCommandBuffer", "VK_SUCCESS", commandBuffer=1),
                           call(2, cmd, commandBuffer=1),
                           call(3, "vkEndCommandBuffer", "VK_SUCCESS", commandBuffer=1), queue)
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                    self.run_cli("--json")
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(expected, stderr.getvalue())

    def test_nonfinite_derived_rates_name_the_field(self):
        self.runs = self.runs[:2]
        self.runs[0].pop("trace")
        self.runs[0].pop("bandwidth")
        for run in self.runs:
            run["decode_seconds"] = 5e-324
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            self.run_cli("--json")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("decode_tok_s must be finite", stderr.getvalue())

    def test_overflowing_derived_rate_names_the_field(self):
        self.runs = self.runs[:2]
        self.runs[0].pop("trace")
        self.runs[0].pop("bandwidth")
        self.runs[0]["decode_tokens"] = 10**1000
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            self.run_cli("--json")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("decode_tok_s must be finite", stderr.getvalue())

    def test_nonfinite_speedup_names_the_field(self):
        self.runs = [
            {"engine": "baseline", "decode_tokens": 1, "decode_seconds": 1e305},
            {"engine": "candidate", "decode_tokens": 1, "decode_seconds": 1e-308},
        ]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            self.run_cli("--json")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("speedup_vs_baseline must be finite", stderr.getvalue())
    def test_out_uses_a_new_file_and_mode_rejects_receipt_paths(self):
        self.runs[0].pop("trace")
        output = self.root / "report.json"
        self.assertEqual(self.run_cli("--json", "--out", str(output)), output.read_text(encoding="utf-8"))
        for args, expected in (
            (("--json", "--out", str(self.manifest)), "File exists"),
            (("receipt.json",), "other X-ray options"),
            (("--audit-baseline", "receipt.json"), "other X-ray options"),
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                self.run_cli(*args)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn(expected, stderr.getvalue())

    def test_invalid_denominators_and_duplicate_engine_labels(self):
        self.runs[0].pop("trace")
        for row, key, bad in ((0, "decode_tokens", True), (0, "decode_tokens", 0),
                              (0, "decode_seconds", float("inf")), (0, "decode_seconds", 0),
                              (0, "trace", {"file": "decode.jsonl", "submit_blocks": [10, 15, 20]}),
                              (1, "engine", " "), (1, "engine", "omarchy-mlx")):
            with self.subTest(key=key):
                old = self.runs[row].get(key)
                self.runs[row][key] = bad
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    self.run_cli("--json")
                self.assertEqual(caught.exception.code, 2)
                self.runs[row][key] = old
        self.runs = self.runs[:1]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.run_cli("--json")
        self.assertIn("at least one comparison", stderr.getvalue())
        self.runs.append({"engine": "SandRunes", "decode_tokens": 1, "decode_seconds": 1})
        self.runs[0]["trace"] = {"file": "decode.jsonl", "submit_blocks": "12"}
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.run_cli("--json")
        self.assertIn("trace.submit_blocks must be [first, last]", stderr.getvalue())

    def test_compares_32k_prefill_separately_from_decode(self):
        baseline, sand, fold = self.runs
        baseline["trace"]["submit_blocks"] = [15, 15]
        baseline["prefill"] = {
            "tokens": 32768, "seconds": 8, "gpu_busy_seconds": 5,
            "trace": {"file": "decode.jsonl", "submit_blocks": [10, 10]},
            "bandwidth": {"dram_bytes": 400_000_000_000, "peak_gbps": 200},
        }
        sand["prefill"] = {"tokens": 32768, "seconds": 4, "gpu_busy_seconds": 3}
        fold["prefill"] = {"tokens": 32768, "seconds": 10, "gpu_busy_seconds": 8}
        self.trace(
            call(0, "vkBeginCommandBuffer", "VK_SUCCESS", commandBuffer=1),
            call(1, "vkCmdDispatch", commandBuffer=1),
            call(2, "vkCmdPipelineBarrier2", commandBuffer=1),
            call(3, "vkEndCommandBuffer", "VK_SUCCESS", commandBuffer=1),
            submit(10, [1, 1]),
            submit(15, [1]),
        )
        baseline, sand, fold = json.loads(self.run_cli("--json"))["runs"]
        self.assertEqual(baseline["dispatches"], 1)
        prefill = baseline["prefill"]
        self.assertEqual(prefill["tokens"], 32768)
        self.assertEqual(prefill["tok_s"], 4096)
        self.assertEqual(prefill["dispatches_per_token"], 2 / 32768)
        self.assertEqual(prefill["barriers_per_token"], 2 / 32768)
        self.assertEqual(prefill["bandwidth_efficiency_pct"], 25)
        self.assertEqual(prefill["gpu_busy_pct"], 62.5)
        self.assertEqual(sand["prefill"]["speedup_vs_baseline"], 2)
        self.assertEqual(sand["prefill"]["gpu_busy_gap_ms_vs_baseline"], -2000)
        self.assertEqual(sand["prefill"]["remaining_gap_ms_vs_baseline"], -2000)
        self.assertEqual(fold["prefill"]["gpu_busy_gap_ms_vs_baseline"], 3000)
        self.assertEqual(fold["prefill"]["remaining_gap_ms_vs_baseline"], -1000)
        self.assertIn("Vulkan 32K prefill", self.run_cli())

    def test_partial_prefill_evidence_cannot_change_baseline(self):
        self.runs[0].pop("trace")
        self.assertNotIn("prefill", json.loads(self.run_cli("--json"))["runs"][0])
        self.assertNotIn("Vulkan 32K prefill", self.run_cli())
        self.runs[1]["prefill"] = {"tokens": 32768, "seconds": 4, "gpu_busy_seconds": 0}
        self.runs[2]["prefill"] = {"tokens": 32768, "seconds": 5}
        baseline, sand, fold = json.loads(self.run_cli("--json"))["runs"]
        self.assertIsNone(baseline["prefill"])
        self.assertIsNone(sand["prefill"]["speedup_vs_baseline"])
        self.assertEqual(sand["prefill"]["gpu_busy_pct"], 0)
        self.assertIsNone(sand["prefill"]["gpu_busy_gap_ms_vs_baseline"])
        self.assertIsNone(fold["prefill"]["gpu_busy_pct"])
        self.assertIn("omarchy-mlx | not captured", self.run_cli().split("Vulkan 32K prefill")[1])

        self.runs[0]["prefill"] = {"tokens": 32768, "seconds": 4}
        sand = json.loads(self.run_cli("--json"))["runs"][1]["prefill"]
        self.assertEqual(sand["speedup_vs_baseline"], 1)
        self.assertIsNone(sand["remaining_gap_ms_vs_baseline"])
        self.runs[0]["prefill"]["gpu_busy_seconds"] = 4
        baseline, sand, fold = json.loads(self.run_cli("--json"))["runs"]
        self.assertEqual(baseline["prefill"]["gpu_busy_pct"], 100)
        self.assertEqual(sand["prefill"]["remaining_gap_ms_vs_baseline"], 4000)
        self.assertIsNone(fold["prefill"]["remaining_gap_ms_vs_baseline"])

    def test_rejects_invalid_prefill_receipts(self):
        self.runs[0].pop("trace")
        for override, expected in (
            ({"tokens": 32000}, "32768"),
            ({"tokens": 32768.0}, "prefill.tokens"),
            ({"seconds": 0}, "prefill.seconds"),
            ({"gpu_busy_seconds": 4.01}, "prefill.gpu_busy_seconds"),
            ({"gpu_busy_seconds": -1}, "prefill.gpu_busy_seconds"),
            ({"gpu_busy_seconds": True}, "prefill.gpu_busy_seconds"),
            ({"gpu_busy_seconds": float("nan")}, "prefill.gpu_busy_seconds"),
        ):
            with self.subTest(override=override):
                self.runs[0]["prefill"] = {"tokens": 32768, "seconds": 4, **override}
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                    self.run_cli("--json")
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("omarchy-mlx: prefill", stderr.getvalue())
                self.assertIn(expected, stderr.getvalue())
        self.runs[0]["prefill"] = {"tokens": 32768, "seconds": 4, "trace": {}}
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.run_cli("--json")
        self.assertIn("omarchy-mlx: prefill: trace.file", stderr.getvalue())
