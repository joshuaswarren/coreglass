import io
import json
import sys
import tempfile
import unittest
import unittest.mock as mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import eval as evaluator, remote, roofline, streaming
from coreglass.__main__ import main


def roofline_receipt(floor_ms, measured_ms=None):
    out = {"schema": "coreglass/roofline/v1", "prov": "modeled", "profile": {"name": "gb10"},
           "floor_ms": floor_ms}
    if measured_ms is not None:
        out["measured_ms"] = measured_ms
    return out


class StreamingBuckets(unittest.TestCase):
    def test_two_minute_split_and_boundaries(self):
        # Six tokens one second apart from t=100, then two more just past the minute edge.
        stamps = [100.0 + i for i in range(6)] + [160.0, 160.5]
        rows = streaming.buckets(stamps)
        self.assertEqual([r["tokens"] for r in rows], [6, 2])
        self.assertEqual(rows[0]["start_unix"], 100.0)
        self.assertEqual(rows[0]["end_unix"], 160.0)  # a stamp exactly at the edge starts the next bucket
        self.assertEqual(rows[1]["start_unix"], 160.0)
        self.assertAlmostEqual(rows[0]["span_s"], 5.0)
        self.assertAlmostEqual(rows[1]["span_s"], 0.5)

    def test_leading_gap_with_t0_lists_empty_buckets(self):
        rows = streaming.buckets([190.0, 190.5], bucket_s=60.0, t0=60.0)
        self.assertEqual([r["tokens"] for r in rows], [0, 0, 2])
        self.assertEqual([r["bucket"] for r in rows], [0, 1, 2])

    def test_empty_and_invalid(self):
        self.assertEqual(streaming.buckets([]), [])
        with self.assertRaises(ValueError):
            streaming.buckets([1.0], bucket_s=0)
        with self.assertRaises(ValueError):
            streaming.buckets([float("nan")])


class StreamingRtf(unittest.TestCase):
    def test_out_of_order_stamps_use_the_same_whole_stream_and_bucket_order(self):
        stamps = (10.5, 7.5, 10.0, 7.0)
        out = streaming.rtf_summary(stamps, 6, bucket_s=3, t0=4)
        self.assertEqual(out["rtf_overall"], 7.0)
        self.assertEqual([(r["tokens"], r["rtf"]) for r in out["bucket_rows"]],
                         [(0, None), (2, 3.0), (2, 3.0)])

    def test_rtf_is_gap_times_rate(self):
        # One token every 0.5 s at a real-time rate of 10 tok/s: rtf = 0.5 * 10 = 5.
        out = streaming.rtf_summary([10.0 + 0.5 * i for i in range(6)], 10.0)
        self.assertEqual(out["tokens"], 6)
        self.assertEqual(out["buckets"], 1)
        self.assertEqual(out["rtf_overall"], 5.0)
        self.assertEqual(out["rtf_p50"], 5.0)
        self.assertEqual(out["rtf_p95"], 5.0)
        self.assertEqual(out["scored_buckets"], 1)

    def test_stall_between_buckets_shows_in_overall_not_in_buckets(self):
        stamps = [0.0, 0.1, 0.2] + [120.0, 120.1, 120.2]  # a ~119.8 s idle gap
        out = streaming.rtf_summary(stamps, 10.0)
        self.assertEqual(out["buckets"], 3)  # the idle minute [60, 120) gets its own empty row
        self.assertEqual(out["empty_buckets"], 1)
        self.assertEqual(out["scored_buckets"], 2)
        self.assertEqual(max(r["rtf"] for r in out["bucket_rows"] if r["rtf"] is not None), 1.0)
        self.assertGreater(out["rtf_overall"], 100.0)  # the gap drags the whole stream behind real time

    def test_single_token_bucket_scores_nothing(self):
        out = streaming.rtf_summary([5.0, 5.1, 200.0], 10.0)
        self.assertEqual(out["bucket_rows"][1]["rtf"], None)
        self.assertEqual(out["scored_buckets"], 1)
        self.assertEqual(out["rtf_p50"], out["bucket_rows"][0]["rtf"])

    def test_percentiles_follow_the_nearest_rank_xray_convention(self):
        # Four scored buckets: rtfs 1..4 -> p50 is the third (int(4*0.5)), p95 the fourth.
        stamps = []
        start = 0.0
        for gap in (0.1, 0.2, 0.3, 0.4):  # rtf = gap * 10 = 1, 2, 3, 4, one bucket each
            for i in range(3):
                stamps.append(start + gap * i)
            start += 60.0
        out = streaming.rtf_summary(stamps, 10.0)
        self.assertEqual(out["scored_buckets"], 4)
        self.assertEqual(out["rtf_p50"], 3.0)
        self.assertEqual(out["rtf_p95"], 4.0)

    def test_rate_and_stamps_validated(self):
        with self.assertRaises(ValueError):
            streaming.rtf_summary([1.0, 2.0], 0)
        with self.assertRaises(ValueError):
            streaming.rtf_summary([1.0, float("inf")], 10.0)

    def test_fewer_than_two_tokens_has_no_rtf(self):
        out = streaming.rtf_summary([1.0], 10.0)
        self.assertEqual(out["rtf_overall"], None)
        self.assertEqual(out["rtf_p50"], None)
        self.assertEqual(out["span_s"], 0.0)


class StreamingVramDrift(unittest.TestCase):
    def test_counters_against_baseline(self):
        drift = streaming.vram_drift([[0.0, 4.0], [10.0, 5.5], [20.0, 3.0], [30.0, 4.5]])
        self.assertEqual(drift["samples"], 4)
        self.assertEqual(drift["baseline_gb"], 4.0)
        self.assertEqual(drift["peak_gb"], 5.5)
        self.assertEqual(drift["trough_gb"], 3.0)
        self.assertEqual(drift["drift_max_up_gb"], 1.5)
        self.assertEqual(drift["drift_max_down_gb"], -1.0)
        self.assertEqual(drift["drift_end_gb"], 0.5)
        self.assertEqual(drift["window_s"], 30.0)

    def test_unsorted_input_is_sorted(self):
        drift = streaming.vram_drift([[30.0, 4.5], [0.0, 4.0], [10.0, 5.5]])
        self.assertEqual(drift["window_s"], 30.0)
        self.assertEqual(drift["baseline_gb"], 4.0)

    def test_needs_two_samples(self):
        self.assertEqual(streaming.vram_drift([]), None)
        self.assertEqual(streaming.vram_drift([[0.0, 4.0]]), None)

    def test_non_numeric_raises(self):
        with self.assertRaises(ValueError):
            streaming.vram_drift([[0.0, "4 GB"], [1.0, 4.1]])

    def test_a_sample_that_is_not_a_pair_is_a_reason(self):
        # A flat series (a list of numbers) and a scalar both used to raise TypeError, which
        # `eval --stream` does not catch: the receipt ended in a traceback, not an answer.
        for samples in ([4.0, 4.2], 4.0, [[1.0, 4.0, 4.2]], "xy", {"a": 1}):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                streaming.vram_drift(samples)


class StreamingLimits(unittest.TestCase):
    """A step receipt is a file anyone can write, so a series that is not a list, or one whose
    stamps ask for more buckets than the cap, is refused with a reason."""

    def test_a_series_that_is_not_a_list_is_a_reason(self):
        for stamps in (1.0, "abc", {"a": 1}, None):
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                streaming.buckets(stamps)
            with self.subTest(stamps=stamps, summary=True), self.assertRaises(ValueError):
                streaming.rtf_summary(stamps, 10.0)

    def test_a_span_that_asks_for_too_many_buckets_is_refused(self):
        for stamps, bucket_s, t0 in (([0.0, 1e308], streaming.BUCKET_S, None),
                                     ([0.0, 1e9], 1.0, None),
                                     ([1e9], streaming.BUCKET_S, 0.0)):
            with self.subTest(stamps=stamps, bucket_s=bucket_s, t0=t0), self.assertRaises(ValueError) as ctx:
                streaming.buckets(stamps, bucket_s, t0)
            self.assertIn("buckets", str(ctx.exception))

    def test_a_span_inside_the_cap_still_buckets(self):
        rows = streaming.buckets([0.0, streaming.MAX_BUCKETS * streaming.BUCKET_S - 1.0])
        self.assertEqual(len(rows), streaming.MAX_BUCKETS)
        self.assertEqual(rows[-1]["tokens"], 1)


class EvalScoring(unittest.TestCase):
    def test_roofline_distance_is_y_minus_y_star(self):
        rows, skipped = evaluator.distance_rows(roofline_receipt(10.0, 25.0), "r.json")
        self.assertEqual(skipped, [])
        self.assertEqual(rows[0]["sense"], "cost")
        self.assertEqual(rows[0]["distance"], 15.0)
        self.assertEqual(rows[0]["climb"], 0.4)

    def test_roofline_uses_saved_inputs_for_every_vendor_not_a_stale_floor(self):
        for key in roofline.profiles():
            with self.subTest(profile=key):
                profile = roofline.load_profile(key)
                # One second of FLOPs, half a second of traffic, 2 seconds measured.
                report = {**roofline_receipt(10.0, 2000.0), "profile": profile,
                          "flops": profile["F"], "bytes": profile["BW"] / 2}
                rows, skipped = evaluator.distance_rows(report, "r.json")
                self.assertEqual(skipped, [])
                self.assertEqual((rows[0]["y_star"], rows[0]["distance"], rows[0]["climb"]),
                                 (1000, 1000, 0.5))

    def test_bad_roofline_inputs_do_not_fall_back_to_a_saved_floor(self):
        profile = {"name": "calibration", "F": 2e12, "BW": "unknown"}
        report = {**roofline_receipt(10.0, 25.0), "profile": profile, "flops": 4e9, "bytes": 1e8}
        rows, skipped = evaluator.distance_rows(report, "r.json")
        self.assertEqual(rows, [])
        self.assertIn("BW (bytes/s)", skipped[0])

    def test_roofline_without_measured_skips(self):
        rows, skipped = evaluator.distance_rows(roofline_receipt(10.0), "r.json")
        self.assertEqual(rows, [])
        self.assertIn("no y to score", skipped[0])

    def test_xray_headroom_rows_are_shares(self):
        report = {"schema": "coreglass/xray-report/v2", "headroom": [
            {"label": "GPU busy", "value": 95.0, "ceiling": 100.0, "unit": "%", "prov": "measured"},
            {"label": "idle", "value": 0, "ceiling": 100.0, "unit": "%", "prov": "measured"}]}
        rows, skipped = evaluator.distance_rows(report, "x.json")
        self.assertEqual(len(rows), 1)  # a zero share has no y worth scoring
        self.assertEqual(rows[0]["sense"], "share")
        self.assertEqual(rows[0]["distance"], -5.0)
        self.assertEqual(rows[0]["climb"], 0.95)
        self.assertEqual(skipped, [])

    def test_malformed_receipts_are_named_not_raised(self):
        roof = dict(roofline_receipt(10.0, 25.0), profile="gpu")
        rows, skipped = evaluator.distance_rows(roof, "r.json")
        self.assertEqual((rows[0]["label"], skipped), ("r.json", []))
        for headroom in (None, "x", {}):
            with self.subTest(headroom=headroom):
                rows, skipped = evaluator.distance_rows(
                    {"schema": "coreglass/xray-report/v2", "headroom": headroom}, "x.json")
                self.assertEqual((rows, len(skipped)), ([], 1))
        rows, skipped = evaluator.distance_rows({"schema": "coreglass/xray-report/v2", "headroom": [
            "junk", {"label": "no value", "value": None, "ceiling": 5},
            {"label": "no ceiling", "value": 5, "ceiling": 0},
            {"label": "good", "value": 5, "ceiling": 10}]}, "x.json")
        self.assertEqual([r["label"] for r in rows], ["good"])
        self.assertEqual(len(skipped), 3)
        self.assertIn("no value", skipped[1])

    def test_unknown_schema_skips(self):
        rows, skipped = evaluator.distance_rows({"schema": "other/v1"}, "x.json")
        self.assertEqual(rows, [])
        self.assertIn("not scoreable", skipped[0])

    def test_nanoclimb_is_mean_climb_and_clamps(self):
        rows = [{"climb": 0.4}, {"climb": 0.95}]
        self.assertEqual(evaluator.nanoclimb(rows), 67.5)
        self.assertEqual(evaluator.nanoclimb([]), None)
        over, _ = evaluator.distance_rows(roofline_receipt(10.0, 5.0), "r.json")  # faster than the floor
        self.assertEqual(over[0]["climb"], 1.0)
        self.assertEqual(evaluator.nanoclimb(over), 100.0)

    def test_score_receipts_routes_by_schema_and_reports_damage(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "roof.json"
            good.write_text(json.dumps(roofline_receipt(10.0, 25.0)))
            bad = Path(d) / "bad.json"
            bad.write_text("{not json")
            out = evaluator.score_receipts([good, bad])
        self.assertEqual(out["schema"], "coreglass/eval/v1")
        self.assertEqual(out["nanoclimb"]["rows"], 1)
        self.assertEqual(out["sources"], [str(good)])
        self.assertIn("JSONDecodeError", out["skipped"][0])


class EvalHostIsolation(unittest.TestCase):
    HOST = {"name": "gpu-host", "ssh": "gpu-alias", "gpu_lock": "/tmp/gpu.lock",
            "llm_model": "/models/m", "mlx_python": "python3"}

    def eval_under_gates(self, blockers, ssh_result=None):
        steps = [("LLM", remote.LLMSTEP.read_text(), True)]
        fails = {"resolve": lambda name: dict(self.HOST),
                 "preflight": lambda host: {"reachable": True, "load1": 0.1},
                 "blockers": lambda pf, host, in_turn=False: blockers,
                 "cautions": lambda pf, host: [],
                 "in_gpu_turn": lambda target: False,
                 "probe_steps": lambda host, meta, secs: steps,
                 "ssh": lambda host, cmd, stdin="", timeout=120, text=True: ssh_result}
        logs = []
        with mock.patch.multiple(remote, **fails):
            runs, rows, skipped, host = evaluator.host_eval(
                "gpu-host", realtime_tok_s=10.0, log=logs.append)
        return runs, rows, skipped, host, logs

    def test_refuses_on_blockers_like_run(self):
        steps = [("LLM", remote.LLMSTEP.read_text(), True)]
        with mock.patch.multiple(remote, preflight=lambda host: {"reachable": True},
                                 blockers=lambda pf, host, in_turn=False: ["GPU lock held"],
                                 cautions=lambda pf, host: [], in_gpu_turn=lambda t: False,
                                 probe_steps=lambda host, meta, secs: steps):
            with self.assertRaises(SystemExit) as ctx:
                evaluator.host_eval("gpu-host")
        self.assertIn("refusing to eval", str(ctx.exception))
        self.assertIn("GPU lock held", str(ctx.exception))

    def test_no_llm_probe_configured(self):
        with mock.patch.multiple(remote, preflight=lambda host: {"reachable": True},
                                 blockers=lambda pf, host, in_turn=False: [],
                                 cautions=lambda pf, host: [], in_gpu_turn=lambda t: False,
                                 probe_steps=lambda host, meta, secs: []):
            with self.assertRaises(SystemExit) as ctx:
                evaluator.host_eval("gpu-host")
        self.assertIn("no LLM probe configured", str(ctx.exception))

    def test_gpu_step_without_lock_refuses(self):
        host = {"name": "h", "ssh": "h", "llm_model": "/m"}  # no gpu_lock, step is gpu=True
        with mock.patch.multiple(remote, preflight=lambda h: {"reachable": True},
                                 blockers=lambda pf, h, in_turn=False: [],
                                 cautions=lambda pf, h: [], in_gpu_turn=lambda t: False,
                                 probe_steps=lambda h, meta, secs: [("LLM", remote.LLMSTEP.read_text(), True)]):
            with self.assertRaises(SystemExit) as ctx:
                evaluator.host_eval("h")
        self.assertIn("needs gpu_lock", str(ctx.exception))

    def test_scores_one_isolated_run(self):
        stamps = [100.0 + 0.5 * i for i in range(6)]
        mem = [[100.0, 4.0], [102.5, 4.5]]
        line = json.dumps({"coreglass_result": {"decode_tok_s": 2.0}, "token_unix": stamps, "mem_gb": mem})
        res = mock.Mock(returncode=0, stdout=f"warmup noise\n{line}\n", stderr="")
        runs, rows, skipped, host, logs = self.eval_under_gates([], res)
        self.assertEqual(host, "gpu-host")
        self.assertEqual(runs[0]["label"], "LLM")
        self.assertEqual(runs[0]["result"]["decode_tok_s"], 2.0)
        self.assertEqual(rows[0]["rtf"]["rtf_overall"], 5.0)
        self.assertEqual(rows[0]["vram_drift"]["drift_max_up_gb"], 0.5)
        self.assertEqual(skipped, [])
        self.assertTrue(any(l.startswith("LLM") for l in logs))

    def test_failed_probe_raises_with_tail(self):
        res = mock.Mock(returncode=4, stdout="", stderr="server streamed 0 chunks")
        with self.assertRaises(SystemExit) as ctx:
            self.eval_under_gates([], res)
        self.assertIn("failed rc=4", str(ctx.exception))
        self.assertIn("server streamed 0 chunks", str(ctx.exception))

    def test_llm_steps_keeps_only_llm_scripts(self):
        host = {**self.HOST, "ane_cmd": "spin"}
        fake = [("P spin", "echo spin", False), ("GPU matmul", "echo matmul", True),
                ("LLM", remote.LLMSTEP.read_text(), True),
                ("endpoint", remote.SERVESTEP.read_text(), True), ("ANE", "echo ane", True)]
        with mock.patch.object(remote, "probe_steps", lambda h, meta, secs: fake):
            steps = evaluator.llm_steps(host)
        self.assertEqual([s[0] for s in steps], ["LLM", "endpoint"])


class EvalReceiptAndSummary(unittest.TestCase):
    def test_receipt_flags_an_empty_score_and_merges_stream(self):
        scored = evaluator.score_receipts([])
        runs, rows, skipped, host = [], [], [], "h"
        out = evaluator.eval_receipt(scored, (runs, rows, skipped, host))
        self.assertEqual(out["host"], "h")
        self.assertIn("no scoreable rows", out["flags"][0])
    def test_receipt_carries_context_integrity_fields_from_runs(self):
        scored = evaluator.score_receipts([])
        runs = [
            {"label": "LLM", "result": {"context_limit": 131072, "compaction_enabled": False,
                                        "remaining_tokens_injected": 0, "ooc_before_submit": False}},
            {"label": "endpoint", "result": {"context_limit": 131072, "compaction_enabled": False,
                                             "remaining_tokens_injected": 0, "ooc_before_submit": False}},
        ]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        block = out["context_integrity"]
        self.assertEqual(block["context_limit"], 131072)
        self.assertFalse(block["compaction_enabled"])
        self.assertEqual(block["remaining_tokens_injected"], 0)
        self.assertEqual(block["ooc_before_submit_rate"], 0.0)
        self.assertTrue(block["ok"])

    def test_receipt_flags_context_integrity_failure(self):
        scored = evaluator.score_receipts([])
        runs = [{"label": "LLM", "result": {"context_limit": 131072, "compaction_enabled": True,
                                            "remaining_tokens_injected": 0, "ooc_before_submit": True}}]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        block = out["context_integrity"]
        self.assertFalse(block["ok"])
        self.assertEqual(block["ooc_before_submit_rate"], 1.0)
        self.assertTrue(any("compaction" in f for f in out["flags"]))

    def test_receipt_without_context_fields_has_no_block(self):
        scored = evaluator.score_receipts([])
        runs = [{"label": "LLM", "result": {"decode_tok_s": 12.0}}]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        self.assertNotIn("context_integrity", out)
    def test_receipt_null_context_fields_stay_unknown_and_do_not_raise(self):
        scored = evaluator.score_receipts([])
        runs = [{"label": "LLM", "result": {"context_limit": None, "compaction_enabled": None,
                                            "remaining_tokens_injected": None,
                                            "ooc_before_submit": None}}]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        block = out["context_integrity"]
        self.assertIsNone(block["context_limit"])
        self.assertIsNone(block["compaction_enabled"])
        self.assertIsNone(block["remaining_tokens_injected"])
        self.assertIsNone(block["ooc_before_submit_rate"])
        self.assertTrue(block["ok"])

    def test_sparse_null_repro_does_not_raise_and_never_invents_clean(self):
        # wBM: the sparse-null repro raised IndexError; a limit-only run invented False/0.
        scored = evaluator.score_receipts([])
        runs = [{"label": "a", "result": {"remaining_tokens_injected": None}},
                {"label": "b", "result": {"context_limit": 4096}}]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        block = out["context_integrity"]
        self.assertEqual(block["context_limit"], 4096)
        self.assertIsNone(block["compaction_enabled"])
        self.assertIsNone(block["remaining_tokens_injected"])
        self.assertIsNone(block["ooc_before_submit_rate"])

    def test_null_or_negative_observations_cannot_mask_known_values(self):
        scored = evaluator.score_receipts([])
        runs = [{"label": "a", "result": {"context_limit": 131072, "compaction_enabled": True,
                                          "remaining_tokens_injected": 512}},
                {"label": "b", "result": {"compaction_enabled": None,
                                          "remaining_tokens_injected": -1,
                                          "context_limit": -5}}]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        block = out["context_integrity"]
        self.assertTrue(block["compaction_enabled"])          # the known True is not masked
        self.assertEqual(block["remaining_tokens_injected"], 512)  # -1 skipped, known kept
        self.assertEqual(block["context_limit"], 131072)
        self.assertFalse(block["ok"])
        self.assertTrue(any("compaction" in r for r in block["reasons"]))
        self.assertTrue(any("remaining_tokens_injected" in r for r in block["reasons"]))

    def test_conflicting_known_context_limits_flag_in_both_orders(self):
        # wA's finding: first-valid-wins made the result depend on run order.
        scored = evaluator.score_receipts([])
        for order in ([8192, 131072], [131072, 8192]):
            runs = [{"label": f"r{i}", "result": {"context_limit": v, "compaction_enabled": False,
                                                  "remaining_tokens_injected": 0,
                                                  "ooc_before_submit": False}}
                    for i, v in enumerate(order)]
            out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
            block = out["context_integrity"]
            self.assertIsNone(block["context_limit"], order)
            self.assertFalse(block["ok"], order)
            self.assertTrue(any("context_limit conflicts" in r for r in block["reasons"]), order)
            self.assertTrue(any("context_limit conflicts" in f for f in out["flags"]), order)

    def test_agreeing_known_context_limits_stay_clean(self):
        scored = evaluator.score_receipts([])
        runs = [{"label": "a", "result": {"context_limit": 131072, "compaction_enabled": False,
                                          "remaining_tokens_injected": 0, "ooc_before_submit": False}},
                {"label": "b", "result": {"context_limit": 131072}}]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        self.assertEqual(out["context_integrity"]["context_limit"], 131072)
        self.assertTrue(out["context_integrity"]["ok"])

    def test_receipt_gates_the_exact_ooc_rate_before_rounding(self):
        scored = evaluator.score_receipts([])
        runs = [{"label": "LLM", "result": {"context_limit": 131072, "compaction_enabled": False,
                                            "remaining_tokens_injected": 0,
                                            "ooc_before_submit": i == 0}}
                for i in range(20001)]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        block = out["context_integrity"]
        self.assertAlmostEqual(block["ooc_before_submit_rate"], 1 / 20001)
        self.assertFalse(block["ok"])
        self.assertTrue(any("out-of-context" in reason for reason in block["reasons"]))
        self.assertTrue(any("out-of-context" in flag for flag in out["flags"]))

    def output_cap(self, results):
        scored = evaluator.score_receipts([])
        runs = [{"label": f"run{i}", "result": r} for i, r in enumerate(results)]
        return evaluator.eval_receipt(scored, (runs, [], [], "h"))

    def test_at_cap_rate_and_stop_at_success_cost(self):
        block = self.output_cap([
            {"finish_reason": "length", "gen_tokens": 256, "max_tokens": 256},
            {"finish_reason": "stop", "prompt_tokens": 18, "gen_tokens": 120},
            {"finish_reason": "stop", "prompt_tokens": 18, "gen_tokens": 60},
            {"finish_reason": "stop", "gen_tokens": 90},
        ])["output_cap"]
        self.assertEqual((block["runs"], block["decided"], block["at_cap"]), (4, 4, 1))
        self.assertAlmostEqual(block["at_cap_rate"], .25)
        self.assertEqual(block["stop_runs"], 3)
        # the no-prompt_tokens run stays out of the mean — unknown is not zero
        self.assertAlmostEqual(block["stop_success_tokens_mean"], (138 + 78) / 2)

    def test_a_max_tokens_request_without_observed_generation_stays_undecided(self):
        block = self.output_cap([
            {"max_tokens": 256},                          # nothing observed: unknown
            {"max_tokens": 256, "gen_tokens": 256},
        ])["output_cap"]
        self.assertEqual((block["decided"], block["at_cap"], block["stop_runs"]), (1, 1, 0))

    def test_a_stop_run_without_prompt_tokens_stays_out_of_the_cost_mean(self):
        block = self.output_cap([
            {"finish_reason": "stop", "gen_tokens": 10},
            {"finish_reason": "stop", "prompt_tokens": 450, "gen_tokens": 60},
        ])["output_cap"]
        self.assertEqual(block["stop_runs"], 2)
        self.assertEqual(block["stop_cost_runs"], 1)
        self.assertAlmostEqual(block["stop_success_tokens_mean"], 510)

    def test_unmeasured_stop_cost_is_not_a_measured_zero(self):
        runs = [{"finish_reason": "stop", "gen_tokens": 5}]
        unknown = self.output_cap(runs)
        self.assertEqual(unknown["output_cap"]["stop_cost_runs"], 0)
        self.assertIn("cost not measured (0 of 1 stop runs measured)", "\n".join(evaluator.summary_lines(unknown)))
        out = self.output_cap([*runs, {"finish_reason": "stop", "prompt_tokens": 0, "gen_tokens": 0}])
        block = out["output_cap"]
        self.assertEqual(block["stop_cost_runs"], 1)
        self.assertEqual(block["stop_success_tokens_mean"], 0)

    def test_a_cap_decided_from_max_tokens_when_the_step_records_no_finish_reason(self):
        block = self.output_cap([
            {"max_tokens": 256, "gen_tokens": 256},   # a server that honoured the cap cut there
            {"max_tokens": 256, "gen_tokens": 24},    # an EOS stop before the cap
        ])["output_cap"]
        self.assertEqual((block["decided"], block["at_cap"], block["stop_runs"]), (2, 1, 1))
        self.assertAlmostEqual(block["at_cap_rate"], .5)

    def test_unknown_finish_stays_out_of_the_rate(self):
        block = self.output_cap([{"gen_tokens": 5}, {}])["output_cap"]
        self.assertEqual((block["runs"], block["decided"], block["at_cap"]), (2, 0, 0))
        self.assertIsNone(block["at_cap_rate"])
        self.assertIsNone(block["stop_success_tokens_mean"])
        out = self.output_cap([{"gen_tokens": 5}])
        self.assertNotIn("every scored run hit", "\n".join(out.get("flags") or []))
        self.assertTrue(any("not measured" in line for line in evaluator.summary_lines(out)))

    def test_every_decided_run_at_the_cap_flags_the_probe(self):
        out = self.output_cap([{"finish_reason": "length", "gen_tokens": 8, "max_tokens": 8},
                               {"max_tokens": 8, "gen_tokens": 8}])
        self.assertTrue(any("every scored run hit the output token cap (2 of 2)" in f
                            for f in out["flags"]))

    def test_a_partial_cap_rate_is_no_flag(self):
        out = self.output_cap([{"finish_reason": "length", "gen_tokens": 8, "max_tokens": 8},
                               {"finish_reason": "stop", "gen_tokens": 8}])
        self.assertFalse(any("output token cap" in f for f in out["flags"]))

    def test_summary_mentions_output_cap(self):
        out = self.output_cap([{"finish_reason": "length", "gen_tokens": 256, "max_tokens": 256},
                               {"finish_reason": "stop", "prompt_tokens": 18, "gen_tokens": 120}])
        text = "\n".join(evaluator.summary_lines(out))
        self.assertIn("output cap: at-cap 1 of 2 (50.0%)", text)
        self.assertIn("stop-at-success cost 138 tok mean (1 of 1 stop runs measured)", text)

    def test_summary_mentions_context_integrity(self):
        scored = evaluator.score_receipts([])
        runs = [{"label": "LLM", "result": {"context_limit": 131072, "compaction_enabled": False,
                                            "remaining_tokens_injected": 0, "ooc_before_submit": False}}]
        out = evaluator.eval_receipt(scored, (runs, [], [], "h"))
        self.assertTrue(any("context" in line for line in evaluator.summary_lines(out)))

    def test_summary_lines_cover_every_section(self):
        scored = evaluator.score_receipts([])
        scored["nanoclimb"]["score"], scored["roofline_distance"] = 61.67, [
            {"label": "GB10 matvec", "sense": "cost", "y": 25.0, "y_star": 10.0, "distance": 15.0,
             "unit": "ms", "climb": 0.4, "prov": "modeled", "src": "r.json"}]
        scored["skipped"] = ["bad.json: JSONDecodeError"]
        scored["streaming"] = {"runs": [{"label": "LLM", "rtf": {"tokens": 6, "buckets": 1,
                                                                 "rtf_p50": 5.0, "rtf_p95": 5.0,
                                                                 "rtf_overall": 5.0},
                                          "vram_drift": {"drift_max_up_gb": 0.5, "drift_end_gb": 0.5,
                                                         "samples": 2}}]}
        text = "\n".join(evaluator.summary_lines(scored))
        self.assertIn("nanoclimb 61.67 (1 scored row)", text)
        self.assertIn("worst |y - y*| 15 ms", text)
        self.assertIn("rtf p50 5.0", text)
        self.assertIn("vram drift up +0.5 GB", text)
        self.assertIn("skipped: bad.json", text)


class EvalCli(unittest.TestCase):
    def eval_main(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            main(["eval", *argv])  # commands return None on success and raise SystemExit on failure
        return out.getvalue()

    def test_json_offline_score_and_stream(self):
        with tempfile.TemporaryDirectory() as d:
            receipt = Path(d) / "roof.json"
            receipt.write_text(json.dumps(roofline_receipt(10.0, 25.0)))
            step = Path(d) / "step.json"
            step.write_text(json.dumps({"coreglass_result": {}, "token_unix": [1.0 + 0.5 * i for i in range(4)],
                                        "mem_gb": [[1.0, 4.0], [2.0, 4.25]]}))
            text = self.eval_main(str(receipt), "--stream", str(step), "--json")
            out = json.loads(text)
            self.assertEqual(out["nanoclimb"]["score"], 40.0)
            self.assertEqual(out["streaming"]["runs"][0]["rtf"]["rtf_overall"], 5.0)
            self.assertEqual(out["streaming"]["runs"][0]["vram_drift"]["drift_max_up_gb"], 0.25)

    def test_text_summary_and_emit(self):
        with tempfile.TemporaryDirectory() as d:
            receipt = Path(d) / "x.json"
            receipt.write_text(json.dumps({"schema": "coreglass/xray-report/v2", "headroom": [
                {"label": "GPU busy", "value": 95.0, "ceiling": 100.0, "unit": "%", "prov": "measured"}]}))
            emit = Path(d) / "eval.json"
            text = self.eval_main(str(receipt), "--emit", str(emit))
            self.assertIn("nanoclimb 95.0", text)
            saved = json.loads(emit.read_text())
            self.assertEqual(saved["nanoclimb"]["score"], 95.0)
            self.assertEqual(saved["roofline_distance"][0]["distance"], -5.0)

    def test_usage_errors_exit_two(self):
        for argv in ([], ["--prompt-tokens", "4"], ["--realtime-tok-s", "0", "x.json"]):
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "x.json").write_text("{}")
                argv = [a.replace("x.json", str(Path(d) / "x.json")) if a == "x.json" else a for a in argv]
                with self.assertRaises(SystemExit) as ctx:
                    self.eval_main(*argv)
                self.assertNotEqual(ctx.exception.code, 0)  # argparse exits 2 on usage errors

    def test_unscoreable_receipt_is_named_not_hidden(self):
        with tempfile.TemporaryDirectory() as d:
            junk = Path(d) / "junk.json"
            junk.write_text(json.dumps({"schema": "nope/v9"}))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as ended:
                main(["eval", str(junk)])
            self.assertIn("skipped: ", out.getvalue())
            self.assertIn("nanoclimb -", out.getvalue())
            self.assertEqual(ended.exception.code, 2)
            self.assertIn(f"nothing to report on. {junk}: ", err.getvalue())

    def test_a_malformed_stream_receipt_is_a_reason_not_a_traceback(self):
        bad = {
            "flat mem_gb": {"coreglass_result": {}, "token_unix": [1.0, 1.5], "mem_gb": [4.0, 4.2]},
            "scalar mem_gb": {"coreglass_result": {}, "token_unix": [1.0, 1.5], "mem_gb": 4.0},
            "scalar token_unix": {"coreglass_result": {}, "token_unix": 1.0, "mem_gb": [[1.0, 4.0], [1.5, 4.2]]},
            "object token_unix": {"coreglass_result": {}, "token_unix": {"a": 1.0}, "mem_gb": []},
            # Two stamps a Hubble time apart: before the cap this asked for 1e306 bucket rows
            # and the process grew to tens of gigabytes instead of answering.
            "impossible span": {"coreglass_result": {}, "token_unix": [0.0, 1e308],
                                "mem_gb": [[0.0, 4.0], [1e308, 4.5]]},
        }
        with tempfile.TemporaryDirectory() as d:
            for name, doc in bad.items():
                path = Path(d) / "step.json"
                path.write_text(json.dumps(doc))
                out, err = io.StringIO(), io.StringIO()
                with self.subTest(name), redirect_stdout(out), redirect_stderr(err), \
                        self.assertRaises(SystemExit) as ended:
                    main(["eval", "--stream", str(path), "--json"])
                self.assertEqual(ended.exception.code, 2, err.getvalue())
                self.assertEqual(out.getvalue(), "")
                self.assertIn(f"--stream {path}", err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())

    def test_the_emitted_receipt_and_the_json_are_the_same_document(self):
        with tempfile.TemporaryDirectory() as d:
            receipt = Path(d) / "x.json"
            receipt.write_text(json.dumps({"schema": "coreglass/xray-report/v2", "headroom": [
                {"label": "GPU busy", "value": 95.0, "ceiling": 100.0, "unit": "%", "prov": "measured"}]}))
            step = Path(d) / "step.json"
            step.write_text(json.dumps({"coreglass_result": {}, "token_unix": [1.0, 1.5, 2.0],
                                        "mem_gb": [[1.0, 4.0], [1.5, 4.2], [2.0, 4.1]]}))
            emit = Path(d) / "eval.json"
            self.eval_main(str(receipt), "--stream", str(step), "--emit", str(emit))
            printed = self.eval_main(str(receipt), "--stream", str(step), "--json")
            self.assertEqual(json.loads(emit.read_text()), json.loads(printed))


if __name__ == "__main__":
    unittest.main()


class Wb294AttentionKld(unittest.TestCase):
    """Workbook #294 Transfer #3: f32-attention KLD yardstick."""

    def test_identical_rows_zero_kld(self):
        rows = [[0.5, 0.3, 0.2], [1.0, 0.0]]
        r = evaluator.f32_attention_kld(rows, rows)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["rows"], 2)
        self.assertAlmostEqual(r["kld_mean_nats"], 0.0, places=12)
        self.assertAlmostEqual(r["kld_max_nats"], 0.0, places=12)

    def test_divergent_rows_fail_tol(self):
        ref = [[0.9, 0.1]]
        cand = [[0.1, 0.9]]
        r = evaluator.f32_attention_kld(ref, cand)
        self.assertFalse(r["ok"])
        self.assertGreater(r["kld_mean_nats"], evaluator.ATTENTION_KLD_TOL_NATS)

    def test_zero_candidate_prob_finite_via_eps(self):
        ref = [[0.5, 0.5]]
        cand = [[1.0, 0.0]]
        r = evaluator.f32_attention_kld(ref, cand)
        self.assertFalse(r["ok"])  # big KLD, but finite
        self.assertIsNotNone(r["kld_max_nats"])

    def test_row_count_mismatch_is_finding(self):
        r = evaluator.f32_attention_kld([[0.5, 0.5]], [])
        self.assertFalse(r["ok"])
        self.assertTrue(any("unpaired" in f for f in r["findings"]))

    def test_length_mismatch_is_finding(self):
        r = evaluator.f32_attention_kld([[0.5, 0.5]], [[1.0]])
        self.assertFalse(r["ok"])
        self.assertTrue(any("length mismatch" in f for f in r["findings"]))

    def test_rows_that_are_not_distributions_are_findings(self):
        inf = float("inf")
        for ref, cand, why in (([[]], [[]], "empty"),
                               ([[1.0]], [[2.0]], "mass"),
                               ([[0.5, 0.5]], [[inf, 0.0]], "non-finite"),
                               ([[0.5, 0.5]], [[-0.5, 1.5]], "negative")):
            r = evaluator.f32_attention_kld(ref, cand)
            self.assertFalse(r["ok"], (ref, cand))
            self.assertEqual(r["rows"], 0, (ref, cand))
            self.assertTrue(any(why in f for f in r["findings"]), (why, r["findings"]))

    def test_rounding_inside_the_mass_tolerance_still_scores(self):
        r = evaluator.f32_attention_kld([[0.3333333, 0.3333333, 0.3333333]], [[1 / 3, 1 / 3, 1 / 3]])
        self.assertTrue(r["ok"], r)
        self.assertGreaterEqual(r["kld_mean_nats"], -1e-6)

    def test_nan_row_is_finding(self):
        r = evaluator.f32_attention_kld([[0.5, float("nan")]], [[0.5, 0.5]])
        self.assertFalse(r["ok"])
        self.assertTrue(any("non-finite" in f for f in r["findings"]))


class Wb294ProvenanceBanner(unittest.TestCase):
    """Workbook #294 Transfer #3: unmerged-build provenance banner in eval
    receipts."""

    def test_unmerged_build_banners(self):
        banner = evaluator.build_provenance_banner(
            {"sha": "b8f1aa9", "branch": "w9z/wb294-transfer3",
             "merged": False})
        self.assertIsNotNone(banner)
        self.assertIn("b8f1aa9", banner)
        self.assertIn("not mainline-representative", banner)

    def test_dirty_only_banners(self):
        self.assertIsNotNone(evaluator.build_provenance_banner(
            {"sha": "abc", "merged": True, "dirty": True}))

    def test_merged_clean_build_no_banner(self):
        self.assertIsNone(evaluator.build_provenance_banner(
            {"sha": "abc", "merged": True}))
        self.assertIsNone(evaluator.build_provenance_banner({"sha": "abc"}))
        self.assertIsNone(evaluator.build_provenance_banner(None))

    def test_eval_receipt_stamps_provenance(self):
        scored = {"schema": "coreglass/eval/v1", "nanoclimb": {"rows": [1]}}
        r = evaluator.eval_receipt(
            scored, build={"sha": "b8f1aa9", "merged": False,
                           "branch": "w9z/wb294-transfer3"})
        self.assertEqual(r["provenance"]["build"]["sha"], "b8f1aa9")
        self.assertIn("UNMERGED-BUILD PROVENANCE",
                      r["provenance"]["banner"])
        self.assertTrue(any("UNMERGED-BUILD" in f for f in r["flags"]))

    def test_eval_receipt_merged_build_no_flag(self):
        scored = {"schema": "coreglass/eval/v1", "nanoclimb": {"rows": [1]}}
        r = evaluator.eval_receipt(scored,
                                   build={"sha": "abc", "merged": True})
        self.assertEqual(r["provenance"]["build"]["sha"], "abc")
        self.assertNotIn("banner", r["provenance"])
        self.assertFalse(any("UNMERGED" in f for f in r.get("flags") or []))

    def test_eval_receipt_without_build_unchanged(self):
        scored = {"schema": "coreglass/eval/v1", "nanoclimb": {"rows": [1]}}
        r = evaluator.eval_receipt(scored)
        self.assertNotIn("provenance", r)


if __name__ == "__main__":
    unittest.main()
