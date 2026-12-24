import importlib.util
import io
import json
import math
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import sharpness, train_health

# Public figures of a 1,024-GPU, 5.5-day run (Workbook #303).
RUN = {"wall_s": 475200, "active_s": 435283, "tokens": 5.5e12, "active_params": 3.6e9,
       "gpus": 1024, "peak_flops_per_gpu": 989.4e12}


def docs(*losses, category="code"):
    return [{"id": f"{category}{i}", "category": category, "losses": row} for i, row in enumerate(losses)]


class Goodput(unittest.TestCase):
    def test_matches_a_published_run(self):
        r = train_health.goodput(RUN)
        self.assertAlmostEqual(r["goodput"], 0.916, places=4)
        self.assertAlmostEqual(r["flops_per_gpu_wall"] / 1e12, 244.1, places=1)
        self.assertAlmostEqual(r["flops_per_gpu_active"] / 1e12, 266.5, places=1)
        self.assertAlmostEqual(r["mfu_wall"], 0.247, places=3)
        self.assertAlmostEqual(r["mfu_active"], 0.269, places=3)
        self.assertEqual(r["findings"], [])

    def test_goodput_alone_needs_only_the_two_times(self):
        r = train_health.goodput({"wall_s": 100, "active_s": 80})
        self.assertEqual((r["goodput"], r["mfu_wall"]), (0.8, None))

    def test_mfu_above_the_hardware_peak_is_a_finding(self):
        # 87e9 is the total parameter count of that MoE, not the active one.
        r = train_health.goodput({**RUN, "active_params": 87e9})
        self.assertEqual([f["kind"] for f in r["findings"]], ["mfu-over-peak"])

    def test_bad_input_is_an_error(self):
        for bad in ({"wall_s": 10, "active_s": 11}, {"wall_s": 0, "active_s": 0}, {"wall_s": 10},
                    {"wall_s": 10, "active_s": 5, "tokens": 1e9}, {**RUN, "gpus": True}, []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                train_health.goodput(bad)


class LossDrops(unittest.TestCase):
    def test_flags_the_document_that_drops_more_than_its_category(self):
        r = train_health.loss_drops({"docs": docs([1, .99, .98], [2, 1.98, 1.96], [1, .99, .88])})
        self.assertEqual([(f["doc"], f["checkpoint"]) for f in r["findings"]], [("code2", 2)])
        self.assertAlmostEqual(r["findings"][0]["excess_pct"], 100 * (.88 / .99 - .98 / .99))

    def test_a_drop_the_whole_category_shares_is_learning(self):
        r = train_health.loss_drops({"docs": docs([1, .8], [2, 1.6], [3, 2.4])})
        self.assertEqual(r["findings"], [])

    def test_a_drop_that_decays_again_is_still_flagged(self):
        r = train_health.loss_drops({"docs": docs([1, 1, 1], [1, 1, 1], [1, .85, 1])})
        self.assertEqual([f["checkpoint"] for f in r["findings"]], [1])

    def test_exactly_five_percent_is_flagged(self):
        r = train_health.loss_drops({"docs": docs([1, .98], [1, .98], [1, .93])})
        self.assertEqual(len(r["findings"]), 1)

    def test_a_gap_is_not_compared_across(self):
        r = train_health.loss_drops({"docs": docs([1, 1, 1], [1, 1, 1], [1, 1, 1], [1, None, .5])})
        self.assertEqual((r["findings"], r["compared"]), ([], 6))

    def test_a_category_too_small_for_a_median_is_named(self):
        r = train_health.loss_drops({"docs": docs([1, 1], [1, 1], [1, 1]) + docs([1, .5], category="news")})
        self.assertEqual((r["findings"], r["not_measured"]), ([], ["news"]))

    def test_bad_input_is_an_error(self):
        for bad in (docs([1, .5]), docs([1], [1], [1]), docs([1, 1], [1, 1], [1, 1, 1]),
                    docs([1, 1], [1, 1], [0, 1]), docs([1, 1], [1, 1], [1, 1])[:2] + docs([1, 1]), []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                train_health.loss_drops({"docs": bad})


class ThinkClosure(unittest.TestCase):
    def test_counts_unclosed_and_separates_the_token_limit(self):
        r = train_health.think_closure({"texts": [
            "<think>a</think> 4", {"text": "<think>loop loop", "finish_reason": "stop"},
            {"text": "<think>long", "finish_reason": "length"}, "<think>a</think><think>b", "plain answer"]})
        self.assertEqual((r["responses"], r["thinking"], r["unclosed"], r["unclosed_at_limit"], r["rate"]),
                         (5, 4, 3, 1, .75))

    def test_a_template_that_opens_the_tag_in_the_prompt(self):
        texts = ["a</think> 4", "never closes"]
        r = train_health.think_closure({"texts": texts, "think_in_prompt": True})
        self.assertEqual((r["thinking"], r["unclosed"]), (2, 1))
        # Without the flag the collapsed response would be dropped from the count.
        with self.assertRaisesRegex(ValueError, "think_in_prompt"):
            train_health.think_closure({"texts": texts})

    def test_no_thinking_is_not_a_zero_rate(self):
        self.assertIsNone(train_health.think_closure({"texts": ["4"]})["rate"])

    def test_bad_input_is_an_error(self):
        for bad in ({"texts": []}, {"texts": [3]}, {"texts": [{"finish_reason": "stop"}]},
                    {"texts": ["a"], "think_in_prompt": "yes"}, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                train_health.think_closure(bad)


class ThinkHeartbeat(unittest.TestCase):
    """WB #354: a summarized-thinking heartbeat cut by the sampler is not a template failure."""

    def test_a_periodic_refresh_counts_as_heartbeat_not_a_real_unclosed(self):
        r = train_health.think_closure({"texts": [
            {"text": "<think>step one</think> mid <think>step two</think> tail <think>cut",
             "finish_reason": "length"},
            "<think>one block that never closes",
            "<think>a</think><think>b</think> done",
        ]})
        self.assertEqual((r["thinking"], r["unclosed"], r["heartbeat"]), (3, 2, 1))
        self.assertEqual(r["unclosed_excluding_heartbeat"], 1)
        self.assertAlmostEqual(r["rate_excluding_heartbeat"], 1 / 3)
        self.assertAlmostEqual(r["rate"], 2 / 3)

    def test_a_heartbeat_rhythm_that_was_not_cut_is_a_real_unclosed(self):
        # only finish_reason "length" proves the sampler cut the text; "stop" ended
        # on its own with an open tag, and a missing reason is unknown — both stay
        # in the real unclosed count.
        r = train_health.think_closure({"texts": [
            {"text": "<think>a</think><think>b</think><think>c", "finish_reason": "stop"},
            {"text": "<think>a</think><think>b</think><think>c"},
            {"text": "<think>a</think><think>b</think><think>c", "finish_reason": "length"},
        ]})
        self.assertEqual((r["unclosed"], r["heartbeat"], r["unclosed_excluding_heartbeat"]),
                         (3, 1, 2))

    def test_one_closed_pair_behind_the_trailing_open_is_a_plain_answer(self):
        r = train_health.think_closure({"texts": ["<think>a</think><think>b"]})
        self.assertEqual((r["unclosed"], r["heartbeat"]), (1, 0))

    def test_a_heartbeat_that_closes_is_not_unclosed_at_all(self):
        r = train_health.think_closure({"texts": [
            "<think>s1</think> x <think>s2</think> y <think>s3</think> z"]})
        self.assertEqual((r["thinking"], r["unclosed"], r["heartbeat"]), (1, 0, 0))

    def test_describe_reports_the_heartbeat_share(self):
        report = {"responses": train_health.think_closure({"texts": [
            {"text": "<think>s1</think> x <think>s2</think> tail <think>cut",
             "finish_reason": "length"}]})}
        text = train_health.describe(report)
        self.assertIn("1 of the unclosed are summarized-thinking heartbeats (WB #354)", text)
        self.assertIn("0.0% excluding them", text)

    def test_describe_stays_quiet_without_heartbeats(self):
        report = {"responses": train_health.think_closure({"texts": ["<think>never closes"]})}
        self.assertNotIn("heartbeat", train_health.describe(report))


class NoiseFloor(unittest.TestCase):
    def check(self, reference, candidate, better="higher"):
        r = train_health.noise_floor({"better": better, "reference": reference, "candidate": candidate})
        return r["verdict"], [f["kind"] for f in r["findings"]]

    def test_two_reference_runs_cannot_support_a_small_gain(self):
        # The same unmodified model scored 75.42 and 71.67 (Workbook #304).
        doc = {"better": "higher", "reference": [75.42, 71.67], "candidate": [72.92]}
        r = train_health.noise_floor(doc)
        self.assertEqual(r["verdict"], "inside-noise")
        self.assertAlmostEqual(r["reference_range"], 3.75)
        self.assertAlmostEqual(r["floor"], 12.706 * 3.75 / math.sqrt(2) * math.sqrt(1.5), places=6)

    def test_verdicts_follow_the_metric_direction(self):
        ref = [70, 71, 70, 71, 70, 71]
        self.assertEqual(self.check(ref, [80]), ("better", []))
        self.assertEqual(self.check(ref, [60]), ("worse", ["worse"]))
        self.assertEqual(self.check(ref, [60], "lower"), ("better", []))
        self.assertEqual(self.check(ref, [71]), ("inside-noise", ["inside-noise"]))

    def test_identical_reference_runs_measure_no_noise(self):
        self.assertEqual(self.check([70, 70, 70], [71]), ("not-measured", ["noise-not-measured"]))

    def test_false_alarm_rate_on_equal_models_is_five_percent(self):
        rng = random.Random(0)
        hits = sum(self.check([rng.gauss(70, 2) for _ in range(4)], [rng.gauss(70, 2) for _ in range(2)])[0]
                   != "inside-noise" for _ in range(4000))
        self.assertAlmostEqual(hits / 4000, .05, delta=.012)

    def test_bad_input_is_an_error(self):
        for ref, cand, better in (([70], [71], "higher"), ([70, 71], [], "higher"),
                                  ([70, 71], [71], "up"), ([70, math.nan], [71], "higher")):
            with self.subTest(ref=ref, better=better), self.assertRaises(ValueError):
                self.check(ref, cand, better)


class Sharpness(unittest.TestCase):
    def test_runs_ten_antithetic_pairs_at_the_set_sigma(self):
        calls = []
        r = sharpness.probe(lambda i, scale: calls.append((i, scale)) or 1 + i + (scale > 0))
        self.assertEqual(calls, [(i, s) for i in range(10) for s in (1e-5, -1e-5)])
        self.assertEqual(r["pairs"][0], [2, 1])
        self.assertAlmostEqual(r["sharpness"], 6.0)  # mean of 1.5 ... 10.5
        self.assertAlmostEqual(r["stderr"], math.sqrt(55 / 6 / 10))

    def test_never_gives_a_verdict(self):
        r = sharpness.probe(lambda i, scale: 9.0)
        self.assertTrue(r["diagnostic_only"])
        self.assertFalse({"ok", "findings", "verdict"} & set(r))
        self.assertIn("diagnostic only", sharpness.describe(r))

    def test_a_perturbation_that_changes_nothing_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "did not change"):
            sharpness.probe(lambda i, scale: 0.0)

    def test_non_finite_kl_is_an_error(self):
        with self.assertRaises(ValueError):
            sharpness.probe(lambda i, scale: math.nan)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "needs mlx")
class SharpnessOnMlx(unittest.TestCase):
    """Runs where mlx is installed. A linear softmax model has a closed-form answer."""

    def model(self, dtype):
        import mlx.core as mx
        from mlx import nn

        class Linear(nn.Module):
            def __init__(self):
                super().__init__()
                self.table = mx.random.normal((4, 32), key=mx.random.key(1)).astype(dtype)
                self.out = mx.random.normal((32, 8), key=mx.random.key(2)).astype(dtype) * 0.1

            def __call__(self, ids):
                return self.table[ids] @ self.out

        return Linear()

    def test_matches_the_closed_form(self):
        import mlx.core as mx
        model = self.model(mx.bfloat16)
        kl_at = sharpness.mlx_kl(model, [[0, 1, 2, 3]], directions=200, seed=0)
        got = sharpness.probe(kl_at, directions=200)["sharpness"]
        # dlogits = x dW + dx W, so KL = var/2 * (1 - sum p^2) for dW, plus the softmax-weighted part of W for dx.
        x, w = model.table.astype(mx.float32), model.out.astype(mx.float32)
        p = mx.softmax(x @ w, axis=-1)
        from_w = mx.sum(x * x, axis=-1) * (1 - mx.sum(p * p, axis=-1))
        mean = p @ w.T
        from_x = mx.sum((p @ (w * w).T) - mean * mean, axis=-1)
        want = 0.5 * 1e-10 * mx.mean(from_w + from_x).item()
        self.assertAlmostEqual(got / want, 1, delta=.1)

    def test_weights_are_restored(self):
        import mlx.core as mx
        model = self.model(mx.bfloat16)
        before = model.out
        sharpness.probe(sharpness.mlx_kl(model, [[0, 1]], directions=2, seed=0), directions=2)
        self.assertTrue(mx.array_equal(before, model.out).item())
        self.assertEqual(model.out.dtype, mx.bfloat16)

    def test_quantized_weights_are_refused(self):
        import mlx.core as mx
        with self.assertRaisesRegex(ValueError, "quantized"):
            sharpness.mlx_kl(self.model(mx.uint32), [[0]], directions=2, seed=0)


class Cli(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                cli.main([str(a) for a in argv])
                code = 0
            except SystemExit as exc:
                code = exc.code or 0
        return code, out.getvalue(), err.getvalue()

    def receipt(self, doc):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "r.json"
        path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
        return path

    def test_exit_codes_separate_clean_findings_and_bad_input(self):
        dirty = {"docs": docs([1, 1], [1, 1], [1, .5])}
        self.assertEqual(self.run_cli("train-health", self.receipt({"run": RUN}))[0], 0)
        self.assertEqual(self.run_cli("train-health", self.receipt({"run": RUN, "checkpoint_losses": dirty}))[0], 1)
        for bad in ("{", "[]", {}, {"runs": RUN}, {"run": RUN, "respones": {}}):
            with self.subTest(bad=bad):
                self.assertEqual(self.run_cli("train-health", self.receipt(bad))[0], 2)

    def test_json_and_text_show_every_section(self):
        path = self.receipt({"run": RUN, "checkpoint_losses": {"docs": docs([1, 1], [1, 1], [1, 1])},
                             "responses": {"texts": ["<think>x"]},
                             "scores": {"better": "higher", "reference": [1, 2, 1, 2], "candidate": [9]}})
        code, out, _ = self.run_cli("train-health", path, "--json")
        self.assertEqual((code, json.loads(out)["schema"]), (0, "coreglass/train-health/v1"))
        text = self.run_cli("train-health", path)[1]
        for part in ("goodput 91.6%", "MFU 26.9% active", "loss drops: none", "1 of 1", "better"):
            self.assertIn(part, text)

    def test_sharpness_never_downloads_a_model(self):
        texts = self.receipt("hello\n")
        code, _, err = self.run_cli("sharpness", "some-org/some-model", texts)
        self.assertEqual(code, 2)
        self.assertIn("local model directory", err)


if __name__ == "__main__":
    unittest.main()
