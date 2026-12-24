"""hard-strata: a mean score against each stratum of benchmarks (Workbook #333)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import hard_strata

# Nested-MoE (arXiv:2612.37744), Qwen3.5-35B-A3B: the frozen teacher and the recovered 128 and 64 expert models.
# The paper states the sizes of the two hard sets; guessing gives 25% on GPQA's four options.
PAPER = {
    "arms": ["teacher", "128 experts", "64 experts"],
    "benchmarks": [
        {"benchmark": name, "stratum": stratum, **extra, "scores": dict(zip(("teacher", "128 experts", "64 experts"), s))}
        for name, stratum, extra, s in (
            ("MMStar", "other", {}, (78.71, 78.98, 74.43)),
            ("MathVision-mini", "other", {}, (71.05, 70.72, 70.07)),
            ("MMMU", "other", {}, (80.56, 71.67, 57.22)),
            ("MMBench-EN", "other", {}, (93.33, 91.74, 86.71)),
            ("MathVista-mini", "other", {}, (86.40, 83.09, 80.60)),
            ("ChartX QA", "other", {}, (80.56, 73.70, 73.44)),
            ("OmniSpatial", "other", {}, (59.03, 59.10, 55.64)),
            ("FrontierScience", "hard", {"samples": 160}, (33.12, 32.50, 9.38)),
            ("GPQA-Diamond", "hard", {"samples": 198, "chance": 25}, (75.25, 77.27, 37.88)),
        )
    ],
}


def doc(*rows, arms=("base", "small")):
    """Rows of (stratum, base score, candidate score[, extra fields])."""
    return {"arms": list(arms), "benchmarks": [
        {"benchmark": f"b{i}", "stratum": stratum, "scores": {"base": base, "small": small}, **(extra[0] if extra else {})}
        for i, (stratum, base, small, *extra) in enumerate(rows)]}


def kinds(report):
    return [(f["kind"], f["arm"], f["set"]) for f in report["findings"]]


def row(report, arm, name):
    return next(r for r in report["rows"] if (r["arm"], r["set"]) == (arm, name))


class PaperTest(unittest.TestCase):
    def test_the_mean_hides_the_hard_loss_at_64_experts_and_not_at_128(self):
        report = hard_strata.analyze(PAPER, floor=0.8)
        self.assertEqual(kinds(report), [("hidden-loss", "64 experts", "hard")])
        for arm, name, retention in (("128 experts", "all", 0.971), ("128 experts", "hard", 1.013),
                                     ("64 experts", "all", 0.829), ("64 experts", "other", 0.906),
                                     ("64 experts", "hard", 0.436)):
            self.assertAlmostEqual(row(report, arm, name)["retention"], retention, places=3)
        self.assertAlmostEqual(row(report, "64 experts", "all")["candidate"], 60.60, places=2)  # the paper's mean

    def test_an_open_loss_is_not_called_hidden(self):
        report = hard_strata.analyze(PAPER)  # the default floor of 90%
        self.assertEqual(kinds(report), [("loss", "64 experts", "all"), ("loss", "64 experts", "hard")])

    def test_the_interval_needs_every_sample_count(self):
        report = hard_strata.analyze(PAPER)
        self.assertIsNone(row(report, "64 experts", "all")["ci95"])
        low, high = row(report, "64 experts", "hard")["ci95"]
        self.assertLess(high, -20)
        self.assertAlmostEqual((low + high) / 2, row(report, "64 experts", "hard")["delta"])
        self.assertIn("includes no loss", hard_strata.analyze(doc(
            ("easy", 90, 90), ("hard", 20, 16, {"samples": 50})))["findings"][0]["detail"])
        self.assertNotIn("includes no loss", report["findings"][1]["detail"])


class FindingsTest(unittest.TestCase):
    def test_a_candidate_that_keeps_everything_is_clean(self):
        report = hard_strata.analyze(doc(("easy", 90, 88), ("hard", 40, 39)))
        self.assertTrue(report["ok"])
        self.assertEqual([r["set"] for r in report["rows"]], ["all", "easy", "hard"])

    def test_the_floor_is_the_share_of_the_base(self):
        document = doc(("easy", 90, 90), ("hard", 40, 36))  # exactly 90%
        self.assertTrue(hard_strata.analyze(document, floor=0.9)["ok"])
        self.assertEqual(kinds(hard_strata.analyze(document, floor=0.91)), [("hidden-loss", "small", "hard")])

    def test_a_lead_that_is_not_on_the_hard_set_is_reversed(self):
        report = hard_strata.analyze(doc(("easy", 70, 80), ("hard", 40, 38)))
        self.assertEqual(kinds(report), [("reversed", "small", "hard")])
        # A candidate that trails overall and leads on the hard set is no hazard.
        self.assertTrue(hard_strata.analyze(doc(("easy", 80, 76), ("hard", 40, 41)))["ok"])

    def test_a_score_at_chance_is_reported(self):
        chance = {"chance": 25}
        report = hard_strata.analyze(doc(("easy", 90, 90), ("hard", 75.25, 12.63, chance)), floor=0.1)
        self.assertEqual(kinds(report), [("at-chance", "small", "hard")])
        self.assertEqual(kinds(hard_strata.analyze(doc(("easy", 90, 90), ("hard", 75, 25, chance)), floor=0.1)),
                         [("at-chance", "small", "hard")])
        self.assertTrue(hard_strata.analyze(doc(("easy", 90, 90), ("hard", 75, 26, chance)), floor=0.1)["ok"])

    def test_a_base_that_guesses_cannot_show_a_loss(self):
        report = hard_strata.analyze(doc(("easy", 90, 90), ("hard", 24, 24, {"chance": 25})))
        self.assertEqual(kinds(report), [("no-headroom", "base", "hard")])
        report = hard_strata.analyze(doc(("easy", 90, 90), ("hard", 0, 0)))
        self.assertEqual(kinds(report), [("no-headroom", "base", "hard")])
        self.assertIsNone(row(report, "small", "hard")["retention"])
        self.assertIn("retention unknown", hard_strata.describe(report))

    def test_a_benchmark_left_out_is_named(self):
        report = hard_strata.analyze(doc(("easy", 90, 90), ("hard", 40, None), ("hard", 50, 50)))
        self.assertEqual(kinds(report), [("not-scored", "small", "hard")])
        self.assertEqual((row(report, "small", "all")["benchmarks"], row(report, "small", "hard")["benchmarks"]), (2, 1))
        report = hard_strata.analyze(doc(("easy", 90, 90), ("hard", None, 40)))
        self.assertIn("no score for base", report["findings"][0]["detail"])
        self.assertEqual([r["set"] for r in report["rows"]], ["all", "easy"])

    def test_a_perfect_score_does_not_give_a_certain_interval(self):
        report = hard_strata.analyze(doc(("easy", 90, 90), ("hard", 100, 100, {"samples": 50})))
        low, high = row(report, "small", "hard")["ci95"]
        self.assertTrue(low < -3 and high > 3)


class InputTest(unittest.TestCase):
    def test_refused(self):
        good = doc(("easy", 90, 90), ("hard", 40, 40))
        cases = {
            "expected": [], "arms\" must name": {**good, "arms": ["base"]}, "an arm twice": {**good, "arms": ["base", "base"]},
            "is not in \"arms\"": {**good, "arms": ["base", "other"]},
            "one stratum": doc(("hard", 90, 90), ("hard", 40, 40)),
            "reserved": doc(("all", 90, 90), ("hard", 40, 40)),
            "0 to 100, got 101": doc(("easy", 101, 90), ("hard", 40, 40)),
            "not fractions": doc(("easy", 0.9, 0.9), ("hard", 0.4, 0.4)),
            "finite number": doc(("easy", "90", 90), ("hard", 40, 40)),
            "samples": doc(("easy", 90, 90, {"samples": 0}), ("hard", 40, 40)),
            "listed twice": {**good, "benchmarks": [good["benchmarks"][0], good["benchmarks"][1], good["benchmarks"][0]]},
            "stratum: expected a name": {**good, "benchmarks": [{"benchmark": "x", "scores": {}}]},
        }
        for message, document in cases.items():
            with self.subTest(message), self.assertRaises(ValueError) as caught:
                hard_strata.analyze(document)
            self.assertIn(message, str(caught.exception))
        for floor in (0, 1.1, float("nan")):
            with self.subTest(floor), self.assertRaises(ValueError):
                hard_strata.analyze(good, floor=floor)


class AtTheFloorTest(unittest.TestCase):
    """Scores are written with one or two decimals. Their sums are exact in decimal and not in binary: 20.1 + 22.9 is
    42.99999999999999 there. A stratum at its floor, and one with the same mean in both arms, were findings."""

    AT_90_PERCENT = ((20.1, 22.9, 33.4, 5.3), (20.1, 36.9, 20.1, 31.2), (20.1, 22.9, 38.3, 0.4), (40.0, 60.0, 45.0, 45.0))

    def test_a_stratum_that_keeps_exactly_the_floor_is_not_below_it(self):
        for a, b, c, d in self.AT_90_PERCENT:
            with self.subTest(base=(a, b), small=(c, d)):
                report = hard_strata.analyze(doc(("easy", 90.0, 89.0), ("hard", a, c), ("hard", b, d)), floor=0.9)
                hard = row(report, "small", "hard")
                self.assertEqual((hard["retention"], hard["below_floor"]), (0.9, False))
                self.assertEqual((kinds(report), report["ok"]), ([], True))
                self.assertNotIn("BELOW FLOOR", hard_strata.describe(report))
        hard = row(hard_strata.analyze(doc(("easy", 90.0, 89.0), ("hard", 20.1, 33.4), ("hard", 22.9, 5.3))), "small", "hard")
        self.assertEqual((hard["base"], hard["candidate"], hard["delta"]), (21.5, 19.35, -2.15))  # not 21.499999999999996

    def test_a_stratum_just_under_the_floor_is_still_below_it(self):
        report = hard_strata.analyze(doc(("easy", 90.0, 89.0), ("hard", 20.1, 33.4), ("hard", 22.9, 5.2)), floor=0.9)
        self.assertEqual(kinds(report), [("hidden-loss", "small", "hard")])
        self.assertTrue(row(report, "small", "hard")["below_floor"])
        report = hard_strata.analyze(doc(("easy", 90.0, 89.0), ("hard", 20.1, 33.4), ("hard", 22.9, 5.3)), floor=0.9001)
        self.assertEqual(kinds(report), [("hidden-loss", "small", "hard")])

    def test_whole_scores_at_the_floor_are_not_below_it_either(self):
        # The control: each stratum keeps exactly 70% and the floor is 70%. Whole numbers were right before as well.
        report = hard_strata.analyze(doc(("easy", 30.0, 21.0), ("hard", 10.0, 7.0), ("hard", 20.0, 14.0)), floor=0.7)
        self.assertEqual((kinds(report), [r["below_floor"] for r in report["rows"]]), ([], [False, False, False]))

    def test_a_stratum_with_the_same_mean_in_both_arms_is_not_reversed(self):
        """Two hard scores that add up to those of the base: 12.7 + 14.0 against 10.1 + 16.6. In binary the first sum is
        the smaller one, and that was the finding "trails it by 0.0 on hard". The same two scores in the other order
        are the control."""
        for a, b, c, d in ((10.1, 16.6, 16.6, 10.1), (10.1, 16.6, 12.7, 14.0), (10.1, 14.0, 17.9, 6.2)):
            with self.subTest(base=(a, b), small=(c, d)):
                report = hard_strata.analyze(doc(("easy", 50.0, 60.0), ("hard", a, c), ("hard", b, d)))
                self.assertEqual((kinds(report), row(report, "small", "hard")["delta"]), ([], 0.0))
        report = hard_strata.analyze(doc(("easy", 50.0, 60.0), ("hard", 10.1, 12.7), ("hard", 16.6, 13.9)))
        self.assertEqual(kinds(report), [("reversed", "small", "hard")])
        self.assertIn("trails it by 0.1 on hard", report["findings"][0]["detail"])


class CliTest(unittest.TestCase):
    def run_cli(self, document, *argv):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.json"
            path.write_text(json.dumps(document))
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), self.assertRaises(SystemExit) as stop:
                cli.main(["hard-strata", str(path), *argv])
        return stop.exception.code, out.getvalue()

    def test_exit_codes(self):
        code, out = self.run_cli(PAPER, "--floor", "0.8")
        self.assertEqual(code, 1)
        self.assertIn("hidden-loss: 64 experts keeps 82.9% of teacher over all benchmarks but 43.6% on hard", out)
        self.assertIn("BELOW FLOOR", out)
        code, out = self.run_cli(doc(("easy", 90, 88), ("hard", 40, 39)), "--json")
        self.assertEqual((code, json.loads(out)["schema"]), (0, "coreglass/hard-strata/v1"))
        self.assertEqual(self.run_cli({})[0], 2)
        self.assertEqual(self.run_cli(PAPER, "--floor", "90")[0], 2)

    def test_a_stratum_at_its_floor_ends_with_exit_0(self):
        code, out = self.run_cli(doc(("easy", 90.0, 89.0), ("hard", 20.1, 33.4), ("hard", 22.9, 5.3)), "--floor", "0.9")
        self.assertEqual(code, 0, out)  # it was exit 1, with "keeps  90.0%  BELOW FLOOR" under a floor of 90%
        self.assertIn("hard    2 benchmarks   21.5 ->  19.4  (-2.1)  keeps  90.0%\n", out)


if __name__ == "__main__":
    unittest.main()
