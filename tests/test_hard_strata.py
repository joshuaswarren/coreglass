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


if __name__ == "__main__":
    unittest.main()
