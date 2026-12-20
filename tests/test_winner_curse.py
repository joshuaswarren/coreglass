import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from coreglass import __main__ as cli
from coreglass import abba_stats, gate


class AbbaStats(unittest.TestCase):
    def test_norm_ppf_known_quantiles(self):
        self.assertAlmostEqual(abba_stats._norm_ppf(0.5), 0.0, places=9)
        self.assertAlmostEqual(abba_stats._norm_ppf(0.975), 1.959964, places=5)
        self.assertAlmostEqual(abba_stats._norm_ppf(0.999), 3.090232, places=5)

    def test_inflation_grows_with_trials(self):
        r2 = abba_stats.stats(2)["expected_winner_inflation_sigma"]
        r64 = abba_stats.stats(64)["expected_winner_inflation_sigma"]
        self.assertGreater(r64, r2)
        self.assertAlmostEqual(r2, math.sqrt(2 * math.log(2)), places=9)

    def test_bonferroni_split(self):
        r = abba_stats.stats(17, alpha=0.05)
        self.assertEqual(r["comparisons"], 16)
        self.assertAlmostEqual(r["bonferroni_alpha"], 0.05 / 16, places=9)
        self.assertGreater(r["z_star"], 2.9)  # ~z(1-0.00156) for alpha/16

    def test_advantage_below_bar_flags(self):
        r = abba_stats.stats(32, sigma=0.02, advantage=0.02)
        self.assertFalse(r["ok"])
        f = r["findings"][0]
        self.assertEqual(f["kind"], "advantage-below-winner-curse-bar")
        self.assertLess(r["advantage"], r["bar"])

    def test_advantage_above_bar_passes(self):
        r = abba_stats.stats(32, sigma=0.02, advantage=1.0)
        self.assertTrue(r["ok"])
        self.assertEqual(r["findings"], [])

    def test_input_validation(self):
        for bad in ({"trials": 1}, {"trials": 8, "alpha": 1.5},
                    {"trials": 8, "sigma": -1}, {"trials": 8, "advantage": 0.1}):
            with self.assertRaises(ValueError):
                abba_stats.stats(**bad)

    def test_cli(self):
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["abba-stats", "--trials", "32", "--sigma", "0.02",
                      "--advantage", "0.02", "--json"])
        self.assertEqual(ctx.exception.code, 1)
        with patch("builtins.print") as mock_print:
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["abba-stats", "--trials", "4"])
        self.assertEqual(ctx.exception.code, 0)


class NullCalibration(unittest.TestCase):
    def _case(self):
        ref = {"dtype": "f32", "shape": [2], "data": [1.0, -2.0]}
        cand = {"dtype": "f32", "shape": [2], "data": [1.0, -1.9999]}
        return {"schema": "coreglass/gate-case/1", "name": "null-case",
                "checks": ["accuracy", "determinism", "kl", "batch"],
                "accuracy": {"candidate": dict(cand), "reference": dict(ref)},
                "determinism": [dict(ref), dict(ref)],
                "kl": {"candidate": dict(cand), "reference": dict(ref),
                       "top_k": 2},
                "batch": {"batched": {"dtype": "f32", "shape": [2, 2],
                                      "data": [1.0, -2.0, 3.0, 4.0]},
                          "row": 0}}

    def test_null_arms_all_pass(self):
        report = gate.null_calibration(self._case())
        self.assertTrue(report["ok"])
        self.assertEqual(report["schema"], "coreglass/gate-null/v1")
        self.assertEqual(sorted(report["null_calibration"]["synthesized_arms"]),
                         ["accuracy", "batch", "kl"])
        acc = report["checks"]["accuracy"]
        self.assertEqual(acc["max_ulp"], 0)

    def test_plain_run_still_flags_real_diff(self):
        # the same case file under a normal gate run fails accuracy (1.9999 vs 2.0
        # is far more than 1 ULP of f32 at magnitude 2)
        report = gate.gate(self._case())
        self.assertFalse(report["ok"])

    def test_describe_labels_null(self):
        text = gate.describe(gate.null_calibration(self._case()))
        self.assertIn("null-calibration", text)
        self.assertIn("synthesized null arms", text)

    def test_cli_flag(self):
        d = tempfile.mkdtemp()
        p = Path(d) / "case.json"
        p.write_text(json.dumps(self._case()))
        cli.main(["gate", "--null-calibration", str(p)])  # pass: returns, no SystemExit
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["gate", str(p)])
        self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
