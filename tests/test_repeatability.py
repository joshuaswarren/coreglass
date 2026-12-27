import contextlib
import io
import json
import math
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from coreglass import __main__ as cli
from coreglass import repeatability as rep

# Center 100, mean moving range 2, sigma 2 / 1.128 = 1.773.
STEADY = [101.0, 99.0] * 4


def kinds(report):
    return {f["kind"] for f in report["findings"]}


def tail(*sigmas):
    """STEADY plus points at the given sigma distances from its center."""
    return STEADY + [100.0 + s * 2.0 / rep.D2 for s in sigmas]


def doc(*series, better="higher", **extra):
    return {"better": better, "loads": [{"load": f"l{i}", "pairs": p} for i, p in enumerate(series)], **extra}


def pairs(wins, losses, ties=0):
    """Independent-looking pairs: A is flat, so both neighbors agree on every B."""
    return [[100.0, 105.0]] * wins + [[100.0, 95.0]] * losses + [[100.0, 100.0]] * ties


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            cli.main(list(argv))
        except SystemExit as exc:
            return exc.code, out.getvalue()
    raise AssertionError("every repeatability command exits explicitly")


class Spc(unittest.TestCase):
    def test_steady_series_passes_with_measured_limits(self):
        r = rep.spc(STEADY * 2)
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["center"], 100.0)
        self.assertAlmostEqual(r["sigma"], 2 / 1.128)
        self.assertAlmostEqual(r["ucl"], 100 + 6 / 1.128)
        self.assertAlmostEqual(r["lcl"], 100 - 6 / 1.128)
        self.assertAlmostEqual(r["threshold"]["pct"], 6 / 1.128)

    def test_rule_1_needs_more_than_3_sigma(self):
        self.assertEqual(kinds(rep.spc(tail(2.9), baseline=8)), set())
        r = rep.spc(tail(-3.1), baseline=8)
        self.assertEqual([(f["kind"], f["index"], f["side"]) for f in r["findings"]], [("we1", 8, "low")])

    def test_rule_2_two_of_three_on_one_side(self):
        self.assertEqual(kinds(rep.spc(tail(2.1, 0, 2.1), baseline=8)), {"we2"})
        self.assertEqual(kinds(rep.spc(tail(2.1, 0, 0, 2.1), baseline=8)), set())
        self.assertNotIn("we2", kinds(rep.spc(tail(2.1, 0, -2.1), baseline=8)))

    def test_rule_3_four_of_five_on_one_side(self):
        self.assertEqual(kinds(rep.spc(tail(1.1, 1.1, 0, 1.1, 1.1), baseline=8)), {"we3"})
        self.assertEqual(kinds(rep.spc(tail(1.1, 1.1, 0, 1.1, 0, 1.1), baseline=8)), set())

    def test_rule_4_eight_in_a_row(self):
        self.assertEqual(kinds(rep.spc(tail(*[0.2] * 7), baseline=8)), set())
        r = rep.spc(tail(*[0.2] * 8), baseline=8)
        self.assertEqual([(f["kind"], f["index"]) for f in r["findings"]], [("we4", 15)])

    def test_moving_range_limit_catches_a_jump_inside_the_limits(self):
        self.assertEqual(kinds(rep.spc(tail(-1.9, 1.9), baseline=8)), {"mr"})

    def test_baseline_keeps_a_shift_out_of_its_own_limits(self):
        shifted = STEADY + [v + 6 for v in STEADY]
        self.assertGreater(rep.spc(shifted)["ucl"], rep.spc(shifted, baseline=8)["ucl"])
        self.assertIn("we1", kinds(rep.spc(shifted, baseline=8)))

    def test_flat_baseline_flags_any_change_and_stays_valid_json(self):
        self.assertTrue(rep.spc([0.1] * 9)["ok"])
        r = rep.spc([0.1] * 8 + [0.2], baseline=8)
        self.assertIn("we1", kinds(r))
        self.assertIsNone(r["threshold"])
        json.dumps(r, allow_nan=False)

    def test_eight_points_is_the_shortest_series_where_a_spike_shows(self):
        spike = [100.0] * 3 + [150.0] + [100.0] * 4
        self.assertIn("we1", kinds(rep.spc(spike)))
        with patch.object(rep, "MIN_POINTS", 7):
            self.assertNotIn("we1", kinds(rep.spc(spike[:7])))
        with self.assertRaises(ValueError):
            rep.spc(spike[:7])

    def test_bad_input(self):
        for bad in ({}, "x", STEADY + [math.nan], STEADY + [True], STEADY + ["3"]):
            with self.assertRaises(ValueError):
                rep.spc(bad)
        for baseline in (7, 9):
            with self.assertRaises(ValueError):
                rep.spc(STEADY, baseline=baseline)


class Abab(unittest.TestCase):
    def test_pairs_each_b_with_the_a_before_and_after(self):
        row = rep.abab(doc([[10, 13], [11, 15], [12, 14], [10, 16], [11, 12]]))["loads"][0]
        self.assertAlmostEqual(row["gain_vs_previous_a"]["mean"], (3 + 4 + 2 + 6 + 1) / 5)
        self.assertAlmostEqual(row["gain_vs_next_a"]["mean"], (2 + 3 + 4 + 5) / 4)
        self.assertEqual((row["gain_vs_previous_a"]["n"], row["gain_vs_next_a"]["n"]), (5, 4))

    def test_interval_is_student_t(self):
        r = rep._mean_ci([1.0, 2.0, 3.0, 4.0])
        half = 3.182 * math.sqrt(5 / 3) / 2
        self.assertAlmostEqual(r["ci95"][0], 2.5 - half)
        self.assertAlmostEqual(r["ci95"][1], 2.5 + half)

    def test_direction_decides_what_a_gain_is(self):
        slower = [[100 + i % 2, 120 + i % 3] for i in range(6)]
        self.assertEqual(rep.abab(doc(slower, better="lower"))["loads"][0]["verdict"], "b-worse")
        row = rep.abab(doc(slower, better="higher"))["loads"][0]
        self.assertEqual(row["verdict"], "b-better")
        self.assertGreater(row["gain_pct"], 19)

    def test_steady_drift_is_not_a_win(self):
        for step in (1.0, -1.0):
            for better in ("higher", "lower"):
                equal_arms = [[100 + step * 2 * i, 100 + step * (2 * i + 1)] for i in range(8)]
                row = rep.abab(doc(equal_arms, better=better))["loads"][0]
                self.assertEqual(row["verdict"], "drift")
                self.assertAlmostEqual(row["drift_per_run"], step)
                self.assertAlmostEqual(row["gain"], 0.0)

    def test_real_gain_survives_drift(self):
        rising = [[100 + 2 * i, 111 + 2 * i] for i in range(8)]
        row = rep.abab(doc(rising))["loads"][0]
        self.assertEqual(row["verdict"], "b-better")
        self.assertAlmostEqual(row["gain"], 10.0)

    def test_bad_input(self):
        good = pairs(5, 0)
        twice = {"better": "higher", "loads": [{"load": "x", "pairs": good}] * 2}
        for bad in ([], {}, doc(), doc(good, better="up"), doc(good[:4]), doc([[1, 2, 3]] * 5),
                    doc([[1, math.inf]] * 5), twice):
            with self.assertRaises(ValueError):
                rep.abab(bad)


class RunAbab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "runs.log"

    def arm(self, name, value):
        return f"echo {name}:{{load}} >> {self.log}; echo tok/s: 1; echo tok/s: {value}"

    def test_interleaves_per_load_and_discards_warmup(self):
        r = rep.run_abab(self.arm("a", 50), self.arm("b", 60), ["x", "long prompt"], pairs=5, warmup=1,
                         metric="tok_s", regex=r"tok/s: ([0-9.]+)", better="higher")
        self.assertEqual(self.log.read_text().splitlines(),
                         ["a:x", "b:x"] * 6 + ["a:long prompt", "b:long prompt"] * 6)
        self.assertEqual(r["prov"], "measured")
        self.assertEqual([row["pairs"] for row in r["loads"]], [[[50.0, 60.0]] * 5] * 2)
        self.assertEqual([row["verdict"] for row in r["loads"]], ["b-better"] * 2)

    def test_wall_time_is_the_default_metric(self):
        r = rep.run_abab("sleep 0.05", "true", ["idle"], pairs=5, warmup=0)
        self.assertEqual((r["metric"], r["better"]), ("wall_s", "lower"))
        self.assertTrue(all(a >= 0.05 and b > 0 for a, b in r["loads"][0]["pairs"]))

    def test_a_failed_run_never_becomes_a_sample(self):
        for cmd, regex, message in (("echo oops >&2; exit 3", None, "exit code 3.*\n.*oops"),
                                    ("echo nothing", r"tok/s: (\d+)", "no match"),
                                    ("echo tok/s: nan", r"tok/s: (\w+)", "finite")):
            with self.assertRaisesRegex(ValueError, message):
                rep.run_abab("echo tok/s: 5", cmd, ["x"], pairs=5, regex=regex)

    def test_timeout_kills_the_whole_process_group(self):
        start = time.perf_counter()
        with self.assertRaisesRegex(ValueError, "timed out"):
            rep.run_abab(f"(sleep 3; echo late >> {self.log}) & wait", "true", ["x"], pairs=5, timeout=0.2)
        self.assertLess(time.perf_counter() - start, 2.9)
        time.sleep(max(0.0, start + 3.6 - time.perf_counter()))
        self.assertFalse(self.log.exists())

    def test_unequal_loads_are_refused_before_any_run(self):
        a, b = self.arm("a", 1), self.arm("b", 1)
        for args, kwargs in (((a, "true", ["x"]), {}), (("true", "true", ["x", "y"]), {}),
                             ((a, b, ["x", "x"]), {}), ((a, b, ["x"]), {"pairs": 4}),
                             ((a, b, ["x"]), {"regex": "("}), ((a, b, ["x"]), {"regex": "no group"})):
            with self.assertRaises(ValueError):
                rep.run_abab(*args, **kwargs)
        self.assertFalse(self.log.exists())


class RaceAudit(unittest.TestCase):
    def test_wilson_reference_values(self):
        for wins, n, lo, hi in ((8, 10, 0.4902, 0.9433), (0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0),
                                (50, 100, 0.4038, 0.5962)):
            got = rep.wilson(wins, n)
            self.assertAlmostEqual(got[0], lo, places=4)
            self.assertAlmostEqual(got[1], hi, places=4)

    def test_stable_win_on_four_loads_passes(self):
        r = rep.race_audit([doc(*[pairs(8, 0)] * 4)])
        self.assertEqual((r["ok"], r["decision"], r["findings"]), (True, "accept", []))

    def test_interval_boundary_7_of_8_clears_and_6_of_8_races(self):
        self.assertTrue(rep.race_audit([doc(*[pairs(7, 1)] * 4)])["ok"])
        r = rep.race_audit([doc(*[pairs(8, 0)] * 3, pairs(6, 2))])
        self.assertEqual((r["ok"], r["decision"]), (False, "race"))
        self.assertIn(("race", "l3"), {(f["kind"], f["load"]) for f in r["findings"]})

    def test_threshold_moves_the_boundary(self):
        docs = [doc(*[pairs(8, 0)] * 4)]
        self.assertGreater(rep.wilson(8, 8)[0], 0.6)
        r = rep.race_audit(docs, threshold=0.6)  # 4 of 4 loads only proves 0.51
        self.assertEqual(kinds(r), {"multi-load-race"})
        self.assertIn("race", kinds(rep.race_audit(docs, threshold=0.7)))

    def test_flip_budget_catches_what_a_clear_interval_hides(self):
        often = pairs(28, 12)
        self.assertGreater(rep.wilson(28, 40)[0], 0.5)
        docs = [doc(*[pairs(8, 0)] * 3, often)]
        self.assertEqual(kinds(rep.race_audit(docs)), {"flips"})
        self.assertTrue(rep.race_audit(docs, flip_budget=0.3)["ok"])

    def test_three_loads_are_a_signal_not_evidence(self):
        r = rep.race_audit([doc(*[pairs(20, 0)] * 3)])
        self.assertEqual((r["decision"], kinds(r)), ("race", {"too-few-loads"}))

    def test_stable_loss(self):
        self.assertEqual(rep.race_audit([doc(*[pairs(0, 8)] * 4)])["decision"], "reject")
        r = rep.race_audit([doc(*[pairs(8, 0)] * 9, pairs(0, 8))])
        self.assertEqual((r["decision"], kinds(r)), ("race", {"rejected"}))

    def test_ties_are_half_wins(self):
        r = rep.race_audit([doc(*[pairs(4, 0, ties=20)] * 4)])
        self.assertEqual(r["loads"][0]["wins"], 14)
        self.assertEqual(r["loads"][0]["flips"], 0)
        self.assertEqual(r["loads"][0]["decision"], "race")

    def test_steady_drift_is_not_a_win(self):
        drift = [[100 + 2 * i, 101 + 2 * i] for i in range(30)]
        self.assertTrue(all(b > a for a, b in drift))
        self.assertEqual(rep.race_audit([doc(*[drift] * 4)])["decision"], "race")

    def test_equal_noisy_arms_are_rejected(self):
        rng = random.Random(295)
        accepted = sum(
            rep.race_audit([doc(*[[[rng.gauss(100, 1), rng.gauss(100, 1)] for _ in range(8)]
                                  for _ in range(4)])])["ok"] for _ in range(300))
        self.assertEqual(accepted, 0)

    def test_four_pairs_per_load_are_refused(self):
        with self.assertRaisesRegex(ValueError, "5 or more pairs"):
            rep.race_audit([doc(*[pairs(4, 0)] * 4)])
        self.assertTrue(rep.race_audit([doc(*[pairs(5, 0)] * 4)])["ok"])

    def test_receipts_join_only_when_comparable(self):
        one = doc(pairs(8, 0), metric="tok_s")
        two = {"better": "higher", "metric": "tok_s", "loads": [
            {"load": f"m{i}", "pairs": pairs(8, 0)} for i in range(3)]}
        self.assertTrue(rep.race_audit([one, two])["ok"])
        for other in (one, {**two, "metric": "ttft"}, {**two, "better": "lower"}, {**two, "arms": {"a": "x"}}):
            with self.assertRaises(ValueError):
                rep.race_audit([one, other])
        for bad in ({"threshold": 1}, {"threshold": 0}, {"flip_budget": -0.1}, {"flip_budget": math.nan}):
            with self.assertRaises(ValueError):
                rep.race_audit([one, two], **bad)
        with self.assertRaises(ValueError):
            rep.race_audit([])


class AbabStop(unittest.TestCase):
    def test_decided_series_stops_below_the_full_budget(self):
        strong = doc(*[[[100.0 + i, 108.0 + i] for i in range(8)] for _ in range(4)])
        r = rep.abab_stop(strong)
        self.assertTrue(r["stop"])
        self.assertEqual(r["pairs_per_load"], rep.MIN_PAIRS)
        self.assertEqual((r["runs_full_budget"], r["runs_stopped"]), (128, 40))
        self.assertEqual(r["runs_saved_pct"], 69)
        self.assertEqual([row["verdict"] for row in r["loads"]], ["b-better"] * 4)
        self.assertEqual(r["findings"], [])

    def test_a_load_without_a_clear_verdict_keeps_running(self):
        noisy = doc([[100.0 + n, 100.3 + n] for n in (0.3, -0.2, 0.1, -0.1, 0.2, 0.4, -0.3, 0.15)])
        r = rep.abab_stop(noisy)
        self.assertFalse(r["stop"])
        self.assertEqual([f["kind"] for f in r["findings"]], ["load-not-decided"])
        self.assertEqual(r["loads"][0]["verdict"], "noise")

    def test_a_b_worse_load_never_stops(self):
        r = rep.abab_stop(doc([[100.0, 92.0 - i] for i in range(8)]))
        self.assertFalse(r["stop"])
        self.assertEqual(r["loads"][0]["verdict"], "b-worse")
        self.assertIn("load-not-decided", {f["kind"] for f in r["findings"]})

    def test_zero_noise_cannot_size_itself(self):
        r = rep.abab_stop(doc([[100.0, 103.5]] * 8))
        self.assertFalse(r["stop"])
        self.assertEqual([f["kind"] for f in r["findings"]], ["power-unmeasurable"])

    def test_an_effect_over_the_budget_is_a_finding_not_a_stop(self):
        rng = random.Random(33)
        pairs = [[100.0 + rng.uniform(-1.0, 1.0), 101.5 + rng.uniform(-1.0, 1.0)] for _ in range(8)]
        r = rep.abab_stop(doc(pairs), max_pairs=5)
        self.assertFalse(r["stop"])
        self.assertEqual([f["kind"] for f in r["findings"]], ["effect-too-small"])
        self.assertEqual(r["loads"][0]["pairs_needed"], 6)

    def test_a_series_that_fits_the_budget_stops_at_it(self):
        rng = random.Random(33)
        pairs = [[100.0 + rng.uniform(-1.0, 1.0), 101.5 + rng.uniform(-1.0, 1.0)] for _ in range(8)]
        r = rep.abab_stop(doc(pairs), max_pairs=6)
        self.assertTrue(r["stop"])
        self.assertEqual(r["pairs_per_load"], 6)
        self.assertEqual(r["runs_saved_pct"], 0)  # honest: the budget itself was the binding size

    def test_the_budget_never_drops_below_min_pairs(self):
        with self.assertRaisesRegex(ValueError, "MIN_PAIRS"):
            rep.abab_stop(doc(pairs(8, 0) * 4), max_pairs=4)

    def test_bad_input_refuses_like_abab(self):
        with self.assertRaisesRegex(ValueError, "better"):
            rep.abab_stop({"loads": doc(pairs(8, 0))["loads"]})
        with self.assertRaisesRegex(ValueError, "5 or more pairs"):
            rep.abab_stop(doc([[100.0, 108.0]] * 4))  # 4 pairs, under MIN_PAIRS

class NegativeControl(unittest.TestCase):
    def test_every_control_is_caught(self):
        for tool in ("spc", "abab", "race-audit"):
            code, out = run_cli(tool, "--negative-control", "--json")
            report = json.loads(out)
            self.assertEqual(code, 0, out)
            self.assertTrue(all(c["gate_caught"] for c in report["cases"]))
            self.assertGreater(len(report["cases"]), 3)

    def test_a_broken_gate_fails_its_control(self):
        for tool, name, value in (("spc", "WE_RULES", ()), ("abab", "_side", lambda ci: 1),
                                  ("race-audit", "_decide", lambda ci, threshold: "accept")):
            with patch.object(rep, name, value):
                code, out = run_cli(tool, "--negative-control")
            self.assertEqual(code, 1, out)
            self.assertIn("gate_caught: false", out)


class Cli(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, value):
        path = self.dir / name
        path.write_text(json.dumps(value))
        return str(path)

    def test_spc(self):
        self.assertEqual(run_cli("spc", self.write("ok.json", STEADY))[0], 0)
        code, out = run_cli("spc", self.write("bad.json", {"metric": "ms", "values": tail(5)}), "--baseline", "8")
        self.assertEqual(code, 1)
        self.assertIn("FINDING we1 at point 8", out)
        self.assertEqual(run_cli("spc", self.write("short.json", STEADY[:5]))[0], 2)

    def test_abab_receipt_feeds_race_audit(self):
        receipt = self.dir / "abab.json"
        bench = f"{sys.executable} -c 'import sys; print(\"tok/s:\", %d + len(sys.argv[1]))' {{load}}"
        code, out = run_cli("abab", "--a", bench % 50, "--b", bench % 60, "--load", "x", "--load", "yy",
                            "--load", "zzz", "--load", "a b", "--pairs", "5", "--warmup", "0",
                            "--metric", "tok_s", "--metric-regex", r"tok/s: (\d+)", "--better", "higher",
                            "--emit", str(receipt))
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(receipt.read_text())["loads"][3]["pairs"][0], [53.0, 63.0])
        code, out = run_cli("race-audit", str(receipt), "--json")
        self.assertEqual((code, json.loads(out)["decision"]), (0, "accept"))
        self.assertEqual(run_cli("race-audit", str(receipt), "--threshold", "0.9")[0], 1)
        code, out = run_cli("abab", "--samples", str(receipt), "--json")
        self.assertEqual((code, json.loads(out)["prov"]), (0, "replay"))

    def test_abab_stop_exit_codes(self):
        rng = random.Random(33)
        good = self.write("good.json", doc(*[[[100.0 + rng.uniform(-1.0, 1.0),
                                               101.5 + rng.uniform(-1.0, 1.0)] for _ in range(8)]
                                             for _ in range(4)]))
        self.assertEqual(run_cli("abab-stop", good)[0], 0)
        noisy = self.write("noisy.json", doc([[100.0 + n, 100.3 + n]
                                              for n in (0.3, -0.2, 0.1, -0.1, 0.2, 0.4, -0.3, 0.15)]))
        self.assertEqual(run_cli("abab-stop", noisy)[0], 1)
        self.assertEqual(run_cli("abab-stop", self.write("bad.json", {"values": [1.0]}))[0], 2)
        self.assertEqual(run_cli("abab-stop", good, "--max-pairs", "4")[0], 2)

    def test_usage_errors_exit_2(self):
        for argv in (["spc"], ["race-audit"], ["abab"], ["abab", "--a", "true", "--b", "true"],
                     ["abab", "--a", "true", "--b", "true", "--load", "x", "--metric-regex", "(.)"],
                     ["abab", "--a", "true", "--b", "false", "--load", "x"],
                     ["abab", "--a", "true", "--b", "true", "--load", "x", "--timeout", "0"],
                     ["abab", "--samples", "x.json", "--a", "true"],
                     ["spc", str(self.dir / "missing.json")],
                     ["spc", "--negative-control", "--emit", str(self.dir / "no" / "r.json")]):
            self.assertEqual(run_cli(*argv)[0], 2, argv)


if __name__ == "__main__":
    unittest.main()
