"""spec-tau: acceptance-stratified speculative-decode reporting (Workbook #355)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import spec_tau


def doc(rounds, **extra):
    """A receipt. Rounds that do not say otherwise draft for free, so a test's numbers are the verify time."""
    return {"schema": spec_tau.SCHEMA, "prov": "measured", "rounds": [{"draft_ms": 0, **r} for r in rounds], **extra}


def inspect(receipt):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "r.json"
        path.write_text(json.dumps(receipt))
        return spec_tau.inspect(path)


def run_cli(receipt):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "receipt.json"
        path.write_text(json.dumps(receipt))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                cli.main(["spec-tau", str(path)])
            except SystemExit as exc:
                return exc.code, out.getvalue()
    raise AssertionError("spec-tau did not exit")


class ParseTest(unittest.TestCase):
    def test_a_round_needs_offered_accepted_and_verify_ms(self):
        for entry in ({}, {"offered": 4}, {"offered": 4, "accepted": 2, "verify_ms": "slow"}):
            with self.subTest(entry=entry):
                code, _ = run_cli(doc([entry]))
                self.assertEqual(code, 2)

    def test_a_round_without_its_draft_time_is_refused(self):
        entry = {"offered": 4, "accepted": 4, "verify_ms": 10}
        for bad in (entry, {**entry, "draft_ms": None}):
            with self.assertRaisesRegex(spec_tau.SpecTauError, r"rounds\[0\]: no draft_ms"):
                inspect({**doc([]), "rounds": [bad]})
        for value in (-1, "fast", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                inspect(doc([{**entry, "draft_ms": value}]))
        self.assertEqual(run_cli({**doc([]), "rounds": [entry]})[0], 2)

    def test_accepted_cannot_exceed_offered(self):
        code, _ = run_cli(doc([{"offered": 3, "accepted": 4, "verify_ms": 10}]))
        self.assertEqual(code, 2)

    def test_committed_stays_inside_what_one_round_emits(self):
        # A round commits at least the drafts it accepted and at most its
        # offered drafts plus the anchor token — a committed outside that is a
        # fabricated count, and an inflated one would let a losing band claim
        # the win this report exists to check.
        entry = {"offered": 4, "accepted": 2, "draft_ms": 1, "verify_ms": 10}
        for committed in (1, 9):
            with self.subTest(committed=committed):
                code, _ = run_cli(doc([{**entry, "committed": committed}]))
                self.assertEqual(code, 2)
                with self.assertRaisesRegex(spec_tau.SpecTauError, "committed"):
                    inspect(doc([{**entry, "committed": committed}]))
        # the legal overrides — the accepted drafts alone, and drafts + anchor — still pass
        for committed in (2, 3):
            report = inspect(doc([{**entry, "committed": committed}]))
            self.assertEqual(report["pooled"]["committed"], committed)

    def test_rounds_must_be_nonempty(self):
        for bad in ({}, {"rounds": []}, {"rounds": "many"}):
            with self.subTest(bad=bad):
                code, _ = run_cli(bad)
                self.assertEqual(code, 2)


class StrataTest(unittest.TestCase):
    def test_every_band_reports_and_the_pooled_row_sums(self):
        receipt = doc(
            [{"offered": 4, "accepted": a, "verify_ms": 12, "samples": s}
             for a, s in ((0, 3), (2, 4), (3, 6), (4, 8))],
            plain_tokens=100, plain_ms=1000)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.json"
            path.write_text(json.dumps(receipt))
            report = spec_tau.inspect(path)
        by_band = {s["band"]: s for s in report["strata"]}
        self.assertEqual(by_band["rejected"]["samples"], 3)
        # tau .5 and .75 both land in the weak band: it pools 26 kept of 40 offered
        self.assertEqual(by_band["weak"]["tau"], 0.65)
        self.assertEqual(by_band["weak"]["accepted"], 26)
        self.assertEqual(by_band["good"]["samples"], 0)
        self.assertEqual(by_band["near-perfect"]["tau"], 1.0)
        self.assertEqual(report["pooled"]["samples"], 21)

    def test_a_losing_band_is_a_finding(self):
        # Plain decode commits 0.2 tokens/ms. The weak band commits 3 tokens in a 20 ms
        # verify (0.15): drafting loses there, while the pooled 0.25 still claims a win.
        receipt = doc(
            [{"offered": 4, "accepted": 2, "verify_ms": 20, "samples": 10},
             {"offered": 4, "accepted": 4, "verify_ms": 12, "samples": 10}],
            plain_tokens=2, plain_ms=10)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.json"
            path.write_text(json.dumps(receipt))
            report = spec_tau.inspect(path)
        kinds = {f["kind"] for f in report["findings"]}
        self.assertEqual(kinds, {"mean-hides-loss"})
        self.assertFalse(report["ok"])

    def test_a_band_below_the_hide_fraction_is_only_losing(self):
        receipt = doc(
            [{"offered": 4, "accepted": 2, "verify_ms": 20, "samples": 1},
             {"offered": 4, "accepted": 4, "verify_ms": 12, "samples": 9}],
            plain_tokens=2, plain_ms=10)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.json"
            path.write_text(json.dumps(receipt))
            report = spec_tau.inspect(path)
        kinds = {f["kind"] for f in report["findings"]}
        self.assertEqual(kinds, {"losing-stratum"})

    def test_a_pooled_loss_names_itself(self):
        receipt = doc(
            [{"offered": 4, "accepted": 1, "verify_ms": 20, "samples": 10}],
            plain_tokens=2, plain_ms=10)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.json"
            path.write_text(json.dumps(receipt))
            report = spec_tau.inspect(path)
        self.assertIn("pooled-loss", {f["kind"] for f in report["findings"]})

    def test_drafting_that_pays_everywhere_is_clean(self):
        receipt = doc(
            [{"offered": 4, "accepted": 4, "verify_ms": 10, "samples": 10}],
            plain_tokens=2, plain_ms=10)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.json"
            path.write_text(json.dumps(receipt))
            report = spec_tau.inspect(path)
        self.assertTrue(report["ok"], report["findings"])

    def test_the_time_to_draft_counts_in_the_band_and_the_pooled_rate(self):
        # Plain decode commits 0.2 tokens/ms. By verify time alone both bands win: 3/12 and 5/12.
        rounds = [{"offered": 4, "accepted": 2, "verify_ms": 12}, {"offered": 4, "accepted": 4, "verify_ms": 12}]
        self.assertTrue(inspect(doc(rounds, plain_tokens=2, plain_ms=10))["ok"])
        # 6 ms of drafting leaves 3/18 in the weak band, which loses, and 5/18 in the top one.
        report = inspect(doc([{**r, "draft_ms": 6} for r in rounds], plain_tokens=2, plain_ms=10))
        by_band = {s["band"]: s for s in report["strata"]}
        self.assertEqual((by_band["weak"]["ms"], by_band["near-perfect"]["ms"], report["pooled"]["ms"]), (18, 18, 36))
        self.assertAlmostEqual(by_band["weak"]["tok_per_ms"], 3 / 18, places=6)
        self.assertAlmostEqual(report["pooled"]["tok_per_ms"], 8 / 36, places=6)
        self.assertEqual([(f["kind"], f.get("band")) for f in report["findings"]], [("mean-hides-loss", "weak")])
        # With 20 ms the whole run loses.
        report = inspect(doc([{**r, "draft_ms": 20} for r in rounds], plain_tokens=2, plain_ms=10))
        self.assertIn("pooled-loss", {f["kind"] for f in report["findings"]})

    def test_a_band_without_rounds_is_listed_and_is_not_a_finding(self):
        # A drafter that always lands in the top band leaves three bands empty. That is no loss.
        code, out = run_cli(doc([{"offered": 4, "accepted": 4, "verify_ms": 10, "samples": 10}],
                                plain_tokens=2, plain_ms=10))
        self.assertEqual(code, 0)
        self.assertEqual(out.count("no rounds"), 3)
        self.assertNotIn("FINDING", out)

    def test_without_a_baseline_the_report_says_it_cannot_check_payment(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "r.json"
            path.write_text(json.dumps(doc([{"offered": 4, "accepted": 4, "verify_ms": 10}])))
            report = spec_tau.inspect(path)
        self.assertIn("no-baseline", {f["kind"] for f in report["findings"]})
        self.assertIsNone(report["pooled"]["gain_vs_plain"])

    def test_samples_stands_for_repeated_identical_rounds(self):
        one = doc([{"offered": 2, "accepted": 2, "verify_ms": 5}])
        many = doc([{"offered": 2, "accepted": 2, "verify_ms": 5, "samples": 7}])
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a.json", Path(td) / "b.json"
            a.write_text(json.dumps(one))
            b.write_text(json.dumps(many))
            ra, rb = spec_tau.inspect(a), spec_tau.inspect(b)
        self.assertEqual(rb["pooled"]["committed"], 7 * ra["pooled"]["committed"])
        self.assertEqual(ra["strata"][3]["tok_per_ms"], rb["strata"][3]["tok_per_ms"])

    def test_the_cli_exits_1_on_a_finding(self):
        receipt = doc([{"offered": 4, "accepted": 1, "verify_ms": 20}],
                      plain_tokens=2, plain_ms=10)
        code, out = run_cli(receipt)
        self.assertEqual(code, 1)
        self.assertIn("FINDING", out)


if __name__ == "__main__":
    unittest.main()
