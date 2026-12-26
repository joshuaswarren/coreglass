"""Tests for looped-moe (WB #374 direction): the graph-baseline guard, the prefill
amortization, and the loop-count NLL monotonicity check - every bad input is a named
refusal, never a guessed verdict.

Run: python3 -m unittest discover -s tests -p test_looped_moe.py
"""
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import looped_moe

HUGE = 10 ** 400


def doc(**over):
    base = {"name": "dense-base", "execution": "asd", "prefill_s": 0.4,
            "decode_s_per_token": 0.01, "loop_count": 1}
    cand = {"name": "looped", "execution": "asd", "prefill_s": 0.4,
            "decode_s_per_token": 0.006, "loop_count": 4,
            "nll_by_loop": {1: 3.0, 2: 2.5, 3: 2.4, 4: 2.4}}
    out = {"baseline": {**base, **over.get("baseline", {})},
           "candidate": {**cand, **over.get("candidate", {})},
           "prompt_tokens": over.get("prompt_tokens", 512)}
    return out


class LoopedMoe(unittest.TestCase):
    def inspect(self, d):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "runs.json"
            p.write_text(json.dumps(d))
            return looped_moe.inspect(p)

    def test_a_matching_pair_prices_both_sides_and_holds_nll(self):
        r = self.inspect(doc())
        self.assertTrue(r["ok"])
        self.assertEqual(r["nll_monotonicity"], "non-increasing")
        # the prefill runs once per prompt: priced per prompt token, no loop divisor
        self.assertEqual(r["candidate"]["prefill_s_per_prompt_token"], round(0.4 / 512, 9))
        self.assertEqual(r["baseline"]["prefill_s_per_prompt_token"], round(0.4 / 512, 9))
        self.assertEqual(r["candidate"]["decode_s_per_token"], 0.006)

    def test_an_asd_candidate_against_an_srp_baseline_is_baseline_inflation(self):
        r = self.inspect(doc(baseline={"execution": "srp"}))
        self.assertFalse(r["ok"])
        self.assertIn("regimes differ", r["findings"][0])
        self.assertIn("re-measure the baseline", r["findings"][0])

    def test_an_unknown_execution_regime_is_a_named_refusal(self):
        with self.assertRaisesRegex(ValueError, "execution must be one of"):
            self.inspect(doc(candidate={"execution": "graph-turbo"}))

    def test_a_missing_execution_regime_is_a_named_refusal(self):
        d = doc()
        del d["baseline"]["execution"]
        with self.assertRaisesRegex(ValueError, "baseline execution"):
            self.inspect(d)

    def test_amortization_refuses_huge_ints_nan_and_bad_counts(self):
        for over, pattern in (({"prefill_s": HUGE}, "too large"),
                              ({"prefill_s": float("nan")}, "finite number"),
                              ({"prefill_s": -1.0}, "must be >= 0"),
                              ({"decode_s_per_token": 0.0}, "must be > 0"),
                              ({"decode_s_per_token": HUGE}, "too large"),
                              ({"loop_count": True}, "whole number"),
                              ({"loop_count": 0}, "whole number"),
                              ({"loop_count": 2.5}, "whole number")):
            with self.subTest(over=over), self.assertRaisesRegex(ValueError, pattern):
                self.inspect(doc(candidate=over))

    def test_prompt_tokens_is_validated_like_a_loop_count(self):
        for bad in (0, True, 2.5, HUGE, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.inspect(doc(prompt_tokens=bad))

    def test_an_nll_increase_at_the_timed_count_is_a_finding_with_the_delta(self):
        r = self.inspect(doc(candidate={"nll_by_loop": {1: 3.0, 2: 2.5, 3: 2.4, 4: 2.5}}))
        self.assertFalse(r["ok"])
        self.assertIn("NLL increased from loop 3 to loop 4", r["findings"][0])
        self.assertIn("+0.100000", r["findings"][0])

    def test_a_single_recorded_loop_count_is_unmeasurable_not_fine(self):
        r = self.inspect(doc(candidate={"loop_count": 1, "nll_by_loop": {1: 2.0}}))
        self.assertFalse(r["ok"])
        self.assertIn("unmeasurable", r["findings"][0])

    def test_nll_coverage_must_match_the_timed_loop_count(self):
        # The same monotone 1..2 series neither covers a timed depth of 4
        # nor describes a candidate timed at depth 1.
        for depth in (4, 1):
            with self.subTest(depth=depth), self.assertRaisesRegex(
                    ValueError, rf"candidate nll_by_loop: expected loop counts 1\.\.{depth} "
                                r"to match loop_count, got 1\.\.2"):
                self.inspect(doc(candidate={"loop_count": depth, "nll_by_loop": {1: 3.0, 2: 2.5}}))

    def test_json_string_loop_keys_are_accepted(self):
        # json.loads makes every object key a string: "1" is loop 1
        r = self.inspect(doc(candidate={"loop_count": 2, "nll_by_loop": {"1": 3.0, "2": 2.5}}))
        self.assertTrue(r["ok"])
        self.assertEqual(list(r["nll_by_loop"]), [1, 2])
        self.assertEqual(r["nll_by_loop"][1], 3.0)
        self.assertEqual(r["nll_by_loop"][2], 2.5)
        with self.assertRaisesRegex(ValueError, "not a whole number"):
            self.inspect(doc(candidate={"nll_by_loop": {"early": 3.0, "2": 2.5}}))


    def test_nll_keys_must_be_consecutive_from_one(self):
        for series in ({2: 3.0, 3: 2.5}, {1: 3.0, 3: 2.5}):
            with self.subTest(series=series), \
                    self.assertRaisesRegex(ValueError, "consecutive from 1"):
                self.inspect(doc(candidate={"nll_by_loop": series}))
        # 0 is refused earlier in the walk, by the >= 1 count check
        with self.assertRaisesRegex(ValueError, "whole number >= 1"):
            self.inspect(doc(candidate={"nll_by_loop": {0: 3.0}}))

    def test_nll_values_must_be_finite(self):
        for bad in (float("nan"), float("inf"), "worse", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.inspect(doc(candidate={"nll_by_loop": {1: 3.0, 2: bad}}))

    def test_describe_names_the_sides_and_any_findings(self):
        r = self.inspect(doc(baseline={"execution": "srp"}))
        text = looped_moe.describe(r)
        self.assertIn("dense-base", text)
        self.assertIn("FINDING: execution regimes differ", text)


if __name__ == "__main__":
    unittest.main()
