"""Offline unit tests for Dory 2.0 (dory2.py) and the WB #361 Async RL profiler.

Single-file, single-import-path, no GPU, no network: the two modules under
test are pure receipt validators and arithmetic.  Pins the six P0 review
findings (w71 + w16 on coreglass#255): empty-receipt fail-closed, staleness
as a step count, no floor before the threshold comparison, 128K context
enforcement, structured key errors, and the paper's C/B math with the Eq. 3
staleness formula.
"""

from __future__ import annotations

import importlib
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

dory2 = importlib.import_module("coreglass.dory2")
balance = importlib.import_module("coreglass.async_rl_balance")

FLAT = dory2.DEFAULT_CONTEXT_TOKENS


class approx:
    """`value == approx(expected)` holds within one part in a million: the tolerance these comparisons had from pytest."""

    def __init__(self, expected):
        self.expected = expected

    def __eq__(self, value):
        return math.isclose(value, self.expected, rel_tol=1e-6, abs_tol=1e-12)

    def __repr__(self):
        return f"approx({self.expected!r})"


def _flat_diffs(n):
    return [0.0] * n


def _picture(schedule, tokens, max_diff=0.0, mean_diff=0.0):
    return {"schedule": schedule, "tokens": tokens, "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff}


# --- Dory 2.0 GDP drift -------------------------------------------------------


class TestGdpDrift(unittest.TestCase):
    def test_agreeing_schedules_are_clean(self):
        report = dory2.check_gdp_drift(
            _picture("single", FLAT), _picture("chunked", FLAT, 0.0, 0.0))
        assert report["schema"] == dory2.GDP_SCHEMA
        assert report["findings"] == []
        assert report["tokens"] == FLAT

    def test_disagreeing_max_is_a_chunking_artifact(self):
        single = _picture("single", FLAT, 0.5, 0.25)
        chunked = _picture("chunked", FLAT, 0.9, 0.45)
        report = dory2.check_gdp_drift(single, chunked)
        rules = [f["rule"] for f in report["findings"]]
        assert rules == [dory2.RULE_CHUNKED_MISMATCH, dory2.RULE_CHUNKED_MISMATCH]
        assert report["findings"][0]["single"] == 0.5
        assert report["findings"][0]["chunked"] == 0.9
        assert report["findings"][1]["detail"].startswith("mean_abs_diff")

    def test_partial_coverage_at_128k(self):
        single = _picture("single", dory2.DEFAULT_CONTEXT_TOKENS)
        chunked = _picture("chunked", 64)
        report = dory2.check_gdp_drift(single, chunked)
        assert [f["rule"] for f in report["findings"]] == [dory2.RULE_PARTIAL_COVERAGE]
        assert "cannot certify" in report["findings"][0]["detail"]

    def test_a_three_token_receipt_cannot_certify_128k(self):
        # Fix 4: DEFAULT_CONTEXT_TOKENS is enforced - a small receipt is a
        # finding, not a clean pass.
        report = dory2.check_gdp_drift(_picture("single", 3), _picture("chunked", 3))
        assert [f["rule"] for f in report["findings"]] == [dory2.RULE_CONTEXT_UNDER_RUN]
        assert report["findings"][0]["tokens"] == 3
        assert report["findings"][0]["required_tokens"] == dory2.DEFAULT_CONTEXT_TOKENS
        assert "did not run at the context length" in report["findings"][0]["detail"]

    def test_small_fixtures_may_opt_out_explicitly(self):
        report = dory2.check_gdp_drift(_picture("single", 3), _picture("chunked", 3),
                                       required_tokens=None)
        assert report["findings"] == []

    def test_swapped_drift_vectors_fail_elementwise(self):
        # Fix 2 (w7W): a reordering has the same max and mean, so the scalar
        # comparison alone silently passes a swapped-drift vector.
        single = dory2.gdp_drift_single([0.0, 0.9, 0.0, 0.1])
        chunked = dory2.gdp_drift_chunked([0.9, 0.0, 0.1, 0.0], chunk=2)
        assert single["max_abs_diff"] == chunked["max_abs_diff"]
        assert single["mean_abs_diff"] == chunked["mean_abs_diff"]
        report = dory2.check_gdp_drift(single, chunked, required_tokens=None)
        assert dory2.RULE_TOKEN_MISMATCH in [f["rule"] for f in report["findings"]]
        mismatch = next(f for f in report["findings"]
                        if f["rule"] == dory2.RULE_TOKEN_MISMATCH)
        assert mismatch["token"] == 0
        assert "max and mean agree" in mismatch["detail"]

    def test_matching_vectors_stay_elementwise_clean(self):
        report = dory2.check_gdp_drift(
            dory2.gdp_drift_single([0.0, 1e-5, 2e-5, 1e-5]),
            dory2.gdp_drift_chunked([0.0, 1e-5, 2e-5, 1e-5], chunk=2),
            required_tokens=None)
        assert report["findings"] == []

    def test_chunk_must_divide_the_span(self):
        with self.assertRaisesRegex(dory2.DoryError, "divisible"):
            dory2.gdp_drift_chunked(_flat_diffs(10), chunk=3)

    def test_schedule_labels_are_validated(self):
        single = _picture("chunked", FLAT)
        with self.assertRaisesRegex(dory2.DoryError, "single picture"):
            dory2.check_gdp_drift(single, _picture("chunked", FLAT))

    def test_nonfinite_diffs_are_refused(self):
        with self.assertRaisesRegex(dory2.DoryError, "finite"):
            dory2.gdp_drift_single([float("nan")])
        with self.assertRaisesRegex(dory2.DoryError, "finite"):
            dory2.gdp_drift_chunked([float("inf")], 1)

    def test_nonfinite_tolerance_cannot_pass_a_drift(self):
        # Every comparison is abs(diff) > tolerance: NaN or inf makes each
        # one False, so a drifting receipt used to read clean.
        single = _picture("single", 4, 0.5, 0.25)
        chunked = _picture("chunked", 4, 0.9, 0.45)
        for bad in (float("nan"), float("inf"), -1.0, True):
            with self.assertRaisesRegex(dory2.DoryError, "tolerance"):
                dory2.check_gdp_drift(single, chunked, tolerance=bad,
                                      required_tokens=None)

    def test_missing_picture_keys_are_structured_not_keyerror(self):
        # Fix 5: a missing key names itself in a DoryError, never a KeyError.
        with self.assertRaisesRegex(dory2.DoryError, "missing required key 'tokens'"):
            dory2.check_gdp_drift({"schedule": "single"}, _picture("chunked", FLAT))
        with self.assertRaisesRegex(dory2.DoryError, "missing required key 'max_abs_diff'"):
            dory2.check_gdp_drift({"schedule": "single", "tokens": FLAT},
                                  _picture("chunked", FLAT))

    def test_unvalidated_diffs_are_structured_not_typeerror(self):
        # A diffs vector is consumed raw by zip/abs: a non-list, a non-numeric
        # or NaN entry, or a length short of the declared span must be a
        # DoryError (CLI exit 2), never a TypeError traceback.
        good_chunked = dict(_picture("chunked", 4), diffs=[0.0] * 4)
        with self.assertRaisesRegex(dory2.DoryError, "finite"):
            dory2.check_gdp_drift(dict(_picture("single", 4), diffs=["x"] * 4),
                                  good_chunked)
        with self.assertRaisesRegex(dory2.DoryError, "finite"):
            dory2.check_gdp_drift(
                dict(_picture("single", 4), diffs=[0.0, float("nan"), 0.0, 0.0]),
                good_chunked)
        with self.assertRaisesRegex(dory2.DoryError, "must be a list"):
            dory2.check_gdp_drift(dict(_picture("single", 4), diffs={"0": 0.0}),
                                  good_chunked)
        with self.assertRaisesRegex(dory2.DoryError, "covers 2 tokens but declares 4"):
            dory2.check_gdp_drift(dict(_picture("single", 4), diffs=[0.0, 0.0]),
                                  good_chunked)

    def test_non_integer_tokens_are_structured_not_typeerror(self):
        with self.assertRaisesRegex(dory2.DoryError, "integer"):
            dory2.check_gdp_drift(dict(_picture("single", 4), tokens=4.5),
                                  _picture("chunked", 4))

    def test_nonfinite_tolerance_cannot_veto_every_finding(self):
        # abs(a - b) > tolerance is always False for a NaN or infinite
        # tolerance: without validation every disagreement audits clean.
        single = _picture("single", FLAT, 0.5, 0.25)
        chunked = _picture("chunked", FLAT, 0.9, 0.45)
        for bad in (float("nan"), float("inf"), float("-inf"), -0.5,
                    "wide", True, None):
            with self.assertRaisesRegex(dory2.DoryError, "tolerance"):
                dory2.check_gdp_drift(single, chunked, tolerance=bad)
        report = dory2.check_gdp_drift(single, chunked)
        assert [f["rule"] for f in report["findings"]][:2] == \
            [dory2.RULE_CHUNKED_MISMATCH] * 2

    def test_zero_tolerance_demands_exact_agreement(self):
        single = dict(_picture("single", 2, 1e-9, 1e-9), diffs=[0.0, 1e-9])
        chunked = dict(_picture("chunked", 2, 0.0, 0.0), diffs=[0.0, 0.0])
        report = dory2.check_gdp_drift(single, chunked, tolerance=0.0,
                                       required_tokens=None)
        rules = [f["rule"] for f in report["findings"]]
        assert dory2.RULE_CHUNKED_MISMATCH in rules
        assert dory2.RULE_TOKEN_MISMATCH in rules

    def test_required_tokens_is_none_or_a_positive_int(self):
        pictures = (_picture("single", 4), _picture("chunked", 4))
        # 0 does not quietly mean "no coverage check" - pass None for that
        for bad in (0, -1, 4.5, True, "128k"):
            with self.assertRaisesRegex(dory2.DoryError, "required_tokens"):
                dory2.check_gdp_drift(*pictures, required_tokens=bad)


# --- Dory 2.0 prefix-cache salt isolation -------------------------------------


class TestPrefixSaltIsolation(unittest.TestCase):
    def test_salts_differ_per_depth(self):
        salts = {d: dory2.salt_for_depth("base", d) for d in range(1, 13)}
        assert len(set(salts.values())) == 12

    def test_deterministic_and_depth_sensitive(self):
        assert dory2.salt_for_depth("base", 7) == dory2.salt_for_depth("base", 7)
        assert dory2.salt_for_depth("base", 7) != dory2.salt_for_depth("base", 8)
        assert dory2.salt_for_depth("other", 7) != dory2.salt_for_depth("base", 7)

    def test_clean_receipt_audits_clean(self):
        receipt = {
            "base_salt": "base",
            "depths": [1, 2, 3],
            "salts": {str(d): dory2.salt_for_depth("base", d) for d in (1, 2, 3)},
            "replays": [{"taken_at_depth": 2, "served_at_depth": 2}],
        }
        report = dory2.validate_prefix_salts(receipt)
        assert report["schema"] == dory2.SALT_SCHEMA
        assert report["findings"] == []

    def test_empty_receipt_fails_closed(self):
        # Fix 1: an empty receipt audits to a finding, not a clean pass.
        for empty in ({}, {"depths": [], "salts": {}, "replays": []},
                      {"depths": [], "salts": {}}):
            report = dory2.validate_prefix_salts(empty)
            assert [f["rule"] for f in report["findings"]] == \
                [dory2.RULE_RECEIPT_EMPTY]
            assert "fails closed" in report["findings"][0]["detail"]

    def test_cross_depth_replay_is_a_finding(self):
        receipt = {
            "base_salt": "base",
            "depths": [1, 2],
            "salts": {str(d): dory2.salt_for_depth("base", d) for d in (1, 2)},
            "replays": [{"taken_at_depth": 1, "served_at_depth": 2}],
        }
        report = dory2.validate_prefix_salts(receipt)
        rules = [f["rule"] for f in report["findings"]]
        assert rules == [dory2.RULE_CROSS_DEPTH_REUSE]
        assert report["findings"][0]["taken_at_depth"] == 1
        assert report["findings"][0]["served_at_depth"] == 2

    def test_unsalted_depth_and_wrong_derivation(self):
        receipt = {
            "base_salt": "base",
            "depths": [1, 2, 3],
            "salts": {"1": dory2.salt_for_depth("base", 1), "2": "forged"},
            "replays": [],
        }
        report = dory2.validate_prefix_salts(receipt)
        assert [f["rule"] for f in report["findings"]] == [
            dory2.RULE_DEPTH_UNSALTED, dory2.RULE_DEPTH_UNSALTED]
        assert "re-forged" in report["findings"][0]["detail"]
        assert "no derived salt" in report["findings"][1]["detail"]

    def test_salt_collision(self):
        receipt = {
            "depths": [1, 2],
            "salts": {"1": "same", "2": "same"},
            "replays": [],
        }
        report = dory2.validate_prefix_salts(receipt)
        assert dory2.RULE_SALT_COLLISION in [f["rule"] for f in report["findings"]]
        collision = next(f for f in report["findings"]
                         if f["rule"] == dory2.RULE_SALT_COLLISION)
        assert collision["depths"] == [1, 2]

    def test_malformed_receipts(self):
        with self.assertRaises(dory2.DoryError):
            dory2.validate_prefix_salts({"base_salt": "b", "depths": [1], "salts": []})
        with self.assertRaisesRegex(dory2.DoryError, "replay"):
            dory2.validate_prefix_salts({"base_salt": "b", "depths": [1],
                                         "salts": {"1": dory2.salt_for_depth("b", 1)},
                                         "replays": ["nope"]})


# --- WB #361 Async RL: paper math, Eq. 3 staleness ------------------------------


class TestAsyncRlPaperMath(unittest.TestCase):
    def _steps(self, n=12, train=1.0, rollout=1.0):
        return [{"train_step": train, "rollout_step": rollout} for _ in range(n)]

    def tmp(self):
        """A new empty folder that goes when the test is over."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return pathlib.Path(folder.name)

    def test_cb_are_concurrency_and_batch_counts_not_compute_bytes(self):
        # Fix 6: C/B are rollout concurrency and batch group counts.
        report = balance.profile(self._steps(), rollout_concurrency=4,
                                 batch_groups=2, queue_depth=0)
        assert report["cb_ratio"] == 2.0
        assert report["rollout_concurrency"] == 4
        assert report["batch_groups"] == 2
        assert "compute" not in report and "bytes" not in report

    def test_balance_point_is_the_node_ratio_max(self):
        # Fix 6: the balance point is the train-vs-rollout node ratio,
        # max(train_step, rollout_step) per step.
        steps = self._steps(3) + [{"train_step": 2.0, "rollout_step": 1.0}] + self._steps(8)
        report = balance.profile(steps, rollout_concurrency=1, batch_groups=1,
                                 queue_depth=0)
        assert report["balance_point"] == approx((3 * 1 + 2 + 8 * 1) / 12)
        assert report["per_step"][3]["bottleneck"] == "train"
        assert report["per_step"][3]["step_time"] == 2.0
        assert report["per_step"][0]["bottleneck"] == "train"  # tie -> train
        assert report["per_step"][1]["bottleneck"] == "train"

    def test_eq3_staleness_formula(self):
        # Fix 6: staleness = h + C/lambda + Q/lambda (Eq. 3), a step count.
        # lambda is the group admission rate in groups/step (one group per
        # pipeline step): h=1, C=4, Q=6 -> 1 + 4 + 6 = 11.
        report = balance.profile(self._steps(), rollout_concurrency=4,
                                 batch_groups=2, queue_depth=6, hook_overhead=1.0)
        assert report["staleness_exact"] == approx(11.0)
        assert report["staleness_steps"] == 11
        assert report["findings"] == []
        assert report["staleness_formula"].startswith("h + C/lambda + Q/lambda")

    def test_eq3_terms_are_dimensionless_steps(self):
        # Fix 1 (w7W): lambda must be groups/step, not 1/step_time - the old
        # code returned 21.0 for step_time=2s, C=4, Q=6, h=1 because the C
        # and Q terms came out in seconds and could not be added to h's
        # step count.
        slow = balance.profile([{"train_step": 2.0, "rollout_step": 2.0}] * 12,
                               rollout_concurrency=4, batch_groups=2,
                               queue_depth=6, hook_overhead=1.0)
        assert slow["staleness_exact"] == approx(11.0)
        assert slow["staleness_steps"] == 11
        # wall-clock lag is the step count times the step time, kept apart
        # from the step count itself.
        assert slow["wall_clock_estimate"] == approx(22.0)

    def test_staleness_is_a_step_count_never_seconds(self):
        # Fix 2: the report carries no seconds figure under the step-count
        # name; the only wall-clock figure is the labeled estimate.
        report = balance.profile(self._steps(), rollout_concurrency=4,
                                 batch_groups=2, queue_depth=6, hook_overhead=1.0)
        assert "staleness_seconds" not in report
        assert report["staleness_exact"] == approx(11.0)  # steps
        assert "wall_clock_estimate" in report
        assert report["wall_clock_estimate"] == approx(11.0)  # 1s steps

    def test_no_floor_before_the_ceiling_comparison(self):
        # Fix 3: 12.97 must fail a ceiling of 12; flooring first would hide it.
        steps = self._steps()  # lambda = 1
        report = balance.profile(steps, rollout_concurrency=2, batch_groups=2,
                                 queue_depth=10, hook_overhead=0.97,
                                 max_staleness=12)
        assert report["staleness_exact"] == approx(12.97)
        assert report["staleness_steps"] == 12  # floored only for the report
        assert [f["rule"] for f in report["findings"]] == [balance.RULE_OVER_STALE]

    def test_exactly_at_the_ceiling_is_clean(self):
        report = balance.profile(self._steps(), rollout_concurrency=2,
                                 batch_groups=2, queue_depth=10,
                                 hook_overhead=0.0, max_staleness=12)
        assert report["staleness_exact"] == approx(12.0)
        assert report["findings"] == []

    def test_missing_keys_are_structured_not_keyerror(self):
        # Fix 5: missing profile keys name themselves in a BalanceError.
        with self.assertRaisesRegex(balance.BalanceError, "steps\\[0\\] missing required key 'rollout_step'"):
            balance.profile([{"train_step": 1.0}], rollout_concurrency=1,
                            batch_groups=1, queue_depth=0)
        with self.assertRaisesRegex(balance.BalanceError, "missing required key 'steps'"):
            balance.profile({}, rollout_concurrency=1, batch_groups=1, queue_depth=0)

    def test_non_object_step_entries_fail_closed_not_typeerror(self):
        for bad_step in (None, 123, True, "train_step", ["train_step", "rollout_step"]):
            with self.subTest(bad_step=bad_step):
                with self.assertRaisesRegex(balance.BalanceError, r"steps\[0\] must be a JSON object"):
                    balance.profile([bad_step], rollout_concurrency=1,
                                    batch_groups=1, queue_depth=0)
        with self.assertRaisesRegex(balance.BalanceError, r"steps\[1\] must be a JSON object"):
            balance.profile([{"train_step": 1.0, "rollout_step": 1.0}, None],
                            rollout_concurrency=1, batch_groups=1, queue_depth=0)

        tmp_path = self.tmp()
        for name, bad_steps in (("null_step.json", [None]),
                                ("list_step.json", [["train_step", "rollout_step"]])):
            with self.subTest(cli=name):
                path = tmp_path / name
                path.write_text(json.dumps({"steps": bad_steps}))
                out = subprocess.run(
                    [sys.executable, "-m", "coreglass.async_rl_balance", str(path),
                     "--rollout-concurrency", "1", "--batch-groups", "1",
                     "--queue-depth", "0"],
                    capture_output=True, text=True, cwd=str(ROOT), check=False)
                assert out.returncode == 2
                assert out.stdout == ""
                payload = json.loads(out.stderr)
                assert payload["schema"] == balance.SCHEMA
                assert "steps[0] must be a JSON object" in payload["error"]
                assert "TypeError" not in out.stderr and "Traceback" not in out.stderr

    def test_max_staleness_refuses_bools_floats_and_nonfinite(self):
        steps = self._steps(1)
        for bad in (True, False, 0, -3, 12.9, 12.0, float("nan"),
                    float("inf"), float("-inf"), None, "12"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(balance.BalanceError, "max_staleness must be an integer >= 1"):
                    balance.profile(steps, rollout_concurrency=1, batch_groups=1,
                                    queue_depth=0, max_staleness=bad)
        report = balance.profile(steps, rollout_concurrency=2, batch_groups=1,
                                 queue_depth=0, max_staleness=1)
        assert [f["rule"] for f in report["findings"]] == [balance.RULE_OVER_STALE]

    def test_mean_remains_finite_when_sum_would_overflow(self):
        steps = [{"train_step": 1e308, "rollout_step": 1.0},
                 {"train_step": 1.0, "rollout_step": 1.6e308}]
        report = balance.profile(steps, rollout_concurrency=1, batch_groups=1,
                                 queue_depth=0)
        assert report["findings"] == []
        assert report["step_time"] == approx(1.3e308)
        assert report["wall_clock_estimate"] == report["step_time"]

    def test_unrepresentable_values_fail_closed(self):
        for case, timing, c, b, q, field in [
            ("ratio-overflow", 1, 1, 1e-310, 0, "cb_ratio"),
            ("staleness-overflow", 1, 1e308, 1, 1e308, "staleness_exact"),
            ("wall-clock-overflow", 1e308, 2, 1, 0, "wall_clock_estimate"),
            ("huge-integer", 10**400, 1, 1, 0, "steps[0].train_step"),
        ]:
            with self.subTest(case):
                tmp_path = self.tmp()
                steps = [{"train_step": timing, "rollout_step": 1}]
                with self.assertRaises(balance.BalanceError) as error:
                    balance.profile(steps, rollout_concurrency=c, batch_groups=b, queue_depth=q)
                assert field in str(error.exception)
                assert "finite" in str(error.exception)

                path = tmp_path / "overflow.json"
                path.write_text(json.dumps({"steps": steps}))
                out = subprocess.run(
                    [sys.executable, "-m", "coreglass.async_rl_balance", str(path),
                     "--rollout-concurrency", str(c), "--batch-groups", str(b),
                     "--queue-depth", str(q)],
                    capture_output=True, text=True, cwd=str(ROOT), check=False)
                assert out.returncode == 2
                assert out.stdout == ""
                assert json.loads(out.stderr) == {"schema": balance.SCHEMA, "error": str(error.exception)}

    def test_gdp_diff_whole_number_past_the_float_range_is_a_dory_error(self):
        # _float's isfinite ran only on floats, so a JSON whole number one past
        # the float range passed validation and OverflowErrored later at the
        # first float conversion — the CLI reported an unreadable receipt
        # instead of this malformed-row error.
        with self.assertRaisesRegex(dory2.DoryError, "finite"):
            dory2.gdp_drift_single([10 ** 400, 1.0])
        with self.assertRaisesRegex(dory2.DoryError, "finite"):
            dory2.gdp_drift_chunked([10 ** 400, 1.0], 2)

    def test_cli_exit_codes_and_errors(self):
        tmp_path = self.tmp()
        clean = tmp_path / "clean.json"
        clean.write_text(json.dumps({"steps": self._steps()}))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.async_rl_balance", str(clean),
             "--rollout-concurrency", "4", "--batch-groups", "2",
             "--queue-depth", "6", "--hook-overhead", "1.0"],
            capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 0
        assert json.loads(out.stdout)["staleness_exact"] == approx(11.0)

        stale = tmp_path / "stale.json"
        stale.write_text(json.dumps({"steps": self._steps()}))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.async_rl_balance", str(stale),
             "--rollout-concurrency", "2", "--batch-groups", "2",
             "--queue-depth", "10", "--hook-overhead", "0.97"],
            capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 1
        assert balance.RULE_OVER_STALE in out.stderr

        broken = tmp_path / "broken.json"
        broken.write_text(json.dumps({"nope": True}))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.async_rl_balance", str(broken),
             "--rollout-concurrency", "1", "--batch-groups", "1",
             "--queue-depth", "0"],
            capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 2  # structured error, not a finding, not a traceback
        assert "missing required key 'steps'" in out.stderr
        assert "KeyError" not in out.stderr and "Traceback" not in out.stderr

        for name, content in (("absent.json", None), ("notjson.txt", "not json {"),
                              ("array.json", "[1, 2]")):
            path = tmp_path / name
            if content is not None:
                path.write_text(content)
            out = subprocess.run(
                [sys.executable, "-m", "coreglass.async_rl_balance", str(path),
                 "--rollout-concurrency", "1", "--batch-groups", "1",
                 "--queue-depth", "0"],
                capture_output=True, text=True, cwd=str(ROOT), check=False)
            assert out.returncode == 2, (name, out.returncode, out.stderr)
            assert '"error"' in out.stderr
            assert "Traceback" not in out.stderr

    def test_dory_cli_exit_codes(self):
        tmp_path = self.tmp()
        good = tmp_path / "gdp.json"
        good.write_text(json.dumps({
            "single": _picture("single", 3), "chunked": _picture("chunked", 3)}))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.dory2", str(good), "--kind", "gdp"],
            capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 1  # under-run finding at the default 128K
        assert dory2.RULE_CONTEXT_UNDER_RUN in out.stderr

        bad = tmp_path / "salt.json"
        bad.write_text(json.dumps({}))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.dory2", str(bad), "--kind", "salt"],
            capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 1  # fail-closed on the empty receipt
        assert dory2.RULE_RECEIPT_EMPTY in out.stderr

        missing = tmp_path / "missing.json"
        missing.write_text(json.dumps({"kind": "gdp"}))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.dory2", str(missing), "--kind", "gdp"],
            capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 2  # structured validation error, exit 2
        assert "missing required key 'single'" in out.stderr
        assert "KeyError" not in out.stderr and "Traceback" not in out.stderr

        for name, content in (("absent.json", None), ("notjson.txt", "not json {"),
                              ("array.json", "[1, 2]")):
            path = tmp_path / name
            if content is not None:
                path.write_text(content)
            out = subprocess.run(
                [sys.executable, "-m", "coreglass.dory2", str(path), "--kind", "salt"],
                capture_output=True, text=True, cwd=str(ROOT), check=False)
            assert out.returncode == 2, (name, out.returncode, out.stderr)
            assert '"error"' in out.stderr
            assert "Traceback" not in out.stderr


if __name__ == "__main__":
    unittest.main()
