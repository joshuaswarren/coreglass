"""Offline unit tests for Dory 2.0 (dory2.py) and the WB #361 Async RL profiler.

Single-file, single-import-path, no GPU, no network: the two modules under
test are pure receipt validators and arithmetic (Joshua #17609 directive:
run ONLY this file on Jarvis).
"""

from __future__ import annotations

import importlib
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

dory2 = importlib.import_module("coreglass.dory2")
balance = importlib.import_module("coreglass.async_rl_balance")


# --- Dory 2.0 GDP drift -------------------------------------------------------


def _flat_diffs(n):
    return [0.0] * n


class TestGdpDrift:
    def test_agreeing_schedules_are_clean(self):
        single = dory2.gdp_drift_single([0.0, 1e-5, 2e-5])
        chunked = dory2.gdp_drift_chunked([0.0, 1e-5, 2e-5], chunk=1)
        report = dory2.check_gdp_drift(single, chunked)
        assert report["schema"] == dory2.GDP_SCHEMA
        assert report["findings"] == []
        assert report["tokens"] == 3

    def test_disagreeing_max_is_a_chunking_artifact(self):
        single = dory2.gdp_drift_single([0.0, 0.5])
        chunked = dory2.gdp_drift_chunked([0.0, 0.9], chunk=1)
        report = dory2.check_gdp_drift(single, chunked, tolerance=1e-3)
        rules = [f["rule"] for f in report["findings"]]
        assert rules == [dory2.RULE_CHUNKED_MISMATCH, dory2.RULE_CHUNKED_MISMATCH]
        assert report["findings"][0]["single"] == 0.5
        assert report["findings"][0]["chunked"] == 0.9
        assert report["findings"][1]["detail"].startswith("mean_abs_diff")

    def test_partial_coverage_at_128k(self):
        single = dory2.gdp_drift_single(_flat_diffs(dory2.DEFAULT_CONTEXT_TOKENS))
        chunked = dory2.gdp_drift_chunked(_flat_diffs(64), chunk=8)
        report = dory2.check_gdp_drift(single, chunked)
        assert [f["rule"] for f in report["findings"]] == [dory2.RULE_PARTIAL_COVERAGE]
        assert "cannot certify" in report["findings"][0]["detail"]

    def test_chunk_must_divide_the_span(self):
        with pytest.raises(dory2.DoryError, match="divisible"):
            dory2.gdp_drift_chunked(_flat_diffs(10), chunk=3)

    def test_schedule_labels_are_validated(self):
        single = dory2.gdp_drift_single([0.0])
        single["schedule"] = "chunked"
        with pytest.raises(dory2.DoryError, match="single picture"):
            dory2.check_gdp_drift(single, dory2.gdp_drift_chunked([0.0], 1))

    def test_nonfinite_diffs_are_refused(self):
        with pytest.raises(dory2.DoryError, match="finite"):
            dory2.gdp_drift_single([float("nan")])
        with pytest.raises(dory2.DoryError, match="finite"):
            dory2.gdp_drift_chunked([float("inf")], 1)


# --- Dory 2.0 prefix-cache salt isolation -------------------------------------


class TestPrefixSaltIsolation:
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
        rules = [f["rule"] for f in report["findings"]]
        assert dory2.RULE_SALT_COLLISION in rules
        assert report["findings"][0]["depths"] == [1, 2]

    def test_malformed_receipts(self):
        with pytest.raises(dory2.DoryError):
            dory2.validate_prefix_salts({"base_salt": "b", "depths": [1], "salts": []})
        with pytest.raises(dory2.DoryError, match="replay"):
            dory2.validate_prefix_salts({"base_salt": "b", "depths": [1],
                                         "salts": {"1": dory2.salt_for_depth("b", 1)},
                                         "replays": ["nope"]})


# --- WB #361 Async RL balance & staleness --------------------------------------


class TestAsyncRlBalance:
    def test_twelve_step_balanced_schedule_is_clean(self):
        steps = [{"compute": 1.0, "bytes": 0.4} for _ in range(12)]
        report = balance.profile(steps, shipping_wait=2.0)
        assert report["schema"] == balance.SCHEMA
        assert report["steps"] == 12
        assert report["balance_step"] == 1
        assert report["findings"] == []
        assert report["staleness_steps"] == 2

    def test_balance_point_lands_late_when_transport_is_heavy(self):
        steps = [{"compute": 0.5, "bytes": 1.0} for _ in range(4)] + \
                [{"compute": 2.0, "bytes": 0.5} for _ in range(8)]
        report = balance.profile(steps, shipping_wait=1.0)
        # cumulative compute passes cumulative bytes first at step 6:
        # after 4 transport-heavy steps C=2.0/B=4.0, step 5 is 4.0 vs 4.5, step 6 6.0 vs 5.0
        assert report["balance_step"] == 6
        assert report["per_step"][5]["compute_bound"] is True
        assert report["per_step"][4]["compute_bound"] is False

    def test_never_balances_is_a_finding(self):
        steps = [{"compute": 0.5, "bytes": 2.0} for _ in range(12)]
        report = balance.profile(steps, shipping_wait=1.0)
        assert [f["rule"] for f in report["findings"]] == [balance.RULE_NEVER_BALANCES]
        assert report["balance_point"] is None

    def test_littles_law_staleness_over_ceiling(self):
        steps = [{"compute": 1.0, "bytes": 0.4} for _ in range(12)]
        report = balance.profile(steps, shipping_wait=30.0, max_staleness=12)
        rules = [f["rule"] for f in report["findings"]]
        assert rules == [balance.RULE_OVER_STALE]
        assert report["findings"][0]["staleness_steps"] == 30
        assert report["staleness_seconds"] == 30.0

    def test_staleness_floor_is_integral(self):
        steps = [{"compute": 1.0, "bytes": 0.4} for _ in range(12)]
        report = balance.profile(steps, shipping_wait=2.75)
        assert report["staleness_seconds"] == 2.75
        assert report["staleness_steps"] == 2  # int() floor

    def test_empty_and_malformed_steps(self):
        with pytest.raises(balance.BalanceError, match="non-empty"):
            balance.profile([], shipping_wait=1.0)
        with pytest.raises(balance.BalanceError, match="positive"):
            balance.profile([{"compute": 0.0, "bytes": 1.0}], shipping_wait=1.0)
        with pytest.raises(balance.BalanceError, match="finite"):
            balance.profile([{"compute": float("nan"), "bytes": 1.0}], shipping_wait=1.0)
        with pytest.raises(balance.BalanceError, match="positive"):
            balance.profile([{"compute": 1.0, "bytes": 1.0}], shipping_wait=0.0)

    def test_cli_json_and_exit_codes(self, tmp_path):
        steps = [{"compute": 1.0, "bytes": 0.4} for _ in range(12)]
        clean = tmp_path / "clean.json"
        clean.write_text(json.dumps({"steps": steps}))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.async_rl_balance", str(clean),
             "--shipping-wait", "2.0"], capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 0
        parsed = json.loads(out.stdout)
        assert parsed["balance_step"] == 1
        assert "clean" in out.stderr

        stale = tmp_path / "stale.json"
        stale.write_text(json.dumps({"steps": steps}))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.async_rl_balance", str(stale),
             "--shipping-wait", "40.0"], capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 1
        assert balance.RULE_OVER_STALE in out.stderr

    def test_dory_cli_exit_codes(self, tmp_path):
        good = tmp_path / "gdp.json"
        good.write_text(json.dumps({
            "single": {"tokens": 2, "max_abs_diff": 0.0, "mean_abs_diff": 0.0,
                       "schedule": "single"},
            "chunked": {"tokens": 2, "max_abs_diff": 0.0, "mean_abs_diff": 0.0,
                        "schedule": "chunked", "chunks": 2},
        }))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.dory2", str(good), "--kind", "gdp"],
            capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 0

        bad = tmp_path / "salt.json"
        bad.write_text(json.dumps({
            "base_salt": "base", "depths": [1, 2],
            "salts": {str(d): dory2.salt_for_depth("base", d) for d in (1, 2)},
            "replays": [{"taken_at_depth": 1, "served_at_depth": 2}],
        }))
        out = subprocess.run(
            [sys.executable, "-m", "coreglass.dory2", str(bad), "--kind", "salt"],
            capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert out.returncode == 1
        assert dory2.RULE_CROSS_DEPTH_REUSE in out.stderr
