"""abba_stats guard pins: booleans are not numbers, and the bar math is honest.

The Winner's Curse gate refused NaN advantages but accepted True/False as the
numbers 1.0/0.0 — a boolean sigma shrank the paired bar to nothing while the
report kept printing True. Same rule as the rest of the fleet: a boolean is
protocol abuse, not a measurement. Also pins the bar/inflation arithmetic and
the finding boundary so the gate stays a gate.
"""
import math
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coreglass.abba_stats import stats, stats_text, AUDIT_SCHEMA  # noqa: E402


class TestAbbaStatsGuards(unittest.TestCase):
    def test_bool_sigma_and_advantage_are_refused_by_name(self):
        for kwargs in ({"sigma": True}, {"sigma": False},
                       {"sigma": 1.0, "advantage": True}, {"sigma": 1.0, "advantage": False},
                       {"alpha": True}, {"alpha": False}):
            try:
                stats(4, **kwargs)
            except ValueError as error:
                assert "must be" in str(error), kwargs
            else:  # pragma: no cover - the pin
                raise AssertionError(f"boolean accepted as a number: {kwargs}")


    def test_trials_and_numeric_bounds(self):
        for kwargs in ({"trials": 1}, {"trials": True}, {"trials": 2.0},
                       {"alpha": 0.0}, {"alpha": 1.0}, {"sigma": 0.0}, {"sigma": math.inf},
                       {"sigma": 1.0, "advantage": math.nan}, {"sigma": 1.0, "advantage": math.inf}):
            try:
                stats(**kwargs) if "trials" in kwargs else stats(4, **kwargs)
            except ValueError:
                pass
            else:  # pragma: no cover - the pin
                raise AssertionError(f"out-of-range input accepted: {kwargs}")


    def test_bar_and_inflation_match_the_documented_math(self):
        report = stats(16, sigma=0.5, alpha=0.05)
        z = report["z_star"]
        assert report["comparisons"] == 15
        assert math.isclose(report["expected_winner_inflation"], 0.5 * math.sqrt(2 * math.log(16)),
                            rel_tol=1e-12)
        assert math.isclose(report["paired_bar"], 0.5 * z * math.sqrt(2), rel_tol=1e-12)


    def test_finding_fires_below_the_bar_and_not_above(self):
        below = stats(16, sigma=0.5, advantage=1.0)
        assert below["ok"] is False
        assert below["findings"][0]["kind"] == "advantage-below-winner-curse-bar"
        above = stats(16, sigma=0.5, advantage=4.0)   # bar for 16 trials is ~3.72 sigma-scaled
        assert above["ok"] is True and above["findings"] == []


    def test_sigma_only_report_has_no_bar_finding_and_ok_true(self):
        report = stats(8, sigma=1.0)
        assert report["ok"] is True and report["findings"] == []
        assert "bar" not in report            # 'bar' exists only with an advantage
        assert "paired_bar" in report         # but the sigma bar is always priced
        assert report["advantage"] is None


    def test_schema_and_text_render(self):
        report = stats(4, sigma=1.0, advantage=1.0)
        assert report["schema"] == AUDIT_SCHEMA
        text = stats_text(report)
        assert "best-of-4" in text and "FINDING" in text
        clean = stats_text(stats(4, sigma=1.0))
        assert "no findings" in clean and "FINDING" not in clean
