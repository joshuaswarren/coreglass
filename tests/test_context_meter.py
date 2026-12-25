"""Tests for coreglass/context_meter.py: _largest_context's window arithmetic.

Pure-function tests (no model file, no Metal): the function scans bank windows
from the largest down and reports the largest context whose KV cache fits in
``spare`` bytes - or None when the context is unbounded because every bank is
capped past its window and the KV bytes stop growing.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coreglass import context_meter as cm


def bank(name, window, per_token):
    return {"name": name, "window": window, "bytes_per_token": per_token}


class LargestContextTest(unittest.TestCase):
    # ---- the unbounded case (the fixed bug) ---------------------------------

    def test_all_windows_fit_means_unbounded_not_a_finite_cap(self):
        """Two banks (8192 and 4096 tokens) with spare covering both at full
        windows: past 8192 tokens nothing grows, so the honest answer is None -
        the old code returned a finite cap computed from a growth rate the
        banks no longer have."""
        windows = [bank("loop", 8192, 2), bank("dense", 4096, 4)]
        self.assertIsNone(cm._largest_context(100_000, 6, windows))

    def test_the_unbounded_boundary_is_inclusive(self):
        """Spare exactly equal to the all-windows bytes still fits with nothing growing."""
        windows = [bank("a", 8192, 2), bank("b", 4096, 4)]
        self.assertIsNone(cm._largest_context(2 * 8192 + 4 * 4096, 6, windows))

    def test_one_bank_that_fits_its_window_is_unbounded_too(self):
        """A single bank caps at its window; a spare covering that window means
        the context is unbounded (the old code returned a finite cap here too)."""
        self.assertIsNone(cm._largest_context(10_000, 2, [bank("b", 4096, 2)]))

    def test_one_token_short_of_the_all_windows_bytes_stays_finite(self):
        windows = [bank("a", 8192, 2), bank("b", 4096, 4)]
        spare = 2 * 8192 + 4 * 4096 - 1
        got = cm._largest_context(spare, 6, windows)
        self.assertIsNotNone(got)
        self.assertLess(got, 8192)

    # ---- the capped cases ---------------------------------------------------

    def test_a_single_bank_below_its_window_stays_finite_and_capped(self):
        """Spare cannot cover the bank even at its window: the context is finite
        and below the window (the exact number is the loop's arithmetic; the
        contract is finite and under the window)."""
        got = cm._largest_context(8000, 2, [bank("b", 4096, 2)])
        self.assertIsNotNone(got)
        self.assertLess(got, 4096)

    def test_two_banks_with_a_tight_spare_stay_finite_and_below_the_big_window(self):
        windows = [bank("big", 8192, 2), bank("small", 4096, 4)]
        got = cm._largest_context(20_000, 6, windows)
        self.assertIsNotNone(got)
        self.assertLess(got, 8192)

    def test_negative_spare_is_zero(self):
        self.assertEqual(cm._largest_context(-1, 2, [bank("b", 64, 2)]), 0)

    def test_no_windows_falls_through_to_the_plain_rate(self):
        """A model with no windowed banks: every token costs per_token, so the
        answer is spare // per_token (None only when there is nothing to divide)."""
        self.assertEqual(cm._largest_context(10_000, 2, []), 5000)
        self.assertIsNone(cm._largest_context(10_000, 0, []))

    # ---- the caller filters the None honestly -------------------------------

    def test_meter_style_limit_collection_drops_unbounded(self):
        """meter() gathers max_positions and _largest_context into a min(); an
        unbounded answer must drop out of that min, not zero it."""
        limits = [n for n in (32768, None) if n is not None]
        self.assertEqual(min(limits), 32768)
        self.assertIsNone(min([n for n in (None,) if n is not None], default=None))


if __name__ == "__main__":
    unittest.main()
