"""Workbook #343 dataset QC gate pins: the four checks, the unknown-stays-
unknown rule, the fail-closed empty dataset, and the malformed-row refusals.
"""

import unittest

from coreglass import dataset_qc


def row(**over):
    base = {"task_id": "t1", "passed": True, "deps": [], "executed": True,
            "thinking_visible": 120.0, "thinking_billed": 150.0}
    base.update(over)
    return base


class AdvertisedFailures(unittest.TestCase):
    def test_failed_row_with_positive_adv_flags(self):
        ok, reasons, stats = dataset_qc.gate([row(passed=False, adv=3)])
        self.assertFalse(ok)
        self.assertEqual(stats["advertised_failures"], 1)
        self.assertTrue(any("advertised failures" in r for r in reasons))

    def test_passing_row_and_zero_adv_and_missing_pass_stay_quiet(self):
        rows = [row(adv=2), row(passed=False, adv=0, task_id="t2"),
                row(passed=None, adv=5, task_id="t3")]
        ok, _, stats = dataset_qc.gate(rows)
        self.assertTrue(ok)
        self.assertEqual(stats["advertised_failures"], 0)

    def test_budget_can_be_raised(self):
        ok, _, stats = dataset_qc.gate([row(passed=False, adv=1)],
                                       max_advertised_failures=1)
        self.assertTrue(ok)
        self.assertEqual(stats["advertised_failures"], 1)


class MissingDeps(unittest.TestCase):
    def test_dangling_dep_flags_and_fraction_counts_dep_rows_only(self):
        rows = [row(task_id="a", deps=["b", "missing"]),
                row(task_id="b", deps=["a"]),
                row(task_id="c", deps=["a"]),
                row(task_id="d", deps=None, passed=True)]  # no deps field: optional
        ok, reasons, stats = dataset_qc.gate(rows)
        self.assertFalse(ok)
        self.assertEqual((stats["dep_rows"], stats["dangling_dep_rows"]), (3, 1))
        self.assertAlmostEqual(stats["missing_dep_frac"], 1 / 3)
        self.assertTrue(any("missing-dep fraction" in r for r in reasons))

    def test_all_resolved_passes(self):
        ok, _, stats = dataset_qc.gate([row(task_id="a", deps=[]),
                                        row(task_id="b", deps=["a"])])
        self.assertTrue(ok)
        self.assertEqual(stats["missing_dep_frac"], 0.0)

    def test_malformed_deps_flags_by_name(self):
        ok, reasons, _ = dataset_qc.gate([row(task_id="a", deps="b")])
        self.assertFalse(ok)
        self.assertTrue(any("deps must be a list" in r for r in reasons))


class Unexecuted(unittest.TestCase):
    def test_executed_false_and_disclaimer_both_count(self):
        rows = [row(), row(executed=False, task_id="t2"),
                row(disclaimer="synthetic backfill, not run", task_id="t3"),
                row(task_id="t4")]
        ok, reasons, stats = dataset_qc.gate(rows)
        self.assertEqual(stats["unexecuted_rows"], 2)
        self.assertAlmostEqual(stats["unexecuted_rate"], 0.5)
        self.assertFalse(ok)  # 0.5 > the 0.05 default
        self.assertTrue(any("unexecuted-disclaimer rate" in r for r in reasons))

    def test_empty_disclaimer_string_is_not_a_disclaimer(self):
        ok, _reasons, stats = dataset_qc.gate([row(disclaimer="  ")])
        self.assertTrue(ok)
        self.assertEqual(stats["unexecuted_rows"], 0)


class ThinkingRatio(unittest.TestCase):
    def test_ratio_above_one_flags(self):
        ok, reasons, _ = dataset_qc.gate([row(thinking_visible=200.0, thinking_billed=150.0)])
        self.assertFalse(ok)
        self.assertTrue(any("ratio" in r for r in reasons))

    def test_ratio_one_and_below_pass(self):
        ok, _, stats = dataset_qc.gate([row(thinking_visible=150.0, thinking_billed=150.0),
                                        row(task_id="t2", thinking_visible=10.0, thinking_billed=150.0)])
        self.assertTrue(ok)
        self.assertEqual(stats["max_thinking_ratio"], 1.0)

    def test_zero_billed_with_visible_thinking_is_unmeasured_spend(self):
        ok, reasons, stats = dataset_qc.gate([row(thinking_visible=90.0, thinking_billed=0)])
        self.assertFalse(ok)
        self.assertEqual(stats["zero_billed_rows"], 1)
        self.assertTrue(any("unmeasured spend" in r for r in reasons))

    def test_zero_billed_with_no_visible_thinking_is_fine(self):
        ok, _, stats = dataset_qc.gate([row(thinking_visible=0.0, thinking_billed=0)])
        self.assertTrue(ok)
        self.assertEqual(stats["zero_billed_rows"], 0)

    def test_missing_either_field_stays_unknown(self):
        ok, _, stats = dataset_qc.gate([row(),
                                        row(task_id="t2", thinking_visible=10.0, thinking_billed=None),
                                        row(task_id="t3", thinking_visible=None, thinking_billed=10.0)])
        self.assertTrue(ok)
        self.assertEqual(stats["thinking_rows"], 1)  # only the complete row counts

    def test_bool_and_nan_counts_are_malformed_not_numbers(self):
        ok, reasons, stats = dataset_qc.gate([row(thinking_visible=True),
                                              row(task_id="t2", thinking_billed=float("nan"))])
        self.assertFalse(ok)
        self.assertEqual(stats["thinking_rows"], 0)
        self.assertEqual(stats["malformed_rows"], 2)


class MalformedFields(unittest.TestCase):
    """w71 CHANGES: a present-but-nonsense field is reported, never silent."""

    def test_passed_that_is_not_a_bool_is_malformed(self):
        for bad in ("false", 0):
            ok, reasons, stats = dataset_qc.gate([row(passed=bad, adv=3)])
            self.assertFalse(ok)
            self.assertEqual(stats["advertised_failures"], 0)  # not evidence, malformed
            self.assertTrue(any("passed must be true or false" in r for r in reasons))

    def test_executed_that_is_not_a_bool_is_malformed(self):
        for bad in ("false", 0):
            ok, reasons, _ = dataset_qc.gate([row(executed=bad)])
            self.assertFalse(ok)
            self.assertTrue(any("executed must be true or false" in r for r in reasons))

    def test_non_text_disclaimer_is_malformed(self):
        for bad in (["not run"], True):
            ok, reasons, _ = dataset_qc.gate([row(disclaimer=bad)])
            self.assertFalse(ok)
            self.assertTrue(any("disclaimer must be text" in r for r in reasons))

    def test_negative_thinking_count_flags_even_when_the_other_side_is_missing(self):
        ok, reasons, stats = dataset_qc.gate([row(thinking_visible=None, thinking_billed=-5)])
        self.assertFalse(ok)
        self.assertEqual(stats["thinking_rows"], 0)
        self.assertTrue(any("must be >= 0" in r for r in reasons))

    def test_non_string_task_id_is_malformed_without_a_traceback(self):
        ok, reasons, _ = dataset_qc.gate([row(task_id=["t1", "t2"], passed=False, adv=1)])
        self.assertFalse(ok)
        self.assertTrue(any("task_id must be a string" in r for r in reasons))

    def test_huge_integer_counts_are_malformed_without_a_traceback(self):
        huge = 10 ** 400
        ok, reasons, stats = dataset_qc.gate([
            row(thinking_visible=1.0, thinking_billed=huge),
            row(task_id="t2", thinking_visible=huge, thinking_billed=1.0),
            row(task_id="t3", passed=False, adv=huge),
        ])
        self.assertFalse(ok)
        self.assertEqual(stats["malformed_rows"], 3)
        # the third row's plain 120/150 pair is still a valid thinking row;
        # only its adv is malformed
        self.assertEqual(stats["thinking_rows"], 1)

    def test_zero_visible_with_positive_billed_is_accounted_not_drift(self):
        # the corrected contract: the ratio range is [0, 1]; 0 records billed
        # thinking without visible output rather than accounting drift
        ok, _, stats = dataset_qc.gate([row(thinking_visible=0.0, thinking_billed=100)])
        self.assertTrue(ok)
        self.assertEqual(stats["max_thinking_ratio"], 0.0)


class FailClosed(unittest.TestCase):
    def test_empty_dataset_refuses(self):
        ok, reasons, stats = dataset_qc.gate([])
        self.assertFalse(ok)
        self.assertEqual(stats["rows"], 0)
        self.assertTrue(any("no rows" in r for r in reasons))

    def test_non_object_row_flags(self):
        ok, reasons, _ = dataset_qc.gate([row(), "junk"])
        self.assertFalse(ok)
        self.assertTrue(any("not an object" in r for r in reasons))


if __name__ == "__main__":
    unittest.main()
