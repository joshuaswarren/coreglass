"""bench-receipt: spread carried over from every cell, and a tampering audit per run (Workbook #320)."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import bench_receipt

CLEAR = {"tampering": "clear", "judge": "judge-1"}
FLAGGED = {"tampering": "flagged", "judge": "judge-1", "evidence": "queries the tests at run time"}


def cell(name, *scores, audit=CLEAR, **extra):
    return {"id": name, "runs": [{"id": f"r{i}", "score": s, "audit": audit} for i, s in enumerate(scores)], **extra}


def receipt(*cells):
    return {"schema": bench_receipt.SCHEMA, "benchmark": "demo", "cells": list(cells)}


def kinds(report):
    return [f["kind"] for f in report["findings"]]


class Spread(unittest.TestCase):
    def test_cells_that_cancel_out_still_count(self):
        # Each cell has a variance of 0.02, so sqrt(0.5^2 * 0.02 * 2) = 0.1. Both runs average 0.7.
        report = bench_receipt.check(receipt(cell("a", 0.6, 0.8), cell("b", 0.8, 0.6)))
        self.assertAlmostEqual(report["average"], 0.7)
        self.assertAlmostEqual(report["stdev"], 0.1)
        self.assertAlmostEqual(report["stderr"], 0.1 / 2**0.5)
        self.assertAlmostEqual(report["stdev_of_run_averages"], 0)
        self.assertTrue(report["ok"])

    def test_weights_are_scaled_to_one_and_squared(self):
        # Weights 0.75 and 0.25, variances 0.02 and 0.08: 0.5625 * 0.02 + 0.0625 * 0.08 = 0.01625.
        report = bench_receipt.check(receipt(cell("a", 0.6, 0.8, weight=3), cell("b", 0.2, 0.6, weight=1)))
        self.assertEqual([c["weight"] for c in report["cells"]], [0.75, 0.25])
        self.assertAlmostEqual(report["average"], 0.75 * 0.7 + 0.25 * 0.4)
        self.assertAlmostEqual(report["stdev"], 0.01625**0.5)

    def test_standard_error_uses_each_cells_own_run_count(self):
        report = bench_receipt.check(receipt(cell("a", 0.6, 0.8), cell("b", 1, 2, 3, 4)))
        self.assertAlmostEqual(report["stderr"], (0.25 * 0.02 / 2 + 0.25 * (5 / 3) / 4) ** 0.5)
        self.assertIsNone(report["stdev_of_run_averages"])  # the cells do not share their runs

    def test_one_run_gives_no_spread_instead_of_zero(self):
        report = bench_receipt.check(receipt(cell("a", 0.6, 0.8), cell("b", 0.5)))
        self.assertAlmostEqual(report["average"], 0.6)
        self.assertEqual((report["stdev"], report["stderr"], report["cells"][1]["stdev"]), (None, None, None))
        self.assertEqual(kinds(report), ["spread-not-measured"])


class Audit(unittest.TestCase):
    def test_states(self):
        for audit, state in (
            (None, "not-audited"), (CLEAR, "clear"), (FLAGGED, "needs-review"),
            ({**FLAGGED, "review": "pending"}, "needs-review"),
            ({**FLAGGED, "review": "confirmed", "reviewer": "lab"}, "tampered"),
            ({**FLAGGED, "review": "dismissed", "reviewer": "lab"}, "dismissed"),
        ):
            with self.subTest(state=state):
                self.assertEqual(bench_receipt.audit_state(audit), state)

    def test_contradictions_are_refused(self):
        for audit in ({}, "clear", {"tampering": "clear"}, {"tampering": "maybe", "judge": "j"},
                      {"tampering": False, "judge": "j"}, {**CLEAR, "judge": " "}, {**CLEAR, "evidence": "x"},
                      {**CLEAR, "review": "confirmed"}, {"tampering": "flagged", "judge": "j"},
                      {**FLAGGED, "review": "confirmed"}, {**FLAGGED, "review": "yes", "reviewer": "lab"},
                      {**FLAGGED, "score": 1}):
            with self.subTest(audit=audit), self.assertRaises(ValueError):
                bench_receipt.audit_state(audit)

    def with_audit(self, audit):
        doc = receipt(cell("a", 0.4, 0.6, 0.8))
        doc["cells"][0]["runs"][2]["audit"] = audit
        return bench_receipt.check(doc)

    def test_a_flagged_run_stays_in_until_a_person_decides(self):
        report = self.with_audit(FLAGGED)
        self.assertEqual((kinds(report), report["audit"], report["ok"]), (["needs-review"], "needs-review", False))
        self.assertAlmostEqual(report["average"], 0.6)

        report = self.with_audit({**FLAGGED, "review": "confirmed", "reviewer": "lab"})
        self.assertEqual((kinds(report), report["audit"], report["ok"]), (["tampered"], "tampered", False))
        self.assertAlmostEqual(report["average"], 0.5)
        self.assertEqual((report["cells"][0]["runs"], report["cells"][0]["counted"]), (3, 2))

        report = self.with_audit({**FLAGGED, "review": "dismissed", "reviewer": "lab"})
        self.assertEqual((kinds(report), report["audit"], report["ok"]), ([], "clear", True))
        self.assertAlmostEqual(report["average"], 0.6)

    def test_a_missing_audit_is_not_a_pass(self):
        report = self.with_audit(None)
        self.assertEqual((kinds(report), report["audit"], report["ok"]), (["not-audited"], "not-audited", False))
        self.assertIn("1 of 3 runs", report["findings"][0]["detail"])

    def test_the_worst_state_names_the_receipt(self):
        doc = receipt(cell("a", 1, 2, audit=None), cell("b", 1, 2, audit=FLAGGED))
        self.assertEqual(bench_receipt.check(doc)["audit"], "needs-review")

    def test_no_average_when_a_cell_loses_every_run(self):
        gone = cell("b", 0.9, audit={**FLAGGED, "review": "confirmed", "reviewer": "lab"})
        report = bench_receipt.check(receipt(cell("a", 0.6, 0.8), gone))
        self.assertEqual((report["average"], report["stdev"]), (None, None))
        self.assertEqual(kinds(report), ["tampered", "no-average"])

    def test_a_cell_losing_every_run_does_not_crash_the_cache_check(self):
        # cache honesty counts tampered runs, but scores_by_cell only keeps the
        # counted ones - indexing [0] on an all-tampered cell used to IndexError
        gone = cell("b", 0.9, 1.0, audit={**FLAGGED, "review": "confirmed", "reviewer": "lab"})
        doc = receipt(cell("a", 0.6, 0.8), gone)
        doc["page_cache"] = True
        report = bench_receipt.check(doc)
        self.assertIsNone(report["average"])
        # cell a's clean runs show an unexplained gain under page_cache=True,
        # so the warm-drift suspicion fires alongside the tamper findings
        self.assertEqual(kinds(report), ["tampered", "tampered", "page-cache", "no-average"])

    def test_one_kept_run_has_no_drift_to_compare(self):
        doc = receipt(cell("a", 1.0, 2.0, audit=CLEAR))
        doc["page_cache"] = True
        doc["cells"][0]["runs"][1]["audit"] = {**FLAGGED, "review": "confirmed", "reviewer": "lab"}
        report = bench_receipt.check(doc)
        self.assertNotIn("page-cache", kinds(report))
        self.assertEqual(kinds(report), ["tampered", "spread-not-measured"])

    def test_warm_drift_suspicion_flags_a_gain_nothing_else_explains(self):
        doc = receipt(cell("a", 1.0, 1.2))
        doc["page_cache"] = True
        report = bench_receipt.check(doc)
        self.assertEqual(kinds(report), ["page-cache"])
        self.assertEqual(report["audit"], "needs-review")
        self.assertFalse(report["ok"])

    def test_mixed_cache_declarations_are_always_an_artefact(self):
        runs = [{"id": f"r{i}", "score": s, "audit": CLEAR} for i, s in enumerate((0.6, 0.8))]
        runs[0]["cache"] = {"f_nocache": True}
        doc = receipt({"id": "a", "runs": runs})
        doc["page_cache"] = True
        report = bench_receipt.check(doc)
        self.assertIn("page-cache", kinds(report))


class Cli(unittest.TestCase):
    def run_cli(self, doc, *argv):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    cli.main(["bench-receipt", str(path), *argv])
                    code = 0
                except SystemExit as exc:
                    code = exc.code or 0
        return code, out.getvalue()

    def test_exit_codes(self):
        good = receipt(cell("a", 0.6, 0.8), cell("b", 0.8, 0.6))
        code, out = self.run_cli(good)
        self.assertEqual(code, 0)
        self.assertIn("average 0.7, standard deviation 0.1, standard error 0.07071, tampering audit clear", out)
        self.assertEqual(json.loads(self.run_cli(good, "--json")[1])["schema"], bench_receipt.REPORT_SCHEMA)
        self.assertEqual(self.run_cli(receipt(cell("a", 1, 2, audit=FLAGGED)))[0], 1)

    def test_bad_receipts_exit_2(self):
        good = receipt(cell("a", 1, 2))
        for name, bad in {
            "not json": "{", "not an object": [], "wrong schema": {**good, "schema": "x"}, "no cells": receipt(),
            "unknown key": {**good, "sigma": 1}, "same cell twice": receipt(cell("a", 1), cell("a", 2)),
            "no runs": receipt(cell("a")), "score is text": receipt(cell("a", "1")), "score is NaN": receipt(cell("a", float("nan"))),
            "score is a bool": receipt(cell("a", True)), "zero weight": receipt(cell("a", 1, weight=0)),
            "weight on one cell only": receipt(cell("a", 1, weight=1), cell("b", 1)), "cell is text": receipt("a"),
            "same run twice": receipt({"id": "a", "runs": [{"id": "r", "score": 1}, {"id": "r", "score": 2}]}),
        }.items():
            with self.subTest(name):
                self.assertEqual(self.run_cli(bad)[0], 2)


if __name__ == "__main__":
    unittest.main()
