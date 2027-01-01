"""The numerics and rounding spec bundle, specs/bundles/numerics.json, is present, matches the spec and has an age limit.

The CI job `coreglass-numeric-spec` runs tools.ci.numeric_spec_bundle --check against the clock. These tests give the
day themselves, so that only that job, and not the test suite, goes red when the refresh window of the bundle ends.
Offline: standard library only. `python3 -m unittest tests.test_numeric_spec_bundle`
"""
import contextlib
import datetime
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.ci import numeric_spec_bundle as tool

WORKFLOW = tool.ROOT / ".github" / "workflows" / "python-tests.yml"
DAY = datetime.date(2026, 12, 31)


def days(count):
    return datetime.timedelta(days=count)


class NumericSpecBundle(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.bundle = self.tmp / "bundle.json"
        self.source = self.tmp / "specs" / "numerics.json"
        self.source.parent.mkdir()
        self.source.write_bytes(tool.SOURCE.read_bytes())
        self.doc = tool.build(self.source, DAY)
        self.save(self.doc)

    def save(self, doc):
        self.bundle.write_text(tool.text_of(doc), encoding="utf-8")

    def change_source(self, change):
        doc = json.loads(self.source.read_text(encoding="utf-8"))
        change(doc)
        self.source.write_text(json.dumps(doc), encoding="utf-8")

    def run_main(self, *argv, today=DAY):
        """The exit code of the command on the day `today`, its stdout and its stderr."""
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(tool, "utc_today", return_value=today), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tool.main([*argv, "--source", str(self.source), "--bundle", str(self.bundle)])
        return code, out.getvalue(), err.getvalue()

    def assert_fails(self, *words, today=DAY):
        code, _, err = self.run_main("--check", today=today)
        self.assertEqual(code, 1, err)
        self.assertEqual(err.count("::error::"), 1, err)
        self.assertTrue(err.startswith(f"::error::{tool._rel(self.bundle)}: {tool.WHAT} "), err)
        for word in words:
            self.assertIn(word, err)

    def test_the_committed_bundle_is_the_current_spec(self):
        doc = json.loads(tool.BUNDLE.read_text(encoding="utf-8"))
        refreshed = datetime.date.fromisoformat(doc["refreshed"])
        self.assertEqual(tool.check(tool.BUNDLE, tool.SOURCE, refreshed), ([], tool.REFRESH_DAYS))
        self.assertEqual(doc["invariants"], json.loads(tool.SOURCE.read_text(encoding="utf-8"))["invariants"])
        self.assertEqual({inv["id"].split("-")[0] for inv in doc["invariants"]}, {"NUM", "RND"})

    def test_a_missing_bundle_fails(self):
        self.bundle.unlink()
        self.assert_fails("is missing", tool.REFRESH)

    def test_the_last_day_of_the_window_passes_and_the_next_day_fails(self):
        last = DAY + days(tool.REFRESH_DAYS)
        code, out, err = self.run_main("--check", today=last)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("::warning::", out)
        self.assert_fails("is stale", "91 days ago", "refresh window is 90 days", tool.REFRESH, today=last + days(1))

    def test_the_warning_starts_two_weeks_before_the_end(self):
        for left, warns in ((tool.WARN_DAYS + 1, False), (tool.WARN_DAYS, True)):
            with self.subTest(left=left):
                code, out, _ = self.run_main("--check", today=DAY + days(tool.REFRESH_DAYS - left))
                self.assertEqual((code, "::warning::" in out), (0, warns))

    def test_a_bundle_cannot_give_itself_more_time(self):
        self.save({**self.doc, "refreshed": (DAY + days(1)).isoformat()})
        self.assert_fails("is dated in the future")
        self.save({**self.doc, "refresh_days": 100000})
        self.assert_fails("was edited by hand", "refresh_days")

    def test_a_changed_spec_makes_the_bundle_stale_until_it_is_written_again(self):
        self.change_source(lambda doc: doc.update(title="Another title"))
        self.assert_fails("is stale", "sha256")
        self.assertEqual(self.run_main("--write")[0], 0)
        self.assertEqual(self.run_main("--check")[0], 0)

    def test_an_old_bundle_is_current_after_a_refresh(self):
        later = DAY + days(1000)
        self.assert_fails("is stale", today=later)
        self.assertEqual(self.run_main("--write", today=later)[0], 0)
        self.assertEqual(self.run_main("--check", today=later)[0], 0)

    def test_a_hand_edited_bundle_fails(self):
        self.save({**self.doc, "invariants": self.doc["invariants"][1:]})
        self.assert_fails("was edited by hand", "invariants")
        self.bundle.write_text(json.dumps(self.doc), encoding="utf-8")
        self.assert_fails("was edited by hand", "only its format")

    def test_a_corrupt_bundle_fails(self):
        for text in ('{"schema": ', "[]", "{}", tool.text_of({**self.doc, "refreshed": None}),
                     tool.text_of({**self.doc, "refreshed": "yesterday"})):
            with self.subTest(text=text[:40]):
                self.bundle.write_text(text, encoding="utf-8")
                self.assert_fails("is corrupt")

    def test_a_spec_that_does_not_hold_is_exit_2_and_is_not_written(self):
        before = self.bundle.read_bytes()

        def drift(doc):
            next(inv for inv in doc["invariants"] if inv["id"] == "NUM-ULP-ACCURACY")["max_ulp"] = 2

        def round_wrong(doc):
            next(inv for inv in doc["invariants"] if inv["id"] == "RND-F16-NEAREST-EVEN")["vectors"][0]["bits"] = "0x3c01"

        for change, words in ((drift, "DEFAULT_TOLERANCE_ULP is 1 in the code and 2 in the spec"),
                              (round_wrong, "does not hold"), (lambda doc: doc.update(pack="other"), "numerics pack"),
                              (None, "cannot read")):
            with self.subTest(words=words):
                self.source.write_bytes(tool.SOURCE.read_bytes())
                self.source.unlink() if change is None else self.change_source(change)
                for action in ("--check", "--write"):
                    code, _, err = self.run_main(action)
                    self.assertEqual(code, 2)
                    self.assertTrue(err.startswith("::error::"), err)
                    self.assertIn(words, err)
                self.assertEqual(self.bundle.read_bytes(), before)

    def test_the_workflow_has_the_job_on_every_pull_request(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("\n  pull_request:\n\n", workflow)  # no branch or path filter
        self.assertEqual(workflow.count("\n  coreglass-numeric-spec:\n"), 1)
        job = workflow.split("\n  coreglass-numeric-spec:\n", 1)[1]
        self.assertIn("run: python3 -m tools.ci.numeric_spec_bundle --check\n", job)
        self.assertNotIn("continue-on-error", job)
        self.assertNotIn("\n    if:", job)


if __name__ == "__main__":
    unittest.main()
