"""abab --selftest: planted errors through the real abab and race-audit code (Workbook #355)."""

import contextlib
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import repeatability


class SelftestTest(unittest.TestCase):
    def test_every_planted_error_is_caught_and_the_honest_run_stays_clean(self):
        report = repeatability.abab_selftest()
        self.assertTrue(report["ok"], [c for c in report["cases"] if not c["gate_caught"]])
        honest = next(c for c in report["cases"] if c["planted"] is None)
        self.assertEqual(honest["got"], ["ok"])
        planted = [c for c in report["cases"] if c["planted"] is not None]
        self.assertGreaterEqual(len(planted), 6)

    def test_the_seed_makes_it_deterministic(self):
        a, b = repeatability.abab_selftest(seed=7), repeatability.abab_selftest(seed=7)
        self.assertEqual(a["cases"], b["cases"])

    def test_the_cli_exits_0_and_can_emit(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            emit = Path(td) / "selftest.json"
            with contextlib.redirect_stdout(out):
                try:
                    cli.main(["abab", "--selftest", "--emit", str(emit)])
                except SystemExit as exc:
                    code = exc.code
            self.assertEqual(code, 0)
            self.assertIn("gate_caught", out.getvalue())
            saved = json.loads(emit.read_text())
            self.assertEqual(saved["schema"], repeatability.SELFTEST_SCHEMA)

    def test_a_clean_case_fails_when_one_load_flips(self):
        """The -5% case must stay clean. It passed as long as one load still said b-better."""
        real = repeatability.abab

        def flips_a_close_load(doc):
            report = real(doc)
            for row in report["loads"]:
                if row["verdict"] == "noise":
                    row["verdict"] = "b-worse"
                    break
            return report

        with unittest.mock.patch.object(repeatability, "abab", flips_a_close_load):
            report = repeatability.abab_selftest()
        missed = [c for c in report["cases"] if not c["gate_caught"]]
        self.assertEqual([c["case"] for c in missed], ["planted -5% B on every load (abab)"])
        self.assertIn("b-better", missed[0]["got"])
        self.assertFalse(report["ok"])

    def test_a_broken_gate_fails_the_selftest(self):
        """Plant through a detector that always says ok: the selftest must report FAILED."""
        real = repeatability.race_audit
        try:
            repeatability.race_audit = lambda docs, **kw: {"schema": "x", "findings": []}
            report = repeatability.abab_selftest()
        finally:
            repeatability.race_audit = real
        self.assertFalse(report["ok"])
        self.assertTrue(any(not c["gate_caught"] for c in report["cases"]))


if __name__ == "__main__":
    unittest.main()
