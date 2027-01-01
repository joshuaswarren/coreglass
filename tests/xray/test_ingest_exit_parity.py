"""G12: the xray receipt-ingest shell subcommand and the app ingest endpoint
must agree on every receipt - accepted (exit 0, at least one judgeable row)
or refused (nonzero, judges to no row). A receipt that parses but judges to
no row ends with 1, like the app endpoint's fail-closed refusal; a receipt
where nothing could be read still ends with 2, which tests/test_nothing_read.py
pins on both the shell and the app's tools runner."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import app as appmod
from coreglass import xray

GOOD = Path(__file__).parent.parent / "fixtures" / "xray" / "cuda-analyze.json"


def app_accepts(path):
    """Whether the app ingest endpoint accepts this receipt: App.xray_ingest
    either returns (accept) or raises SystemExit with a reason (refuse)."""
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(appmod, "DATA", Path(tmp)), \
            mock.patch.object(appmod, "PREFS", Path(tmp) / "prefs" / "app.json"):
        try:
            appmod.App().xray_ingest(str(path))
            return True
        except SystemExit as refused:
            assert "not a parseable xray receipt" in str(refused.code), refused.code
            return False


class IngestExitCodeParity(unittest.TestCase):
    def shell(self, *paths):
        return subprocess.run(
            [sys.executable, "-m", "coreglass", "xray", "--json", *map(str, paths)],
            capture_output=True, text=True, check=False)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.malformed = self.folder / "malformed.json"
        self.malformed.write_text("not json at all")
        self.empty = self.empty_receipt()

    def empty_receipt(self):
        """The good fixture, minus every kernel: the same receipt format that
        judges to no row. Asserted here, so the parity cases cannot pass
        vacuously."""
        good = xray.ingest([GOOD])
        self.assertTrue(xray.judges_to_a_row(good))
        path = self.folder / "empty.json"
        path.write_text(json.dumps({**json.loads(GOOD.read_text()), "kernels": []}))
        none = xray.ingest([path])
        self.assertFalse(xray.judges_to_a_row(none))
        self.assertEqual(none["skipped"], [])
        return path

    def test_exit_code_parity_shell_and_app_agree_for_good_empty_and_malformed(self):
        for name, path, code in (("successful", GOOD, 0), ("empty", self.empty, 1),
                                 ("malformed", self.malformed, 2)):
            with self.subTest(case=name):
                shell = self.shell(path)
                self.assertEqual(shell.returncode, code,
                                 f"{name}: exited {shell.returncode}; stderr: {shell.stderr}")
                self.assertEqual(shell.returncode == 0, app_accepts(path),
                                 f"{name}: shell {'accepted' if shell.returncode == 0 else 'refused'} "
                                 f"what the app did not")

    def test_exit_code_parity_empty_receipt_is_refused_even_with_device(self):
        self.assertFalse(app_accepts(self.empty))
        shell = self.shell(self.empty, "--device", "gb10")
        self.assertEqual(shell.returncode, 1, shell.stderr)
        self.assertIn("not a parseable xray receipt", shell.stderr)
        self.assertEqual(shell.stdout, "")

    def test_exit_code_parity_empty_receipt_error_names_the_facts_input(self):
        shell = self.shell("--facts", self.empty)
        self.assertEqual(shell.returncode, 1, shell.stderr)
        self.assertIn(self.empty.name, shell.stderr)

    def test_exit_code_parity_receipt_warning_counts_even_with_device(self):
        path = self.folder / "warning.json"
        path.write_text(json.dumps({"schema": "cuda-xray-profile/1", "warnings": ["No GPU activity captured"]}))
        self.assertTrue(app_accepts(path))
        shell = self.shell(path, "--device", "gb10")
        self.assertEqual(shell.returncode, 0, shell.stderr)

    def test_exit_code_parity_a_mix_stays_lenient_while_one_receipt_parses_rows(self):
        shell = self.shell(GOOD, self.malformed)
        self.assertEqual(shell.returncode, 0, shell.stderr)
        self.assertTrue(app_accepts(GOOD))
        shell = self.shell(self.malformed, self.empty)
        self.assertEqual(shell.returncode, 1, shell.stderr)
        self.assertFalse(app_accepts(self.empty))


if __name__ == "__main__":
    unittest.main()
