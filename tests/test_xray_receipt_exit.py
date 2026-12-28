"""`coreglass xray RECEIPT` ends with 0 on a receipt it reads and with a non-zero code on a malformed one, and the app ends
the same way the shell does.

tests/test_nothing_read.py calls main() in process; here the CLI runs end to end as its own process, the way a gate in CI
runs it, and each shell run is answered by the same run from the app's Receipts and counters screen. The fixture receipt is
the cpu-xray live receipt of tests/fixtures/xray.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import test_gui_parity as gui

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).parent / "fixtures" / "xray" / "cpu-xray.json"


def cli(*argv, cwd):
    """The command line a CI gate types, as its own process."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "coreglass", *argv], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120, check=False)


class XrayReceiptExit(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.malformed = self.folder / "malformed.json"
        self.malformed.write_bytes(b'{"schema":')  # cut off mid-document: no parser can read it

    def test_the_fixture_receipt_is_exit_0_end_to_end(self):
        run = cli("xray", str(FIXTURE), "--json", cwd=self.folder)
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["schema"], "coreglass/xray-report/v2")
        self.assertEqual(report["tools"], ["cpu-xray:live-receipt"])
        self.assertTrue(report["attribution"])
        self.assertEqual(report["skipped"], [])

    def test_a_malformed_receipt_is_non_zero_end_to_end(self):
        run = cli("xray", str(self.malformed), "--json", cwd=self.folder)
        self.assertNotEqual(run.returncode, 0, run.stdout)
        self.assertEqual(run.returncode, 2)
        self.assertIn(f"coreglass xray: error: nothing to report on. {self.malformed}: ", run.stderr)
        self.assertEqual(len(json.loads(run.stdout)["skipped"]), 1)

    def test_no_receipt_at_all_is_non_zero_end_to_end(self):
        run = cli("xray", "--json", cwd=self.folder)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(run.returncode, 2)  # the usage error, not the skip path
        self.assertNotIn("nothing to report on", run.stderr)

    def test_the_app_ends_with_the_code_of_the_shell(self):
        # (case, receipt paths, the code both sides must end with): the mixed run reads the fixture, so it passes
        cases = (("good", [str(FIXTURE)], 0), ("malformed", [str(self.malformed)], 2), ("mixed", [str(self.malformed), str(FIXTURE)], 0))
        with gui.served() as (app, port):
            for label, paths, code in cases:
                with self.subTest(case=label):
                    form = {"command": "xray", "values": {"paths": paths, "--json": True}}
                    status, job = gui.call(port, "/api/tools/run", form, {"X-Coreglass-Key": app.key})
                    self.assertEqual(status, 200, job)
                    until = time.monotonic() + 120
                    while (done := app.tools.status(job["id"]))["running"] and time.monotonic() < until:
                        time.sleep(0.05)
                    shell = cli("xray", *paths, "--json", cwd=self.folder)
                    self.assertEqual((done["code"], shell.returncode), (code, code), done["errors"])
                    self.assertEqual(done["errors"].strip(), shell.stderr.strip())


if __name__ == "__main__":
    unittest.main()
