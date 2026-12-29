"""`coreglass xray RECEIPT` ends with 0 on a receipt it reads and with a non-zero code on an empty or a malformed one, and
the app ends the same way the shell does.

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
import urllib.parse
from pathlib import Path

import test_gui_parity as gui

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent.parent / "fixtures" / "xray" / "cpu-xray.json"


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
        # every way a receipt can hold nothing: a producer that wrote no byte, only a newline, or an empty document
        self.empty = {}
        for label, payload in (("zero bytes", b""), ("whitespace", b" \n"), ("empty object", b"{}"), ("empty list", b"[]")):
            self.empty[label] = self.folder / f"{label.replace(' ', '-')}.json"
            self.empty[label].write_bytes(payload)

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

    def test_an_empty_receipt_is_non_zero_end_to_end(self):
        for label, path in self.empty.items():
            with self.subTest(payload=label):
                run = cli("xray", str(path), "--json", cwd=self.folder)
                self.assertEqual(run.returncode, 2, run.stdout)
                self.assertIn(f"coreglass xray: error: nothing to report on. {path}: ", run.stderr)
                self.assertEqual(len(json.loads(run.stdout)["skipped"]), 1)

    def test_no_receipt_at_all_is_non_zero_end_to_end(self):
        run = cli("xray", "--json", cwd=self.folder)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(run.returncode, 2)  # the usage error, not the skip path
        self.assertNotIn("nothing to report on", run.stderr)

    def test_the_app_ends_with_the_code_of_the_shell(self):
        # (case, receipt paths, the code both sides must end with): the mixed run reads the fixture, so it passes
        cases = (("good", [str(FIXTURE)], 0), ("malformed", [str(self.malformed)], 2), ("mixed", [str(self.malformed), str(FIXTURE)], 0),
                 *((label, [str(path)], 2) for label, path in self.empty.items()))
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

    def test_the_app_ingest_takes_a_receipt_only_when_the_shell_ends_with_0(self):
        # POST /api/xray/ingest answers with an HTTP status and no exit code: 200 stands for 0, and 400 for a refusal
        cases = {"good": FIXTURE, "malformed": self.malformed, **self.empty}
        with gui.served() as (app, port):
            for label, path in cases.items():
                with self.subTest(case=label):
                    shell = cli("xray", str(path), "--json", cwd=self.folder)
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {"X-Coreglass-Key": app.key})
                    self.assertEqual((status, shell.returncode), (200, 0) if label == "good" else (400, 2), answer)
            self.assertEqual([f["name"] for f in app.xray_receipts()["files"]], [FIXTURE.name])  # no refused file was kept


if __name__ == "__main__":
    unittest.main()
