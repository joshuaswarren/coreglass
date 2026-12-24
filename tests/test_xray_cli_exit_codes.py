"""Regression tests for the `coreglass xray` profiling CLI exit codes:
0 when a valid receipt produces a profile report, 1 when the input is
missing and no profile can be generated."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "xray" / "cpu-xray.json"


def run_xray(*argv):
    return subprocess.run(
        [sys.executable, "-m", "coreglass", "xray", *argv],
        capture_output=True, text=True)


class XrayCliExitCodes(unittest.TestCase):
    def test_valid_profile_generation_exits_0(self):
        proc = run_xray(str(FIXTURE), "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertTrue(report["attribution"])

    def test_missing_input_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "no-such-receipt.json")
            proc = run_xray(missing, "--json")
        self.assertEqual(proc.returncode, 1)
        self.assertIn(missing, proc.stderr + proc.stdout)

    def test_one_good_receipt_still_sinks_nothing(self):
        # one bad receipt never sinks the report: valid + missing stays 0
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "no-such-receipt.json")
            proc = run_xray(str(FIXTURE), missing, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
