"""G12: the parser of roofline receipts ends `xray` with 0 on a valid receipt and with 2 on a malformed one, in the app as in
a shell.

tests/fixtures/malformed/roofline.json is tests/fixtures/receipts/roofline.json with its FLOP count written as text. The
fixture has a folder of its own because other tests read every file of the two receipt folders. Each case runs from the form
of the app and as its own process, and each refusal must give the parser's own reason: exit 2 is also the code of a usage
error. tests/xray/test_roofline_gate_parity.py has the gates and the diffs.
"""
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass.__main__ import build_parser

FIXTURES = Path(__file__).parent.parent / "fixtures"
VALID = (FIXTURES / "receipts" / "roofline.json").read_bytes()
MODEL = (FIXTURES / "receipts" / "model-roofline.json").read_bytes()
MALFORMED = (FIXTURES / "malformed" / "roofline.json").read_bytes()
MALFORMED_EXIT = 2


def edited(**fields):
    return json.dumps({**json.loads(VALID), **fields}).encode()


FLOPS = "parser failed: flops must be a finite non-negative number"
# file -> (its bytes, exit code, the reason that the parser gives)
RECEIPTS = {
    "valid.json": (VALID, 0, ""),
    "valid-model.json": (MODEL, 0, ""),
    "malformed.json": (MALFORMED, MALFORMED_EXIT, FLOPS),
    "flops-nan.json": (edited(flops=float("nan")), MALFORMED_EXIT, FLOPS),
    "flops-true.json": (edited(flops=True), MALFORMED_EXIT, FLOPS),
    "bytes-negative.json": (edited(bytes=-1), MALFORMED_EXIT, "parser failed: bytes must be a finite positive number"),
    "measured-zero.json": (edited(measured_ms=0), MALFORMED_EXIT, "parser failed: measured_ms must be a finite positive number"),
    "stages-text.json": (edited(stages="one"), MALFORMED_EXIT, "parser failed: stages must be a positive integer"),
    "profile-null.json": (edited(profile=None), MALFORMED_EXIT, "parser failed: expected a JSON profile object"),
    "cut-off.json": (VALID[:len(VALID) // 2], MALFORMED_EXIT, "unrecognized receipt format"),
}
FILES = {name: data for name, (data, _, _) in RECEIPTS.items()}


class XrayRooflineReceiptParity(unittest.TestCase):
    def both(self, cases):
        """Run each (receipts, exit code) on both sides, check that they end alike, and return (standard output, error)."""
        parser, ends = build_parser(), []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for paths, code in cases:
                with self.subTest(paths=paths):
                    values = {"paths": paths, "--json": True}
                    in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), FILES, "xray", values)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    ends.append((json.loads(in_shell[1]), in_shell[2]))
        self.assertEqual(len(ends), len(cases))
        return ends

    def test_a_valid_receipt_ends_with_0(self):
        (kernel, kernel_error), (model, model_error) = self.both([(["valid.json"], 0), (["valid-model.json"], 0)])
        self.assertEqual((kernel_error, model_error), ("", ""))
        self.assertEqual((kernel["skipped"], model["skipped"]), ([], []))
        # the roofline parser read them, and no other one
        self.assertEqual((kernel["tools"], model["tools"]), (["coreglass:roofline"], ["coreglass:model-roofline"]))
        self.assertEqual([row["label"] for row in kernel["attribution"]], ["roofline latency floor"])
        self.assertEqual([row["label"] for row in model["attribution"]], ["decode latency floor", "prefill latency floor"])

    def test_a_malformed_receipt_ends_with_2_and_the_reason_of_the_parser(self):
        bad = {name: reason for name, (_, code, reason) in RECEIPTS.items() if code}
        for (name, reason), (report, error) in zip(bad.items(), self.both([([name], MALFORMED_EXIT) for name in bad])):
            with self.subTest(receipt=name):
                self.assertIn(f"coreglass xray: error: nothing to report on. {name}: {reason}", error)
                self.assertEqual((report["attribution"], len(report["skipped"])), ([], 1))

    def test_a_malformed_receipt_beside_a_valid_one_is_reported_as_skipped(self):
        [(report, _)] = self.both([(["malformed.json", "valid.json"], 0)])
        self.assertEqual(len(report["skipped"]), 1)
        self.assertIn(FLOPS, json.dumps(report["skipped"]))

    def test_the_flop_count_is_all_that_is_wrong_with_the_malformed_fixture(self):
        # else the fixture could be refused for another reason than the one it is here for
        broken, valid = json.loads(MALFORMED), json.loads(VALID)
        self.assertIsInstance(broken["flops"], str)
        self.assertEqual({**broken, "flops": float(broken["flops"])}, valid)

    def test_the_ingest_endpoint_takes_a_receipt_only_when_the_shell_ends_with_0(self):
        # POST /api/xray/ingest has no exit code: 200 stands for 0, and 400 for a refusal
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), FILES)
            for name, (_, code, _) in RECEIPTS.items():
                with self.subTest(receipt=name):
                    path = Path(tmp) / name
                    shell = subprocess.run([sys.executable, "-m", "coreglass", "xray", str(path)], cwd=app_runs.ROOT,
                                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {app_runs.KEY: app.key})
                    self.assertEqual((shell.returncode, status), (code, 400 if code else 200), answer)
            kept = {file["name"] for file in app.xray_receipts()["files"]}
            self.assertEqual(kept, {name for name, (_, code, _) in RECEIPTS.items() if code == 0})


if __name__ == "__main__":
    unittest.main()
