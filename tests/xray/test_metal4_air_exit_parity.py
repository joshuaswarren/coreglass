"""G12: a malformed Metal 4 AIR receipt ends `xray` with a code other than 0, and with the same one in the app as in a shell.

tests/xray/test_metal4_air_parity.py has the static metrics, the forms of the output and the gates of a diff. Its only
malformed receipt is cut off, so no parser ever takes it. Here most of the malformed receipts are whole JSON that the
metal-xray parser takes and then fails on. Exit 2 is also the code of a usage error, so each refusal must name its reason.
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
from xray.test_metal4_air_parity import KERNEL, cert, profile
from xray.test_metal_air_metrics import AIR

from coreglass.__main__ import build_parser

VALID = profile(metal4_tensor_ops=4)
MALFORMED_EXIT = 2


def edited(**fields):
    return json.dumps({**json.loads(VALID), **fields}).encode()


UNREADABLE = "unrecognized receipt format"
FAILED = "parser failed: "
# file -> (its bytes, exit code, the start of the reason that xray gives)
RECEIPTS = {
    "valid.json": (VALID, 0, ""),
    # the profile of the valid receipt, in a list
    "malformed.json": (edited(air_profile=[json.loads(VALID)["air_profile"]]), MALFORMED_EXIT, FAILED),
    "profile-text.json": (edited(air_profile="metal4.0"), MALFORMED_EXIT, FAILED),
    "cost-text.json": (edited(cost_estimate="high"), MALFORMED_EXIT, FAILED),
    "evidence-list.json": (profile(field_evidence=["measured"]), MALFORMED_EXIT, FAILED),
    "cut-off.json": (VALID[:len(VALID) // 2], MALFORMED_EXIT, UNREADABLE),
    "empty.json": (b"", MALFORMED_EXIT, UNREADABLE),
}
FILES = {name: data for name, (data, _, _) in RECEIPTS.items()}
AIR_FILES = {"kernel.ll": AIR.encode(), "fast.ll": AIR.replace("fadd ", "fadd fast ").encode(), "empty.ll": b""}


class Metal4AIRExitParity(unittest.TestCase):
    def both(self, cases):
        """Run each (form values, exit code) on both sides, check that they end alike, and return (standard output, error)."""
        parser, ends = build_parser(), []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), {**FILES, **AIR_FILES}, "xray", values)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    ends.append((in_shell[1], in_shell[2]))
        self.assertEqual(len(ends), len(cases))
        return ends

    def test_a_valid_receipt_ends_with_0(self):
        [(out, error)] = self.both([({"paths": ["valid.json"], "--json": True}, 0)])
        report = json.loads(out)
        self.assertEqual((error, report["skipped"], report["tools"]), ("", [], ["metal-xray:analyze"]))
        rows = {row["label"]: row["value"] for row in report["attribution"]}
        self.assertEqual(rows["Metal 4 tensor ops"], 4)
        self.assertIn(KERNEL, out)

    def test_a_malformed_receipt_ends_with_2_and_its_reason(self):
        bad = {name: reason for name, (_, code, reason) in RECEIPTS.items() if code}
        ends = self.both([({"paths": [name], "--json": True}, MALFORMED_EXIT) for name in bad])
        for (name, reason), (out, error) in zip(bad.items(), ends):
            with self.subTest(receipt=name):
                self.assertIn(f"coreglass xray: error: nothing to report on. {name}: {reason}", error)
                report = json.loads(out)
                self.assertEqual((report["attribution"], len(report["skipped"])), ([], 1))

    def test_a_malformed_receipt_beside_a_valid_one_is_reported_as_skipped(self):
        [(out, _)] = self.both([({"paths": ["malformed.json", "valid.json"], "--json": True}, 0)])
        [skipped] = json.loads(out)["skipped"]
        self.assertIn(FAILED, skipped["error"])

    def test_a_certification_of_textual_air_ends_alike(self):
        self.both([(cert("kernel.ll"), 0), (cert("fast.ll"), 1), (cert("empty.ll"), 1), (cert("missing.ll"), 2)])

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
            self.assertEqual([file["name"] for file in app.xray_receipts()["files"]], ["valid.json"])


if __name__ == "__main__":
    unittest.main()
