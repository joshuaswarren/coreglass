"""`coreglass xray` ends with the same exit code in the app and in a shell on profiling receipts: those of `cuda-xray profile`
and of `coreglass roofline`.

xray has no `profile` or `roofline` subcommand. It takes files, and the receipt itself says which kind it is. Each case below
runs twice for each kind: as its own process, and from the form of the app. tests/xray/test_receipt_exit.py has the same for
a receipt of any kind that is empty or cut off, and tests/roofline/test_xray_roofline_cli.py for each way to break roofline data.
"""
import json
import tempfile
import time
import unittest
from pathlib import Path

import test_gui_parity as gui
from xray.test_receipt_exit import cli

FIXTURES = Path(__file__).parent.parent / "fixtures"
PROFILE = FIXTURES / "xray" / "cuda-profile.json"
ROOFLINE = FIXTURES / "receipts" / "roofline.json"
MODEL_ROOFLINE = FIXTURES / "receipts" / "model-roofline.json"


def slower_profile(doc):
    for kernel in doc["timeline"]["top_kernels"]:
        kernel["total_us"] *= 2


def slower_roofline(doc):
    doc["flops"] *= 2
    doc["bytes"] *= 2


def slower_model(doc):
    for part in ("decode", "prefill"):
        doc[part]["flops"] *= 2
        doc[part]["bytes"] *= 2


# kind of xray.parse -> (receipt, the same work at twice the cost, a field that a broken producer wrote as text)
KINDS = {
    "cuda-xray:profile": (PROFILE, slower_profile, "timeline"),
    "coreglass:roofline": (ROOFLINE, slower_roofline, "profile"),
    "coreglass:model-roofline": (MODEL_ROOFLINE, slower_model, "profile"),
}


class ProfilingReceiptExit(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, name, doc):
        path = self.folder / name
        path.write_text(json.dumps(doc))
        return str(path)

    def cases(self, kind):
        """(case, what is typed into the form, the same as a command line, exit code)"""
        receipt, slow_down, field = KINDS[kind]
        good, gone = str(receipt), str(self.folder / "gone.json")
        broken = self.write("broken.json", {**json.loads(receipt.read_text()), field: "fast"})
        slower = json.loads(receipt.read_text())
        slow_down(slower)
        slower = self.write("slower.json", slower)
        return (
            ("read", {"paths": [good], "--json": True}, ["--json", good], 0),
            ("read as text", {"paths": [good]}, [good], 0),
            ("one of two is missing", {"paths": [gone, good], "--json": True}, ["--json", gone, good], 0),
            ("missing", {"paths": [gone], "--json": True}, ["--json", gone], 2),
            ("broken data", {"paths": [broken], "--json": True}, ["--json", broken], 2),
            ("bad option", {"paths": [good], "--top": "0"}, ["--top", "0", good], 2),
            ("gate passes", {"--diff": [good, good], "--ci-gate": "10"}, ["--diff", good, good, "--ci-gate", "10"], 0),
            ("gate fails", {"--diff": [good, slower], "--ci-gate": "10"}, ["--diff", good, slower, "--ci-gate", "10"], 3),
        )

    def in_app(self, app, port, values):
        status, job = gui.call(port, "/api/tools/run", {"command": "xray", "values": values}, {"X-Coreglass-Key": app.key})
        self.assertEqual(status, 200, job)
        until = time.monotonic() + 120
        while (done := app.tools.status(job["id"]))["running"]:
            self.assertLess(time.monotonic(), until, "the run in the app does not end")
            time.sleep(0.05)
        return done

    def test_each_receipt_is_read_as_its_kind(self):
        # else the cases below would compare exit codes of some other parser
        for kind, (receipt, _, _) in KINDS.items():
            with self.subTest(kind=kind):
                report = json.loads(cli("xray", "--json", str(receipt), cwd=self.folder).stdout)
                self.assertEqual((report["tools"], report["skipped"]), ([kind], []))
                self.assertTrue(report["attribution"])

    def test_the_app_ends_with_the_exit_code_of_the_shell(self):
        with gui.served() as (app, port):
            for kind in KINDS:
                for case, values, line, code in self.cases(kind):
                    with self.subTest(kind=kind, case=case):
                        shell = cli("xray", *line, cwd=self.folder)
                        done = self.in_app(app, port, values)
                        self.assertEqual((done["code"], shell.returncode), (code, code), done["errors"] + shell.stderr)
                        self.assertEqual(done["errors"].strip(), shell.stderr.strip())


if __name__ == "__main__":
    unittest.main()
