"""G12: each receipt check ends with the same exit code, text and error in the app as in a shell.

tests/receipt/test_receipt_endings.py pins the codes in process, for every field of the same receipts. Here the command runs
as its own process and from the form of the app: 0 for the clean receipt, 1 for one with a finding, and 2 for a file that is
missing or that no parser can read. `bench-receipt` has the same three codes and its receipts in test_bench_receipt.py.
"""
import json
import tempfile
import unittest
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui
from receipt import test_bench_receipt as tbr
from receipt.test_receipt_endings import RECEIPTS

from coreglass.__main__ import build_parser

BROKEN = {"empty.json": b"", "cut.json": b'{"schema":', "list.json": b"[]"}
BENCH = {  # name: (receipt, exit code)
    "clear.json": (tbr.receipt(tbr.cell("a", 0.6, 0.8), tbr.cell("b", 0.8, 0.6)), 0),
    "tampered.json": (tbr.receipt(tbr.cell("a", 0.6, 0.8, audit=tbr.FLAGGED)), 1),
    "one-run.json": (tbr.receipt(tbr.cell("a", 0.6)), 1),  # no spread was measured
    "no-cells.json": (tbr.receipt(), 2),
    "text-score.json": (tbr.receipt(tbr.cell("a", "0.6", "0.8")), 2),
}


class ReceiptExitParity(unittest.TestCase):
    def test_the_app_ends_each_receipt_check_as_the_shell_does(self):
        parser = build_parser()
        files = {**BROKEN, **{f"{command}.json": json.dumps(doc).encode() for command, doc in RECEIPTS.items()}}
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for command in RECEIPTS:
                for name, code in ((f"{command}.json", 0), *((name, 2) for name in BROKEN), ("missing.json", 2)):
                    with self.subTest(command=command, file=name):
                        in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), files, command, {"path": name})
                        self.assertEqual(in_app, in_shell)
                        self.assertEqual(in_shell[0], code, in_shell[2])
                        self.assertEqual(f"coreglass {command}: error: " in in_shell[2], code == 2)

    def test_the_app_ends_a_finding_with_1_as_the_shell_does(self):
        parser = build_parser()
        runs = [(command, values) for command, values, code in app_runs.RUNS if command in RECEIPTS and code == 1]
        self.assertGreaterEqual(len({command for command, _ in runs}), 8)  # so that the loop cannot pass on nothing
        with tempfile.TemporaryDirectory() as tools, app_runs.fake_ssh(Path(tools)), gui.served() as (app, port), \
                tempfile.TemporaryDirectory() as tmp:
            for command, values in runs:
                with self.subTest(command=command, values=values):
                    in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), app_runs.FILES, command, values)
                    self.assertEqual(in_app, in_shell)
                    self.assertEqual(in_shell[0], 1, in_shell[2])

    def test_the_app_ends_bench_receipt_as_the_shell_does(self):
        parser = build_parser()
        files = {**BROKEN, **{name: json.dumps(doc).encode() for name, (doc, _) in BENCH.items()}}
        codes = {**{name: code for name, (_, code) in BENCH.items()}, **dict.fromkeys(BROKEN, 2), "missing.json": 2}
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for name, code in codes.items():
                for form in ({}, {"--json": True}):
                    with self.subTest(file=name, form=form):
                        in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), files, "bench-receipt",
                                                         {"path": name, **form})
                        self.assertEqual(in_app, in_shell)
                        self.assertEqual(in_shell[0], code, in_shell[2])
                        self.assertEqual("coreglass bench-receipt: error: " in in_shell[2], code == 2)
                        if form and code != 2:
                            self.assertEqual(json.loads(in_shell[1])["ok"], code == 0)


if __name__ == "__main__":
    unittest.main()
