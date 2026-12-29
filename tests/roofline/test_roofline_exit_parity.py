"""G12: `coreglass roofline` ends with the same exit code, text, error and receipt in the app as in a shell.

tests/roofline/test_xray_roofline_app_side.py has the same for `xray` on a receipt that this command wrote.
"""
import tempfile
import unittest
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass.__main__ import build_parser

WORK, MODEL = app_runs.WORK, app_runs.MODEL
# what is typed into the form -> exit code. The runs that end well are those of tests/test_app_cli_runs.py.
REFUSED = (
    {**WORK, "--bytes": "0"},
    {**WORK, "--flops": "-1"},
    {**WORK, "--bytes": "nan"},
    {"--gpu": "gb10", "--flops": "1e12"},  # no bytes
    {**MODEL, "--model": "missing.gguf"},
    {**MODEL, "--model": "cut.gguf"},
    {**MODEL, "--context": "0"},
)


class RooflineExitParity(unittest.TestCase):
    def test_the_app_ends_as_the_shell_does(self):
        parser = build_parser()
        runs = [(values, code) for command, values, code in app_runs.RUNS if command == "roofline"]
        self.assertEqual({code for _, code in runs}, {0, 2})  # so that the loop cannot pass on nothing
        files = {**app_runs.FILES, "cut.gguf": app_runs.GGUF[:20]}
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code in (*runs, *((values, 2) for values in REFUSED)):
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), files, "roofline", values)
                    self.assertEqual(in_app, in_shell)
                    self.assertEqual(in_shell[0], code, in_shell[2])
                    self.assertEqual("coreglass roofline: error: " in in_shell[2], code == 2)
                    self.assertEqual(in_shell[3] is not None, code == 0 and "--emit" in values)


if __name__ == "__main__":
    unittest.main()
