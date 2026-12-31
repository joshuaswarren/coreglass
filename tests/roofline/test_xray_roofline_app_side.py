"""`xray` on a roofline receipt ends the same way for the app's Receipts screen as for a shell.

`xray` has no roofline subcommand: it takes files and names the kind from the receipt. So the command under test is
`coreglass xray RECEIPT`. A gate reads the exit code and nothing else, so a roofline receipt that the library reads (one
row of attribution) must end 0 from both callers, and one that it can only skip must end 2 from both. stderr is compared
too: the reason a gate prints must be the reason the app shows.

tests/roofline/test_xray_roofline_cli.py pins the codes of each kind of bad roofline receipt in the shell. Here each case runs
through the app's form and as its own process, and the two statuses must be the same number.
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

from coreglass import app_tools, xray
from coreglass.__main__ import build_parser

ROOT = Path(__file__).resolve().parents[2]
KEY = "X-Coreglass-Key"
# A receipt `coreglass roofline` wrote: the app and the shell both read its floor row.
VALID = (Path(__file__).parent.parent / "fixtures" / "receipts" / "roofline.json").read_text()
# The schema and no inputs at all: the roofline parser refuses it, so the file can only be skipped.
EMPTY = json.dumps({"schema": "coreglass/roofline/v1"}) + "\n"


def finished(app, job, seconds=120):
    """The status of a command of the app, once it ended."""
    end = time.monotonic() + seconds  # on a busy machine a command that takes a second has needed more than 30
    while time.monotonic() < end:
        found = app.tools.status(job)
        if not found["running"]:
            return found
        time.sleep(0.05)
    raise AssertionError(f"xray did not end: {app.tools.status(job)}")


class XrayRooflineAppSide(unittest.TestCase):
    def test_xray_roofline_app_side(self):
        """A valid roofline and an empty one end with the same code in the app as in a shell."""
        parser = build_parser()
        cases = (("valid", VALID, 0), ("empty", EMPTY, 2))
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            for name, receipt, expected in cases:
                with self.subTest(receipt=name):
                    filename, values = f"{name}-roofline.json", {"paths": [f"{name}-roofline.json"]}
                    (app.tools.folder / filename).write_text(receipt)
                    shell_dir = Path(tmp) / name
                    shell_dir.mkdir()
                    (shell_dir / filename).write_text(receipt)  # the same bytes, so the same reason on stderr

                    status, job = gui.call(port, "/api/tools/run", {"command": "xray", "values": values},
                                           {KEY: app.key})
                    self.assertEqual(status, 200, job)
                    shell = subprocess.run([sys.executable, "-m", "coreglass",
                                            *app_tools.argv(parser, "xray", values)],
                                           cwd=shell_dir, env={**os.environ, "PYTHONPATH": str(ROOT)},
                                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
                                           check=False)
                    done = finished(app, job["id"])
                    self.assertEqual(done["code"], shell.returncode,
                                     f"app stderr:\n{done['errors']}\nshell stderr:\n{shell.stderr}")
                    self.assertEqual((shell.returncode, done["code"]), (expected, expected), done["errors"])
                    self.assertEqual(done["errors"].strip(), shell.stderr.strip())
                    # The code is the verdict on these very bytes: a read row, or nothing but a skip.
                    report = xray.ingest([shell_dir / filename])
                    self.assertEqual(bool(report["attribution"]), expected == 0)
                    self.assertEqual(bool(report["skipped"]), expected != 0)


if __name__ == "__main__":
    unittest.main()
