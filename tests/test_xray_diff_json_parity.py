"""The CLI file and the X-Ray page agree when a regression has no finite percent."""

import json
import subprocess
import sys
import unittest

import test_gui_parity as gui

from coreglass import app as appmod
from coreglass import xray


class DiffJsonParity(unittest.TestCase):
    def test_zero_baseline_still_trips_the_gate_and_writes_strict_json(self):
        with gui.served() as (_, port):
            folder = appmod.DATA / "xray"
            for name, value in (("before.json", 0), ("after.json", 2)):
                report = xray.ingest([])
                report["attribution"] = [{
                    "component": "gpu", "label": "kernel stage", "value": value,
                    "unit": "ms", "tool": "test", "src": "fixture", "prov": "measured",
                }]
                (folder / name).write_text(json.dumps(report))
            out = folder / "saved.diff.json"
            cli = subprocess.run(
                [sys.executable, "-m", "coreglass", "xray", "--diff", str(folder / "before.json"),
                 str(folder / "after.json"), "--ci-gate", "5", "--out", str(out)],
                text=True, capture_output=True, timeout=15, check=False,
            )
            self.assertEqual(cli.returncode, 3, cli.stderr)
            self.assertIn("'kernel stage' regressed", cli.stderr)
            self.assertEqual(out.read_text(), cli.stdout.rstrip("\n"))
            code, on_page = gui.call(port, "/api/xray/diff?before=before.json&after=after.json&gate=5")
            self.assertEqual(code, 200, on_page)

        def bad_constant(value):
            self.fail(f"the CLI wrote a non-JSON number: {value}")

        report = json.loads(cli.stdout, parse_constant=bad_constant)
        self.assertIsNone(report["gate_worst"]["pct_over_before"])
        self.assertTrue(on_page.pop("gate")["tripped"])
        self.assertEqual(report, on_page)
