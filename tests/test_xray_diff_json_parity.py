"""The CLI and X-Ray page agree on regression and counter-gate evidence."""

import json
import subprocess
import sys
import unittest

import test_gui_parity as gui
from test_xray_kernel_counters import PTXAS_ONLY, SASS_ONLY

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

    def test_no_shared_counters_trips_in_cli_and_gui(self):
        with gui.served() as (_, port):
            folder = appmod.DATA / "xray"
            b, a = folder / "ptxas.log", folder / "sass.log"
            b.write_text(PTXAS_ONLY)
            a.write_text(SASS_ONLY)
            cli = subprocess.run(
                [sys.executable, "-m", "coreglass", "xray", "--diff", str(b), str(a), "--counter-gate", "0"],
                text=True, capture_output=True, timeout=15, check=False,
            )
            code, on_page = gui.call(port, "/api/xray/diff?before=ptxas.log&after=sass.log&counter_gate=0")
            self.assertEqual(code, 200, on_page)
            self.assertEqual(cli.returncode, 3, cli.stderr)
            gate = on_page.pop("counter_gate")
            self.assertTrue(gate["tripped"])
            self.assertIn("no shared numeric counters", gate["why"])
            self.assertEqual(cli.stderr, f"counter-gate: {gate['why']}\n")
            self.assertEqual(json.loads(cli.stdout), on_page)
