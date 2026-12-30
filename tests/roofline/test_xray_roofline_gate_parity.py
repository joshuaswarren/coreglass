"""G12: the gates and the output forms of `xray` on roofline receipts end with the same exit code in the app as in a shell.

tests/roofline/test_xray_roofline_cli.py and test_xray_roofline_app_side.py have the plain read: 0 for a receipt that is read
and 2 for one that is not. Here is the third code, 3 for a gate that failed, from --diff and from --bounds-gate, and the two
plain codes for each form of the output. Each case runs from the form of the app and as its own process, and the text, the
error and the written file must be the same too.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass import roofline
from coreglass.__main__ import build_parser, main


def written(folder, name, *work):
    """The bytes of a receipt that `coreglass roofline` wrote."""
    path = Path(folder) / name
    with contextlib.redirect_stdout(io.StringIO()):
        main(["roofline", "--gpu", "b60", *work, "--emit", str(path)])
    return path.read_bytes()


def receipts():
    """The b60 is bound by memory here, so twice the bytes is twice the latency floor."""
    with tempfile.TemporaryDirectory() as tmp:
        one = ("--flops", "1e12", "--bytes", "1e10")
        files = {"base.json": written(tmp, "base.json", *one),
                 "slower.json": written(tmp, "slower.json", "--flops", "1e12", "--bytes", "2e10"),
                 "timed.json": written(tmp, "timed.json", *one, "--measured-ms", "50000")}
    return {**files, "schema-only.json": json.dumps({"schema": roofline.SCHEMA}).encode()}


def diff(before, after, **gates):
    return {"--diff": [before, after], **{f"--{name.replace('_', '-')}": value for name, value in gates.items()}}


# (what is typed into the form, exit code, part of the error)
DIFFS = (
    (diff("base.json", "slower.json", ci_gate="5"), 3, "ci-gate: 'roofline latency floor' regressed 100.0%"),
    (diff("base.json", "slower.json", ci_gate="150"), 0, ""),
    (diff("base.json", "base.json", ci_gate="0"), 0, ""),
    (diff("slower.json", "base.json", ci_gate="5"), 0, ""),  # faster is no regression
    (diff("base.json", "slower.json"), 0, ""),  # no gate, so only a report
    # a roofline has no kernel counters, and a gate that checked nothing must not pass
    (diff("base.json", "slower.json", counter_gate="5"), 3, "counter-gate: no kernel has counters on both sides"),
    (diff("base.json", "schema-only.json", ci_gate="5"), 2, "--diff after: no attribution rows parsed"),
    (diff("schema-only.json", "base.json", ci_gate="5"), 2, "--diff before: no attribution rows parsed"),
    (diff("base.json", "missing.json", ci_gate="5"), 2, "--diff: no such file: missing.json"),
)
BOUNDS = (
    # 50 s against a floor of 22.6 ms is a gap of 2210x
    ({"paths": ["timed.json"], "--bounds-gate": "5"}, 3, "bounds-gate: trace-exceeds-bound"),
    ({"paths": ["timed.json"], "--bounds-gate": "5000"}, 0, ""),
    # nothing was measured, so there is nothing to hold against the bound
    ({"paths": ["base.json"], "--bounds-gate": "5"}, 3, "bounds-gate: no physical-bound checks could be evaluated"),
    ({"paths": ["schema-only.json"], "--bounds-gate": "5"}, 2, "nothing to report on. schema-only.json: "),
)
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True})


class XrayRooflineGateParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = receipts()
        cls.parser = build_parser()

    def alike(self, cases):
        """Run each case on both sides, and compare the code, the text, the error and the file out.json."""
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code, reason in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, self.parser, Path(tmp), self.files, "xray", values)
                    self.assertEqual(in_app, in_shell)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    if reason:
                        self.assertIn(reason, in_shell[2])
                    else:
                        self.assertEqual(in_shell[2], "")
                    if "--out" in values:
                        # a failed gate leaves its evidence, and a diff that was refused leaves no file
                        self.assertEqual(in_shell[3] is not None, code != 2)

    def test_a_diff_of_two_rooflines_ends_alike(self):
        self.alike([({**values, "--out": "out.json"}, code, reason) for values, code, reason in DIFFS])

    def test_the_bounds_gate_on_a_roofline_ends_alike(self):
        self.alike(BOUNDS)

    def test_each_form_of_the_output_ends_alike(self):
        """The code is about the receipt, so no form of the report may change it."""
        self.alike([({"paths": [name], **form}, code, reason) for form in FORMS
                    for name, code, reason in (("base.json", 0, ""), ("schema-only.json", 2, "nothing to report on. "))])


if __name__ == "__main__":
    unittest.main()
