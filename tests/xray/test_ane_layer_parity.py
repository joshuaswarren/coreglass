"""G12: `xray` on the Metal/Vulkan/ANE layer comparison ends with the same exit code in the app as in a shell.

tests/test_xray_apple_layers.py has the numbers of the comparison. Here every capture runs from the form of the app
(POST /api/tools/run) and as its own process, and the text, the error and the written file must be the same too, through
the plain read, --diff and its gates. POST /api/xray/ingest has no exit code: it must take a layer receipt when the
shell ends with 0 and refuse it when the shell does not.

Exit codes of the plain read: 0 for a capture that yields a comparison, 2 when nothing that was given could be judged.
A capture that parses to rows is never 0 for one form of the output and non-zero for another, so each form is run over
the same captures.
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

from coreglass import xray
from coreglass.__main__ import build_parser

FIXTURE = Path(__file__).parent.parent / "fixtures" / "receipts" / "apple-layers.json"
OUT = "out.json"
READABLE = ("layers.json", "unmatched.json", "heavy.json")


def rebuild(mutate):
    """The fixture receipt with one layer, one backend or one field changed."""
    doc = json.loads(FIXTURE.read_text())
    mutate(doc)
    return json.dumps(doc).encode()


def heavy(doc):
    """The same layers at twice the dispatch time: the worst regression the gates can flag."""
    for layer in doc["layers"]:
        for sample in layer.values():
            if isinstance(sample, dict) and "dispatch_us" in sample:
                sample["dispatch_us"] *= 2


def unmatched(doc):
    """No ANE on the first layer and no Metal on the second: layers never borrow a timing or a limit."""
    del doc["layers"][0]["ane"]
    del doc["layers"][1]["metal"]


FILES = {
    "layers.json": FIXTURE.read_bytes(),
    "unmatched.json": rebuild(unmatched),
    "heavy.json": rebuild(heavy),
    # one broken producer detail per way a layer capture can be invalid
    "zero-dispatch.json": rebuild(lambda d: d["layers"][0]["metal"].update(dispatch_us=0)),
    "text-dispatch.json": rebuild(lambda d: d["layers"][0]["vulkan"].update(dispatch_us="4")),
    "unknown-field.json": rebuild(lambda d: d["layers"][0]["metal"].update(warp_size=32)),
    "duplicate-layer.json": rebuild(lambda d: d["layers"][1].update(name=d["layers"][0]["name"])),
    "nameless-layer.json": rebuild(lambda d: d["layers"][1].pop("name")),
    "unknown-backend.json": rebuild(lambda d: d["layers"][1].update(rocm={"source": "a ROCm capture", "dispatch_us": 3})),
    "no-layers.json": rebuild(lambda d: d.update(layers=[])),
    "bad-prov.json": rebuild(lambda d: d.update(prov="modeled")),
    "subnormal-ratio.json": rebuild(lambda d: d["layers"][0]["ane"].update(dispatch_us=1e-320)),
    "torn.json": b'{"schema": "coreglass/apple-layers/v1", "layers": [',
    "empty.json": b"{}",
}
# capture -> exit code of the plain read; a readable capture is 0, every invalid one is 2
READS = {name: (0 if name in READABLE else 2) for name in FILES}
# capture -> the reason it is refused. A capture must end with 2 for its own reason: a refusal that swapped the reason for
# another one, or a parser that accepted the field and refused elsewhere, still has to say what is wrong with this file.
REFUSED = {
    "zero-dispatch.json": "metal: expected positive finite dispatch_us",
    "text-dispatch.json": "vulkan: expected positive finite dispatch_us",
    "unknown-field.json": "metal: unexpected field warp_size",
    "duplicate-layer.json": "duplicate layer: block.0.attn",
    "nameless-layer.json": "expected a nonempty name",
    "unknown-backend.json": "block.1.attn: expected metal, vulkan or ane dispatches",
    "no-layers.json": "expected a nonempty layers list",
    "bad-prov.json": "expected measured, replay or demo prov",
    "subnormal-ratio.json": "dispatch_us ratio out of range",
    "torn.json": "unrecognized receipt format",
    "empty.json": "unrecognized receipt format",
}
# every form of the output, on a capture that reads and on one that does not: a refused capture prints its reason whatever
# the form would have been, and no form may turn a refusal into a report or the other way round
FORMS = ({}, {"--json": True}, {"--summary": True}, {"--term": True}, {"--json": True, "--out": OUT})
# (what is typed into the form, exit code, part of the error)
READ_CASES = [
    ({"paths": [name], **form}, 0, "") for form in FORMS for name in READABLE
] + [
    ({"paths": [name], **form}, 2, reason) for form in FORMS
    for name, reason in REFUSED.items()
]
MIXED_CASES = (
    ({"paths": ["torn.json", "layers.json"]}, 0, ""),  # one readable capture is enough
    ({"paths": ["torn.json", "no-layers.json"]}, 2, "nothing to report on"),
    ({"paths": ["missing.json"]}, 2, "nothing to report on. missing.json"),
    ({"paths": ["layers.json"], "--top": "0"}, 2, "argument --top: must be >= 1"),
    ({"paths": ["layers.json"], "--device": "gb10"}, 0, ""),
    ({"paths": ["layers.json"], "--device": ["gb10", "gb10"]}, 2, "--device takes one name for a report"),
)
DIFF_CASES = (
    ({"--diff": ["layers.json", "layers.json"], "--out": OUT}, 0, ""),
    ({"--diff": ["layers.json", "heavy.json"], "--ci-gate": "300"}, 0, ""),
    ({"--diff": ["layers.json", "heavy.json"], "--ci-gate": "10"}, 3, "ci-gate: "),
    ({"--diff": ["layers.json", "heavy.json"], "--counter-gate": "5"}, 3, "no kernel has counters on both sides"),
    ({"--diff": ["layers.json", "heavy.json"], "--compare": True}, 0, ""),
    ({"--diff": ["layers.json", "torn.json"]}, 2, "--diff after: no attribution rows parsed"),
    ({"--diff": ["torn.json", "torn.json"]}, 2, "--diff before: no attribution rows parsed"),
    ({"--diff": ["layers.json", "empty.json"]}, 2, "unrecognized receipt format"),
    ({"--diff": ["layers.json", "missing.json"]}, 2, "--diff: no such file: missing.json"),
    ({"--diff": ["layers.json", "heavy.json"], "--summary": True}, 2, "--diff cannot be combined with --bundle, --summary or --json"),
    ({"--diff": ["layers.json", "heavy.json"], "--ci-gate": "-1"}, 2, "--ci-gate must be a finite non-negative percent"),
)


class AneLayerParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = build_parser()

    def alike(self, cases, files=FILES):
        """Run each case on both sides and compare the code, the text, the error and out.json. Return what the shell gave."""
        ends = []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, code, reason in cases:
                with self.subTest(values=values):
                    in_app, in_shell = app_runs.both(app, port, self.parser, Path(tmp), files, "xray", values)
                    self.assertEqual((in_app[0], in_shell[0]), (code, code), in_shell[2])
                    self.assertEqual(in_app, in_shell)
                    if reason:
                        self.assertIn(reason, in_shell[2])
                    else:
                        self.assertEqual(in_shell[2], "")
                    ends.append(in_shell)
        self.assertEqual(len(ends), len(cases))
        return ends

    def test_each_capture_ends_alike_in_each_form_of_the_output(self):
        self.alike(READ_CASES)

    def test_the_layer_comparison_is_in_the_report_that_ends_with_0(self):
        # without this the codes could be those of a generic JSON reader, which has no layer comparison
        plain, without_ane, term = self.alike([
            ({"paths": ["layers.json"], "--json": True}, 0, ""),
            ({"paths": ["unmatched.json"], "--json": True}, 0, ""),
            ({"paths": ["layers.json"], "--term": True}, 0, ""),
        ])
        report = json.loads(plain[1])
        self.assertEqual(report["tools"], ["coreglass:apple-layers"])
        self.assertEqual(report["skipped"], [])
        self.assertEqual([(r["layer"], r["backend"], r["value"]) for r in report["attribution"]], [
            ("block.0.attn", "metal", 12), ("block.0.attn", "vulkan", 4), ("block.0.attn", "ane", 8),
            ("block.1.attn", "metal", 6), ("block.1.attn", "ane", 6)])
        self.assertEqual([(r["model"]["gpu_over_ane"], r["model"]["delta_us"]) for r in report["attribution"]
                          if r["component"] == "gpu"], [(1.5, 4), (0.5, -4), (1.0, 0)])
        self.assertNotIn("gpu_over_ane", report["attribution"][2]["model"])  # the ANE is its own baseline
        self.assertEqual([(r["layer"], r["backend"]) for r in json.loads(without_ane[1])["attribution"]],
                         [("block.0.attn", "metal"), ("block.0.attn", "vulkan"), ("block.1.attn", "ane")])
        self.assertIn("APPLE SILICON DISPATCHES BY LAYER", term[1])

    def test_a_mix_of_captures_ends_alike(self):
        self.alike(MIXED_CASES)

    def test_a_diff_of_two_layer_receipts_ends_alike(self):
        ends = self.alike(DIFF_CASES)
        table = ends[4][1]
        self.assertTrue(table.startswith("# xray diff"), table[:80])
        self.assertIn("block.0.attn", table)
        saved = json.loads(ends[0][3])
        self.assertEqual(saved["schema"], "coreglass/xray-diff/v1")
        self.assertIn("out.json: diff of 5 x 5 attribution rows", ends[0][1])
        self.assertIn("regressed 100.0%", ends[2][2])

    def test_a_saved_report_ends_alike_when_it_is_validated(self):
        report = xray.ingest([FIXTURE])
        good = json.dumps(report).encode()
        broken = json.loads(good)
        del broken["attribution"][0]["value"]
        self.alike([({"--validate": ["saved.json"]}, 0, "")], {"saved.json": good})
        end, = self.alike([({"--validate": ["saved.json"]}, 1, "")], {"saved.json": json.dumps(broken).encode()})
        self.assertIn("missing required key 'value'", end[1])  # the finding is the report's, on the standard output

    def test_the_ingest_endpoint_takes_a_receipt_only_when_the_shell_ends_with_0(self):
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            app_runs.put(Path(tmp), FILES)
            for name, code in READS.items():
                with self.subTest(receipt=name):
                    path = Path(tmp) / name
                    shell = subprocess.run([sys.executable, "-m", "coreglass", "xray", str(path)], cwd=app_runs.ROOT,
                                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
                    query = urllib.parse.urlencode({"path": path})
                    status, answer = gui.call(port, f"/api/xray/ingest?{query}", {}, {app_runs.KEY: app.key})
                    self.assertEqual((shell.returncode, status), (code, 400 if code else 200), answer)
            kept = {file["name"] for file in app.xray_receipts()["files"]}
            self.assertEqual(kept, {name for name, code in READS.items() if code == 0})


if __name__ == "__main__":
    unittest.main()
