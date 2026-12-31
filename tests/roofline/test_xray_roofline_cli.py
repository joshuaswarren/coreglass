"""`xray` on roofline receipts ends 0 on a read and non-zero on missing or malformed roofline data.

A gate or the app reads the exit code and nothing else, so it must agree with what the library made of the
same bytes: rows read -> 0, nothing but a skip -> 2. The malformed cases are roofline receipts in schema
and shape — not just broken JSON — so the refusals under test are the roofline parser's own.
"""
import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

import test_gui_parity as gui

from coreglass import xray
from coreglass.__main__ import main

FIXTURES = Path(__file__).parent.parent / "fixtures"
ROOFLINE = FIXTURES / "receipts" / "roofline.json"
MODEL_ROOFLINE = FIXTURES / "receipts" / "model-roofline.json"
GLM_CONFIG = FIXTURES / "hf-configs" / "GLM-5.4.json"


def shell(*argv):
    out, err, code = io.StringIO(), io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            main([str(a) for a in argv])
        except SystemExit as ended:
            code = ended.code or 0
    return code, out.getvalue(), err.getvalue()


class XrayRooflineExitCodes(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, name, doc):
        path = self.folder / name
        path.write_text(json.dumps(doc))
        return path

    def malformed(self):
        """Roofline receipts whose JSON and schema are fine and whose data is not, each with why it is malformed."""
        base = json.loads(ROOFLINE.read_text())
        model = json.loads(MODEL_ROOFLINE.read_text())
        without = lambda doc, key: {k: v for k, v in doc.items() if k != key}
        return {
            "profile-not-object": (self.write("p1.json", {**base, "profile": "fast"}), "profile is a string"),
            "flops-not-number": (self.write("p2.json", {**base, "profile": {**base["profile"], "F": "fast"}}),
                                 "the peak rate is a string"),
            "bandwidth-zero": (self.write("p3.json", {**base, "profile": {**base["profile"], "BW": 0}}),
                               "the bandwidth is zero"),
            "schema-only": (self.write("p4.json", {"schema": "coreglass/roofline/v1"}), "only the schema key"),
            "flops-missing": (self.write("p5.json", without(base, "flops")), "no FLOP count"),
            "decode-missing": (self.write("p6.json", without(model, "decode")), "a model receipt without its decode side"),
            "decode-flops-string": (self.write("p7.json", {**model, "decode": {**model["decode"], "flops": "lots"}}),
                                    "a decode FLOP count that is a string"),
            "model-peak-zero": (self.write("p8.json", {**model, "profile": {**model["profile"], "F": 0}}),
                                "a model receipt on a zero-FLOP/s device"),
        }

    def test_the_roofline_subcommand_chains_into_xray_end_to_end(self):
        plain = self.folder / "plain.json"
        code, _, err = shell("roofline", "--gpu", "b60", "--flops", 1e12, "--bytes", 1e10, "--emit", plain)
        self.assertEqual((code, err), (0, ""), err)
        code, out, err = shell("xray", "--json", plain)
        self.assertEqual((code, err), (0, ""), err)
        rows = json.loads(out)["attribution"]
        self.assertEqual([r["label"] for r in rows], ["roofline latency floor"])
        # the report of the CLI is the report of the library on the same bytes, row for row
        self.assertEqual(rows, xray.ingest([plain])["attribution"])

        modeled = self.folder / "modeled.json"
        code, _, err = shell("roofline", "--gpu", "b60", "--model", GLM_CONFIG, "--emit", modeled)
        self.assertEqual((code, err), (0, ""), err)
        code, out, err = shell("xray", "--json", modeled)
        self.assertEqual((code, err), (0, ""), err)
        rows = json.loads(out)["attribution"]
        self.assertEqual([r["label"] for r in rows], ["decode latency floor", "prefill latency floor"])
        self.assertEqual(rows, xray.ingest([modeled])["attribution"])

    def test_the_bundled_roofline_receipts_are_read_with_exit_zero(self):
        for fixture, floor in ((ROOFLINE, "roofline latency floor"), (MODEL_ROOFLINE, "decode latency floor")):
            with self.subTest(receipt=fixture.name):
                code, out, err = shell("xray", "--json", fixture)
                self.assertEqual((code, err), (0, ""), err)
                report = json.loads(out)
                self.assertEqual(report["skipped"], [])
                self.assertIn(floor, [r["label"] for r in report["attribution"]])

    def test_a_missing_roofline_receipt_is_nonzero_with_its_reason(self):
        gone = self.folder / "gone.json"
        code, out, err = shell("xray", "--json", gone)
        self.assertNotEqual(code, 0)
        self.assertEqual(code, 2)
        self.assertIn(f"nothing to report on. {gone}: ", err)
        self.assertEqual(len(json.loads(out)["skipped"]), 1)

    def test_malformed_roofline_data_is_nonzero_with_its_reason(self):
        for name, (path, why) in self.malformed().items():
            with self.subTest(malformed=name, because=why):
                code, out, err = shell("xray", "--json", path)
                self.assertNotEqual(code, 0, f"{why}: xray ended 0 on it")
                self.assertEqual(code, 2)
                self.assertIn(f"nothing to report on. {path}: ", err)
                self.assertEqual(len(json.loads(out)["skipped"]), 1)

    def test_the_exit_code_is_the_library_verdict_on_the_same_bytes(self):
        cases = [("read", ROOFLINE), ("read", MODEL_ROOFLINE), ("missing", self.folder / "gone.json")]
        cases += [(name, path) for name, (path, _) in self.malformed().items()]
        for name, path in cases:
            with self.subTest(case=name):
                read_rows = bool(xray.ingest([path])["attribution"])
                code, out, _ = shell("xray", "--json", path)
                self.assertEqual(code == 0, read_rows, f"exit {code} but the library read rows: {read_rows}")
                self.assertEqual(json.loads(out)["attribution"], xray.ingest([path])["attribution"])

    def test_the_app_ends_as_the_shell_does(self):
        malformed = self.write("broken.json", {**json.loads(ROOFLINE.read_text()), "flops": "lots"})
        with gui.served() as (app, port):
            for paths in ([str(ROOFLINE)], [str(self.folder / "gone.json")], [str(malformed)]):
                with self.subTest(paths=[Path(p).name for p in paths]):
                    form = {"command": "xray", "values": {"paths": paths, "--json": True}}
                    status, job = gui.call(port, "/api/tools/run", form, {"X-Coreglass-Key": app.key})
                    self.assertEqual(status, 200, job)
                    until = time.monotonic() + 120
                    while (done := app.tools.status(job["id"]))["running"] and time.monotonic() < until:
                        time.sleep(0.05)
                    code, out, err = shell("xray", "--json", *paths)
                    self.assertEqual((done["code"], done["errors"].strip()), (code, err.strip()))
                    self.assertEqual(done["json"]["skipped"], json.loads(out)["skipped"])
                    self.assertEqual(code, 0 if paths == [str(ROOFLINE)] else 2)


if __name__ == "__main__":
    unittest.main()
