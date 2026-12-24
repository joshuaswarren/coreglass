"""`xray` and `eval` end with 2 when nothing that they were given could be judged, from a shell and from the app.

They printed "skipped" and ended with 0, so a gate passed on a receipt that was never written.
"""
import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

import test_gui_parity as gui
from coreglass.__main__ import main

FIXTURES = Path(__file__).parent / "fixtures" / "receipts"
ROOFLINE = FIXTURES / "roofline.json"
STEP = {"label": "step", "token_unix": [0.0, 0.1, 0.2], "mem_gb": []}
BAD = {"text.json": b"no JSON", "cut.json": b'{"schema":', "empty.json": b"", "list.json": b"[]", "object.json": b"{}",
       "bytes.json": b"\xff\xfe\x00\xe9"}


def shell(*argv):
    out, err, code = io.StringIO(), io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            main([str(a) for a in argv])
        except SystemExit as ended:
            code = ended.code or 0
    return code, out.getvalue(), err.getvalue()


class NothingRead(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, data in BAD.items():
            (self.folder / name).write_bytes(data)
        (self.folder / "step.json").write_text(json.dumps(STEP))

    def test_no_paths_is_a_usage_error_not_a_traceback(self):
        for command in ("xray", "eval"):
            code, _, err = shell(command)
            self.assertEqual((code, "Traceback" in err), (2, False), err)

    def test_a_file_that_cannot_be_judged_is_exit_2_with_its_reason(self):
        for command in ("xray", "eval"):
            for name in (*BAD, "gone.json"):
                with self.subTest(command=command, file=name):
                    code, out, err = shell(command, "--json", self.folder / name)
                    self.assertEqual(code, 2)
                    self.assertIn(f"coreglass {command}: error: nothing to report on. {self.folder / name}: ", err)
                    self.assertEqual(len(json.loads(out)["skipped"]), 1)

    def test_zero_paths_is_the_usage_error_not_the_skip_path(self):
        """No paths at all is a parser error, so the skipped==paths check never sees an empty list."""
        for command in ("xray", "eval"):
            with self.subTest(command=command):
                code, _, err = shell(command, "--json")
                self.assertEqual((code, f"coreglass {command}: error: " in err), (2, True), err)
                self.assertNotIn("nothing to report on", err)

    def test_every_form_of_the_report_is_written_before_it_ends(self):
        gone, out = self.folder / "gone.json", self.folder / "out.json"
        for flags in (["--out", out], ["--summary", "--out", out], ["--bundle", out]):
            with self.subTest(flags=flags):
                out.unlink(missing_ok=True)
                self.assertEqual(shell("xray", *flags, "--json", gone)[0], 2)
                self.assertTrue(json.loads(out.read_text()))
        out.unlink()
        self.assertEqual(shell("eval", "--emit", out, gone)[0], 2)
        self.assertEqual(json.loads(out.read_text())["nanoclimb"]["rows"], 0)

    def test_the_reason_counts_the_other_files(self):
        for command in ("xray", "eval"):
            code, _, err = shell(command, self.folder / "gone.json", self.folder / "text.json", self.folder / "list.json")
            self.assertEqual((code, err.strip().endswith("(and 2 more)")), (2, True), err)

    def test_one_file_that_is_judged_is_enough(self):
        gone = self.folder / "gone.json"
        for argv in (["xray", ROOFLINE, gone], ["eval", ROOFLINE, gone], ["eval", gone, "--stream", self.folder / "step.json"]):
            with self.subTest(argv=argv[0]):
                code, out, err = shell(*argv, "--json")
                self.assertEqual((code, err, len(json.loads(out)["skipped"])), (0, "", 1))

    def test_every_example_receipt_is_read_by_xray(self):
        for path in sorted(p for p in FIXTURES.iterdir() if p.is_file()):
            with self.subTest(receipt=path.name):
                self.assertEqual(shell("xray", "--json", path)[0], 0)

    def test_the_app_ends_as_the_shell_does(self):
        with gui.served() as (app, port):
            for command in ("xray", "eval"):
                for names in (["gone.json"], ["gone.json", str(ROOFLINE)]):
                    paths = [str(self.folder / n) for n in names]
                    with self.subTest(command=command, files=len(names)):
                        form = {"command": command, "values": {"paths": paths, "--json": True}}
                        status, job = gui.call(port, "/api/tools/run", form, {"X-Coreglass-Key": app.key})
                        self.assertEqual(status, 200, job)
                        until = time.monotonic() + 120
                        while (done := app.tools.status(job["id"]))["running"] and time.monotonic() < until:
                            time.sleep(0.05)
                        code, out, err = shell(command, "--json", *paths)
                        self.assertEqual((done["code"], done["errors"].strip()), (code, err.strip()))
                        self.assertEqual(done["json"]["skipped"], json.loads(out)["skipped"])
                        self.assertEqual(code, 2 if len(names) == 1 else 0)


if __name__ == "__main__":
    unittest.main()
