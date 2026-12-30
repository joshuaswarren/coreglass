"""G26: the browser action loop, without a browser. The `browser` CI job runs the real one."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import action_loop
from tools import browser_action_loop as loop

WORDS = [{"text": "Apply", "conf": 96.0, "box": [280, 80, 100, 40]}]
# The centre of that box is (330, 100) in the region; REGION puts it here on the page.
POINT = (330 + loop.REGION[0], 100 + loop.REGION[1])

# A stand-in for Chrome: NUL-ended JSON on fds 3 and 4, and a page that records its clicks.
FAKE = """\
#!{python}
import base64, json, os, sys
buf, clicks = b"", []
MODE = {mode!r}
while True:
    chunk = os.read(3, 65536)
    if not chunk:
        sys.exit()
    buf += chunk
    while b"\\0" in buf:
        raw, buf = buf.split(b"\\0", 1)
        m = json.loads(raw)
        method, p, result = m["method"], m["params"], {{}}
        if method == "Browser.getVersion":
            result = {{"product": "Fake/1"}}
        elif method == "Target.createTarget":
            result = {{"targetId": "t"}}
        elif method == "Target.attachToTarget":
            result = {{"sessionId": "s"}}
        elif method == "Page.captureScreenshot":
            if MODE == "crash":
                sys.exit("[1:1:x.cc:FATAL:x.cc:9] renderer is gone\\n" + "#0 0x00\\n" * 9)
            result = {{"data": base64.b64encode(json.dumps(p["clip"]).encode()).decode()}}
        elif method == "Input.dispatchMouseEvent" and p["type"] == "mouseReleased":
            if MODE != "drop":
                clicks.append({{"target": "apply", "x": p["x"], "y": p["y"], "trusted": True}})
        elif method == "Runtime.evaluate":
            result = {{"result": {{"value": clicks if p["expression"] == "window.clicks" else True}}}}
        reply = {{"id": m["id"], "result": result}}
        if MODE == "refuse" and method == "Page.captureScreenshot":
            reply = {{"id": m["id"], "error": {{"message": "no surface"}}}}
        # An event first, and the reply in two writes: neither may confuse the reader.
        out = json.dumps({{"method": "Some.event", "params": {{}}}}).encode() + b"\\0"
        out += (b"not json" if MODE == "garbage" else json.dumps(reply).encode()) + b"\\0"
        os.write(4, out[:-5])
        os.write(4, out[-5:])
"""


class BrowserLoop(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def main(self, mode="ok", words=WORDS, extra=()):
        fake = self.root / "chrome"
        fake.write_text(FAKE.format(python=sys.executable, mode=mode))
        fake.chmod(0o755)
        self.seen = None

        def ocr(image):
            self.seen = json.loads(Path(image).read_text())
            return words

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(action_loop, "ocr", ocr), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = loop.main(["--browser", str(fake), *extra])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_captures_the_region_clicks_once_and_prints_the_receipt(self):
        code, out, err = self.main()
        self.assertEqual((code, err), (0, ""))
        receipt = json.loads(out)
        self.assertEqual(self.seen, dict(zip(("x", "y", "width", "height"), loop.REGION), scale=1))
        self.assertEqual(receipt["schema"], "coreglass/action-loop/v1")
        self.assertEqual((receipt["surface"], receipt["browser"]), ("browser", "Fake/1"))
        self.assertEqual(receipt["region"], list(loop.REGION))
        self.assertEqual(receipt["click"], {"x": POINT[0], "y": POINT[1], "verified": list(POINT)})
        self.assertEqual(list(receipt["stages_ms"]), ["capture", "ocr", "decide", "click"])
        self.assertAlmostEqual(receipt["total_ms"], sum(receipt["stages_ms"].values()), delta=0.5)
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["screen"], "region.png")  # no path of this machine

    def test_over_budget_exits_1_and_still_prints_the_receipt(self):
        with mock.patch.object(action_loop, "DEFAULT_BUDGET_MS", 0.0):
            code, out, _ = self.main()
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["ok"])

    def test_a_loop_that_does_not_complete_exits_2_without_a_receipt(self):
        for mode, words, message in (("drop", WORDS, "click did not land"),
                                     ("crash", WORDS, "x.cc:9] renderer is gone"),
                                     ("refuse", WORDS, "Page.captureScreenshot: no surface"),
                                     ("garbage", WORDS, "JSONDecodeError"),
                                     ("ok", [], "no OCR word matches")):
            with self.subTest(mode=mode, words=len(words)):
                code, out, err = self.main(mode, words)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(message, err)

    def test_the_receipt_goes_to_the_file_and_an_unwritable_one_exits_2(self):
        path = self.root / "new" / "receipt.json"
        code, out, _ = self.main(extra=["-o", str(path)])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(path.read_text())["ok"])
        self.assertIn("| capture |", out)
        code, out, err = self.main(extra=["-o", str(self.root)])  # a folder
        self.assertEqual((code, out), (2, ""))
        self.assertIn("IsADirectoryError", err)

    def test_a_browser_that_cannot_start_exits_2(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            loop.main(["--browser", str(self.root / "missing")])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("missing", err.getvalue())


class Confirmed(unittest.TestCase):
    CLICK = {"target": "apply", "x": 5, "y": 6, "trusted": True}

    def test_only_one_real_click_on_the_target_counts(self):
        self.assertEqual(loop.confirmed([self.CLICK], 5, 6), [5, 6])
        for clicks in ([], None, [self.CLICK] * 2, [self.CLICK | {"target": "decoy"}],
                       [self.CLICK | {"x": 7}], [self.CLICK | {"trusted": False}]):
            with self.subTest(clicks=clicks), self.assertRaises(action_loop.ActionLoopError):
                loop.confirmed(clicks, 5, 6)


if __name__ == "__main__":
    unittest.main()
