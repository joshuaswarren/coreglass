"""G26: the browser action loop, without a browser. The `browser` CI job runs the real one."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import action_footprint, action_loop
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
        if MODE == "hang-start" or MODE == "hang-later" and method == "Page.captureScreenshot":
            print("still loading", file=sys.stderr, flush=True)
            continue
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
            if MODE != "drop" and not (MODE == "drop-second" and len(clicks) == 1):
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

    def test_footprint_brackets_each_capture_and_confirmation(self):
        events = []

        @contextlib.contextmanager
        def meter(root):
            self.assertEqual(root, self.root)
            events.append("start")
            stats = {}
            yield stats
            events.append("stop")
            stats["samples"] = 4

        original = loop.Browser.call

        def track(browser, method, **params):
            if method == "Page.captureScreenshot":
                events.append("capture")
            result = original(browser, method, **params)
            if params.get("expression") == "window.clicks":
                events.append("confirmed")
            return result

        with mock.patch.object(action_footprint, "own_scope", return_value=self.root), \
                mock.patch.object(action_footprint, "measure", meter), \
                mock.patch.object(loop.Browser, "call", track):
            code, out, err = self.main(extra=["--steps", "2", "--footprint"])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(events, ["start", "capture", "confirmed", "stop"] * 2)
        for step in json.loads(out)["steps"]:
            self.assertEqual(step["footprint"], {"samples": 4})

    def test_missing_counters_or_lost_click_cannot_produce_a_footprint(self):
        path = self.root / "footprint.json"
        with mock.patch.object(action_footprint, "own_scope", return_value=self.root), \
                mock.patch.object(action_footprint, "machine", return_value={}):
            for mode, error in (("ok", "cpu.stat"), ("drop", "click did not land")):
                if mode == "drop":
                    (self.root / "cpu.stat").write_text("usage_usec 200\n")
                    (self.root / "memory.current").write_text("100")
                code, out, err = self.main(mode, extra=["--footprint", "-o", str(path)])
                self.assertEqual((code, out), (2, ""))
                self.assertIn(error, err)
                self.assertFalse(path.exists())

    def test_press_type_and_close_speak_the_protocol_without_confirming(self):
        fake = self.root / "chrome"
        fake.write_text(FAKE.format(python=sys.executable, mode="ok"))
        fake.chmod(0o755)
        sent = []
        original = loop.Browser.call

        def record(browser, method, **params):
            sent.append(method)
            return original(browser, method, **params)

        with mock.patch.object(loop.Browser, "call", record), loop.Browser(str(fake), self.root) as browser:
            browser.open(loop.PAGE)
            browser.press(5, 6)  # three mouse events, no confirmation read
            browser.type("GLM-5")  # a keyDown and a keyUp per character
            browser.close()
        self.assertEqual(sent[-14:], ["Input.dispatchMouseEvent"] * 3 + ["Input.dispatchKeyEvent"] * 10
                         + ["Target.closeTarget"])
        self.assertEqual((browser._session, browser._target, browser.clicks), (None, None, []))
        with mock.patch.object(loop.Browser, "call", record), loop.Browser(str(fake), self.root) as browser:
            browser.open(loop.PAGE)
            browser.close()
            browser.open(loop.PAGE, ready="window.clicks.length === 0")  # a fresh tab after a close
            browser.capture(self.root / "other.png", (1, 2, 3, 4))  # another region than REGION
            clip = json.loads((self.root / "other.png").read_text())
        self.assertLess(sent.index("Target.closeTarget"), max(i for i, m in enumerate(sent) if m == "Target.createTarget"))
        self.assertEqual(clip, {"x": 1, "y": 2, "width": 3, "height": 4, "scale": 1})

    def test_three_steps_in_one_tab(self):
        path = self.root / "task.json"
        code, out, err = self.main(extra=["--steps", "3", "-o", str(path)])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.count("| capture |"), 3)
        receipt = json.loads(path.read_text())
        self.assertEqual(receipt["schema"], "coreglass/browser-task-loop/v1")
        self.assertTrue(receipt["ok"])
        self.assertEqual([s["step"] for s in receipt["steps"]], [1, 2, 3])
        self.assertEqual([s["screen"] for s in receipt["steps"]],
                         ["region-1.png", "region-2.png", "region-3.png"])

    def test_a_slow_middle_step_fails_the_task_even_if_the_average_is_fast(self):
        # Five clock reads per step: start, capture, OCR, decision, confirmation.
        times = [0, .1, .2, .3, .4, 1, 1.1, 1.2, 1.3, 2, 3, 3.1, 3.2, 3.3, 3.4]
        with mock.patch.object(action_loop.time, "perf_counter", side_effect=times):
            code, out, _ = self.main(extra=["--steps", "3"])
        self.assertEqual(code, 1)
        receipt = json.loads(out)
        self.assertEqual([s["ok"] for s in receipt["steps"]], [True, False, True])
        self.assertEqual(receipt["max_ms"], 1000)
        self.assertFalse(receipt["ok"])

    def test_a_dropped_second_click_is_not_confirmed_by_the_first(self):
        path = self.root / "task.json"
        code, out, err = self.main("drop-second", extra=["--steps", "3", "-o", str(path)])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("asked for click 2", err)
        self.assertFalse(path.exists())

    def test_no_empty_task(self):
        code, out, err = self.main(extra=["--steps", "0"])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("--steps must be positive", err)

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

    def test_only_the_first_command_gets_the_start_timeout_and_a_timeout_shows_the_browser_log(self):
        for mode, start, later, message in (
                ("hang-start", 2, 60, "Browser.getVersion timed out after 2s: still loading"),
                ("hang-later", 60, 2, "Page.captureScreenshot timed out after 2s: still loading")):
            with self.subTest(mode=mode), mock.patch.object(loop, "START_TIMEOUT_S", start), \
                    mock.patch.object(loop, "CDP_TIMEOUT_S", later):
                code, out, err = self.main(mode)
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


class BrowserReceipt(unittest.TestCase):
    def test_measured_browser_task(self):
        path = Path(__file__).parent / "fixtures" / "action-loop" / "browser" / "receipt.json"
        task = json.loads(path.read_text())
        self.assertEqual((task["surface"], task["prov"]), ("browser", "measured"))
        self.assertTrue(task["ok"])
        steps = task["steps"]
        self.assertGreaterEqual(len(steps), 3)
        self.assertEqual(task["max_ms"], max(s["total_ms"] for s in steps))
        self.assertEqual(len({tuple(s["click"]["verified"]) for s in steps[:3]}), 3)
        for i, step in enumerate(steps, 1):
            with self.subTest(step=i):
                self.assertEqual((step["step"], step["prov"], step["text"]), (i, "measured", "Apply"))
                self.assertEqual(step["match"]["text"], "Apply")
                x, y, w, h = step["match"]["box"]
                point = [task["region"][0] + x + w // 2, task["region"][1] + y + h // 2]
                self.assertEqual(step["click"], {"x": point[0], "y": point[1], "verified": point,
                                                 "target": "apply", "trusted": True})
                stages = step["stages_ms"]
                self.assertEqual(set(stages), {"capture", "ocr", "decide", "click"})
                self.assertGreater(stages["capture"], 0)
                self.assertAlmostEqual(step["total_ms"], sum(stages.values()), delta=0.5)
                self.assertLess(step["total_ms"], 1000)
                self.assertTrue(step["ok"])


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
