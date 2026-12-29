"""G26: the action loop consumes local OCR output, clicks once, and receipts the latency."""

import json
import shutil
import sys
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import action_loop

SCREEN = Path(__file__).resolve().parent / "fixtures" / "action-loop" / "screen.png"
HAVE_TESSERACT = bool(shutil.which("tesseract"))


@unittest.skipUnless(HAVE_TESSERACT, "needs local tesseract")
class Ocr(unittest.TestCase):
    def test_reads_real_words_with_boxes(self):
        words = {w["text"]: w for w in action_loop.ocr(SCREEN)}
        self.assertIn("Apply", words)
        self.assertIn("Roofline", words)
        _x, y, w, _h = words["Apply"]["box"]
        self.assertGreater(w, 80)          # the 56px label, not a stray mark
        self.assertGreater(y, 200)         # below the title line
        self.assertGreater(words["Apply"]["conf"], 80)

    def test_missing_image_names_the_file(self):
        with self.assertRaisesRegex(action_loop.ActionLoopError, "no such screen image"):
            action_loop.ocr("/nonexistent/screen.png")


class Locate(unittest.TestCase):
    WORDS: ClassVar[list[dict[str, object]]] = [
        {"text": "Roofline", "conf": 92.0, "box": [64, 73, 156, 33]},
        {"text": "Bench", "conf": 96.0, "box": [237, 73, 115, 33]},
        {"text": "Apply", "conf": 96.0, "box": [330, 305, 144, 50]},
    ]

    def test_single_word_centres(self):
        got = action_loop.locate(self.WORDS, "apply")
        self.assertEqual(got["text"], "Apply")
        self.assertEqual(got["point"], [(330 + 474) // 2, (305 + 355) // 2])

    def test_adjacent_words_group_into_one_label(self):
        got = action_loop.locate(self.WORDS, "Roofline Bench")
        self.assertEqual(got["box"], [64, 73, 237 + 115 - 64, 33])
        self.assertEqual(got["point"][0], (64 + 352) // 2)

    def test_the_most_confident_repeat_wins_over_the_first(self):
        words = [{"text": "Apply", "conf": 61.0, "box": [10, 10, 60, 20]},
                 {"text": "Apply", "conf": 95.0, "box": [10, 300, 60, 20]}]
        self.assertEqual(action_loop.locate(words, "Apply")["point"], [40, 310])

    def test_no_match_raises(self):
        with self.assertRaisesRegex(action_loop.ActionLoopError, "no OCR word matches"):
            action_loop.locate(self.WORDS, "Cancel")


class Binaries(unittest.TestCase):
    def test_missing_binary_is_named_before_any_work(self):
        with mock.patch.object(action_loop.shutil, "which", return_value=None), \
                self.assertRaisesRegex(action_loop.ActionLoopError, "needs local tesseract and xdotool"):
            action_loop.require_binaries()

    def test_both_present_passes(self):
        with mock.patch.object(action_loop.shutil, "which", return_value="/usr/bin/tool"):
            action_loop.require_binaries()


class Loop(unittest.TestCase):
    def test_receipt_times_every_stage_and_clicks_the_match(self):
        clicked = []

        def fake_click(x, y):
            clicked.append((x, y))
            return [x, y]

        receipt = action_loop.run_action_loop(SCREEN, "Apply", click_fn=fake_click) \
            if HAVE_TESSERACT else None
        if receipt is None:
            self.skipTest("needs local tesseract")
        self.assertEqual(receipt["schema"], "coreglass/action-loop/v1")
        self.assertEqual(receipt["prov"], "measured")
        self.assertEqual(clicked, [tuple(receipt["click"]["verified"])])
        self.assertEqual(receipt["click"]["verified"], [receipt["click"]["x"], receipt["click"]["y"]])
        # The click lands inside the Apply box tesseract reported.
        x, y, w, h = receipt["match"]["box"]
        self.assertTrue(x <= clicked[0][0] <= x + w and y <= clicked[0][1] <= y + h)
        self.assertEqual(set(receipt["stages_ms"]), {"ocr", "decide", "click"})
        self.assertAlmostEqual(
            receipt["total_ms"], sum(receipt["stages_ms"].values()), delta=0.5)
        self.assertEqual(receipt["budget_ms"], 1000.0)

    def test_a_click_that_does_not_land_is_an_error(self):
        def lost_click(x, y):
            raise action_loop.ActionLoopError("click did not land")

        with self.assertRaisesRegex(action_loop.ActionLoopError, "click did not land"):
            action_loop.run_action_loop(SCREEN, "Apply", click_fn=lost_click) \
                if HAVE_TESSERACT else self.skipTest("needs local tesseract")

    def test_receipt_is_json_and_markdown_prints_the_verdict(self):
        receipt = {"schema": action_loop.ACTION_LOOP_SCHEMA, "screen": "s.png", "text": "Apply",
                   "match": {"text": "Apply", "conf": 96.0, "box": [1, 2, 3, 4]},
                   "click": {"x": 2, "y": 4, "verified": [2, 4]},
                   "stages_ms": {"ocr": 190.0, "decide": 0.1, "click": 9.0},
                   "total_ms": 199.1, "budget_ms": 1000.0, "ok": True}
        self.assertEqual(json.loads(json.dumps(receipt))["total_ms"], 199.1)
        text = action_loop.markdown(receipt)
        self.assertIn("under budget", text)
        self.assertIn("| ocr | 190.0 |", text)

    def test_over_budget_is_not_ok(self):
        slow = {"screen": "s.png", "text": "Apply",
                "match": {"text": "Apply", "conf": 96.0, "box": [1, 2, 3, 4]},
                "click": {"x": 2, "y": 4, "verified": [2, 4]},
                "stages_ms": {"ocr": 1200.0, "decide": 0.1, "click": 9.0},
                "total_ms": 1209.1, "budget_ms": 1000.0, "ok": False}
        self.assertIn("OVER BUDGET", action_loop.markdown(slow))


if __name__ == "__main__":
    unittest.main()
