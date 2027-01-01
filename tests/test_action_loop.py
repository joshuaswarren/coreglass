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

    def test_a_word_with_a_taller_box_stays_in_its_own_label(self):
        # tesseract boxes a digit taller than the word beside it, so its top edge is higher.
        # Sorting by the top would read this row as "1 Deploy 2 Deploy" and lose both labels.
        words = [{"text": "Deploy", "conf": 95.0, "box": [149, 157, 110, 26]},
                 {"text": "1", "conf": 95.0, "box": [244, 153, 18, 34]},
                 {"text": "Deploy", "conf": 96.0, "box": [541, 157, 110, 26]},
                 {"text": "2", "conf": 96.0, "box": [636, 153, 18, 34]}]
        self.assertEqual(action_loop.locate(words, "Deploy 1")["text"], "Deploy 1")
        self.assertEqual(action_loop.locate(words, "Deploy 2")["text"], "Deploy 2")

    def test_a_label_matches_whole_words_only(self):
        words = [{"text": "Applies", "conf": 99.0, "box": [10, 10, 60, 20]},
                 {"text": "Apply", "conf": 90.0, "box": [10, 100, 50, 20]}]
        self.assertEqual(action_loop.locate(words, "Apply")["text"], "Apply")
        with self.assertRaises(action_loop.ActionLoopError):   # "Applies" is not "App"
            action_loop.locate([words[0]], "App")

    def test_a_label_with_punctuation_matches_as_tokens(self):
        # A lone "+" is not a word: the label matches on "Add", and the click goes to Add.
        words = [{"text": "+", "conf": 90.0, "box": [10, 10, 12, 20]},
                 {"text": "Add", "conf": 92.0, "box": [26, 10, 40, 20]}]
        self.assertEqual(action_loop.locate(words, "+ Add")["text"], "Add")
        self.assertEqual(action_loop.locate(words, "+ Add")["box"], [26, 10, 40, 20])

    def test_punctuation_at_a_words_end_is_trimmed(self):
        # tesseract reads this desktop's label as "[APPLY"; the CLI takes "--text APPLY".
        words = [{"text": "[APPLY", "conf": 83.9, "box": [63, 50, 34, 9]},
                 {"text": "NOW", "conf": 90.0, "box": [104, 50, 30, 20]}]
        self.assertEqual(action_loop.locate(words, "APPLY")["text"], "[APPLY")
        self.assertEqual(action_loop.locate(words, "apply now")["text"], "[APPLY NOW")

    def test_the_point_is_the_centre_of_the_words_that_matched(self):
        # Two buttons on one baseline, and a menu bar: a neighbour must not pull the click off the label.
        words = [{"text": "Apply", "conf": 96.8, "box": [203, 47, 66, 23]},
                 {"text": "Cancel", "conf": 96.9, "box": [318, 47, 78, 18]},
                 {"text": "File", "conf": 95.0, "box": [60, 40, 70, 40]},
                 {"text": "Edit", "conf": 95.0, "box": [170, 40, 70, 40]},
                 {"text": "View", "conf": 95.0, "box": [280, 40, 70, 40]}]
        self.assertEqual(action_loop.locate(words, "Apply")["box"], [203, 47, 66, 23])
        self.assertEqual(action_loop.locate(words, "Apply")["point"], [236, 58])
        self.assertEqual(action_loop.locate(words, "Edit")["point"], [205, 60])
        self.assertEqual(action_loop.locate(words, "Cancel")["conf"], 96.9)  # the most confident run wins
        # A two-word label still spans both of its words.
        self.assertEqual(action_loop.locate(self.WORDS, "Roofline Bench")["point"], [(64 + 352) // 2, (73 + 106) // 2])

    def test_a_line_is_read_left_to_right_even_when_its_word_tops_differ(self):
        # A form row: the label left of a field whose placeholder is two words; tesseract gives
        # every word its own top, and "Full" starts one pixel above "Name".
        row = [{"text": "Name", "conf": 96.9, "box": [42, 50, 71, 19]},
               {"text": "Full", "conf": 97.0, "box": [151, 49, 41, 20]},
               {"text": "name", "conf": 96.1, "box": [204, 54, 66, 15]}]
        got = action_loop.locate(row, "Full name")
        self.assertEqual((got["text"], got["box"]), ("Full name", [151, 49, 119, 20]))
        self.assertEqual(action_loop.locate(row, "Name")["box"], [42, 50, 71, 19])

    def test_an_empty_label_matches_nothing(self):
        for empty in ("", "   "):
            with self.assertRaises(action_loop.ActionLoopError):
                action_loop.locate(self.WORDS, empty)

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


class OcrRows(unittest.TestCase):
    """tesseract's TSV as text, so a malformed row is covered without a tesseract binary."""

    def words(self, rows):
        proc = mock.Mock(returncode=0, stdout="level\tpage\n" + rows, stderr="")
        with mock.patch.object(action_loop.subprocess, "run", return_value=proc), \
                mock.patch.object(action_loop.Path, "is_file", return_value=True):
            return action_loop.ocr("screen.png")

    def test_a_degenerate_or_container_row_is_dropped(self):
        got = self.words("1\t1\t0\t0\t0\t0\t5\t5\t0\t9\t-1\t\n"   # container row
                         "1\t1\t1\t1\t1\t1\t10\t10\t0\t20\t90.0\tZero\n"   # no width
                         "1\t1\t1\t1\t1\t1\t10\t10\t40\t20\t88.0\tReal\n")
        self.assertEqual([w["text"] for w in got], ["Real"])

    def test_a_row_with_an_unreadable_confidence_is_dropped(self):
        got = self.words("1\t1\t1\t1\t1\t1\t10\t10\t40\t20\tNaN-ish\tBad\n")
        self.assertEqual(got, [])

    def test_a_failed_tesseract_is_named(self):
        proc = mock.Mock(returncode=1, stdout="", stderr="Error, cannot read input file")
        with mock.patch.object(action_loop.subprocess, "run", return_value=proc), \
                mock.patch.object(action_loop.Path, "is_file", return_value=True), \
                self.assertRaisesRegex(action_loop.ActionLoopError, "cannot read input file"):
            action_loop.ocr("screen.png")


class Click(unittest.TestCase):
    def run_click(self, pointers):
        replies = [mock.Mock(returncode=0, stdout="", stderr=""), *pointers]
        with mock.patch.object(action_loop.subprocess, "run", side_effect=replies) as run:
            try:
                return action_loop.click(402, 335), run
            except action_loop.ActionLoopError as exc:
                return exc, run

    def test_a_click_that_reports_success_and_lands_is_acknowledged(self):
        got, run = self.run_click([mock.Mock(returncode=0, stdout="X=402\nY=335\n", stderr="")])
        self.assertEqual(got, [402, 335])
        self.assertEqual(run.call_args_list[0].args[0],
                         ["xdotool", "mousemove", "402", "335", "click", "1"])

    def test_a_click_the_display_drops_is_an_error(self):
        got, _ = self.run_click([mock.Mock(returncode=0, stdout="X=450\nY=300\n", stderr="")])
        self.assertIsInstance(got, action_loop.ActionLoopError)
        self.assertIn("did not land", str(got))

    def test_a_failed_mousemove_is_an_error_even_when_the_pointer_is_already_there(self):
        # The pointer already sits on the target, so a silent no-op would look like a landed click.
        failed = mock.Mock(returncode=1, stdout="", stderr="XGetInputFocus returned an error")
        replies = [failed, mock.Mock(returncode=0, stdout="X=402\nY=335\n", stderr="")]
        with mock.patch.object(action_loop.subprocess, "run", side_effect=replies), \
                self.assertRaisesRegex(action_loop.ActionLoopError, "exited 1"):
            action_loop.click(402, 335)

    def test_an_unreadable_pointer_reply_is_an_error(self):
        got, _ = self.run_click([mock.Mock(returncode=0, stdout="X=nope\nY=335\n", stderr="")])
        self.assertIsInstance(got, action_loop.ActionLoopError)
        self.assertIn("did not report the pointer", str(got))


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
        # A completed Xvfb run, not a new latency measurement on the test host.
        path = SCREEN.parent / "desktop" / "receipt.json"
        receipt = json.loads(path.read_text())
        self.assertEqual(receipt["schema"], action_loop.ACTION_LOOP_SCHEMA)
        self.assertEqual(receipt["prov"], "measured")
        self.assertTrue((path.parent / receipt["screen"]).is_file())
        self.assertEqual(receipt["button"], receipt["text"])
        stages = receipt["stages_ms"]
        self.assertEqual(set(stages), {"capture", "ocr", "decide", "click"})
        self.assertAlmostEqual(receipt["total_ms"], sum(stages.values()), delta=0.5)
        self.assertLess(receipt["total_ms"], 1000)
        text = action_loop.markdown(receipt)
        self.assertIn("under budget", text)
        for stage, ms in stages.items():
            self.assertIn(f"| {stage} | {ms} |", text)

    def test_the_stage_hook_names_each_stage_as_it_begins(self):
        seen = []

        def capture(path):
            seen.append("captured")

        def click_at(x, y):
            seen.append("clicked")
            return [x, y]

        with mock.patch.object(action_loop, "ocr", side_effect=lambda image: seen.append("read") or [
                {"text": "Apply", "conf": 96.0, "box": [330, 305, 144, 50]}]):
            action_loop.run_action_loop("s.png", "Apply", click_fn=click_at, capture_fn=capture,
                                        on_stage=seen.append)
            action_loop.run_action_loop("s.png", "Apply", click_fn=click_at, on_stage=seen.append)
        self.assertEqual(seen, ["capture", "captured", "ocr", "read", "decide", "click", "clicked",
                                "ocr", "read", "decide", "click", "clicked"])

    def test_over_budget_is_not_ok(self):
        slow = {"screen": "s.png", "text": "Apply",
                "match": {"text": "Apply", "conf": 96.0, "box": [1, 2, 3, 4]},
                "click": {"x": 2, "y": 4, "verified": [2, 4]},
                "stages_ms": {"ocr": 1200.0, "decide": 0.1, "click": 9.0},
                "total_ms": 1209.1, "budget_ms": 1000.0, "ok": False}
        self.assertIn("OVER BUDGET", action_loop.markdown(slow))

    def test_a_passing_total_is_not_rounded_up_to_the_budget(self):
        # 999.96 ms passed the real-time gate; printing it as 1000.0 would read as over budget
        # and `analyze_run` would then recompute p95 from the rounded receipt and fail the run.
        words = [{"text": "Apply", "conf": 96.0, "box": [330, 305, 144, 50]}]
        with (
            mock.patch.object(action_loop.time, "perf_counter",
                              side_effect=[0.0, 0.1, 0.2, 0.3, 0.99996]),
            mock.patch.object(action_loop, "ocr", return_value=words),
        ):
            receipt = action_loop.run_action_loop("s.png", "Apply", click_fn=lambda x, y: [x, y])
        self.assertTrue(receipt["ok"])
        self.assertLess(receipt["total_ms"], action_loop.DEFAULT_BUDGET_MS)


if __name__ == "__main__":
    unittest.main()
