"""G26: the twenty fixed screen tasks, their statistics, their gate, and the suite runner.

Nothing here needs tesseract, an X display or a browser: the live run is the CI job that
`tools/action_task_suite.py` performs, and the committed receipt is checked at the end.
"""

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import action_loop, action_tasks
from tools import action_task_suite as suite

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "receipts" / "action-task-suite" / "receipt.json"
BASELINE = ROOT / "receipts" / "action-task-suite" / "baseline.json"


def tokens(text):
    return action_loop._tokens(text)


class Tasks(unittest.TestCase):
    def test_twenty_fixed_tasks_on_both_surfaces(self):
        self.assertEqual(len(action_tasks.TASKS), action_tasks.TASK_COUNT)
        self.assertEqual(len({row["id"] for row in action_tasks.TASKS}), 20)
        for surface in action_tasks.SURFACES:
            self.assertEqual(sum(1 for row in action_tasks.TASKS if row["surface"] == surface),
                             10, surface)

    def test_the_instruction_names_exactly_one_button(self):
        for row in action_tasks.TASKS:
            with self.subTest(row["id"]):
                hits = [b for b in row["buttons"]
                        if action_tasks.holds(b["label"], row["instruction"])]
                self.assertEqual(len(hits), 1, [b["label"] for b in row["buttons"]])
                self.assertEqual(hits[0]["result"], row["expect"])
                # Nothing else on the screen may answer to the instruction.
                for text in [row["title"], f"Status {row['status']}"]:
                    self.assertFalse(action_tasks.holds(text, row["instruction"]), text)

    def test_the_result_text_is_absent_until_the_click(self):
        for row in action_tasks.TASKS:
            with self.subTest(row["id"]):
                on_screen = [row["title"], f"Status {row['status']}"]
                on_screen += [b["label"] for b in row["buttons"]]
                for text in on_screen:
                    self.assertFalse(action_tasks.holds(text, row["expect"]), text)
                # A wrong click must not produce the expected result either.
                for button in row["buttons"]:
                    if button["result"] != row["expect"]:
                        self.assertFalse(action_tasks.holds(button["result"], row["expect"]),
                                         button["result"])

    def test_every_label_is_short_ascii_and_distinct(self):
        for row in action_tasks.TASKS:
            with self.subTest(row["id"]):
                labels = [b["label"] for b in row["buttons"]]
                self.assertEqual(len(set(labels)), len(labels))
                self.assertTrue(3 <= len(labels) <= 6)
                for text in [*labels, row["instruction"], row["expect"], row["title"]]:
                    self.assertTrue(text.isascii() and text.strip() == text, text)
                    self.assertLessEqual(len(tokens(text)), 3, text)

    def test_the_negative_controls_ask_for_the_wrong_button(self):
        self.assertEqual({c["id"] for c in action_tasks.NEGATIVE_CONTROLS},
                         {"nc-desktop", "nc-browser"})
        surfaces = set()
        for control in action_tasks.NEGATIVE_CONTROLS:
            with self.subTest(control["id"]):
                scene = action_tasks.control_task(control)
                surfaces.add(scene["surface"])
                hits = [b for b in scene["buttons"]
                        if action_tasks.holds(b["label"], control["instruction"])]
                self.assertEqual(len(hits), 1)
                self.assertNotEqual(hits[0]["result"], control["expect"])
                self.assertFalse(action_tasks.holds(hits[0]["result"], control["expect"]))
        self.assertEqual(surfaces, set(action_tasks.SURFACES))


class Layout(unittest.TestCase):
    def test_every_scene_fits_the_screen_without_overlapping(self):
        width, height = action_tasks.SCREEN
        for row in action_tasks.TASKS:
            with self.subTest(row["id"]):
                items = action_tasks.layout(row)
                self.assertEqual([i["kind"] for i in items[:2]], ["title", "status"])
                self.assertEqual(len(items), 2 + len(row["buttons"]))
                boxes = [(i["x"], i["y"], i["x"] + i["width"], i["y"] + i["height"])
                         for i in items]
                for x, y, x2, y2 in boxes:
                    self.assertTrue(0 <= x < x2 <= width and 0 <= y < y2 <= height, (x, y, x2, y2))
                for i, a in enumerate(boxes):
                    for b in boxes[i + 1:]:
                        overlap = a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
                        self.assertFalse(overlap, (a, b))

    def test_a_scene_with_too_many_buttons_is_refused(self):
        scene = dict(action_tasks.task("d01"))
        scene["buttons"] = scene["buttons"] * 2
        with self.assertRaisesRegex(ValueError, "buttons"):
            action_tasks.layout(scene)


class Statistics(unittest.TestCase):
    def test_nearest_rank_percentiles(self):
        values = list(range(1, 21))
        self.assertEqual(action_tasks.percentile(values, 50), 10)
        self.assertEqual(action_tasks.percentile(values, 95), 19)
        self.assertEqual(action_tasks.percentile([7], 95), 7)
        self.assertEqual(action_tasks.percentile([3, 1, 2], 50), 2)
        with self.assertRaises(ValueError):
            action_tasks.percentile([], 50)

    def test_latency_stats_round_and_name_the_method(self):
        stats = action_tasks.latency_stats([100.04, 200.06, 300.0])
        self.assertEqual(stats, {"p50": 200.1, "p95": 300.0, "min": 100.0, "max": 300.0,
                                 "method": "nearest-rank"})

    def test_summarize_counts_completion_and_latencies(self):
        results = [{"passed": True, "latency_ms": 100.0},
                   {"passed": False, "latency_ms": 300.0},
                   {"passed": False, "latency_ms": None}]
        got = action_tasks.summarize(results)
        self.assertEqual((got["task_count"], got["completed"], got["latency_samples"]), (3, 1, 2))
        self.assertEqual(got["completion_rate"], 0.3333)
        self.assertEqual(got["latency_ms"]["p95"], 300.0)
        self.assertIsNone(action_tasks.summarize([])["latency_ms"])


def good_receipt(**overrides):
    """A receipt that passes the gate, for the failing cases to break one field at a time."""
    tasks = [{"id": row["id"], "surface": row["surface"], "instruction": row["instruction"],
              "expect": row["expect"], "passed": True, "latency_ms": 300.0 + index,
              "clicked_label": row["instruction"], "result_text": f"Status {row['expect']}"}
             for index, row in enumerate(action_tasks.TASKS)]
    controls = [{"id": c["id"], "surface": action_tasks.control_task(c)["surface"],
                 "instruction": c["instruction"], "expect": c["expect"], "clicked": True,
                 "accepted": False, "latency_ms": 250.0, "clicked_label": c["instruction"],
                 "result_text": f"Status {action_tasks.wrong_result(c)}"}
                for c in action_tasks.NEGATIVE_CONTROLS]
    receipt = {"schema": action_tasks.TASK_SUITE_SCHEMA, "prov": "measured", "tasks": tasks,
               "negative_controls": controls,
               "footprint": {"peak_ram_bytes": 1024, "cpu_pct": 12.5}}
    receipt.update(action_tasks.summarize(tasks))
    return receipt | overrides


def restate(receipt):
    """Recompute the aggregates a runner would have written, after a row was broken."""
    receipt.update(action_tasks.summarize(receipt["tasks"]))
    return receipt


class Gate(unittest.TestCase):
    BASELINE: ClassVar[dict] = {"completion_rate": 1.0}

    def test_a_complete_fast_run_passes(self):
        verdict = action_tasks.gate(good_receipt(), self.BASELINE)
        self.assertEqual(verdict["failures"], [])
        self.assertTrue(verdict["ok"])
        self.assertEqual(verdict["p95_ms"], 318.0)

    def test_p95_of_one_second_or_more_fails(self):
        receipt = good_receipt()
        receipt["tasks"] = [dict(row, latency_ms=1000.0) for row in receipt["tasks"]]
        failures = action_tasks.gate(restate(receipt), self.BASELINE)["failures"]
        self.assertTrue(any("p95 screen-to-action latency 1000.0 ms" in f for f in failures),
                        failures)

    def test_a_missing_duplicated_or_skipped_task_fails(self):
        receipt = good_receipt()
        receipt["tasks"] = receipt["tasks"][:-1]
        self.assertIn("missing task results: b10", action_tasks.gate(receipt, self.BASELINE)
                      ["failures"][0])
        receipt = good_receipt()
        receipt["tasks"] = [*receipt["tasks"], dict(receipt["tasks"][0])]
        self.assertIn("duplicate task results: d01",
                      action_tasks.gate(restate(receipt), self.BASELINE)["failures"])
        receipt = good_receipt()
        receipt["tasks"][3] = dict(receipt["tasks"][3], skipped=True)
        self.assertIn("skipped tasks: d04", action_tasks.gate(restate(receipt), self.BASELINE)
                      ["failures"])

    def test_a_task_without_a_latency_fails(self):
        receipt = good_receipt()
        receipt["tasks"][0] = dict(receipt["tasks"][0], latency_ms=None, passed=False)
        failures = action_tasks.gate(restate(receipt), self.BASELINE)["failures"]
        self.assertIn("no screen-to-action latency for: d01", failures)

    def test_a_completion_rate_under_the_baseline_fails(self):
        receipt = good_receipt()
        receipt["tasks"][0] = dict(receipt["tasks"][0], passed=False)
        verdict = action_tasks.gate(restate(receipt), self.BASELINE)
        self.assertFalse(verdict["ok"])
        self.assertIn("completion rate 0.95 is under the baseline 1.0", verdict["failures"])

    def test_a_receipt_that_states_better_numbers_than_its_tasks_fails(self):
        receipt = good_receipt()
        receipt["tasks"][0] = dict(receipt["tasks"][0], passed=False)
        for index in (18, 19):  # nearest rank: p95 of twenty values is the nineteenth
            receipt["tasks"][index] = dict(receipt["tasks"][index], latency_ms=9000.0)
        receipt.update({"completion_rate": 1.0, "latency_ms": {"p95": 100.0}})
        failures = action_tasks.gate(receipt, self.BASELINE)["failures"]
        self.assertIn("the receipt states a completion rate of 1.0, its tasks give 0.95",
                      failures)
        self.assertIn("the receipt states a p95 of 100.0, its tasks give 9000.0", failures)

    def test_a_task_marked_passed_without_the_result_on_screen_fails(self):
        receipt = good_receipt()
        receipt["tasks"][0] = dict(receipt["tasks"][0], result_text="Status Cancelled")
        failures = action_tasks.gate(restate(receipt), self.BASELINE)["failures"]
        self.assertIn("d01 is marked passed, but the screen read 'Status Cancelled'", failures[0])

    def test_a_missing_footprint_fails(self):
        for footprint in ({}, {"peak_ram_bytes": 0, "cpu_pct": 1.0}, {"cpu_pct": 1.0},
                          {"peak_ram_bytes": 1}):
            with self.subTest(footprint=footprint):
                failures = action_tasks.gate(good_receipt(footprint=footprint),
                                             self.BASELINE)["failures"]
                self.assertTrue(any("footprint is missing" in f for f in failures), failures)

    def test_an_accepted_negative_control_fails(self):
        receipt = good_receipt()
        receipt["negative_controls"][0] = dict(receipt["negative_controls"][0],
                                               result_text="Status Applied", accepted=True)
        failures = action_tasks.gate(receipt, self.BASELINE)["failures"]
        self.assertIn("negative control nc-desktop was accepted", failures[0])

    def test_a_control_that_did_not_click_its_wrong_label_fails(self):
        receipt = good_receipt()
        receipt["negative_controls"][1] = dict(receipt["negative_controls"][1],
                                               clicked_label="Decline",
                                               result_text="Status Declined")
        failures = action_tasks.gate(receipt, self.BASELINE)["failures"]
        self.assertTrue(any("negative control nc-browser did not click 'Reject'" in f
                            for f in failures), failures)
        receipt = good_receipt()
        receipt["negative_controls"][0] = dict(receipt["negative_controls"][0], latency_ms=None)
        self.assertTrue(any("negative control nc-desktop did not click 'Cancel'" in f
                            for f in action_tasks.gate(receipt, self.BASELINE)["failures"]))
        receipt = good_receipt(negative_controls=[])
        self.assertIn("negative control nc-desktop is missing",
                      action_tasks.gate(receipt, self.BASELINE)["failures"])

    def test_a_row_that_describes_the_wrong_task_fails(self):
        receipt = good_receipt()
        receipt["tasks"][0] = dict(receipt["tasks"][0], surface="browser",
                                   instruction="Close", expect="Saved")
        failures = action_tasks.gate(restate(receipt), self.BASELINE)["failures"]
        self.assertIn("d01 does not describe the fixed task: it records "
                      "browser/'Close'/'Saved'", failures)

    def test_a_task_marked_passed_without_clicking_the_instruction_fails(self):
        receipt = good_receipt()
        receipt["tasks"][0] = dict(receipt["tasks"][0], clicked_label="Cancel")
        failures = action_tasks.gate(restate(receipt), self.BASELINE)["failures"]
        self.assertIn("d01 is marked passed, but it clicked 'Cancel', not 'Apply'", failures)

    def test_a_latency_that_is_not_a_positive_number_fails(self):
        for value in (0.0, -1.0, float("nan"), float("inf"), "300.0"):
            with self.subTest(latency=value):
                receipt = good_receipt()
                receipt["tasks"][0] = dict(receipt["tasks"][0], latency_ms=value)
                failures = action_tasks.gate(restate(receipt), self.BASELINE)["failures"]
                self.assertTrue(any("latency of " in f and "d01" in f for f in failures),
                                failures)

    def test_duplicate_or_unknown_negative_controls_fail(self):
        receipt = good_receipt()
        receipt["negative_controls"] = [*receipt["negative_controls"],
                                        receipt["negative_controls"][0],
                                        {"id": "nc-elsewhere"}]
        failures = action_tasks.gate(receipt, self.BASELINE)["failures"]
        self.assertIn("duplicate negative controls: nc-desktop", failures)
        self.assertIn("negative controls that are not in the suite: nc-elsewhere", failures)

    def test_a_footprint_number_that_a_stopwatch_cannot_have_fails(self):
        for footprint in ({"peak_ram_bytes": 0, "cpu_pct": 1.0},
                          {"peak_ram_bytes": -5, "cpu_pct": 1.0},
                          {"peak_ram_bytes": 1024, "cpu_pct": -1.0},
                          {"peak_ram_bytes": 1024, "cpu_pct": float("nan")}):
            with self.subTest(footprint=footprint):
                failures = action_tasks.gate(good_receipt(footprint=footprint),
                                             self.BASELINE)["failures"]
                self.assertTrue(any("footprint is missing" in f for f in failures), failures)

    def test_a_receipt_that_was_not_measured_fails(self):
        failures = action_tasks.gate(good_receipt(prov="demo"), self.BASELINE)["failures"]
        self.assertIn("receipt prov is 'demo', not 'measured'", failures)

    def test_results_for_tasks_outside_the_suite_fail(self):
        receipt = good_receipt()
        receipt["tasks"] = [*receipt["tasks"], {"id": "x99", "latency_ms": 1.0, "passed": True}]
        self.assertIn("results for tasks that are not in the suite: x99",
                      action_tasks.gate(restate(receipt), self.BASELINE)["failures"])

    def test_the_wrong_result_of_a_control_is_the_button_it_names(self):
        self.assertEqual(action_tasks.wrong_result(action_tasks.NEGATIVE_CONTROLS[0]),
                         "Cancelled")
        broken = dict(action_tasks.NEGATIVE_CONTROLS[0], instruction="Nowhere")
        with self.assertRaisesRegex(ValueError, "names 0 buttons"):
            action_tasks.wrong_result(broken)

    def test_markdown_prints_every_task_and_the_verdict(self):
        receipt = good_receipt()
        receipt["gate"] = action_tasks.gate(receipt, self.BASELINE)
        text = action_tasks.markdown(receipt)
        for row in action_tasks.TASKS:
            self.assertIn(f"| {row['id']} |", text)
        self.assertIn("control rejected", text)
        self.assertIn("gate passed", text)
        receipt["gate"] = {"ok": False, "failures": ["p95 too slow"]}
        self.assertIn("GATE FAILED: p95 too slow", action_tasks.markdown(receipt))


class FakeSurface:
    """A surface that records what it was asked to do and answers with fixed pixels."""

    name = "desktop"
    click_verification = "pointer position"

    def __init__(self):
        self.clicks = []
        self.captures = []

    def start(self, scene, tmp):
        self.scene = scene

    def capture(self, path):
        self.captures.append(Path(path).name)
        Path(path).write_text("pixels")

    def click(self, x, y):
        self.clicks.append([x, y])
        return [x, y]


class RunOne(unittest.TestCase):
    def setUp(self):
        self.scene = action_tasks.task("d01")
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.surface = FakeSurface()
        # The OCR box sits far from where the fixture paints the label: a click that comes
        # from the layout instead of the pixels lands somewhere else entirely.
        self.words = [{"text": self.scene["title"], "conf": 90.0, "box": [10, 10, 100, 30]},
                      {"text": "Apply", "conf": 95.0, "box": [500, 400, 60, 20]}]
        self.after = [*self.words, {"text": "Applied", "conf": 93.0, "box": [120, 75, 80, 20]}]

    def run_task(self, words=None, after=None):
        shots = {name: (after if name.endswith("after.png") else words or self.words)
                 for name in ("d01-before.png", "d01-after.png")}
        with mock.patch.object(action_loop, "ocr", side_effect=lambda image: shots[Path(image).name]), \
                mock.patch.object(suite.time, "sleep"):
            return suite.run_one(self.surface, self.scene, self.scene["instruction"],
                                 self.scene["expect"], self.tmp, {"id": "d01"})

    def test_the_click_comes_from_the_ocr_box(self):
        row = self.run_task(after=self.after)
        self.assertTrue(row["passed"])
        self.assertEqual(self.surface.clicks, [[530, 410]])
        self.assertEqual(row["clicked_label"], "Apply")
        self.assertEqual(row["click"]["verified"], [530, 410])
        self.assertEqual(row["click_verified_by"], "pointer position")
        painted = next(i for i in action_tasks.layout(self.scene) if i["text"] == "Apply")
        centre = [painted["x"] + painted["width"] // 2, painted["y"] + painted["height"] // 2]
        self.assertNotEqual(self.surface.clicks[0], centre)

    def test_the_result_is_read_back_from_the_screen(self):
        row = self.run_task(after=self.after)
        self.assertTrue(row["passed"])
        self.assertIn("Applied", row["result_text"])
        # One capture to wait for the title, one inside the timed loop, one to check.
        self.assertEqual(self.surface.captures, ["d01-before.png", "d01-before.png",
                                                 "d01-after.png"])
        self.surface.captures.clear()
        row = self.run_task(after=self.words)  # the click changed nothing on screen
        self.assertFalse(row["passed"])
        self.assertNotIn("Applied", row["result_text"])
        self.assertEqual(self.surface.captures, ["d01-before.png", "d01-before.png",
                                                 "d01-after.png", "d01-after.png",
                                                 "d01-after.png"])

    def test_a_label_that_is_not_on_screen_fails_the_task_without_a_latency(self):
        with mock.patch.object(action_loop, "ocr", return_value=self.words[:1]), \
                mock.patch.object(suite.time, "sleep"):
            row = suite.run_one(self.surface, self.scene, "Cancel", "Applied", self.tmp,
                                {"id": "d01"})
        self.assertFalse(row["passed"])
        self.assertIsNone(row["latency_ms"])
        self.assertIn("no OCR word matches 'Cancel'", row["error"])
        self.assertEqual(self.surface.clicks, [])


class Attempt(unittest.TestCase):
    def test_a_surface_that_breaks_fails_that_row_and_not_the_suite(self):
        class Broken(FakeSurface):
            def start(self, scene, tmp):
                raise suite.SuiteError("the desktop fixture exited")

        with tempfile.TemporaryDirectory() as tmp:
            row = suite.attempt({"desktop": Broken()}, action_tasks.task("d01"), "Apply",
                                "Applied", tmp, {"id": "d01"}, "chrome", ())
        self.assertFalse(row["passed"])
        self.assertIsNone(row["latency_ms"])
        self.assertEqual(row["surface"], "desktop")
        self.assertIn("the desktop fixture exited", row["error"])


class BrowserSurface(unittest.TestCase):
    def test_the_page_is_driven_by_pixels_and_input_only(self):
        page = object.__new__(suite.Page)
        page._session = "session"
        seen = []

        def call(method, **params):
            seen.append(method)
            return {"data": base64.b64encode(b"png").decode()}

        page.call = call
        with tempfile.TemporaryDirectory() as tmp:
            page.capture(Path(tmp) / "shot.png")
            self.assertEqual(page.click(10, 20), [10, 20])
        self.assertEqual(sorted(set(seen)), ["Input.dispatchMouseEvent", "Page.captureScreenshot"])
        for method in seen:
            self.assertNotIn("Runtime", method)
            self.assertNotIn("DOM.", method)
            self.assertNotIn("CSS.", method)

    def test_the_markup_paints_every_label_and_one_status_line(self):
        markup = suite.page_markup(action_tasks.task("b06"))
        for item in action_tasks.layout(action_tasks.task("b06")):
            self.assertIn(item["text"].replace("&", "&amp;"), markup)
        self.assertEqual(markup.count("class='label status'"), 1)
        self.assertIn("data-result='Continued'", markup)
        self.assertIn("</title>", markup)


class Footprint(unittest.TestCase):
    def test_the_cpu_rate_comes_from_accumulated_ticks(self):
        with mock.patch.object(suite.action_loop_budget, "machine",
                               return_value={"cpus": 4, "memory_bytes": 8 * 1024 ** 3}), \
                suite.TreeFootprint() as meter:
                meter._first = (0, 100, 10, 100)                 # ns, rss, ticks, largest rss
                meter._last = (2 * 10 ** 9, 4096, 10 + 200, 200)  # 200 ticks in 2 s
                summary = meter.summary()
        self.assertEqual(summary["cpu_pct"], 100.0)             # one CPU busy for 2 s of 2 s
        self.assertEqual(summary["peak_ram_bytes"], 4096)
        self.assertEqual(summary["cpu_ms"], 2000.0)

    def test_a_sampled_peak_window_is_the_busiest_pair(self):
        with mock.patch.object(suite.action_loop_budget, "machine",
                               return_value={"cpus": 4, "memory_bytes": 8 * 1024 ** 3}), \
                suite.TreeFootprint() as meter:
                meter._first = (0, 100, 0, 0)
                meter._samples = [(10 ** 8, 100, 20, 50), (2 * 10 ** 8, 900, 50, 800),
                                  (3 * 10 ** 8, 500, 65, 500)]
                meter._last = (4 * 10 ** 8, 500, 75, 500)
                summary = meter.summary()
        self.assertEqual(summary["peak_ram_bytes"], 900)
        self.assertEqual(summary["peak_cpu_pct"], 300.0)        # 30 ticks in 0.1 s
        self.assertEqual(summary["peak_cpu_window_ms"], 100.0)
        self.assertEqual(summary["cpu_pct"], 187.5)             # 75 ticks in 0.4 s

    def test_the_process_tree_is_measured_here(self):
        if not Path("/proc/self/stat").exists():
            return  # not Linux: nothing to read, and no skip to declare
        with suite.TreeFootprint() as meter:
            pass
        summary = meter.summary()
        self.assertGreater(summary["peak_ram_bytes"], 0)
        self.assertGreaterEqual(summary["cpu_pct"], 0.0)
        self.assertIn("cpus", summary["machine"])

    def test_the_memory_cap_of_the_scope_is_read_from_the_files_it_is_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            (proc / "self").mkdir(parents=True)
            base = Path(tmp) / "cgroup" / "scope"
            base.mkdir(parents=True)
            (proc / "self/cgroup").write_text("0::/scope\n")
            (base / "memory.max").write_text("8589934592\n")
            self.assertEqual(suite.memory_max(proc, Path(tmp) / "cgroup"), 8589934592)
            (base / "memory.max").write_text("max\n")
            self.assertIsNone(suite.memory_max(proc, Path(tmp) / "cgroup"))
        self.assertIsNone(suite.memory_max(Path("/nonexistent")))


class Main(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "receipt.json"
        self.baseline = {"completion_rate": 1.0}

    def main(self, receipt, argv=()):
        with mock.patch.object(suite, "require_binaries"), \
                mock.patch.object(suite, "run", return_value=receipt), \
                mock.patch.object(suite.Path, "read_text",
                                  return_value=json.dumps(self.baseline)), \
                mock.patch.object(suite, "DEFAULT_BASELINE", self.out):
            return suite.main(["-o", str(self.out), "--baseline", str(self.out), *argv])

    def test_a_passing_gate_exits_0_and_writes_the_receipt(self):
        receipt = good_receipt()
        with mock.patch.object(suite, "print") as printer:
            code = self.main(receipt)
        self.assertEqual(code, 0)
        written = json.loads(self.out.read_text())
        self.assertTrue(written["gate"]["ok"])
        self.assertEqual(written["baseline"]["completion_rate"], 1.0)
        self.assertIn("gate passed", printer.call_args[0][0])

    def test_a_failing_gate_exits_1_and_still_writes_the_receipt(self):
        receipt = good_receipt(prov="demo")
        with mock.patch.object(suite, "print"):
            code = self.main(receipt)
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(self.out.read_text())["gate"]["ok"])

    def test_a_suite_that_cannot_run_exits_2_without_a_receipt(self):
        with mock.patch.object(suite, "require_binaries",
                               side_effect=suite.SuiteError("needs local tesseract")), \
                mock.patch.object(suite.sys, "stderr"):
            code = suite.main(["-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertFalse(self.out.exists())


class CommittedReceipt(unittest.TestCase):
    """The receipt in the repository is a measured run of exactly these tasks."""

    def setUp(self):
        self.receipt = json.loads(RECEIPT.read_text())
        self.baseline = json.loads(BASELINE.read_text())

    def test_it_covers_every_task_on_its_surface(self):
        self.assertEqual(self.receipt["schema"], action_tasks.TASK_SUITE_SCHEMA)
        self.assertEqual(self.receipt["prov"], "measured")
        rows = {row["id"]: row for row in self.receipt["tasks"]}
        self.assertEqual(sorted(rows), sorted(row["id"] for row in action_tasks.TASKS))
        for task in action_tasks.TASKS:
            with self.subTest(task["id"]):
                row = rows[task["id"]]
                self.assertEqual((row["surface"], row["instruction"], row["expect"]),
                                 (task["surface"], task["instruction"], task["expect"]))
                self.assertFalse(row.get("skipped"))
                self.assertIsNotNone(row["latency_ms"])
                self.assertLess(row["latency_ms"], action_tasks.BUDGET_MS)
                self.assertIn(task["expect"], row["result_text"])

    def test_it_reports_the_rate_the_latencies_and_the_footprint(self):
        summary = action_tasks.summarize(self.receipt["tasks"])
        self.assertEqual(self.receipt["completion_rate"], summary["completion_rate"])
        self.assertEqual(self.receipt["latency_ms"], summary["latency_ms"])
        self.assertEqual(self.receipt["completion_rate"], 1.0)
        self.assertLess(self.receipt["latency_ms"]["p95"], action_tasks.BUDGET_MS)
        footprint = self.receipt["footprint"]
        self.assertGreater(footprint["peak_ram_bytes"], 0)
        self.assertGreater(footprint["cpu_pct"], 0)
        # The run the receipt records: no network but loopback, four CPUs, an 8 GiB scope.
        self.assertEqual(self.receipt["interfaces"], ["lo"])
        machine = footprint["machine"]
        self.assertLessEqual(machine["cpus"], 4)
        self.assertEqual(machine["cgroup_memory_max_bytes"], 8 * 1024 ** 3)

    def test_the_gate_passes_against_the_committed_baseline(self):
        verdict = action_tasks.gate(self.receipt, self.baseline)
        self.assertEqual(verdict["failures"], [])
        self.assertTrue(verdict["ok"])
        self.assertEqual(self.receipt["gate"], verdict)
        self.assertEqual(self.receipt["baseline"]["completion_rate"],
                         self.baseline["completion_rate"])

    def test_both_negative_controls_clicked_and_were_rejected(self):
        controls = {row["id"]: row for row in self.receipt["negative_controls"]}
        self.assertEqual(sorted(controls), ["nc-browser", "nc-desktop"])
        for control in action_tasks.NEGATIVE_CONTROLS:
            with self.subTest(control["id"]):
                row = controls[control["id"]]
                self.assertTrue(row["clicked"])
                self.assertFalse(row["accepted"])
                self.assertEqual(row["instruction"], control["instruction"])


if __name__ == "__main__":
    unittest.main()
