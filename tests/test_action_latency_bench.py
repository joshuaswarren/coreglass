"""G26: the screen-to-action latency benchmark, without a desktop or a browser. The `bench` CI job runs the real one."""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import action_loop
from tools import action_latency_bench as bench

REGION = (100, 160, 600, 200)
BOX = [280, 80, 100, 40]  # where every label sits in a fake capture; its centre is (330, 100)
POINT = [330 + 100, 100 + 160]


def aimed(match, rule, region):
    """bench.aim for a receipt's match (which keeps no point) and the region it was captured in."""
    x, y, w, h = match["box"]
    return bench.aim(match | {"point": [(x + x + w) // 2, (y + y + h) // 2]}, rule, region[:2])


def fake_ocr(image):
    """The fake capture holds one word, the label of the step it was taken for."""
    return [{"text": Path(image).read_text(), "conf": 96.0, "box": BOX}]


class FakeSurface(bench.Surface):
    """A surface with one control per label: every action is confirmed unless `fail` names it."""

    tool = "Fake/1"
    region = REGION

    def __init__(self, fail=None):
        self.resets = 0
        self.fail = fail

    def reset(self):
        self.resets += 1

    def capture(self, path, step):
        Path(path).write_text(step.label)

    def origin(self, step):
        return REGION[:2]

    def click(self, x, y, step):
        if self.fail == "click":
            raise action_loop.ActionLoopError("click did not land")
        return {"verified": [x, y], "target": "apply", "trusted": True}

    def type(self, text, step):
        if self.fail == "type":
            raise action_loop.ActionLoopError("the page did not confirm")
        return {"value": text, "keys": len(text)}


def clock(test, reads):
    """Six or seven clock reads: 10 ms of capture, 250 of OCR, half of deciding, 20 of clicking, 50 of typing."""
    times = [0, .01, .26, .2605, .2805, .2805] if reads == 6 else [0, .01, .26, .2605, .2805, .3305, .3305]
    patch = mock.patch.object(action_loop.time, "perf_counter", side_effect=times)
    patch.start()
    test.addCleanup(patch.stop)


class Bench(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.surfaces = []
        self.broken = None

    def surface(self, scenario, session):
        self.surfaces.append(FakeSurface(fail=self.broken))
        return self.surfaces[-1]

    def main(self, extra=(), broken=None, words=fake_ocr):
        self.broken = broken
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(bench, "surface_for", self.surface), \
                mock.patch.object(bench, "require_binaries", lambda *a: None), \
                mock.patch.object(action_loop, "ocr", words), \
                mock.patch.object(bench, "environment", lambda *a, **k: {"os": "fake"}), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = bench.main(["--browser", "/fake/chrome", *extra])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_every_scenario_runs_its_warmup_then_its_reps_and_the_receipt_holds_each_run(self):
        path = self.root / "new" / "latency.json"
        code, out, err = self.main(["--reps", "3", "--warmup", "1", "-o", str(path)])
        self.assertEqual((code, err), (0, ""))
        receipt = json.loads(path.read_text())
        self.assertEqual((receipt["schema"], receipt["prov"], receipt["budget_ms"]),
                         (bench.SCHEMA, "measured", 1000.0))
        self.assertEqual((receipt["reps"], receipt["warmup"], receipt["environment"]), (3, 1, {"os": "fake"}))
        self.assertEqual([s["id"] for s in receipt["scenarios"]], list(bench.SCENARIOS))
        for part, surface in zip(receipt["scenarios"], self.surfaces, strict=True):
            scenario = bench.SCENARIOS[part["id"]]
            with self.subTest(scenario=scenario.id):
                self.assertEqual((part["surface"], part["title"], part["tool"], part["region"]),
                                 (scenario.surface, scenario.title, "Fake/1", list(REGION)))
                self.assertEqual(part["steps"], [s.as_dict() for s in scenario.steps])
                self.assertEqual(surface.resets, 4)  # one per warm-up run and one per recorded run
                self.assertEqual([run["run"] for run in part["runs"]], [1, 2, 3])
                for run in part["runs"]:
                    self.assertEqual([s["text"] for s in run["steps"]], [s.label for s in scenario.steps])
                    self.assertEqual(run["total_ms"], round(sum(s["total_ms"] for s in run["steps"]), 1))
                    for j, (step, defined) in enumerate(zip(run["steps"], scenario.steps, strict=True), 1):
                        self.assertEqual((step["schema"], step["prov"], step["action"], step["region"]),
                                         (action_loop.ACTION_LOOP_SCHEMA, "measured", defined.action, list(REGION)))
                        self.assertEqual(step["screen"], f"{scenario.id}-run-{run['run']}-{j}.png")
                        self.assertEqual(step["match"], {"text": defined.label, "conf": 96.0, "box": BOX})
                        self.assertEqual((step["click"]["x"], step["click"]["y"]), aimed(step["match"], defined.aim, REGION))
                        self.assertEqual(step["click"]["verified"], [step["click"]["x"], step["click"]["y"]])
                        self.assertEqual(("type" in step["stages_ms"], "typed" in step),
                                         (defined.action == "type", defined.action == "type"))
                        self.assertTrue(step["ok"])
                    self.assertTrue(run["ok"])
                totals = [run["total_ms"] for run in part["runs"]]
                self.assertEqual(part["total_ms"],
                                 {"min": min(totals), "median": sorted(totals)[1], "max": max(totals)})
                self.assertTrue(part["ok"])
        worst = max(s["total_ms"] for p in receipt["scenarios"] for r in p["runs"] for s in r["steps"])
        self.assertEqual(receipt["max_ms"], worst)
        self.assertTrue(receipt["ok"])
        self.assertEqual(out.count("| under budget |"), len(bench.SCENARIOS))
        self.assertIn("every recorded step under the 1000.0 ms budget", out)

    def test_each_stage_is_timed_and_a_type_step_has_a_type_stage(self):
        surface = FakeSurface()
        with mock.patch.object(action_loop, "ocr", fake_ocr):
            clock(self, 6)
            click = bench.run_step(surface, bench.Step("Apply"), self.root / "s.png")
            clock(self, 7)
            typed = bench.run_step(surface, bench.Step("Name:", "type", "after", "GLM-5"), self.root / "t.png")
        self.assertEqual(click["stages_ms"], {"capture": 10.0, "ocr": 250.0, "decide": 0.5, "click": 20.0})
        self.assertEqual(click["total_ms"], 280.5)
        self.assertEqual(click["click"], {"x": POINT[0], "y": POINT[1], "verified": POINT,
                                          "target": "apply", "trusted": True})
        self.assertEqual(click["region"], list(REGION))
        self.assertNotIn("typed", click)
        self.assertEqual(list(typed["stages_ms"]), ["capture", "ocr", "decide", "click", "type"])
        self.assertEqual(typed["stages_ms"]["type"], 50.0)
        self.assertEqual(typed["total_ms"], 330.5)
        self.assertEqual(typed["typed"], {"value": "GLM-5", "keys": 5})
        self.assertEqual(typed["text"], "Name:")

    def test_a_passing_step_is_not_rounded_up_to_the_budget(self):
        surface = FakeSurface()
        with mock.patch.object(action_loop, "ocr", fake_ocr), \
                mock.patch.object(action_loop.time, "perf_counter", side_effect=[0, .01, .26, .2605, .2805, .99996]):
            step = bench.run_step(surface, bench.Step("Apply"), self.root / "s.png")
        self.assertAlmostEqual(step["total_ms"], 999.96, places=2)
        self.assertTrue(step["ok"])

    def test_a_step_over_budget_exits_1_and_the_receipt_is_still_written(self):
        path = self.root / "latency.json"
        with mock.patch.object(action_loop, "DEFAULT_BUDGET_MS", 0.0):
            code, out, err = self.main(["-o", str(path)])
        self.assertEqual((code, err), (1, ""))
        receipt = json.loads(path.read_text())
        self.assertFalse(receipt["ok"])
        self.assertEqual([s["ok"] for s in receipt["scenarios"]], [False] * len(bench.SCENARIOS))
        self.assertIn("NOT every recorded step", out)
        self.assertIn("| OVER BUDGET |", out)

    def test_a_run_without_warmup_records_from_the_first_run(self):
        code, out, err = self.main(["--warmup", "0", "--reps", "2"])
        self.assertEqual((code, err), (0, ""))
        receipt = json.loads(out)
        self.assertEqual((receipt["warmup"], receipt["reps"]), (0, 2))
        self.assertEqual([s.resets for s in self.surfaces], [2] * len(bench.SCENARIOS))

    def test_an_unconfirmed_action_exits_2_without_a_receipt(self):
        for broken, message in (("click", "click did not land"), ("type", "the page did not confirm")):
            with self.subTest(broken=broken):
                path = self.root / f"{broken}.json"
                code, out, err = self.main(["-o", str(path)], broken=broken)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(message, err)
                self.assertFalse(path.exists())

    def test_a_label_that_is_not_on_the_screen_cannot_be_clicked(self):
        code, out, err = self.main(words=lambda image: [])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("no OCR word matches 'Apply'", err)

    def test_a_subset_runs_in_the_order_given_and_an_unknown_id_is_named(self):
        code, out, err = self.main(["--scenarios", "browser-menu,desktop-dialog"])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([s["id"] for s in json.loads(out)["scenarios"]], ["browser-menu", "desktop-dialog"])
        code, out, err = self.main(["--scenarios", "browser-menu,nope"])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("no scenario 'nope'", err)

    def test_list_names_the_scenarios(self):
        code, out, err = self.main(["--list"])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([line.split()[0] for line in out.splitlines()], list(bench.SCENARIOS))

    def test_the_arguments_are_checked_before_any_work(self):
        for extra, message in ((["--reps", "0"], "--reps must be positive"),
                               (["--warmup", "-1"], "--warmup cannot be negative")):
            with self.subTest(extra=extra):
                code, out, err = self.main(extra)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(message, err)
                self.assertEqual(self.surfaces, [])
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(bench.build, "browser", return_value=None), \
                self.assertRaises(SystemExit) as caught:
            bench.main([])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("needs Chrome or Chromium", err.getvalue())

    def test_missing_binaries_are_named_before_any_work(self):
        scenarios = [bench.SCENARIOS["desktop-dialog"], bench.SCENARIOS["browser-button"]]
        with mock.patch.object(bench.shutil, "which", side_effect=lambda b: None if b in ("yad", "scrot") else "/bin/x"), \
                self.assertRaisesRegex(action_loop.ActionLoopError, "needs local scrot and yad on PATH"):
            bench.require_binaries(scenarios, "/bin/chrome")
        with mock.patch.object(bench.shutil, "which", return_value=None), \
                self.assertRaisesRegex(action_loop.ActionLoopError,
                                       r"needs local /bin/chrome and Xvfb and scrot and tesseract and xdotool and yad on PATH"):
            bench.require_binaries(scenarios, "/bin/chrome")
        with mock.patch.object(bench.shutil, "which", return_value="/bin/x"):
            bench.require_binaries(scenarios, "/bin/chrome")
        with mock.patch.object(bench.shutil, "which", side_effect=lambda b: None if b == "tesseract" else "/bin/x"), \
                self.assertRaisesRegex(action_loop.ActionLoopError, "needs local tesseract on PATH"):
            bench.require_binaries([], "/bin/chrome")  # the reader is needed by every scenario


class Aim(unittest.TestCase):
    MATCH = {"text": "Apply", "conf": 96.0, "box": [280, 80, 100, 40], "point": [330, 100]}

    def test_centre_after_and_below_with_the_origin_of_the_capture(self):
        self.assertEqual(bench.aim(self.MATCH, "centre"), (330, 100))
        self.assertEqual(bench.aim(self.MATCH, "centre", (100, 160)), (430, 260))
        self.assertEqual(bench.aim(self.MATCH, "after", (100, 160)), (100 + 280 + 100 + 20, 160 + 100))
        self.assertEqual(bench.aim(self.MATCH, "below", (100, 160)), (100 + 330, 160 + 80 + 40 + 50))
        small = self.MATCH | {"box": [280, 80, 100, 4], "point": [330, 82]}
        self.assertEqual(bench.aim(small, "after"), (280 + 100 + 12, 82))  # never closer than 12 px
        with self.assertRaisesRegex(ValueError, "unknown aim"):
            bench.aim(self.MATCH, "left")


class Summarize(unittest.TestCase):
    def step(self, **stages):
        return {"stages_ms": stages, "total_ms": round(sum(stages.values()), 1), "ok": True, "region": [0, 0, 9, 9]}

    def test_min_median_max_and_the_stage_medians_over_runs(self):
        scenario = bench.Scenario("two", "browser", "Two steps", (bench.Step("File"), bench.Step("Open")))
        runs = [
            {"run": 1, "steps": [self.step(capture=10, ocr=100, decide=0.1, click=5), self.step(capture=20, ocr=300, click=10)],
             "total_ms": 445.1, "ok": True},
            {"run": 2, "steps": [self.step(capture=30, ocr=200, decide=0.2, click=6), self.step(capture=40, ocr=100, click=8)],
             "total_ms": 384.2, "ok": True},
            {"run": 3, "steps": [self.step(capture=50, ocr=500, decide=0.3, click=7), self.step(capture=60, ocr=200, click=12)],
             "total_ms": 829.3, "ok": False},
        ]
        got = bench.summarize(scenario, FakeSurface(), runs)
        self.assertEqual(got["total_ms"], {"min": 384.2, "median": 445.1, "max": 829.3})
        self.assertEqual(got["stages_ms"], {"capture": 70.0, "ocr": 400.0, "decide": 0.2, "click": 15.0})
        self.assertEqual((got["id"], got["surface"], got["tool"], got["region"], got["ok"]),
                         ("two", "browser", "Fake/1", [0, 0, 9, 9], False))
        self.assertEqual(got["steps"], [{"label": "File", "action": "click", "aim": "centre"},
                                        {"label": "Open", "action": "click", "aim": "centre"}])
        self.assertEqual(got["runs"], runs)

    def test_a_type_stage_appears_only_for_type_steps(self):
        runs = [{"run": 1, "steps": [self.step(capture=1, ocr=2, decide=0.1, click=3, type=4)], "total_ms": 10.1, "ok": True}]
        got = bench.summarize(bench.SCENARIOS["desktop-entry"], FakeSurface(), runs)
        self.assertEqual(list(got["stages_ms"]), ["capture", "ocr", "decide", "click", "type"])
        self.assertEqual(got["steps"][0]["text"], "GLM-5")


class Scenarios(unittest.TestCase):
    def test_at_least_three_workflows_on_each_of_the_two_surfaces(self):
        for surface in ("desktop", "browser"):
            self.assertGreaterEqual(sum(s.surface == surface for s in bench.SCENARIOS.values()), 3)
        self.assertEqual(len({s.id for s in bench.SCENARIOS.values()}), len(bench.SCENARIOS))

    def test_every_scenario_has_a_surface_that_knows_how_to_run_it(self):
        self.assertEqual(sorted(bench.APPS), sorted(k for k, s in bench.SCENARIOS.items() if s.surface == "desktop"))
        self.assertEqual(sorted(bench.TABS), sorted(k for k, s in bench.SCENARIOS.items() if s.surface == "browser"))
        for scenario in bench.SCENARIOS.values():
            with self.subTest(scenario=scenario.id):
                self.assertTrue(scenario.steps)
                for step in scenario.steps:
                    self.assertIn(step.action, ("click", "type"))
                    self.assertEqual(step.text == "", step.action == "click")
                    bench.aim({"box": [0, 0, 10, 10], "point": [5, 5]}, step.aim)  # every aim is one the runner knows
        self.assertEqual(set(bench.MENU_TARGETS), {s.label for s in bench.SCENARIOS["browser-menu"].steps})

    def test_the_form_page_confirms_the_focus_then_the_text(self):
        page = bench.FormTab(mock.Mock())
        step = bench.SCENARIOS["browser-form"].steps[0]
        focus = page.expect(step, "click")
        self.assertIn("c.length === 1 && c[0].target === 'n' && c[0].trusted", focus)  # the click hit the field
        self.assertIn("f.length === 1 && f[0].id === 'n' && f[0].trusted", focus)  # and it took the focus
        typed = page.expect(step, "type")
        for part in ("v === \"GLM-5\"", "s.typed === \"GLM-5\"", "s.keys.length === 5", "s.keys.every(k => k.trusted)"):
            self.assertIn(part, typed)

    def test_the_menu_page_confirms_each_click_as_the_next_trusted_one_on_its_item(self):
        page = bench.MenuTab(mock.Mock())
        file, open_ = bench.SCENARIOS["browser-menu"].steps
        page.clicks = 1
        self.assertIn("s.clicks.length === 1 && last.target === 'file' && last.trusted && s.open === 'File'",
                      page.expect(file, "click"))
        page.clicks = 2
        self.assertIn("s.clicks.length === 2 && last.target === 'open' && last.trusted && s.chosen === 'Open'",
                      page.expect(open_, "click"))
        with self.assertRaisesRegex(action_loop.ActionLoopError, "no field to type into"):
            page.expect(file, "type")

    def test_an_unconfirmed_page_action_is_an_error_that_shows_the_state(self):
        browser = mock.Mock()
        browser.evaluate.return_value = None
        page = bench.FormTab(browser)
        with mock.patch.object(bench, "CONFIRM_TIMEOUT_S", 0), \
                self.assertRaisesRegex(action_loop.ActionLoopError, "did not confirm 'Full name': null"):
            page.click(1, 2, bench.SCENARIOS["browser-form"].steps[0])
        self.assertEqual(page.clicks, 1)
        browser.evaluate.return_value = {"value": "GLM-5", "keys": 5, "trusted": True}
        self.assertEqual(page.type("GLM-5", bench.SCENARIOS["browser-form"].steps[0]),
                         {"value": "GLM-5", "keys": 5, "trusted": True})
        browser.press.assert_called_once_with(1, 2)
        browser.type.assert_called_once_with("GLM-5")


class CommittedReceipt(unittest.TestCase):
    """The measured receipt committed with the benchmark: tests/fixtures/action-loop/latency.json."""

    def setUp(self):
        path = Path(__file__).parent / "fixtures" / "action-loop" / "latency.json"
        self.receipt = json.loads(path.read_text())

    def test_it_is_a_measured_bench_receipt_over_both_surfaces(self):
        r = self.receipt
        self.assertEqual((r["schema"], r["prov"], r["budget_ms"]), (bench.SCHEMA, "measured", 1000.0))
        self.assertEqual((r["reps"], r["warmup"]), (5, 1))
        self.assertEqual([s["id"] for s in r["scenarios"]], list(bench.SCENARIOS))
        self.assertEqual({s["surface"] for s in r["scenarios"]}, {"desktop", "browser"})
        self.assertEqual(set(r["environment"]), {"os", "ocr", "browser", "desktop"})
        self.assertNotIn("/", r["environment"]["os"])
        self.assertTrue(r["ok"])
        self.assertEqual(r["max_ms"], max(step["total_ms"] for s in r["scenarios"] for run in s["runs"] for step in run["steps"]))

    def test_every_run_holds_its_steps_and_the_statistics_come_from_the_runs(self):
        r = self.receipt
        for s in r["scenarios"]:
            scenario = bench.SCENARIOS[s["id"]]
            with self.subTest(scenario=s["id"]):
                self.assertEqual((s["surface"], s["title"], s["steps"]),
                                 (scenario.surface, scenario.title, [st.as_dict() for st in scenario.steps]))
                if s["surface"] == "browser":
                    self.assertEqual(s["tool"], r["environment"]["browser"])
                else:
                    self.assertTrue(s["tool"].startswith(bench.APPS[s["id"]].program + " "), s["tool"])
                self.assertEqual([run["run"] for run in s["runs"]], list(range(1, r["reps"] + 1)))
                for run in s["runs"]:
                    self.assertEqual(run["total_ms"], round(sum(step["total_ms"] for step in run["steps"]), 1))
                    self.assertEqual(run["ok"], all(step["ok"] for step in run["steps"]))
                    for j, (step, defined) in enumerate(zip(run["steps"], scenario.steps, strict=True), 1):
                        self.assertEqual((step["schema"], step["prov"], step["action"], step["text"]),
                                         ("coreglass/action-loop/v1", "measured", defined.action, defined.label))
                        self.assertEqual(step["screen"], f"{s['id']}-run-{run['run']}-{j}.png")
                        self.assertEqual(step["region"], s["region"])
                        self.assertLess(step["total_ms"], step["budget_ms"])
                        self.assertTrue(step["ok"])
                        self.assertAlmostEqual(step["total_ms"], sum(step["stages_ms"].values()), delta=0.5)
                        self.assertGreater(step["match"]["conf"], 80)
                        # the click is where `aim` sends it for the match, in surface pixels
                        expected = aimed(step["match"], defined.aim, step["region"])
                        self.assertEqual((step["click"]["x"], step["click"]["y"]), expected)
                        self.assertEqual(step["click"]["verified"], list(expected))
                        if defined.action == "type":
                            self.assertEqual({k: step["typed"][k] for k in ("text", "received")},
                                             {"text": defined.text, "received": defined.text})
                            self.assertIn(step["typed"]["via"], ("stdout", "read", "input events"))
                            self.assertIn("type", step["stages_ms"])
                        else:
                            self.assertNotIn("type", step["stages_ms"])
                totals = [run["total_ms"] for run in s["runs"]]
                self.assertEqual(s["total_ms"], {"min": min(totals), "median": sorted(totals)[len(totals) // 2], "max": max(totals)})
                self.assertEqual(s["ok"], True)

    def test_the_surfaces_confirmed_the_actions(self):
        for s in self.receipt["scenarios"]:
            for run in s["runs"]:
                for step in run["steps"]:
                    with self.subTest(scenario=s["id"], run=run["run"]):
                        if s["id"] == "desktop-dialog":
                            self.assertEqual(step["click"]["exit"], 0)  # Apply, not Cancel
                        elif s["surface"] == "browser":
                            self.assertTrue(step["click"]["trusted"])
                        if step["action"] == "type":
                            self.assertEqual(step["typed"]["received"], "GLM-5")


class Launch(unittest.TestCase):
    """What `App.reset` does when its program cannot open the display."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.display = mock.Mock()
        self.display.name = ":0"
        self.display.env.return_value = dict(os.environ, DISPLAY=":0")
        self.display.dead.return_value = None
        self.display.accepts.return_value = True
        self.attempts = []

    class Flaky(bench.Dialog):
        def __init__(self, test, display, root):
            super().__init__(display, root)
            self.test = test

        def argv(self):
            self.test.attempts.append(1)
            if len(self.test.attempts) < 3:
                return ["sh", "-c", "echo '(yad:1): Gtk-WARNING: cannot open display: :0' >&2; exit 1"]
            return ["sh", "-c", "sleep 30"]

        def tool(self, cmd, env=None, timeout=bench.CONFIRM_TIMEOUT_S):
            if cmd[1] == "search":
                found = len(self.test.attempts) >= 3
                return mock.Mock(returncode=0, stdout="123\n", stderr="") if found else mock.Mock(returncode=1, stdout="", stderr="")
            if cmd[1] == "getwindowgeometry":
                return mock.Mock(returncode=0, stdout="X=1\nY=2\nWIDTH=3\nHEIGHT=4\n", stderr="")
            return mock.Mock(returncode=0, stdout="X=0\nY=0\nSCREEN=0\nWINDOW=0\n", stderr="")

    def test_an_app_that_cannot_open_a_live_display_is_launched_again(self):
        app = self.Flaky(self, self.display, self.root)
        with mock.patch.object(bench, "_tool", app.tool), mock.patch.object(bench.time, "sleep") as sleep:
            app.reset()
            app.close()
        self.assertEqual((len(self.attempts), app.region), (3, (1, 2, 3, 4)))
        self.assertEqual([call.args[0] for call in sleep.call_args_list if call.args[0] in (0.2, 0.4)], [0.2, 0.4])
        self.assertIn(mock.call(1), self.display.dead.call_args_list)  # the server gets a second to show it died

    def test_a_display_that_takes_no_connection_or_died_is_named_without_a_retry(self):
        for accepts, dead, message in ((False, None, "exited 1 before its window: (yad:1): Gtk-WARNING: cannot open display"),
                                       (True, -15, "Xvfb exited -15 during the run; yad said: (yad:1): Gtk-WARNING: cannot open display")):
            with self.subTest(accepts=accepts, dead=dead):
                self.display.accepts.return_value = accepts
                self.display.dead.return_value = dead
                self.attempts.clear()
                app = self.Flaky(self, self.display, self.root)
                with mock.patch.object(bench, "_tool", app.tool), mock.patch.object(bench.time, "sleep"), \
                        self.assertRaises(action_loop.ActionLoopError) as caught:
                    app.reset()
                self.assertIn(message, str(caught.exception))
                self.assertEqual(len(self.attempts), 1)


class Helpers(unittest.TestCase):
    def test_a_missing_binary_is_named_and_a_failing_one_quotes_its_error(self):
        with self.assertRaisesRegex(action_loop.ActionLoopError, "no-such-binary-0 not found on PATH"):
            bench._run(["no-such-binary-0"])
        with self.assertRaisesRegex(action_loop.ActionLoopError, r"exited 3: boom"):
            bench._run(["sh", "-c", "echo boom >&2; exit 3"])
        self.assertEqual(bench._run(["sh", "-c", "echo ok"]), "ok\n")

    def test_version_is_the_first_number_a_tool_prints(self):
        self.assertEqual(bench._version(["sh", "-c", "echo 'xdotool version 3.20160805.1'"]), "3.20160805.1")
        self.assertEqual(bench._version(["sh", "-c", "echo 'XTerm(379)' >&2"]), "379")
        self.assertEqual(bench._version(["sh", "-c", "echo nothing; exit 1"]), "unknown")

    def test_markdown_shows_each_scenario_and_the_verdict(self):
        step = {"stages_ms": {"capture": 1.0, "ocr": 2.0, "decide": 0.1, "click": 3.0}, "total_ms": 6.1, "ok": True}
        receipt = {"budget_ms": 1000.0, "max_ms": 6.1, "ok": True, "scenarios": [{
            "id": "browser-button", "surface": "browser", "runs": [{"steps": [step], "total_ms": 6.1, "ok": True}],
            "total_ms": {"min": 6.1, "median": 6.1, "max": 6.1}, "stages_ms": {"capture": 1.0}, "ok": True}]}
        text = bench.markdown(receipt)
        self.assertIn("| browser-button | browser | 1 | 6.1 | 6.1 | 6.1 | 6.1 | under budget |", text)
        self.assertIn("| browser-button | 1.0 | - | - | - | - |", text)
        self.assertIn("every recorded step under the 1000.0 ms budget; worst step 6.1 ms over 1 step", text)


class DisplayStarts(unittest.TestCase):
    """A real Xvfb, when this machine has the tools: the display children open is the one it reported."""

    def test_a_server_that_never_names_its_display_is_an_error_not_a_traceback(self):
        server = mock.Mock()
        with mock.patch.object(bench.subprocess, "Popen", return_value=server), \
                mock.patch.object(bench.select, "select", return_value=([], [], [])), \
                self.assertRaisesRegex(action_loop.ActionLoopError, "Xvfb did not start a display"):
            bench.Display()
        server.terminate.assert_called_once()

    def test_the_display_starts_once_and_names_a_display_children_can_open(self):
        for binary in ("Xvfb", "xdotool"):
            if not shutil.which(binary):
                self.skipTest(f"needs local {binary}")
        display = bench.Display()
        try:
            self.assertTrue(display.name.startswith(":"))
            self.assertIsNone(display.dead())
            self.assertIn("SCREEN=0", bench._run(["xdotool", "getmouselocation", "--shell"], display.env()))
        finally:
            display.close()
        self.assertIsNotNone(display.dead())


if __name__ == "__main__":
    unittest.main()
