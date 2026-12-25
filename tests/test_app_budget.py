"""budget-cdf in the app: each option through its form, and a sign flip that a reader cannot miss (Workbook #331)."""

import json
import re
import shutil
import unittest

import test_gui_parity as gui
from test_budget_cdf import FLIP, UNGRADED, doc, rows

from coreglass import app_budget, app_tools, budget_cdf
from coreglass.__main__ import build_parser

CLEAN = doc(rows("high", "a", [100], [50]), rows("high", "b", [100], [50]))
# Both solve "a", where the adapter is dearer. Only the base solves "b", at a high cost, so overall the adapter is cheaper.
TOKEN_FLIP = doc(rows("high", "a", [100], [110]), rows("high", "b", [9000], [None]))


def words(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


class Screen(unittest.TestCase):
    def test_no_option_of_the_command_is_folded_away(self):
        (card,) = app_budget.SCREENS[0]["cards"]
        self.assertEqual(set(card["fields"]), set(app_tools.options(dict(app_tools.leaves(build_parser()))["budget-cdf"])))

    def test_the_app_offers_the_screen(self):
        with gui.served() as (_, port):
            screens = gui.call(port, "/api/tools")[1]["screens"]
        self.assertIn(("budget", ["budget-cdf"]), [(s["id"], [c["command"] for c in s["cards"]]) for s in screens])


class Form(unittest.TestCase):
    """What the form sends reaches the command, and the answer is that of the command line."""

    finish = gui.Runner.finish

    def run_form(self, document, **values):
        with gui.served() as (app, port):
            folder = app.tools.folder
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "attempts.json").write_text(json.dumps(document))
            form = {"command": "budget-cdf", "values": {"path": "attempts.json", **values}}
            code, job = gui.call(port, "/api/tools/run", form, {"X-Coreglass-Key": app.key})
            self.assertEqual(code, 200, job)
            done = self.finish(app, job["id"])
            made = folder / "receipt.json"
            return done, json.loads(made.read_text()) if made.is_file() else None

    def test_a_sign_flip_reaches_the_app_with_exit_1(self):
        done, _ = self.run_form(FLIP, **{"--json": True})
        self.assertEqual((done["code"], done["errors"]), (1, ""))
        self.assertEqual(done["json"], json.loads(json.dumps(budget_cdf.analyze(FLIP))))
        self.assertIn("sign-flip", [f["kind"] for f in done["json"]["findings"]])

    def test_no_flip_is_exit_0(self):
        done, _ = self.run_form(CLEAN, **{"--json": True})
        self.assertEqual((done["code"], done["json"]["findings"]), (0, []))

    def test_each_budget_of_the_form_is_compared(self):
        done, _ = self.run_form(CLEAN, **{"--json": True, "--budget": ["60", "120.5"]})
        self.assertEqual(list(dict.fromkeys(r["budget"] for r in done["json"]["settings"][0]["rows"])), [60, 120.5, None])

    def test_without_json_the_app_shows_the_text_of_the_command(self):
        done, _ = self.run_form(FLIP)
        self.assertEqual(done["text"].strip(), budget_cdf.describe(budget_cdf.analyze(FLIP)).strip())
        self.assertIn("SIGN FLIP", done["text"])

    def test_emit_writes_the_receipt_beside_the_other_files(self):
        done, receipt = self.run_form(FLIP, **{"--json": True, "--emit": "receipt.json"})
        self.assertEqual(receipt, done["json"])

    def test_bad_input_is_exit_2_with_a_message_and_not_a_finding(self):
        for values in ({"--budget": ["-1"]}, {"--budget": ["many"]}, {"path": "missing.json"}):
            with self.subTest(values):
                done, _ = self.run_form(CLEAN, **{"--json": True, **values})
                self.assertEqual(done["code"], 2)
                self.assertTrue(done["errors"])
                self.assertNotIn("json", done)


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class View(unittest.TestCase):
    def test_a_sign_flip_is_shown_first_and_in_its_row(self):
        report = budget_cdf.analyze(FLIP)
        (html,) = gui.rendered([report])
        flips = [f for f in report["findings"] if f["kind"] == "sign-flip"]
        self.assertTrue(flips)
        self.assertIn(f'<div class="res warn"><b>{len(flips)}</b><span>sign flips', html)
        for finding in report["findings"]:
            self.assertLess(html.index(escaped(finding["detail"])), html.index("<table>"))
        marked = sum(r["sign_flip"] for s in report["settings"] for r in s["rows"])
        self.assertEqual(html.count('<td class="hot">SIGN FLIP</td>'), marked)

    def test_a_flip_in_the_token_costs_is_shown_though_no_row_has_it(self):
        report = budget_cdf.analyze(TOKEN_FLIP)
        self.assertEqual([f["metric"] for f in report["findings"]], ["tokens"])
        self.assertFalse(any(r["sign_flip"] for r in report["settings"][0]["rows"]))
        (html,) = gui.rendered([report])
        self.assertIn('<div class="res warn"><b>1</b><span>sign flips', html)
        self.assertIn(escaped(report["findings"][0]["detail"]), html)

    def test_a_report_without_a_flip_raises_no_alarm(self):
        (html,) = gui.rendered([budget_cdf.analyze(CLEAN)])
        self.assertIn('<div class="res "><b>0</b><span>sign flips at the budgets of this report</span>', html)
        for alarm in ("SIGN FLIP", 'class="why"', 'class="flip"', "res warn"):
            self.assertNotIn(alarm, html)

    def test_no_limit_is_not_shown_as_a_missing_value(self):
        (html,) = gui.rendered([budget_cdf.analyze(CLEAN, budgets=[30000])])
        self.assertIn("30,000 tokens", words(html))
        self.assertIn("no limit", words(html))
        self.assertNotIn("–", html)

    def test_the_curve_has_a_step_for_each_cost_and_a_line_for_each_budget(self):
        report = budget_cdf.analyze(doc(rows("high", "a", [10, 30], [10, 20]), rows("high", "b", [40, None], [20, None])), budgets=[20, 30])
        (html,) = gui.rendered([report])
        paths = re.findall(r'<path [^>]*d="([^"]+)"', html)
        self.assertEqual([p.count("V") for p in paths], [len(c) for c in report["settings"][0]["curves"].values()])
        self.assertEqual(html.count('class="budget"') + html.count('class="flip"'), 2)

    def test_the_curve_and_the_median_name_the_tasks_they_cover(self):
        # the table starts with all graded tasks, where other shares hold
        (html,) = gui.rendered([budget_cdf.analyze(FLIP)])
        self.assertLess(html.index("on the complete tasks (every attempt graded in every setting)"), html.index("<svg"))
        self.assertIn("median tokens of a solved attempt, on the complete tasks", html)

    def test_each_task_left_out_and_each_setting_is_shown(self):
        report = budget_cdf.analyze(doc(rows("low", "a", [10], [10]), rows("high", "a", [10], [10]), rows("high", "lost-task", [UNGRADED], [10])))
        (html,) = gui.rendered([report])
        self.assertTrue({"one-arm-only", "low", "high", "lost-task"} <= set(re.findall(r"[\w-]+", words(html))))

    def test_models_that_solve_nothing_give_a_note_and_no_broken_number(self):
        nothing = budget_cdf.analyze(doc(rows("high", "a", [None], [None])))
        one_side = budget_cdf.analyze(doc(rows("high", "a", [10], [None])))
        for html in gui.rendered([nothing, one_side]):
            self.assertIn("none solved", html)
            for broken in ("NaN", "undefined", "Infinity", "null"):
                self.assertNotIn(broken, html)

    def test_names_from_the_file_are_text_and_not_markup(self):
        bad = "<img src=x onerror=alert(1)>"
        named = json.loads(json.dumps({**FLIP, "subsets": {bad: ["c"]}}).replace('"adapter"', json.dumps(bad)).replace('"high"', json.dumps(bad)))
        (html,) = gui.rendered([budget_cdf.analyze(named)])
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img src=x", html)


def escaped(text):
    """`text` as the `esc` function of the page writes it."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


if __name__ == "__main__":
    unittest.main()
