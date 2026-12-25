"""The parity that the tests of each command leave out, for the three screens of Workbooks #334 and #335:
ane-binary-point, ane-energy and attn-grad.

What the page must say because the command says it: the summary that `describe` prints is the first tile, a finding that
no table row carries stands above the tables in the words of the command, a value that the command could not measure is
named and is never a 0 or a null, and the matmul gate of ane-binary-point marks only the run that the command gates, at
the setting in use or at the compiler's choice.

The dedicated cards also surface the inputs that decide each gate.
"""

import html
import json
import re
import unittest

import test_app_checks as tac
import test_ane_binary_point as tab
import test_attn_grad as tag
import test_gui_parity as gui
from test_app_output import needs_node

from coreglass import ane_binary_point as abp, ane_energy, app_binary_point, app_checks, app_energy, app_screens, \
    app_tools, attn_grad
from coreglass.__main__ import build_parser

# (the module of a screen, its command, the module that gates the receipt)
SURFACES = ((app_binary_point, "ane-binary-point", abp), (app_energy, "ane-energy", ane_energy),
            (app_checks, "attn-grad", attn_grad))


def whole(self, report, page):
    """Every finding stands above the first table, in the words of the command, and nothing is broken."""
    shown = tac.words(page)
    first_table = page.index("<table")
    for finding in report["findings"]:
        self.assertIn(finding["detail"], shown)
        self.assertLess(page.index(html.escape(finding["detail"], quote=False).replace('"', "&quot;")), first_table)
    for broken in tac.BROKEN:
        self.assertNotIn(broken, shown)


class Screens(unittest.TestCase):
    """The cards and the views, as the commands know them."""

    def test_the_inputs_that_decide_the_gate_are_settable(self):
        """The card carries the inputs that decide the gate. The rest are folded on purpose; the Tools form has all of
        them, and test_gui_parity holds the card to that."""
        leaves = dict(app_tools.leaves(build_parser()))
        primary = {"ane-binary-point": ("path", "--use", "--max-error"),
                   "ane-energy": ("path", "--host", "--expect-ane"),
                   "attn-grad": ("path", "--tol")}
        for module, command, _ in SURFACES:
            (card,) = [c for s in module.SCREENS for c in s["cards"] if c["command"] == command]
            with self.subTest(command):
                options = set(app_tools.options(leaves[command]))
                self.assertTrue(set(primary[command]) <= set(card["fields"]) <= options)

    def test_each_command_is_on_one_screen_and_its_report_has_a_view(self):
        have = set(dict(app_tools.leaves(build_parser())))
        screens = app_screens.screens(have)
        for module, command, gate in SURFACES:
            base = gate.REPORT_SCHEMA.rsplit("/", 1)[0]
            with self.subTest(command):
                self.assertEqual([s["id"] for s in screens if command in [c["command"] for c in s["cards"]]],
                                 [s["id"] for s in module.SCREENS])
                self.assertIn(f"RENDER['{base}']=", app_screens.scripts())


@needs_node
class BinaryPoint(unittest.TestCase):
    """ane-binary-point: what the page shows for the sweep and the matmul, against the report of the command."""

    def page(self, report):
        (page,) = gui.rendered([tac.json_copy(report)])
        return page

    def matmul(self, runs, use=None, max_error=None):
        reference = [0.1, 0.2, 0.3, 0.4]
        doc = tab.receipt(*tab.means(), matmul={"reference": reference, "runs": runs})
        return abp.check(doc, use=use, max_error=max_error)

    def test_the_page_says_whether_a_setting_is_in_use(self):
        doc = tab.receipt(*tab.means())
        without = tac.words(self.page(abp.check(doc)))
        self.assertIn("no setting in use was given: a loss is shown and is no finding", without)
        self.assertNotIn("setting in use:", without)
        with_use = tac.words(self.page(abp.check(doc, use=6)))
        self.assertIn("setting in use: 6", with_use)
        self.assertIn("6, in use", with_use)
        self.assertNotIn("no setting in use was given", with_use)

    def test_a_run_without_the_attribute_names_what_is_not_known(self):
        report = abp.check(tab.receipt(tab.case([0.0625] * 4, [0.25] * 4, [(4, 0), (6, 0.0625), (None, 0)])))
        page = self.page(report)
        cells = tac.cells(page)
        at = cells.index("the compiler's choice")
        self.assertEqual(cells[at:at + 7], ["the compiler's choice", "as listed", "0", "not the exact sum",
                                            "not known", "not known", "not known"])
        whole(self, report, page)

    def test_the_matmul_names_the_floor_and_whether_a_limit_was_given(self):
        runs = [{"b": 6, "out": [0.1, 0.2, 0.3, 0.4]}]
        limited = tac.words(self.page(self.matmul(runs, max_error=0.5)))
        self.assertRegex(limited, r"rounding the reference to fp16 alone gives 0\.[0-9]+; allowed: 0\.5")
        free = tac.words(self.page(self.matmul(runs)))
        self.assertIn("allowed: no limit was given", free)
        self.assertNotIn("OVER THE LIMIT", free)

    def test_the_error_gate_marks_only_the_run_that_the_command_gates(self):
        for use, setting in ((4, "4, in use"), (6, "6, in use"), (None, "the compiler's choice")):
            report = self.matmul([{"b": 4, "out": [0.2, 0.4, 0.6, 0.8]}, {"b": 6, "out": [0.2, 0.4, 0.6, 0.8]},
                                  {"b": None, "out": [0.2, 0.4, 0.6, 0.8]}], use=use, max_error=0.5)
            gated = [f["b"] for f in report["findings"] if f["kind"] == "error"]
            self.assertEqual(gated, [use])
            page = self.page(report)
            hot = [c for c in tac.cells(page, "hot") if c.endswith(", OVER THE LIMIT")]
            self.assertEqual(len(hot), 1, use)
            cells = tac.cells(page)
            self.assertEqual(cells[cells.index(hot[0]) - 1], setting)
            whole(self, report, page)

    def test_matmul_values_the_command_could_not_measure_are_named(self):
        report = self.matmul([{"b": 4, "out": [0.2, 0.4, 0.6, 0.8]}, {"b": 31, "out": [float("inf")] * 4}])
        page = self.page(report)
        cells = tac.cells(page)
        at = len(cells) - 1 - cells[::-1].index("31")  # the last table is the matmul: its row at B=31
        self.assertEqual(cells[at:at + 5], ["31", "not known", "not known", "4", "0"])
        self.assertNotIn("Infinity", tac.words(page))
        whole(self, report, page)

    def test_findings_that_no_row_carries_stand_above_the_tables(self):
        matmul = {"reference": [0.1, 0.2, 0.3, 0.4], "runs": [{"b": 4, "out": [0.2, 0.4, 0.6, 0.8]}]}
        orders = tab.case([0.0625] * 4, [0.25] * 4, [(4, 0), (6, 0.0625), {"b": 6, "order": "reversed", "out": 0.046875}])
        reports = (abp.check(tab.receipt(*tab.means()), use=20),
                   abp.check(tab.receipt(*tab.means(), matmul=matmul), use=5, max_error=1),
                   abp.check(tab.receipt(tab.case([0.0625] * 4, [0.25] * 4,
                                                  [(4, 0), (6, 0.0625), (None, 0.0625), (None, 0)]))),
                   abp.check(tab.receipt(orders)),
                   abp.check(tab.receipt(tab.case([1, 2], [1, 1], [(4, 3), (6, 3)]))),
                   abp.check(tab.receipt(*tab.means(first=((4, 0),), second=((4, 1),)))),
                   abp.check(tab.receipt(*tab.means(first=((4, 0),), second=((6, 1),)))))
        for report in reports:
            with self.subTest([f["kind"] for f in report["findings"]]):
                self.assertTrue(report["findings"])
                whole(self, report, self.page(report))

    def test_the_first_tile_is_the_summary_that_describe_prints(self):
        doc = tab.receipt(*tab.means())
        reports = (abp.check(doc, use=6), abp.check(doc), abp.check(tab.receipt(*tab.means(first=((4, 0),),
                                                                                                  second=((4, 1),)))),
                   abp.check(tab.receipt(*tab.means(first=((4, 0),), second=((6, 1),)))))
        for report in reports:
            head = abp.describe(report).splitlines()[0]
            count, total = re.search(r"(\d+) of (\d+) settings", head).groups()
            with self.subTest(head):
                self.assertEqual(tac.tiles(self.page(report)),
                                 [(f"{count} of {total}", "settings give the exact sum in every case", count == "0"),
                                  (str(len(report["findings"])), "findings" if len(report["findings"]) != 1 else "finding",
                                   bool(report["findings"]))])


@needs_node
class AttentionControl(unittest.TestCase):
    def test_unstable_control_is_explained_in_the_page_and_text(self):
        slices = [
            {"id": "view", "offset": 8, "grads": tag.grad([1., 2.], [3., 4.], again=[5., 6.])},
            {"id": "other", "offset": 16, "grads": tag.grad([3., 4.], [3., 4.])},
        ]
        report = attn_grad.check(tag.receipt([tag.SWEEP], slices))
        (page,) = gui.rendered([tac.json_copy(report)])
        whole(self, report, page)
        text = attn_grad.describe(report)
        self.assertIn("difference in the view says nothing about slicing", text)
        self.assertNotIn("FINDING slice-mismatch", text)
        self.assertIn("not attributable: copy changed on repeat", tac.cells(page))


class Form(unittest.TestCase):
    """What the form sends reaches the command, and the answer is that of the command line."""

    finish = gui.Runner.finish

    def test_the_matmul_gate_reaches_the_command_from_the_form(self):
        reference = [0.1, 0.2, 0.3, 0.4]
        doc = tab.receipt(*tab.means(), matmul={"reference": reference, "runs": [{"b": 4, "out": [0.2, 0.4, 0.6, 0.8]}]})
        with gui.served() as (app, port):
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            (app.tools.folder / "r.json").write_text(json.dumps(doc))
            for values in ({"path": "r.json", "--use": "4", "--max-error": "0.01", "--json": True},
                           {"path": "r.json", "--use": "4", "--max-error": "0.01"}):
                code, job = gui.call(port, "/api/tools/run", {"command": "ane-binary-point", "values": values},
                                     {"X-Coreglass-Key": app.key})
                self.assertEqual(code, 200, job)
                done = self.finish(app, job["id"])
                with self.subTest(json="--json" in values):
                    self.assertEqual(done["code"], 1, done["errors"])
                    report = abp.check(doc, use=4, max_error=0.01)
                    if "--json" in values:
                        self.assertEqual(done["json"], tac.json_copy(report))
                    else:
                        self.assertEqual(done["text"].strip(), abp.describe(report).strip())
                        self.assertIn("FINDING error", done["text"])


if __name__ == "__main__":
    unittest.main()
