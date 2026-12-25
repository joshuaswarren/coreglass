"""What a user of the window sees and types: a view opens at its top, a key runs the form, and the result is in sight.

These came from a pass through the app in a browser (WebKit). The tests run the script of the page in node, where a view
has no size: they check where the page puts the scroll position and the focus.
"""

import json
import unittest
from pathlib import Path
from unittest import mock

import test_app_dead_ends as dead_ends
import test_gui_forms as forms
import test_gui_parity as gui

from coreglass import hawkeye

LOW = "part('#stage').scrollTop=900;"
AT = "return part('#stage').scrollTop"
CHIP = "{id:'m2',name:'M2',vendor:'',language:'',backend:''}"
HAWKEYE = f"hk={{chips:[{CHIP}],strategies:[{{id:'s'}}],cells:{{m2:{{s:{{status:'reference'}}}}}}}};"
XRAYS = "xrays=[{name:'a.json'},{name:'b.json'}];xi=0;routes['/api/xray/report']={tools:[]};"


@forms.needs_node
class OpensAtTheTop(unittest.TestCase):
    """The new content is shorter than the form before it, and WebKit kept the scroll position: the view was empty."""

    def test_each_view(self):
        views = {
            "receipt": XRAYS + LOW + "await showXray();",
            "diff": XRAYS + "xb='a.json';xa='b.json';routes['/api/xray/diff']={counts:{}};" + LOW + "await diffXray();",
            "capture": f"caps=[{dead_ends.CAPTURE}];ci=0;{dead_ends.PHASES}" + LOW + "await showCap();",
            "matrix": HAWKEYE + LOW + "await hkMatrix();",
            "chip": HAWKEYE + LOW + "hki=0;await showHawkeye();",
            "cell": HAWKEYE + "routes['/api/hawkeye/cell']={};" + LOW + "hki=0;hkc={chip:'m2',strategy:'s'};await showHawkeye();",
            "start": LOW + "welcome();",
            "form": dead_ends.MENU + LOW + "showTool(0,0);",
            "live": LOW + "st={mode:'live',target:'m2'};stage();",  # last: no other view opens over it
        }
        for name, at in zip(views, dead_ends.page(*(step + AT for step in views.values()))):
            with self.subTest(name):
                self.assertEqual(at, 0)

    def test_the_same_receipt_drawn_again_stays_where_it_is(self):
        (at,) = dead_ends.page(XRAYS + "await showXray();" + LOW + "xSet('b',0);await rest();" + AT)
        self.assertEqual(at, 900)

    def test_a_receipt_after_a_form_opens_at_the_top_again(self):
        (at,) = dead_ends.page(dead_ends.MENU + XRAYS + "await showXray();showTool(0,0);" + LOW + "await showXray();" + AT)
        self.assertEqual(at, 0)


@forms.needs_node
class RunsByKey(unittest.TestCase):
    """Enter is a new line in a field of several lines, and WebKit does not send a form from a field with suggestions."""

    PRESS = ("const form={requestSubmit(){ran.push('form')}},press=(has,inside)=>onkey({key:'Enter',ctrlKey:false,metaKey:false,...has,"
             "preventDefault(){ran.push('kept')},target:{closest:s=>s==='form.card'&&inside?form:null}});globalThis.ran=[];")

    def test_ctrl_enter_runs_the_form_around_the_field(self):
        ctrl, cmd, plain, outside = dead_ends.page(*(self.PRESS + f"press({has},{inside});return ran" for has, inside in (
            ("{ctrlKey:true}", "true"), ("{metaKey:true}", "true"), ("{}", "true"), ("{ctrlKey:true}", "false"))))
        self.assertEqual((ctrl, cmd), (["kept", "form"], ["kept", "form"]))
        self.assertEqual(plain.count("form"), 0)
        self.assertEqual(outside, [])

    def run_at(self, top, bottom):
        """What a run does to the view when the buttons of its form are at these places in a window that is 700 high."""
        job = dead_ends.RunsOnThePage.JOB % ("false", "0", "done")
        (found,) = dead_ends.page(
            dead_ends.MENU + f"globalThis.innerHeight=700;routes['/api/tools/run']={job};showTool(0,0);const a=part('#card0 .actions');"
            f"a.getBoundingClientRect=()=>({{top:{top},bottom:{bottom}}});part('#card0 .actions .primary').focus=o=>opened.push('focus '+o.preventScroll);"
            "await runCard(0);await rest();return [opened,part('#card0 .jobout').innerHTML]")
        self.assertIn("done", found[1])
        return found[0]

    def test_a_result_out_of_sight_is_brought_into_view_with_the_focus(self):
        moved = ["scrolled to #card0 .actions", "focus true"]
        self.assertEqual(self.run_at(2400, 2440), moved)
        self.assertEqual(self.run_at(-90, -50), moved)

    def test_a_result_in_sight_moves_nothing(self):
        self.assertEqual(self.run_at(300, 340), [])

    def test_a_view_opened_before_the_answer_is_left_alone(self):
        """The user pressed Run and went on: to another form, or to a receipt."""
        job = dead_ends.RunsOnThePage.JOB % ("false", "0", "done")
        for name, leave in (("form", "showTool(0,0);"), ("receipt", XRAYS + "await showXray();missing.add('#card0 .actions');")):
            (moved,) = dead_ends.page(
                dead_ends.MENU + f"globalThis.innerHeight=700;let answer;routes['/api/tools/run']=()=>new Promise(r=>answer=()=>r({job}));showTool(0,0);"
                f"const run=runCard(0);await rest();{leave}part('#card0 .actions').getBoundingClientRect=()=>({{top:2400,bottom:2440}});"
                "answer();await run;await rest();return opened")
            with self.subTest(name):
                self.assertEqual(moved, [])


class HawkeyePath(unittest.TestCase):
    def test_the_path_box_knows_the_home_folder(self):
        with gui.served() as (app, port), mock.patch.dict("os.environ", {"HOME": str(app.tools.folder)}):
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            (Path(app.tools.folder) / "r.json").write_text(json.dumps({"schema": hawkeye.CHECK_SCHEMA}))
            for name, found in (("r.json", True), ("none.json", False)):
                url = f"/api/hawkeye/check?chip={hawkeye.chip_ids()[0]}&strategy={hawkeye.strategy_ids()[0]}&path=~/{name}"
                _, answer = gui.call(port, url, {})
                with self.subTest(name):
                    self.assertEqual("no such file" not in str(answer.get("error")), found, answer)
                    self.assertEqual("verdict" in answer, found, answer)


if __name__ == "__main__":
    unittest.main()
