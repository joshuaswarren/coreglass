"""Every control of the app says what it does, and no button leaves the view as it is.

The Tools form takes the help text of an option from argparse, so an option without `help=` is a control with a name only.
The views that are no forms (targets, captures, X-Ray, Hawkeye) say it in the `title` of each button and input.
"""

import json
import os
import re
import shutil
import subprocess
import unittest

from coreglass import app_tools, apppage, hawkeye, theme
from coreglass.__main__ import build_parser

PAGE = apppage.render(theme.get("synthwave"))
# In CI a missing Node is a failure. A check that skips itself there would guard nothing.
needs_node = unittest.skipUnless(shutil.which("node") or os.environ.get("CI"), "node runs the script of the page")


def commands(parser):
    return [c for g in app_tools.catalog(parser) for c in g["commands"]]


def controls(page):
    """(tag, its attributes) of each button and input in the HTML and in the script of the page. A control of the Tools
    form is left out: `control` makes it with its name in `${n}`, and `fieldRow` puts the help text of the option below it."""
    found = re.findall(r"<(button|input|select|textarea)\b([^>]*)>", page)
    return [(tag, has) for tag, has in found if "${n}" not in has and 'class="stdin"' not in has]


def clickable(page):
    """(tag, its attributes) of each link, and of each card or cell that works as a button."""
    return re.findall(r"<(a)\b([^>]*)>", page) + re.findall(r'<(\w+)\b([^>]*\brole="button"[^>]*)>', page)


class Help(unittest.TestCase):
    def test_every_option_says_what_it_does(self):
        bare = [f"{c['command']} {f['name']}" for c in commands(build_parser()) for f in c["fields"] if not f["help"].strip()]
        self.assertEqual(bare, [], "Give these options a help text in coreglass/__main__.py")

    def test_every_command_says_what_it_does(self):
        self.assertEqual([c["command"] for c in commands(build_parser()) if not c["help"].strip()], [])

    def test_a_second_name_of_a_command_points_to_the_first(self):
        about = {c["command"]: c["help"] for c in commands(build_parser())}
        self.assertEqual(about["probe"], f"another name of doctor: {about['doctor']}")

    def test_a_new_option_without_a_help_text_is_found(self):
        parser = build_parser()
        dict(app_tools.leaves(parser))["tco"].add_argument("--brand-new")
        bare = [f"{c['command']} {f['name']}" for c in commands(parser) for f in c["fields"] if not f["help"].strip()]
        self.assertEqual(bare, ["tco --brand-new"])

    def test_the_help_texts_have_their_values_filled_in(self):
        texts = [f["help"] for c in commands(build_parser()) for f in c["fields"]]
        self.assertEqual([t for t in texts if "%(" in t or "%%" in t], [])
        fields = {f["name"]: f["help"] for c in commands(build_parser()) if c["command"] == "hawkeye check" for f in c["fields"]}
        for name in hawkeye.chip_ids():
            self.assertIn(name, fields["chip"])
        for name in hawkeye.strategy_ids():
            self.assertIn(name, fields["strategy"])


class Titles(unittest.TestCase):
    def test_every_button_and_input_outside_the_forms_has_a_title(self):
        found = controls(PAGE)
        self.assertGreater(len(found), 30)
        self.assertEqual([f"<{tag}{has}>" for tag, has in found if not re.search(r'\btitle="[^"]{8,}"', has)], [])

    def test_every_card_cell_and_link_that_can_be_clicked_has_a_title(self):
        found = clickable(PAGE)
        self.assertGreater(len(found), 8)
        self.assertEqual([f"<{tag}{has}>" for tag, has in found if not re.search(r'\btitle="[^"]{8,}"', has)], [])

    def test_a_card_or_link_without_a_title_is_found(self):
        self.assertEqual(clickable('<aside><a href="/x">x</a><div class="cap" role="button" tabindex="0">y</div><div>z</div>'),
                         [("a", ' href="/x"'), ("div", ' class="cap" role="button" tabindex="0"')])

    def test_a_control_without_a_title_is_found(self):
        self.assertEqual(controls('<button onclick="x()">go</button><input ${n} value=""><input id="q">'),
                         [("button", ' onclick="x()"'), ("input", ' id="q"')])

    def test_a_title_cannot_end_the_script_text_around_it(self):
        """Most titles are inside a template of the script, where a backtick or `${` is code."""
        for title in re.findall(r'\btitle="([^"]*)"', PAGE):
            if not title.startswith("${esc("):
                self.assertNotRegex(title, r"[`<>]|\$\{")


# The script of the page with a stage around it. It opens the view of the first chip, then of its first cell, and goes back.
# The handler of the button runs in a direct eval, so that it sees the variables of the script as it does in a browser.
HAWKEYE = """
const el=new Proxy(function(){},{get:(t,k)=>k===Symbol.toPrimitive?()=>'':k==='value'?'':el,set:()=>true,apply:()=>el});
const fs=require('fs'),job=JSON.parse(fs.readFileSync(0,'utf8'));
globalThis.stage={innerHTML:'',scrollTop:0};
const answer=u=>String(u).includes('/api/hawkeye/cell')?Promise.resolve({json:async()=>job.cell}):new Promise(()=>{});
Object.assign(globalThis,{document:{querySelector:s=>s==='#stage'?stage:el,addEventListener(){}},location:{hash:'',pathname:'/'},
  sessionStorage:{},history:{replaceState(){}},matchMedia:()=>({matches:true}),fetch:answer,setInterval:()=>0});
(0,eval)(job.script+`;globalThis.walk=async data=>{hk=data;hki=0;hkc=null;await showHawkeye();const chip=stage.innerHTML;
  hkc={chip:hk.chips[0].id,strategy:hk.strategies[0].id};await showHawkeye();const cell=stage.innerHTML;
  const back=/<button[^>]*onclick="([^"]*)"[^>]*>←/.exec(cell);await eval(back[1]);return {chip,cell,back:stage.innerHTML}}`);
walk(job.hk).then(seen=>{fs.writeSync(1,JSON.stringify(seen));process.exit(0)},e=>{console.error(e);process.exit(1)});
"""


@needs_node
class Hawkeye(unittest.TestCase):
    def setUp(self):
        matrix = hawkeye.matrix_summary()
        chips = [{"id": k, **v} for k, v in matrix["chips"].items()]
        detail = hawkeye.cell_detail(chips[0]["id"], matrix["strategies"][0]["id"])
        job = {"script": re.search(r"<script>(.*)</script>", PAGE, re.S)[1],
               "hk": {"chips": chips, "strategies": matrix["strategies"], "cells": matrix["cells"]},
               "cell": {"chip": chips[0]["id"], "strategy": matrix["strategies"][0]["id"], "config": detail["config"], "guide": "", "problems": []}}
        done = subprocess.run(["node", "-e", HAWKEYE], input=json.dumps(job), capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.seen, self.chips = json.loads(done.stdout), chips

    def test_the_view_of_a_chip_has_no_button_that_shows_it_again(self):
        """It had `← all chips`, which opened the view that it was on. All chips are in the matrix of that view."""
        self.assertNotIn("<button", self.seen["chip"])
        for chip in self.chips:
            self.assertIn(f"<td>{chip['id']}</td>", self.seen["chip"])

    def test_back_from_a_cell_is_the_view_of_its_chip(self):
        self.assertNotEqual(self.seen["cell"], self.seen["chip"])
        self.assertEqual(self.seen["back"], self.seen["chip"])


if __name__ == "__main__":
    unittest.main()
