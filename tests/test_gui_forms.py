"""The page half of the parity check: what a user types into the form of a command is what the command gets.

tests/test_gui_parity.py proves that the server knows each command and option. This runs the script of the page in Node,
opens each command with its button in the menu, fills in the controls, presses Run, and gives what the page sends to the
parser of the CLI. It also finds what no form can show: an option above the commands, and a command that reads stdin.
"""

import argparse
import ast
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_app_dead_ends as dead
import test_gui_parity as gui
from coreglass import app_screens, app_tools, apppage, theme
from coreglass.__main__ import build_parser

class Exclusive(unittest.TestCase):
    """Two options of one mutually exclusive group are refused when the form is translated, with both names in the reason."""

    def test_a_pair_from_one_group_is_refused_with_both_names(self):
        parser = build_parser()
        with self.assertRaises(ValueError) as up:
            app_tools.argv(parser, "ledger run", {"--stack": "big", "--cells-only": True})
        self.assertIn("--stack", str(up.exception))
        self.assertIn("--cells-only", str(up.exception))
        self.assertIn("ledger run", str(up.exception))

    def test_either_side_of_the_group_alone_still_translates(self):
        parser = build_parser()
        args = parser.parse_args(app_tools.argv(parser, "ledger run", {"--stack": "big"}))
        self.assertEqual(args.stack, ["big"])
        args = parser.parse_args(app_tools.argv(parser, "ledger run", {"--cells-only": True}))
        self.assertTrue(args.cells_only)

    def test_an_empty_field_does_not_count_as_a_side(self):
        parser = build_parser()
        args = parser.parse_args(app_tools.argv(parser, "ledger run", {"--stack": "", "--cells-only": True}))
        self.assertTrue(args.cells_only)
        args = parser.parse_args(app_tools.argv(parser, "ledger run", {"--stack": "big", "--cells-only": False}))
        self.assertEqual(args.stack, ["big"])

# In CI a missing Node is a failure. A check that skips itself there would guard nothing.
needs_node = unittest.skipUnless(shutil.which("node") or os.environ.get("CI"), "node runs the script of the page")

# As much of a browser as the forms need: controls made from the HTML of the page, which hold what is typed into them.
BROWSER = r"""
const blank=new Proxy(function(){},{get:(t,k)=>k===Symbol.toPrimitive?()=>'':k==='value'?'':blank,set:()=>true,apply:()=>blank});
const parts={'#tools':{},'#stage':{innerHTML:''},'#toolq':{value:''}};let open={};
const plain=s=>s.replace(/&quot;/g,'"').replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&');
const controls=html=>[...html.matchAll(/<(input|select|textarea)([^>]*)>(?:([^]*?)<\/\1>)?/g)].map(([,tag,has,body=''])=>({tag,
  dataset:{f:plain((/data-f="([^"]*)"/.exec(has)||['',''])[1])},stdin:/class="stdin"/.test(has),checkbox:/type="checkbox"/.test(has),
  checked:/ checked/.test(has),multiple:/ multiple/.test(has),selectedOptions:[],value:plain(tag==='input'?(/ value="([^"]*)"/.exec(has)||['',''])[1]:tag==='textarea'?body:''),
  options:[...body.matchAll(/<option([^>]*)>([^<]*)/g)].map(([,a,text])=>({value:/value=""/.test(a)?'':plain(text)}))}));
const form=i=>open[i]=open[i]||controls(parts['#stage'].innerHTML.split('<form class="card"')[+i+1]);
const find=s=>{const card=/^#card(\d+)( \.stdin)?$/.exec(s);if(!card)return parts[s]||blank;
  return card[2]?form(card[1]).find(e=>e.stdin):{querySelectorAll:()=>form(card[1]).filter(e=>e.dataset.f)}};
Object.assign(globalThis,{document:{querySelector:find,addEventListener(){}},location:{hash:'',pathname:'/'},sessionStorage:{},
  history:{replaceState(){}},matchMedia:()=>({matches:true}),fetch:()=>new Promise(()=>{}),setInterval:()=>0});
function type(els,v){const all=[].concat(v),e=els[0];
  if(e.checkbox)e.checked=v===true;
  else if(e.tag==='select'){e.selectedOptions=e.options.filter(o=>all.includes(o.value));if(!e.multiple&&e.selectedOptions[0])e.value=e.selectedOptions[0].value}
  else if(els.length>1)els.forEach((x,i)=>x.value=all[i]);
  else e.value=e.tag==='textarea'?all.join('\n'):all[0]}
const fs=require('fs'),job=JSON.parse(fs.readFileSync(0,'utf8'));
(0,eval)(job.script+`;globalThis.start=m=>{menu=m;keyed=(path,body)=>{globalThis.sent=body;return{error:'the test sends nothing'}};renderTools()}`);
start(job.menu);
const button=Object.fromEntries([...parts['#tools'].innerHTML.matchAll(/data-command="([^"]*)"[^>]*onclick="([^"]*)"/g)].map(([,c,run])=>[plain(c),run]));
const show=run=>{open={};parts['#stage'].innerHTML='';(0,eval)(run)};
const names=i=>[...new Set(form(i).map(e=>e.dataset.f).filter(Boolean))];
const answers=job.cases.map(([command,values])=>{sent={};try{show(button[command]);
    for(const [name,v] of Object.entries(values))type(form(0).filter(e=>e.dataset.f===name),v);
    const input=form(0).find(e=>e.stdin);if(input)input.value='typed';
    runCard(0)}catch(e){}  // a form that breaks sends nothing, so its options are lost
  return{values:sent.values||{},stdin:sent.stdin||''}});
const screens=job.menu.screens.map((s,i)=>{show(`showScreen(${i})`);return s.cards.map((c,j)=>names(j))});
fs.writeSync(1,JSON.stringify({answers,screens}));process.exit(0)
"""


def on_the_page(parser, cases):
    """What the page sends for each (command, values), and the options on each card of each dedicated screen."""
    groups = app_tools.catalog(parser)
    menu = {"groups": groups, "screens": app_screens.screens({c["command"] for g in groups for c in g["commands"]}), "files": []}
    script = re.search(r"<script>(.*)</script>", apppage.render(theme.get("synthwave")), re.S)[1]
    with tempfile.TemporaryFile("w+") as out:
        done = subprocess.run(["node", "-e", BROWSER], input=json.dumps({"script": script, "menu": menu, "cases": cases}), stdout=out,
                              stderr=subprocess.PIPE, text=True, timeout=120)
        if done.returncode:
            raise AssertionError(done.stderr)
        out.seek(0)
        return {**json.load(out), "menu": menu}


def several(form, action, one=gui.sample):
    """Two values where an option takes any number, so that a control for a single line does not pass."""
    value = one(form, action)
    if not form["many"] or form["count"]:
        return value
    return form["choices"][-2:] if form["choices"] else value * 2


def lost_on_the_page(parser):
    """`command option` for which a value typed into the page does not reach the command. This is `missing_options` with the
    page between the form and the parser: the first run collects the values to type, the second gets what the page sent."""
    real, cases = app_tools.argv, []
    with mock.patch.object(gui, "sample", several), contextlib.redirect_stderr(io.StringIO()):
        with mock.patch.object(app_tools, "argv", lambda p, c, v: cases.append((c, v)) or real(p, c, v)):
            lost = gui.missing_options(parser)
        sent = iter(on_the_page(parser, cases)["answers"])
        with mock.patch.object(app_tools, "argv", lambda p, c, v: real(p, c, next(sent)["values"])):
            return sorted({*lost, *gui.missing_options(parser)})


def options_above(parser, path=()):
    """Options of `coreglass` itself or of a group of commands. The app makes its forms from the commands and shows none."""
    groups = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not groups:
        return []
    own = [" ".join(["coreglass", *path, app_tools.name_of(a)]) for a in parser._actions if a not in groups and not isinstance(a, argparse._HelpAction)]
    return own + [x for g in groups for name, sub in g.choices.items() for x in options_above(sub, (*path, name))]


def stdin_readers(folder):
    """Names of the functions in `folder` that read sys.stdin."""
    found = set()
    for path in sorted(folder.glob("*.py")):
        for function in (n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, (ast.FunctionDef, ast.Lambda))):
            if any(isinstance(n, ast.Attribute) and n.attr == "stdin" and isinstance(n.value, ast.Name) and n.value.id == "sys" for n in ast.walk(function)):
                found.add(getattr(function, "name", f"a lambda in {path.name}"))
    return found


class Forms(unittest.TestCase):
    @needs_node
    def test_a_value_typed_into_the_page_reaches_the_command(self):
        self.assertEqual(lost_on_the_page(build_parser()), [], "The form in coreglass/apppage.py has no working control for these options")

    @needs_node
    def test_paths_keep_the_spaces_that_are_part_of_the_filename(self):
        parser = build_parser()
        model = " model.gguf "
        receipts = [" before.json", "after.json "]
        cases = [("roofline", {"--model": model, "--gpu": "gb10"}),
                 ("xray", {"--diff": receipts}),
                 ("eval", {"paths": [receipts[0], "", " ", receipts[1]]})]
        answers = on_the_page(parser, cases)["answers"]
        roofline, diff, evaluation = [parser.parse_args(app_tools.argv(parser, command, answer["values"]))
                                      for (command, _), answer in zip(cases, answers)]
        self.assertEqual(str(roofline.model), model)
        self.assertEqual(diff.diff, receipts)
        self.assertEqual(evaluation.paths, [receipts[0], " ", receipts[1]])

    @needs_node
    def test_a_card_of_a_screen_has_every_option_of_its_command(self):
        page = on_the_page(build_parser(), [])
        options = {c["command"]: sorted(f["name"] for f in c["fields"]) for g in page["menu"]["groups"] for c in g["commands"]}
        self.assertTrue(page["screens"])
        for screen, cards in zip(page["menu"]["screens"], page["screens"]):
            for card, shown in zip(screen["cards"], cards):
                with self.subTest(screen=screen["id"], card=card["title"]):
                    self.assertEqual(sorted(shown), options[card["command"]])

    def test_no_option_is_above_the_commands(self):
        self.assertEqual(options_above(build_parser()), [], "The app cannot set these. Put them on the commands that use them")

    @needs_node
    def test_a_command_that_reads_stdin_has_an_input_box(self):
        commands = dict(app_tools.leaves(build_parser()))
        answers = on_the_page(build_parser(), [(name, {}) for name in commands])["answers"]
        boxes = {commands[name].get_default("fn").__name__ for name, answer in zip(commands, answers) if answer["stdin"] == "typed"}
        self.assertEqual(stdin_readers(gui.PACKAGE), boxes, "Read sys.stdin in the function of the command, and add the command to "
                                                            "READS_STDIN in coreglass/app_tools.py")


class TheTestItself(unittest.TestCase):
    """The checks must fail when the page or the CLI goes out of step."""

    def test_an_option_above_the_commands_is_reported(self):
        parser = build_parser()
        parser.add_argument("--quiet", action="store_true")
        (commands,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        commands.choices["guard"].add_argument("--strict", action="store_true")
        self.assertEqual(options_above(parser), ["coreglass --quiet", "coreglass guard --strict"])

    def test_a_new_reader_of_stdin_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "new.py").write_text("import sys\ndef _new_cmd(args):\n    return sys.stdin.read()\nTEXT = 'sys.stdin'\n")
            self.assertEqual(stdin_readers(Path(tmp)), {"_new_cmd"})

    @needs_node
    def test_a_page_that_loses_an_option_is_reported(self):
        for fault, was, now, lost in (
                ("checkboxes are not read", "out[f.name]=e.checked", "0", "tco --json"),
                ("only one value of a list is sent", r".split('\n')", ".split()", "xray paths"),
                ("a list has no control", "if(f.many)return `<textarea", "if(f.many)return '';if(0)return `<textarea", "xray paths"),
                ("a command has no button", 'data-command="${esc(c.command)}"', "", "tco --tok-s")):
            with self.subTest(fault):
                self.assertEqual(apppage.JS.count(was), 1)
                with mock.patch.object(apppage, "JS", apppage.JS.replace(was, now)):
                    self.assertIn(lost, lost_on_the_page(build_parser()))

    @needs_node
    def test_a_screen_that_hides_the_other_options_is_reported(self):
        self.assertEqual(apppage.JS.count("${rest.length?`<details"), 1)
        with mock.patch.object(apppage, "JS", apppage.JS.replace("${rest.length?`<details", "${0?`<details")):
            page = on_the_page(build_parser(), [])
        self.assertIn(["--diff", "--counter-gate", "--top"], [shown for cards in page["screens"] for shown in cards])


class Targets(unittest.TestCase):
    """An option that takes a target offers the targets of the page. In a shell, `coreglass hosts` lists them."""

    BAD = "<img src=x onerror=alert(1)>"

    def fields(self):
        return {(c["command"], f["name"]): f for g in app_tools.catalog(build_parser()) for c in g["commands"] for f in c["fields"]}

    def test_each_option_that_takes_one_target_is_marked_and_no_other(self):
        """There is no list of options here: the help of an option says that it takes a name of hosts.toml."""
        fields = self.fields()
        said = {key for key, f in fields.items() if re.search(r"hosts\.toml (name|target)", f["help"]) and not f["many"]}
        marked = {key for key, f in fields.items() if f["target"]}
        self.assertEqual(marked, said)
        self.assertLessEqual({("ane-energy", "--host"), ("run", "host"), ("live", "host"), ("doctor", "target"), ("eval", "--host")}, marked)
        self.assertEqual({f["kind"] for f in fields.values() if f["target"]}, {"text"})

    def test_an_option_that_is_no_target_is_not_marked_for_its_name(self):
        fields = self.fields()
        for key in (("ingest-lab", "--ane-host"), ("ingest-lab", "--host-profile"), ("ledger run", "--only")):
            with self.subTest(key):
                self.assertFalse(fields[key]["target"])  # a name of a record, a folder, and a list that has one name on each line

    @needs_node
    def test_the_control_of_a_target_offers_the_targets_of_the_page(self):
        fields = self.fields()
        energy = [f for (command, _), f in fields.items() if command == "ane-energy"]
        rows = [{"name": "desk", "ssh": "desk", "blockers": [], "cautions": [], "turn": False, "ane": False,
                 "preflight": {"reachable": True, "model": "Apple M1 Max", "arch": "aarch64", "load1": 0.1, "stats": [], "mlx_python": "", "accel": []}},
                {"name": self.BAD, "ssh": "spare", "blockers": [], "cautions": [], "turn": False, "ane": False, "preflight": {"reachable": False}},
                {"name": "local", "ssh": "local", "blockers": [], "cautions": [], "turn": False, "ane": False,  # a machine that names no model
                 "preflight": {"reachable": True, "model": "", "arch": "x86_64", "load1": 0.1, "stats": [], "mlx_python": "", "accel": []}}]
        menu = {"groups": [{"group": "g", "commands": [{"command": "ane-energy", "help": "", "stdin": False, "fields": energy}]}],
                "screens": [], "receipts": [], "files": []}
        (before, offered, form), = dead.page(
            f"menu={json.dumps(menu)};const before=part('#targets').innerHTML;hosts={json.dumps(rows)};renderHosts();showTool(0,0);"
            "return [before,part('#targets').innerHTML,part('#stage').innerHTML]")
        self.assertEqual(before, "")
        self.assertEqual(re.findall(r'<option value="([^"]*)"(?: label="([^"]*)")?>', offered),
                         [("desk", "M1 Max"), (self.BAD.replace("<", "&lt;").replace(">", "&gt;"), "offline"), ("local", "")])
        self.assertNotIn('label=""', offered)
        self.assertNotIn("<img", offered)
        lists = {name: found for found, name in re.findall(r'<input (?:inputmode="decimal"|list="(\w+)"|) data-f="([^"]*)"', form)}
        self.assertEqual(lists["--host"], "targets")
        self.assertEqual((lists["path"], lists["--save"]), ("files", "files"))  # a file keeps the list of files
        self.assertEqual(lists["--seconds"], "")  # a number has none
        self.assertNotIn("--run", lists)  # a command line is a box of several lines


if __name__ == "__main__":
    unittest.main()
