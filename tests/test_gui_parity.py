"""Everything that the command line can do must be in the app: each command, each option and each receipt type.

A failure here means that something new is missing in the app. The message says what to add. There is no list of
exceptions, and there must be none.
"""
import argparse
import ast
import html
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from coreglass import app as appmod
from coreglass import app_screens, app_tools, apppage, metal_counters, roofline, theme, xray, xray_schema
from coreglass.__main__ import build_parser

PACKAGE = Path(appmod.__file__).parent
FIXTURES = Path(__file__).parent / "fixtures" / "xray"
EXAMPLES = FIXTURES.with_name("receipts")  # receipts of the types that FIXTURES lacks. Other tests ingest all of FIXTURES as one report


def receipt_files():
    """The receipts that the tests open and draw in the app."""
    return sorted(p for folder in (FIXTURES, EXAMPLES) for p in folder.iterdir() if p.is_file())
SAMPLES = ("-a=b c", "some file.json", "3", "5m", "A=1", "1,2")  # a user types in the first that the type of an option takes


def cli(parser, path=()):
    """[(command, its parser)] of the CLI. It asks argparse and no function of the app: what the app leaves out by mistake
    would be left out here too, and no test would fail."""
    below = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    return [c for a in below for name, sub in a.choices.items() for c in cli(sub, (*path, name))] if below else [(" ".join(path), parser)]


def missing_commands(parser):
    """Commands of the CLI without a place in the menu."""
    placed = [c["command"] for g in app_tools.catalog(parser) if g["group"] in app_tools.GROUPS for c in g["commands"]]
    return sorted(name for name, _ in cli(parser) if placed.count(name) != 1)


def missing_options(parser):
    """`command option` of the CLI for which a value typed into the form does not reach the command."""
    lost = []
    shown = {c["command"]: {f["name"]: f for f in c["fields"]} for g in app_tools.catalog(parser) for c in g["commands"]}
    for command, sub in cli(parser):
        fields = shown.get(command, {})
        named = {a: next((n for n in a.option_strings or [a.dest] if n in fields), None) for a in sub._actions}
        always = [a for a in sub._actions if not a.option_strings or a.required]
        for action in (a for a in sub._actions if not isinstance(a, argparse._HelpAction)):
            name = named[action] or (action.option_strings or [action.dest])[-1]
            one_of = [g._group_actions for g in sub._mutually_exclusive_groups if g.required and action not in g._group_actions]
            needed = [*always, *(group[0] for group in one_of)]
            form = fields.get(name)
            if form is None or None in [named[a] for a in needed]:
                lost.append(f"{command} {name}")
                continue
            values = {named[a]: sample(fields[named[a]], a) for a in needed}
            values[name] = sample(form, action)
            try:
                args = parser.parse_args(app_tools.argv(parser, command, values))
            except (SystemExit, ValueError):
                lost.append(f"{command} {name}")
                continue
            got = getattr(args, action.dest)
            if not (got is True if form["kind"] == "flag" else same(got, values[name], action)):
                lost.append(f"{command} {name}")
    return lost


def sample(form, action):
    """What a user could enter into this control."""
    if form["kind"] == "flag":
        return True
    listed = action.option_strings and action.nargs not in (None, "?")  # argparse takes no "-a" as a value of such a list
    one = form["choices"][-1] if form["choices"] else next(s for s in SAMPLES if takes(action, s) and not (listed and s[0] == "-"))
    return [one] * (form["count"] or 1) if form["many"] else one


def takes(action, text):
    try:
        (action.type or str)(text)
    except (ValueError, TypeError, argparse.ArgumentTypeError):
        return False
    return True


def same(got, value, action):
    """`got` is `value` after the type of the option was applied."""
    convert = action.type or str
    want = [convert(v) for v in value] if isinstance(value, list) else convert(value)
    return got == want or isinstance(want, list) and list(got or [])[-len(want):] == want


def xray_source():
    """Source of the modules that build xray receipt records: xray.py plus every xray_* module.

    G14 split the vendor analyzers out of xray.py into xray_<vendor>.py, so the kinds they
    build are no longer in xray.py alone.
    """
    package = Path(xray.__file__).parent
    return "\n".join(p.read_text() for p in [package / "xray.py", *sorted(package.glob("xray_*.py"))])


def receipt_types(source):
    """(types, expressions that this cannot read) of the records that the source of xray.py makes."""
    types, unread = set(), []

    def read(node):
        """The strings that a `kind` expression can give, or None."""
        if isinstance(node, ast.Constant):
            return {node.value} if isinstance(node.value, str) else None
        if isinstance(node, ast.IfExp):
            a, b = read(node.body), read(node.orelse)
            return a | b if a and b else None
        if isinstance(node, ast.Attribute) and node.attr == "KIND":
            return {metal_counters.KIND}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and isinstance(node.func.value, ast.Dict):
            parts = [read(n) for n in [*node.func.value.values, *node.args[1:]]]
            return set().union(*parts) if all(parts) else None
        return None

    for function in (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)):
        named = {t.id: n.value for n in ast.walk(function) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        parameters = {a.arg for a in function.args.args}
        for node in ast.walk(function):
            found = []
            if isinstance(node, ast.Dict):
                keys = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
                found = [keys["kind"]] if {"tool", "kind", "attribution"} <= keys.keys() else []
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_spans_record":
                found = [node.args[1]]
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
                found = [k.value for k in node.keywords if k.arg == "kind"]
            elif isinstance(node, ast.Assign):  # out["kind"] = "name", alone or in a tuple as out["tool"], out["kind"] = "t", "name"
                pairs = [(target, node.value) for target in node.targets]
                pairs += [pair for target, value in pairs if isinstance(target, ast.Tuple)
                          for pair in (zip(target.elts, value.elts) if isinstance(value, ast.Tuple) else [(e, value) for e in target.elts])]
                found = [value for target, value in pairs
                         if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant) and target.slice.value == "kind"]
            for value in found:
                if isinstance(value, ast.Name) and value.id in parameters:
                    continue  # the caller names it, and is read there
                names = read(named.get(value.id, value) if isinstance(value, ast.Name) else value)
                types |= names or set()
                unread += [] if names else [f"{function.name}: {ast.unparse(value)}"]
    return types, unread


class Parity(unittest.TestCase):
    def test_every_command_is_in_the_menu(self):
        self.assertEqual(missing_commands(build_parser()), [], "Add these commands to GROUPS in coreglass/app_tools.py")

    def test_every_option_reaches_the_command_from_its_form(self):
        self.assertEqual(missing_options(build_parser()), [], "The Tools form in coreglass/app_tools.py cannot set these options")

    def test_every_flag_spelling_is_named_in_the_form(self):
        parser = build_parser()
        flags = {(cmd, spelling) for cmd, sub in cli(parser) for action in sub._actions
                 if not isinstance(action, argparse._HelpAction) for spelling in action.option_strings}
        shown = {(card["command"], spelling) for group in app_tools.catalog(parser) for card in group["commands"]
                 for form in card["fields"] for spelling in (form["name"], *form["aliases"]) if spelling.startswith("-")}
        self.assertEqual(shown, flags)

    def test_every_receipt_type_has_a_name_in_the_app(self):
        types, unread = receipt_types(xray_source())
        self.assertGreater(len(types), 60)
        self.assertEqual(sorted(types - app_tools.RECEIPTS.keys()), [], "Add these receipt types to RECEIPTS in coreglass/app_tools.py")
        self.assertEqual(unread, [], "Write the kind of these records as a plain string, so that this test can see it")

    def test_a_receipt_that_a_command_makes_names_a_real_command(self):
        """`made by` tells a user what to run. A command or an option that the CLI lost must not stay in that text."""
        commands = dict(app_tools.leaves(build_parser()))
        wrong = []
        for kind, (_, made_by) in app_tools.RECEIPTS.items():
            if made_by.startswith("coreglass ") and kind not in app_tools.COMING:
                words = made_by.split()[1:]
                command = " ".join(w for w in words if not w.startswith("-"))
                given = [w for w in words if w.startswith("-")]
                if command not in commands or set(given) - app_tools.options(commands[command]).keys():
                    wrong.append(f"{kind}: {made_by}")
        self.assertEqual(wrong, [])
        # tests/test_app_every_run.py runs each of them and gives the file to xray
        self.assertGreater(sum(m.startswith("coreglass ") for _, m in app_tools.RECEIPTS.values()), 6)

    def test_nothing_in_the_app_is_a_leftover(self):
        """An entry for something that is gone, or a misspelled one. COMING holds the entries of open pull requests."""
        commands = {name for name, _ in app_tools.leaves(build_parser())}
        placed = {name for names in app_tools.GROUPS.values() for name in names}
        types, _ = receipt_types(xray_source())
        self.assertEqual(sorted(((placed - commands) | (app_tools.RECEIPTS.keys() - types)) - app_tools.COMING), [])

    def test_a_receipt_type_of_an_open_pull_request_is_not_promised(self):
        source = xray_source()
        shown = {r["kind"] for r in app_tools.receipts(source)}
        self.assertEqual(shown, receipt_types(source)[0])
        self.assertEqual({r["kind"] for r in app_tools.receipts(source + " ".join(f'"{k}"' for k in app_tools.COMING))}, set(app_tools.RECEIPTS))

    def test_every_fixture_receipt_opens_in_the_app(self):
        with served() as (app, port):
            opened = 0
            for path in receipt_files():
                record = xray.parse(str(path))
                if record is None:
                    continue
                (appmod.DATA / "xray" / path.name).write_bytes(path.read_bytes())
                code, report = call(port, f"/api/xray/report?name={path.name}")
                with self.subTest(receipt=path.name):
                    self.assertEqual((code, report["skipped"]), (200, []))
                    self.assertIn(record["kind"], app_tools.RECEIPTS)
                    findings = xray_schema.report_findings(report)
                    self.assertFalse(xray_schema.has_errors(findings), xray_schema.text(findings))
                opened += 1
            self.assertGreater(opened, 20)


class TheTestItself(unittest.TestCase):
    """The test must fail for something new that the app does not have."""

    def test_a_new_command_is_reported(self):
        parser = build_parser()
        (commands,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        commands.add_parser("brand-new")
        self.assertEqual(missing_commands(parser), ["brand-new"])
        self.assertEqual([c["command"] for g in app_tools.catalog(parser) if g["group"] == "Other" for c in g["commands"]], ["brand-new"])

    def test_a_new_command_below_a_command_is_reported(self):
        parser = build_parser()
        (commands,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        (guards,) = [a for a in commands.choices["guard"]._actions if isinstance(a, argparse._SubParsersAction)]
        guards.add_parser("brand-new")
        self.assertEqual(missing_commands(parser), ["guard brand-new"])

    def test_an_option_that_the_form_cannot_set_is_an_error(self):
        parser = build_parser()
        dict(app_tools.leaves(parser))["tco"].add_argument("--level", action="count")
        with self.assertRaisesRegex(ValueError, "--level: the Tools form has no control for _CountAction"):
            missing_options(parser)
        parser = build_parser()
        dict(app_tools.leaves(parser))["tco"].add_argument("--rest", nargs=argparse.REMAINDER)
        with self.assertRaisesRegex(ValueError, "--rest: the Tools form has no control for nargs"):
            missing_options(parser)

    def test_a_form_that_drops_an_option_is_reported(self):
        real = app_tools.argv
        with mock.patch.object(app_tools, "argv", lambda p, c, v: real(p, c, {k: x for k, x in v.items() if k != "--ref"})):
            self.assertIn("tco --ref", missing_options(build_parser()))

    def test_what_the_app_does_not_list_is_reported(self):
        options, leaves = app_tools.options, app_tools.leaves
        with mock.patch.object(app_tools, "options", lambda sub: {n: a for n, a in options(sub).items() if n != "--ref"}):
            self.assertIn("tco --ref", missing_options(build_parser()))
        with mock.patch.object(app_tools, "options", lambda sub: {n: a for n, a in options(sub).items() if a.option_strings}):
            self.assertIn("tco-diff baseline", missing_options(build_parser()))  # a positional that the others need
        with mock.patch.object(app_tools, "leaves", lambda parser, path=(): [(n, sub) for n, sub in leaves(parser, path) if n != "tco"]):
            self.assertEqual(missing_commands(build_parser()), ["tco"])
            self.assertIn("tco --ref", missing_options(build_parser()))

    def test_a_new_receipt_type_is_reported(self):
        new = "def _a(d):\n    return {'tool': 't', 'kind': 'brand-new', 'attribution': []}\n"
        self.assertEqual(receipt_types(new), ({"brand-new"}, []))
        self.assertEqual(receipt_types("def _a(d):\n    return _spans_record('t', 'new-spans', 's', [])\n"), ({"new-spans"}, []))
        self.assertEqual(receipt_types("def _a(d):\n    out.update(tool='t', kind='new-update')\n"), ({"new-update"}, []))
        # the mil-hwxc compile log got its type this way, and the app did not list it
        self.assertEqual(receipt_types("def _a(d):\n    out['kind'] = 'new-assigned'\n"), ({"new-assigned"}, []))
        self.assertEqual(receipt_types("def _a(d):\n    out['tool'], out['kind'] = 't', 'new-pair'\n"), ({"new-pair"}, []))
        self.assertEqual(receipt_types("def _a(d):\n    out['tool'], out['kind'] = names(d)\n"), (set(), ["_a: names(d)"]))
        self.assertEqual(receipt_types("def _a(d):\n    out['tool'] = 't'\n    if row['kind'] == 'C':\n        pass\n"), (set(), []))
        hidden = "def _a(d):\n    return {'tool': 't', 'kind': d['x'], 'attribution': []}\n"
        self.assertEqual(receipt_types(hidden), (set(), ["_a: d['x']"]))


class Page(unittest.TestCase):
    def setUp(self):
        self.page = apppage.render(theme.get("synthwave"))

    def test_the_page_has_a_control_for_each_kind_of_field(self):
        kinds = {f["kind"] for g in app_tools.catalog(build_parser()) for c in g["commands"] for f in c["fields"]}
        self.assertEqual(kinds, {"flag", "choice", "number", "file", "text"})
        self.assertIn('id="tools"', self.page)
        self.assertIn('id="screens"', self.page)

    def test_a_dedicated_screen_names_real_commands_and_options(self):
        parser = build_parser()
        have = {c["command"]: {f["name"] for f in c["fields"]} for g in app_tools.catalog(parser) for c in g["commands"]}
        actions = {command: app_tools.options(sub) for command, sub in cli(parser)}
        screens = [s for m in app_screens.MODULES for s in m.SCREENS] + app_screens.SCREENS
        self.assertEqual(len({s["id"] for s in screens}), len(screens))
        for screen in screens:
            for card in screen["cards"]:
                with self.subTest(screen=screen["id"], card=card["title"]):
                    if card["command"] in have:
                        self.assertLessEqual({*card["fields"], *card.get("values", {})}, have[card["command"]])
                        for name, value in card.get("values", {}).items():
                            action = actions[card["command"]][name]
                            if isinstance(action, argparse._StoreTrueAction):
                                self.assertIs(type(value), bool)
                                continue
                            for item in value if isinstance(value, list) else [value]:
                                self.assertTrue(takes(action, str(item)), (name, item))
                                if action.choices is not None:
                                    self.assertIn((action.type or str)(str(item)), action.choices)
                    else:
                        self.assertIn(card["command"], app_tools.COMING)

    def test_no_text_gets_into_a_handler(self):
        """A file name in `onclick="..."` is code: a capture named x')(alert(1))(' once ran it. Only row numbers may go there."""
        put_in = {name for handler in re.findall(r'\bon\w+="([^"]*)"', self.page) for name in re.findall(r"\$\{([^}]*)\}", handler)}
        self.assertLessEqual(put_in, {"i", "j", "xi"})

    def test_a_field_says_which_other_option_can_replace_it(self):
        fields = {f["name"]: f for g in app_tools.catalog(build_parser()) for c in g["commands"] if c["command"] == "roofline" for f in c["fields"]}
        self.assertEqual((fields["--gpu"]["or"], fields["--list"]["or"], fields["--model"]["or"]), (["--list"], ["--gpu"], []))

    @unittest.skipUnless(shutil.which("node"), "node checks the script of the page")
    def test_the_script_of_the_page_parses(self):
        script = re.search(r"<script>(.*)</script>", self.page, re.S)[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.js"
            path.write_text(script)
            self.assertEqual(subprocess.run(["node", "--check", str(path)], capture_output=True, text=True).stderr, "")


# The script of the page, with an empty page around it. It prints what resultView makes of each JSON value on stdin.
RENDER = """
const el=new Proxy(function(){},{get:(t,k)=>k===Symbol.toPrimitive?()=>'':k==='value'?'':el,set:()=>true,apply:()=>el});
Object.assign(globalThis,{document:{querySelector:()=>el,addEventListener(){}},location:{hash:'',pathname:'/'},sessionStorage:{},
  history:{replaceState(){}},matchMedia:()=>({matches:true}),fetch:()=>new Promise(()=>{}),setInterval:()=>0});
const fs=require('fs'),job=JSON.parse(fs.readFileSync(0,'utf8'));
(0,eval)(job.script+';globalThis.pages=job=>job.map(resultView)');
fs.writeSync(1,JSON.stringify(pages(job.reports)));process.exit(0)
"""


def rendered(reports):
    """The HTML that the page shows for each report."""
    script = re.search(r"<script>(.*)</script>", apppage.render(theme.get("synthwave")), re.S)[1]
    with tempfile.TemporaryFile("w+") as out:
        done = subprocess.run(["node", "-e", RENDER], input=json.dumps({"script": script, "reports": reports}), stdout=out,
                              stderr=subprocess.PIPE, text=True, timeout=60)
        if done.returncode:
            raise AssertionError(done.stderr)
        out.seek(0)
        return json.load(out)


def texts(value):
    """Every text in a report, but not the names of its fields."""
    if isinstance(value, str):
        return {value} - {""}
    return set().union(*map(texts, value.values() if isinstance(value, dict) else value)) if isinstance(value, (dict, list)) else set()


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class Views(unittest.TestCase):
    def missing(self, report, page):
        shown = html.unescape(page)
        # a record names its tool in each row, and the report lists the tools once. `counter` is the id behind the label
        rows = [{k: v for k, v in row.items() if not k.startswith("tool") and k != "counter"} if isinstance(row, dict) else row
                for key in ("attribution", "headroom", "compile", "flags", "deltas", "new", "removed") for row in report.get(key, [])]
        return sorted(t for t in texts(rows) if t.split("/")[-1] not in shown and t not in shown)

    def test_every_text_of_every_receipt_is_on_the_page(self):
        reports = {p.name: xray.ingest([p]) for p in receipt_files()}
        reports = {name: r for name, r in reports.items() if r["attribution"] or r["compile"] or r["headroom"]}
        self.assertGreater(len(reports), 20)
        for (name, report), page in zip(reports.items(), rendered(list(reports.values()))):
            with self.subTest(receipt=name):
                self.assertEqual(self.missing(report, page), [])

    def test_model_roofline_view_names_calibration_and_keeps_zero_distinct_from_unknown(self):
        stats = {"schema": "coreglass/model-stats/v1", "file": "model.gguf", "weight_bytes": 1000,
                 "per_token_bytes": 1000, "per_token_params": 100}
        profile = roofline.load_profile("m1-ultra")
        known = roofline.model_bounds(profile, {**stats, "kv_bytes_per_token": 0}, context=1)
        unknown = roofline.model_bounds(profile, stats, context=1)
        known_page, unknown_page = rendered([known, unknown])
        self.assertIn("fp16 calibration", known_page)
        self.assertIn("<b>0 KB</b><span>KV cache that a token adds</span>", known_page)
        self.assertIn("<b>not captured</b><span>KV cache that a token adds</span>", unknown_page)

    def test_a_shader_diff_shows_the_counters_and_which_got_worse(self):
        line = "{} shader: {} instrs, 410 alu, {} gprs, 0 scratch, 1024 threads, 0 loops, 0:0 spills:fills\n"
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("a", line.format("CS", 630, 49) + line.format("VS", 11, 12)), ("b", line.format("CS", 600, 71) + line.format("FS", 21, 22))):
                (Path(tmp) / name).write_text(text)
            diff = xray.diff(*(xray.ingest([Path(tmp) / name]) for name in "ab"))
        (page,) = rendered([diff])
        cells = re.findall(r"<td[^>]*>(.*?)</td>", page)
        at = cells.index("Registers")
        self.assertEqual(cells[at - 1:at + 4], ["CS", "Registers", "49", "71", "+22 registers"])
        self.assertIn(">worse<", cells[at + 5])
        for label, value in (("FS shader (21 instrs)", "22"), ("VS shader (11 instrs)", "12")):  # new, removed
            self.assertEqual(cells[cells.index(label) + 1], value)

    def test_a_diff_shows_the_counter_gate_points_and_kernels_without_a_counterpart(self):
        def row(change, **more):
            return {"kernel": "k", "label": "Occupancy", "unit": "%", "before": 80, "after": 60, "delta": -20, "delta_pct": -25.0, "change": change, **more}

        counters = {"compared": 1, "unchanged": 0, "worse": 1, "better": 0, "moved": 1, "in_order": 0, "only_before": 2, "only_after": 3,
                    "no_shared_counters": 1, "rows": [row("worse")]}
        diff = {"schema": "coreglass/xray-diff/v1", "deltas": [], "new": [], "removed": [], "kernel_counters": counters}
        why = "'k' occupancy 80% -> 60%"
        tripped, clear = rendered([{**diff, "counter_gate": {"threshold": 5, "tripped": True, "why": why}},
                                   {**diff, "counter_gate": {"threshold": 50, "tripped": False, "why": None}}])
        self.assertIn("COUNTER GATE TRIPPED — " + html.escape(why, quote=False), tripped)
        self.assertIn("counter gate clear at 50%", clear)
        self.assertNotIn("TRIPPED", clear)
        for text in ("<td class=\"\">80%</td>", "<td class=\"\">-20 points</td>", "no counterpart: 2 only before, 3 only after",
                     "not compared: 1 matched kernel(s) with no shared numeric counters"):
            self.assertIn(text, tripped)

    def test_a_report_of_any_other_command_is_shown_and_escaped(self):
        report = {"schema": "coreglass/new/v1", "ok": False, "rows": [{"name": "<b>x</b>", "deep": {"a": [1]}}], "nothing": None, "list": [1, 2]}
        (page,) = rendered([report])
        self.assertNotIn("<b>x</b>", page)
        for text in ("&lt;b&gt;x&lt;/b&gt;", "coreglass/new/v1", "false", "{&quot;a&quot;:[1]}", "nothing"):
            self.assertIn(text, page)


class served:
    """The app on a free port, with its data in a temporary folder."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        data = Path(self.tmp.name) / "data"
        self.patches = [mock.patch.object(appmod, "DATA", data), mock.patch.object(appmod, "PREFS", data / "app.json")]
        for p in self.patches:
            p.start()
        self.app = appmod.App()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), appmod.handler(self.app))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self.app, self.server.server_address[1]

    def __exit__(self, *_):
        self.app.tools.stop_all()
        self.server.shutdown()
        self.server.server_close()
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()


def call(port, path, body=None, headers=None):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), headers or {})
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


class Runner(unittest.TestCase):
    def finish(self, app, job):
        end = time.monotonic() + 120  # on a busy machine a command that takes a second has needed more than 30
        while time.monotonic() < end:
            found = app.tools.status(job)
            if not found["running"]:
                return found
            time.sleep(0.05)
        self.fail("the command did not end")

    def test_a_form_runs_the_command_and_gives_its_json(self):
        with served() as (app, port):
            key = {"X-Coreglass-Key": app.key}
            code, job = call(port, "/api/tools/run", {"command": "tco", "values": {"--tok-s": "50", "--device": "apple_m2_max", "--json": True}}, key)
            self.assertEqual((code, job["line"]), (200, "coreglass tco --tok-s=50 --device=apple_m2_max --json"))
            done = self.finish(app, job["id"])
            self.assertEqual((done["code"], done["errors"]), (0, ""))
            self.assertEqual(call(port, f"/api/tools/job?id={job['id']}", headers=key)[1]["json"], done["json"])

    def test_a_diff_of_two_shader_logs_runs_with_the_json_box_ticked(self):
        """The form asks for JSON by default, but --diff refuses --json, because it prints JSON anyway."""
        line = "CS shader: {} instrs, {} alu, {} gprs, 0 scratch, 1024 threads, 0 loops, 0:0 spills:fills\n"
        with served() as (app, port):
            for name, numbers in (("a.log", (630, 410, 49)), ("b.log", (600, 400, 71))):
                (appmod.DATA / "xray" / name).write_text(line.format(*numbers))
            files = [str(appmod.DATA / "xray" / name) for name in ("a.log", "b.log")]
            _, job = call(port, "/api/tools/run", {"command": "xray", "values": {"--diff": files, "--json": True}}, {"X-Coreglass-Key": app.key})
            done = self.finish(app, job["id"])
            self.assertEqual((done["code"], done["errors"]), (0, ""))
            self.assertEqual([(r["counter"], r["before"], r["after"]) for r in done["json"]["kernel_counters"]["rows"]][0], ("registers", 49, 71))

    def test_a_wrong_value_shows_the_message_of_the_command(self):
        with served() as (app, port):
            code, job = call(port, "/api/tools/run", {"command": "tco", "values": {"--tok-s": "fast", "--device": "apple_m2_max"}},
                             {"X-Coreglass-Key": app.key})
            done = self.finish(app, job["id"])
            self.assertEqual((code, done["code"]), (200, 2))
            self.assertIn("invalid float value: 'fast'", done["errors"])

    def test_only_the_window_of_the_app_can_run_commands(self):
        form = {"command": "hawkeye list", "values": {}}
        with served() as (app, port):
            for headers in ({}, {"X-Coreglass-Key": "guess"}, {"X-Coreglass-Key": app.key, "Origin": "http://evil.example"}):
                with self.subTest(headers=headers):
                    request = urllib.request.Request(f"http://127.0.0.1:{port}/api/tools/run", json.dumps(form).encode(), headers)
                    with self.assertRaises(urllib.error.HTTPError) as e:
                        urllib.request.urlopen(request, timeout=10)
                    self.assertEqual(e.exception.code, 403)
            self.assertEqual(app.tools.jobs, {})
            self.assertEqual((appmod.DATA / "app.key").stat().st_mode & 0o777, 0o600)
            self.assertNotIn(app.key, urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10).read().decode())
            self.assertEqual(call(port, "/api/tools/job?id=1")[0], 403)

    def test_a_bad_request_is_an_error_message(self):
        with served() as (app, port):
            key = {"X-Coreglass-Key": app.key}
            for form, text in (({"command": "rm"}, "no such command: rm"), ({"command": "tco", "values": {"--x": "1"}}, "tco has no option --x"),
                               ({}, "missing value"), ([], "expected a JSON object"),
                               ({"command": "xray", "values": {"--diff": ["--out", "b"]}}, "cannot start with '-'")):
                with self.subTest(form=form):
                    code, answer = call(port, "/api/tools/run", form, key)
                    self.assertEqual(code, 400)
                    self.assertIn(text, answer["error"])

    def test_a_running_command_can_be_stopped(self):
        with served() as (app, port):
            key = {"X-Coreglass-Key": app.key}
            _, job = call(port, "/api/tools/run", {"command": "abab", "values": {"--a": "sleep 61.73", "--b": "sleep 61.73", "--load": ["x"]}}, key)
            # On a busy machine Python takes seconds to start. A command that refuses its options ends, and that ends the wait.
            self.wait(lambda: "sleep 61.73" in self.processes() or not app.tools.status(job["id"])["running"], 60)
            self.assertTrue(app.tools.status(job["id"])["running"], app.tools.status(job["id"]))
            self.assertIn("sleep 61.73", self.processes())
            code, stopped = call(port, f"/api/tools/stop?id={job['id']}", {}, key)
            self.assertEqual((code, stopped["running"]), (200, False))
            self.assertNotEqual(stopped["code"], 0)
            self.wait(lambda: "sleep 61.73" not in self.processes(), 10)
            self.assertNotIn("sleep 61.73", self.processes(), "the benchmark that the command started still runs")

    @staticmethod
    def wait(done, seconds):
        """Return when `done()` holds, or after `seconds`. The test then states what it expects."""
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            time.sleep(0.1)

    @staticmethod
    def processes():
        """The command lines of the machine, without abab itself, which names the benchmark in its options."""
        rows = subprocess.run(["ps", "-A", "-ww", "-o", "command="], capture_output=True, text=True).stdout.splitlines()
        return "\n".join(row for row in rows if "abab" not in row)


if __name__ == "__main__":
    unittest.main()
