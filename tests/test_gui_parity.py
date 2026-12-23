"""Everything that the command line can do must be in the app: each command, each option and each receipt type.

A failure here means that something new is missing in the app. The message says what to add. There is no list of
exceptions, and there must be none.
"""
import argparse
import ast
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
from coreglass import app_screens, app_tools, apppage, metal_counters, theme, xray
from coreglass.__main__ import build_parser

PACKAGE = Path(appmod.__file__).parent
FIXTURES = Path(__file__).parent / "fixtures" / "xray"
SAMPLES = ("-a=b c", "some file.json", "3", "5m", "A=1", "1,2")  # a user types in the first that the type of an option takes


def missing_commands(parser):
    """Commands of the CLI without a place in the menu."""
    placed = [name for names in app_tools.GROUPS.values() for name in names]
    return sorted(name for name, _ in app_tools.leaves(parser) if placed.count(name) != 1)


def missing_options(parser):
    """`command option` of the CLI for which a value typed into the form does not reach the command."""
    lost = []
    shown = {c["command"]: {f["name"]: f for f in c["fields"]} for g in app_tools.catalog(parser) for c in g["commands"]}
    for command, sub in app_tools.leaves(parser):
        always = [a for a in sub._actions if not a.option_strings or a.required]
        for name, action in app_tools.options(sub).items():
            one_of = [g._group_actions for g in sub._mutually_exclusive_groups if g.required and action not in g._group_actions]
            needed = [*always, *(group[0] for group in one_of)]
            form = shown.get(command, {}).get(name)
            if form is None:
                lost.append(f"{command} {name}")
                continue
            values = {n: sample(shown[command][n], a) for a in needed for n in [app_tools.name_of(a)]}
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

    def test_every_receipt_type_has_a_name_in_the_app(self):
        types, unread = receipt_types(Path(xray.__file__).read_text())
        self.assertGreater(len(types), 60)
        self.assertEqual(sorted(types - app_tools.RECEIPTS.keys()), [], "Add these receipt types to RECEIPTS in coreglass/app_tools.py")
        self.assertEqual(unread, [], "Write the kind of these records as a plain string, so that this test can see it")

    def test_nothing_in_the_app_is_a_leftover(self):
        """An entry for something that is gone, or a misspelled one. COMING holds the entries of open pull requests."""
        commands = {name for name, _ in app_tools.leaves(build_parser())}
        placed = {name for names in app_tools.GROUPS.values() for name in names}
        types, _ = receipt_types(Path(xray.__file__).read_text())
        self.assertEqual(sorted(((placed - commands) | (app_tools.RECEIPTS.keys() - types)) - app_tools.COMING), [])

    def test_every_fixture_receipt_opens_in_the_app(self):
        with served() as (app, port):
            opened = 0
            for path in sorted(p for p in FIXTURES.iterdir() if p.is_file()):
                record = xray.parse(str(path))
                if record is None:
                    continue
                (appmod.DATA / "xray" / path.name).write_bytes(path.read_bytes())
                code, report = call(port, f"/api/xray/report?name={path.name}")
                with self.subTest(receipt=path.name):
                    self.assertEqual((code, report["skipped"]), (200, []))
                    self.assertIn(record["kind"], app_tools.RECEIPTS)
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

    def test_a_new_receipt_type_is_reported(self):
        new = "def _a(d):\n    return {'tool': 't', 'kind': 'brand-new', 'attribution': []}\n"
        self.assertEqual(receipt_types(new), ({"brand-new"}, []))
        self.assertEqual(receipt_types("def _a(d):\n    return _spans_record('t', 'new-spans', 's', [])\n"), ({"new-spans"}, []))
        self.assertEqual(receipt_types("def _a(d):\n    out.update(tool='t', kind='new-update')\n"), ({"new-update"}, []))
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
        have = {c["command"]: {f["name"] for f in c["fields"]} for g in app_tools.catalog(build_parser()) for c in g["commands"]}
        screens = [s for m in app_screens.MODULES for s in m.SCREENS] + app_screens.SCREENS
        self.assertEqual(len({s["id"] for s in screens}), len(screens))
        for screen in screens:
            for card in screen["cards"]:
                with self.subTest(screen=screen["id"], card=card["title"]):
                    if card["command"] in have:
                        self.assertLessEqual({*card["fields"], *card.get("values", {})}, have[card["command"]])
                    else:
                        self.assertIn(card["command"], app_tools.COMING)

    @unittest.skipUnless(shutil.which("node"), "node checks the script of the page")
    def test_the_script_of_the_page_parses(self):
        script = re.search(r"<script>(.*)</script>", self.page, re.S)[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.js"
            path.write_text(script)
            self.assertEqual(subprocess.run(["node", "--check", str(path)], capture_output=True, text=True).stderr, "")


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
        for _ in range(600):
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
            _, job = call(port, "/api/tools/run", {"command": "abab", "values": {"--a": "sleep 60", "--b": "sleep 60", "--load": ["x"]}}, key)
            time.sleep(2)  # a command that refuses its options has ended by now
            self.assertTrue(app.tools.status(job["id"])["running"], app.tools.status(job["id"]))
            code, stopped = call(port, f"/api/tools/stop?id={job['id']}", {}, key)
            self.assertEqual((code, stopped["running"]), (200, False))
            self.assertNotEqual(stopped["code"], 0)


if __name__ == "__main__":
    unittest.main()
