"""What a form shows, and what it does with the text that a shell would change first.

For every option of every command: the form says what `--help` says of it, the search box finds it, and a run that is
opened again has what was typed. The expected side comes from argparse, not from the app.
"""

import argparse
import json
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

import test_app_dead_ends as dead_ends
import test_gui_forms as forms
import test_gui_parity as gui
from coreglass import app_tools
from coreglass.__main__ import build_parser


def blank_control(value):
    """True when a control of any arity holds nothing."""
    return value in (False, "", []) or isinstance(value, list) and all(part in ("", False) for part in value)


class Rows(HTMLParser):
    """The rows of the forms in a page: {option: its mark, help text, hint, choices and what is filled in}."""

    def __init__(self, page):
        super().__init__()
        self.rows, self.row, self.at, self.stdin = {}, None, None, ""
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        has = dict(attrs)
        if tag == "label":
            self.row = {"b": "", "small": "", "aliases": "", "choices": "", "option": [], "textarea": "", "hint": None, "filled": []}
        if tag == "option" and (self.row is None or self.row.get("tag") != "select"):
            return  # A datalist suggests values for an editable input; it does not restrict choices.
        if tag in ("b", "small", "option", "textarea") and self.row is not None:
            self.at = has.get("class", tag) if tag == "small" else tag
        if tag == "textarea":
            self.first_textarea_data = True
        if tag == "option" and self.row is not None and self.row["option"] is not None:
            self.row["option"].append(["", "selected" in has, has.get("value")])
        if "data-f" in has:
            self.rows[has["data-f"]] = self.row
            self.row.update(tag=tag, many="multiple" in has, flag=has.get("type") == "checkbox")
            self.row["hint"] = " ".join(filter(None, [self.row["hint"], has.get("placeholder")]))
            if tag == "input":
                self.row["filled"].append("checked" in has if self.row["flag"] else has.get("value"))
        self.typing = "stdin" if has.get("class") == "stdin" else None

    def handle_endtag(self, tag):
        self.at = None if tag == self.at or tag == "small" and self.at in ("aliases", "choices") else self.at

    def handle_data(self, data):
        if self.at == "textarea" and self.first_textarea_data:
            # Unlike HTMLParser, browsers discard one LF directly after <textarea>.
            data = data.removeprefix("\n")
            self.first_textarea_data = False
        if self.typing == "stdin" and self.at == "textarea":
            self.stdin += data
        elif self.at == "option":
            self.row["option"][-1][0] += data
        elif self.at:
            self.row[self.at] += data

    def value(self, name):
        """What the control of an option holds: True, one text or several."""
        row = self.rows[name]
        if row["tag"] == "select":
            picked = [text for text, selected, _ in row["option"] if selected]
            return picked if row["many"] else picked[0] if picked else ""
        if row["tag"] == "textarea":
            return row["textarea"].split("\n") if row["textarea"] else []
        return row["filled"][0] if len(row["filled"]) == 1 else row["filled"]


def opened(options="{}"):
    """{command: the rows of its form}. `options` is JavaScript that gives the second argument of `card` for a command."""
    menu = {"groups": app_tools.catalog(build_parser()), "screens": [], "receipts": [], "files": []}
    (pages,) = dead_ends.page(f"menu={json.dumps(menu)};return Object.fromEntries(menu.groups.flatMap(g=>g.commands).map(c=>"
                              f"{{cards=[];return [c.command,card(c,({options}))]}}))")
    return {command: Rows(page) for command, page in pages.items()}


def everything_typed():
    """{command: {option: two values where it takes several, else one}}, for all options at once."""
    return {command: {name: forms.several(app_tools.field(name, action), action) for name, action in app_tools.options(parser).items()}
            for command, parser in gui.cli(build_parser())}


@forms.needs_node
class Shown(unittest.TestCase):
    def test_a_form_says_of_each_option_what_the_help_of_the_command_says(self):
        shown, wrong = opened(), []
        for command, parser in gui.cli(build_parser()):
            for action in (a for a in parser._actions if not isinstance(a, argparse._HelpAction)):
                name = app_tools.name_of(action)
                row = shown[command].rows[name]
                hint = " ".join([row["hint"] or "", *(text for text, _, value in row["option"] if value == "")])
                choices = (row["choices"].removeprefix("Choices (one per line): ").split(", ") if row["choices"]
                           else [text for text, _, value in row["option"] if value != ""])
                aliases = [spelling for spelling in action.option_strings if spelling != name]
                told = {"is needed": row["b"].endswith(" *") == (bool(action.required) and action.nargs != "*") or " * or " in row["b"],
                        "help": row["small"] == (action.help or "") % {**vars(action), "prog": "coreglass"},
                        "choices": choices == [str(c) for c in action.choices or ()],
                        "aliases": row["aliases"] == (f"Also {', '.join(aliases)}." if aliases else ""),
                        "default": action.default in (None, False, []) or callable(action.default) or f"default {action.default}" in hint}
                wrong += [f"{command} {name}: {what}" for what, right in told.items() if not right]
        self.assertEqual(wrong, [])

    def test_a_list_that_may_be_empty_is_not_marked_as_needed(self):
        """`xray --diff A B` needs no paths. Python 3.11 marks them as required in argparse, and newer versions do not."""
        for nargs, marked in (("*", False), ("+", True), (None, True)):
            action = argparse.ArgumentParser().add_argument("paths", nargs=nargs)
            action.required = True
            with self.subTest(nargs=nargs):
                self.assertIs(app_tools.field("paths", action)["required"], marked)

    def test_the_search_finds_each_command_by_its_name_and_by_each_option(self):
        menu = {"groups": app_tools.catalog(build_parser()), "screens": [], "receipts": [], "files": []}
        wanted = [(c, n) for c, p in gui.cli(build_parser()) for n in (c, *app_tools.options(p))]
        found, none = dead_ends.page(
            f"menu={json.dumps(menu)};return {json.dumps(wanted)}.filter(([c,typed])=>{{part('#toolq').value=typed;renderTools();"
            "return !part('#tools').innerHTML.includes(`data-command=\"${c}\"`)})",
            "part('#toolq').value='no such thing';renderTools();return part('#tools').innerHTML")
        self.assertEqual(found, [])
        self.assertIn("no command matches", none)


@forms.needs_node
class Reopened(unittest.TestCase):
    def test_each_option_comes_back_as_it_was_typed(self):
        typed = everything_typed()
        shown = opened(f"{{typed:true,stdin:'a <b>\\n{{}}',values:{json.dumps(typed)}[c.command]}}")
        lost = [f"{command} {name}" for command, values in typed.items() for name, value in values.items()
                if shown[command].value(name) not in (value, [value])]  # a command line has a textarea and is one value
        self.assertEqual(lost, [])
        self.assertEqual(shown["gpu-rpc"].stdin, "a <b>\n{}")

    def test_reopened_literal_textareas_keep_a_leading_newline(self):
        cmd = "\nprintf '%s\\n' ' a < b '\n"
        stdin = "\n{\"jsonrpc\":\"2.0\"}\n"
        existing = json.dumps({"typed": True, "stdin": stdin, "values": {"--run": cmd}})
        shown = opened(existing)
        self.assertEqual(shown["ane-energy"].value("--run"), cmd.split("\n"))
        self.assertEqual(shown["gpu-rpc"].stdin, stdin)

    def test_a_run_opened_from_the_list_has_what_was_typed(self):
        """The whole way: the form of a run is closed, and the list of runs opens it again."""
        with gui.served() as (app, port):
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            values = {"--tok-s": "50", "--device": "apple_m2_max", "--ref": ["gb10", "rx_9070"], "--json": False}
            code, job = gui.call(port, "/api/tools/run", {"command": "tco", "values": values}, {"X-Coreglass-Key": app.key})
            self.assertEqual(code, 200, job)
            done = gui.Runner.finish(self, app, job["id"])
            menu, runs = gui.call(port, "/api/tools")[1], app.tools.runs()
        (stage,) = dead_ends.page(f"menu={json.dumps(menu)};routes['/api/state']={{mode:'idle',palette:'p',theme:'synthwave',runs:{json.dumps(runs)}}};"
                                  f"await poll();routes['/api/tools/job']={json.dumps(done)};await click(part('#runs').innerHTML,'tco');"
                                  "return part('#stage').innerHTML")
        form = Rows(stage)
        self.assertEqual({name: form.value(name) for name in values}, values)

    def test_a_new_form_asks_for_json_and_holds_nothing_else(self):
        for command, form in opened().items():
            filled = {name: form.value(name) for name in form.rows if not blank_control(form.value(name))}
            with self.subTest(command):
                self.assertEqual(filled, {"--json": True} if "--json" in form.rows else {})


class Shell(unittest.TestCase):
    """What a shell does with the words of a command line, and what the box for JSON must not undo."""

    def argv(self, command, **values):
        with mock.patch.dict("os.environ", {"HOME": "/home/me"}):
            return app_tools.argv(build_parser(), command, values)

    def test_a_tilde_at_the_start_is_the_home_folder(self):
        self.assertEqual(self.argv("xray", paths=["~/a.json", "/b/~/c", "d~/e", "~"], **{"--out": "~/x.md"}),
                         ["xray", "--out=/home/me/x.md", "--", "/home/me/a.json", "/b/~/c", "d~/e", "/home/me"])
        self.assertEqual(self.argv("xray", **{"--diff": ["~/a", "b"]}), ["xray", "--diff", "/home/me/a", "b"])

    def test_a_command_keeps_its_tilde_for_the_shell_that_runs_it(self):
        self.assertEqual(self.argv("abab", **{"--a": "~/run a"}), ["abab", "--a=~/run a"])
        self.assertEqual(self.argv("run", host="mac", **{"--step": ["warm=~/x"]}), ["run", "--step=warm=~/x", "--", "mac"])

    def test_the_path_box_of_x_ray_knows_the_home_folder(self):
        with gui.served() as (app, port), mock.patch.dict("os.environ", {"HOME": str(app.tools.folder)}):
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            receipt = next(p for p in sorted(gui.FIXTURES.iterdir()) if p.name == "cuda-profile.json")
            (Path(app.tools.folder) / receipt.name).write_bytes(receipt.read_bytes())
            code, listed = gui.call(port, "/api/xray/ingest?path=~/" + receipt.name, {})
        self.assertEqual(code, 200, listed)
        self.assertIn(receipt.name, [f["name"] for f in listed["files"]])

    def test_xray_diff_overrides_default_json_but_terminal_preserves_explicit_json(self):
        self.assertNotIn("--json", self.argv("xray", **{"--diff": ["a", "b"], "--json": True}))
        for terminal in (False, True):
            with self.subTest(terminal=terminal):
                self.assertIn("--json", self.argv("xray", paths=["a"], **{"--json": True, "--term": terminal}))


if __name__ == "__main__":
    unittest.main()
