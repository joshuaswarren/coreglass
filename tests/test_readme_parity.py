"""README.md may only show coreglass commands and options that exist.

Every `coreglass <command>` mention in the README must name a real subcommand
of build_parser(), and inside a ```sh example fence every `--option` used on a
line must be an option (or alias) of that command tree — the README cannot
drift from the CLI the way docs/CLI.md cannot.
"""
import argparse
import importlib
import pkgutil
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coreglass.__main__ import build_parser

README = ROOT / "README.md"


def option_names(parser):
    names = set()
    subparsers = None
    for action in parser._actions:
        if action.option_strings:
            names.update(o for o in action.option_strings if o != "--help")
        if isinstance(action, argparse._SubParsersAction):
            subparsers = action
    if subparsers:
        for child in subparsers.choices.values():
            names |= option_names(child)
    return names


def catalog():
    parser = build_parser()
    action = parser._subparsers._group_actions[0]
    return {name: option_names(child) for name, child in action.choices.items()}


def fenced_sh_lines():
    lines = []
    fence = False
    for line in README.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fence = line.startswith("```sh")
            continue
        if fence:
            lines.append(line)
    return lines


def screen_titles():
    import coreglass as pkg
    titles = set()
    for m in pkgutil.iter_modules(pkg.__path__):
        if m.name.startswith("app_"):
            mod = importlib.import_module(f"coreglass.{m.name}")
            for s in getattr(mod, "SCREENS", []):
                titles.add(s["title"])
    return titles


class ReadmeParityTest(unittest.TestCase):
    def setUp(self):
        self.options = catalog()

    def test_every_named_screen_exists(self):
        names = set(re.findall(r"\*\*([A-Z][^*]{3,40})\*\* screen", README.read_text(encoding="utf-8")))
        titles = screen_titles()
        for name in names:
            assert name in titles, f"README names the **{name}** screen, which no app module's SCREENS list defines"

    def test_every_named_command_exists(self):
        text = README.read_text(encoding="utf-8")
        spans = re.findall(r"`coreglass[ \t]+([a-z][a-z0-9-]*)`", text)
        for line in fenced_sh_lines():
            spans += re.findall(r"\bcoreglass[ \t]+([a-z][a-z0-9-]*)", line)
        for name in spans:
            assert name in self.options, f"README names `coreglass {name}`, which is not a CLI command"

    def test_fenced_examples_use_real_options(self):
        for line in fenced_sh_lines():
            match = re.search(r"\bcoreglass\s+([a-z][a-z0-9-]*)", line)
            if not match or match.group(1) not in self.options:
                continue
            command, allowed = match.group(1), self.options[match.group(1)]
            # options inside quoted strings belong to a sub-command, not to coreglass
            used = set(re.findall(r"(--[\w-]+)", re.sub(r"'[^']*'|\"[^\"]*\"", "", line)))
            unknown = sorted(used - allowed)
            assert not unknown, f"README example `coreglass {command}` uses unknown option(s) {unknown}"


if __name__ == "__main__":
    unittest.main()
