"""docs/CLI.md is generated from build_parser(); the page and the parser may not drift.

A new option without a generated row, a removed option still listed here, or an edit to the
page that tools/gen-cli-docs.py would not produce all fail. Regenerate with:

    python3 tools/gen-cli-docs.py
"""
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coreglass import app_tools
from coreglass.__main__ import build_parser

PAGE = ROOT / "docs" / "CLI.md"


def catalog_options():
    options = set()
    commands = []
    for group in app_tools.catalog(build_parser()):
        for command in group["commands"]:
            commands.append(command["command"])
            for field in command["fields"]:
                if field["name"].startswith("--") and field["name"] != "--help":
                    options.add((command["command"], field["name"]))
    return commands, options


class CliDocsTest(unittest.TestCase):
    def test_every_command_has_a_section(self):
        commands, _ = catalog_options()
        page = PAGE.read_text(encoding="utf-8")
        for name in commands:
            assert f"### `{name}`" in page, f"docs/CLI.md has no section for `{name}`"

    def test_every_option_is_listed_under_its_command(self):
        _, options = catalog_options()
        page = PAGE.read_text(encoding="utf-8")
        sections = {}
        head = None
        for line in page.splitlines():
            if line.startswith("### `"):
                head = line
            elif head and re.match(r"^\| `", line):
                sections.setdefault(head, []).append(line)
        for command, option in options:
            rows = sections.get(f"### `{command}`", [])
            assert any(f"| `{option}` |" in row for row in rows), f"`{option}` of `{command}` is missing from docs/CLI.md"

    def test_the_page_is_exactly_what_the_generator_produces(self):
        before = PAGE.read_text(encoding="utf-8")
        subprocess.run([sys.executable, str(ROOT / "tools" / "gen-cli-docs.py")], check=True, cwd=ROOT)
        assert PAGE.read_text(encoding="utf-8") == before, "docs/CLI.md drifts from tools/gen-cli-docs.py — regenerate it"
