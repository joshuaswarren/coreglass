"""GUI help tooltips may not drift from the CLI they mirror (#17041 parity).

The command menu's tooltips are the CLI's own help strings, served through
app_tools.catalog(build_parser()); that stays pinned so a hand-written menu
cannot replace it. The hand-written tooltips across the page carry their own
rule: they cite only commands that exist, and they read as plain sentences."""

import re
import unittest
from pathlib import Path

from coreglass.__main__ import build_parser
from coreglass.app_tools import _help_texts, catalog

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "coreglass" / "apppage.py").read_text(encoding="utf-8")


def static_tooltips():
    """The hand-written `title=` texts; `${...}` slots are the menu's dynamic help."""
    for tip in re.findall(r'title="([^"]+)"', PAGE):
        if "$" not in tip:
            yield tip


class GuiTooltipParityTest(unittest.TestCase):
    def test_every_cited_command_exists(self):
        choices = set()
        for action in build_parser()._actions:
            choices.update(getattr(action, "choices", {}) or {})
        cited = set()
        for tip in static_tooltips():
            cited.update(re.findall(r"coreglass (\w+)", tip))
        assert cited, "the page stopped citing CLI commands in its tooltips"
        phantom = sorted(cited - choices)
        assert not phantom, f"tooltips cite commands the CLI does not have: {phantom}"

    def test_static_tooltips_are_plain_sentences(self):
        for tip in static_tooltips():
            assert re.match(r"^[a-z]", tip), f"tooltip does not read as a sentence: {tip!r}"
            assert " " in tip, f"tooltip is a bare word: {tip!r}"

    def test_the_menu_serves_the_cli_help_verbatim(self):
        """A command's tooltip in the app is exactly its help line in the CLI."""
        menu = catalog(build_parser())
        served = {
            row["command"]: row["help"]
            for group in menu
            for row in group["commands"]
        }
        assert served, "the app menu came back empty"
        for command, help_text in served.items():
            assert help_text, f"`{command}` is served without help text"
        # two named commands, straight from the parser, must match word for word
        for command in ("build", "export"):
            assert command in served, f"`{command}` left the app menu"
            self.assertEqual(served[command], _help_texts(build_parser())[command])


if __name__ == "__main__":
    unittest.main()
