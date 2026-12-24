"""What is typed into a form is what the command gets, for texts that a shell or argparse could change on the way.

tests/test_gui_parity.py types one sample into each option. This types many into each option that takes free text: with
spaces, quotes, a leading dash, `=`, shell characters and letters outside ASCII. The CLI is read from argparse, so a new
command or option is covered without a change here. It needs no Node and starts no command.
"""

import argparse
import contextlib
import io
import unittest
from pathlib import Path
from unittest import mock

import test_gui_parity as gui
from coreglass import app_screens, app_tools
from coreglass.__main__ import build_parser

# A shell would split, expand or drop most of these, and argparse reads a leading dash as an option.
TEXTS = ("plain", "two words", "-dash", "--two-dashes", "name=value", "=starts with equals", "it's \"quoted\"", "naïve café 日本",
         "a,b;c|d", "a~b", "$HOME `pwd` $(id)", "*.json ?", "@response-file", "tab\tinside", "#hash %25 &and",
         "back\\slash", "0", "-")
# `--` alone is left out: argparse of Python 3.11 drops it from any value, also in a shell, and that of 3.14 keeps it.
# So is a leading `~`: the form puts the home folder there, as a shell does. tests/test_gui_state.py has that.


def free_text(action):
    """An option whose value is any text: no flag, no list of choices, and no type that reads a number."""
    return (not isinstance(action, argparse._StoreTrueAction) and not action.choices
            and action.type in (None, str, Path) and not isinstance(action, argparse._HelpAction))


def typed(form, text):
    """`text` as the form holds it: a list for an option of several values, with a second value to tell them apart."""
    if not form["many"]:
        return text
    return [text] * form["count"] if form["count"] else [text, "second " + text]


def changed_on_the_way(parser, texts=TEXTS):
    """`command option: text` for which the command does not get the text that was typed, and the count of all tried.

    The values of a list option come after its name (`--diff A B`), where argparse of Python 3.11 reads a leading dash
    as the next option. The form refuses such a text with the name of the option. That is said to the user and changes
    nothing, so it is not in the list."""
    shown = {c["command"]: {f["name"]: f for f in c["fields"]} for g in app_tools.catalog(parser) for c in g["commands"]}
    lost, tried = [], 0
    for command, sub in gui.cli(parser):
        fields = shown.get(command, {})
        names = {a: app_tools.name_of(a) for a in sub._actions if not isinstance(a, argparse._HelpAction)}
        always = [a for a in names if not a.option_strings and a.nargs not in ("?", "*") or a.required]
        for action in (a for a in names if free_text(a)):
            name, form = names[action], fields.get(names[action])
            if form is None:
                lost.append(f"{command} {name}: no control")
                continue
            one_of = [g._group_actions[0] for g in sub._mutually_exclusive_groups if g.required and action not in g._group_actions]
            others = {names[a]: gui.sample(fields[names[a]], a) for a in (*always, *one_of) if a is not action}
            for text in texts:
                tried += 1
                value = typed(form, text)
                after_its_name = action.option_strings and form["many"] and not isinstance(action, argparse._AppendAction)
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        args = parser.parse_args(app_tools.argv(parser, command, {**others, name: value}))
                except ValueError as refused:
                    if not (after_its_name and text.startswith("-") and name in str(refused)):
                        lost.append(f"{command} {name}: {text!r} is refused: {refused}")
                    continue
                except SystemExit:
                    lost.append(f"{command} {name}: {text!r} is no value for the command")
                    continue
                if not gui.same(getattr(args, action.dest), value, action):
                    lost.append(f"{command} {name}: {text!r} arrives as {getattr(args, action.dest)!r}")
    return lost, tried


class Values(unittest.TestCase):
    def test_a_text_reaches_its_option_as_it_was_typed(self):
        lost, tried = changed_on_the_way(build_parser())
        self.assertGreater(tried, 2000, "the commands have more options of free text than this")
        self.assertEqual(lost, [], "app_tools.argv changes or loses these values")

    def test_a_leading_dash_is_refused_by_name_or_arrives(self):
        """The one refusal of the form names its option. Nothing else is done with a dash: no other value is sent."""
        parser = build_parser()
        with self.assertRaisesRegex(ValueError, "--diff: a value cannot start with '-': -a"):
            app_tools.argv(parser, "xray", {"--diff": ["-a", "b"]})
        # where the value is joined to its option, or comes after `--`, a dash is a letter like any other
        args = parser.parse_args(app_tools.argv(parser, "xray", {"paths": ["-a", "--b"], "--device": ["-c"], "--out": "-d"}))
        self.assertEqual((args.paths, args.device, args.out), (["-a", "--b"], ["-c"], "-d"))

    def test_what_the_form_leaves_empty_is_not_given_to_the_command(self):
        parser = build_parser()
        for empty in (None, "", [], False):
            with self.subTest(empty=empty):
                self.assertEqual(app_tools.argv(parser, "xray", {"paths": ["r.json"], "--out": empty, "--device": empty, "--json": empty}),
                                 ["xray", "--", "r.json"])
        # a zero is a value, and so is the text of one
        self.assertEqual(app_tools.argv(parser, "export", {"--view": "diff", "--out": "x.svg", "--gate": 0, "--counter-gate": "0"}),
                         ["export", "--view=diff", "--gate=0", "--counter-gate=0", "--out=x.svg"])

    def test_values_come_in_the_order_of_the_command_not_of_the_form(self):
        parser = build_parser()
        values = {"candidate": "c.json", "--json": True, "baseline": "b.json", "--fail-on-regression": "5"}
        args = parser.parse_args(app_tools.argv(parser, "tco-diff", values))
        self.assertEqual((args.baseline, args.candidate, args.fail_on_regression, args.json), ("b.json", "c.json", 5.0, True))


class Screens(unittest.TestCase):
    """The cards of the dedicated screens name options of the CLI. A name that no option has would put nothing first."""

    def cards(self):
        commands = dict(gui.cli(build_parser()))
        defined = [s for module in app_screens.MODULES for s in module.SCREENS] + app_screens.SCREENS
        return [(s["id"], card, commands.get(card["command"])) for s in defined for card in s["cards"]]

    def test_every_field_of_a_card_is_an_option_of_its_command(self):
        cards = self.cards()
        self.assertGreater(len(cards), 10)
        for screen, card, sub in cards:
            with self.subTest(screen=screen, card=card["title"]):
                self.assertIsNotNone(sub, f"no command {card['command']}")
                have = set(app_tools.options(sub))
                self.assertEqual([f for f in card["fields"] if f not in have], [])
                self.assertEqual(len(set(card["fields"])), len(card["fields"]), "an option is on the card twice")


class TheTestItself(unittest.TestCase):
    """The check must fail when the form changes a value."""

    def test_a_form_that_splits_a_text_at_its_spaces_is_reported(self):
        real = app_tools.argv

        def split(parser, command, values):
            return [part for word in real(parser, command, values) for part in (word.split(" ") if "=" in word else [word])]

        with mock.patch.object(app_tools, "argv", split):
            lost, _ = changed_on_the_way(build_parser(), ("two words",))
        self.assertIn("build --out: 'two words' arrives as 'two'", lost)

    def test_a_form_that_gives_a_value_after_its_option_is_reported(self):
        real = app_tools.argv

        def apart(parser, command, values):
            return [part for word in real(parser, command, values) for part in (word.split("=", 1) if word.startswith("--") else [word])]

        with mock.patch.object(app_tools, "argv", apart):
            lost, _ = changed_on_the_way(build_parser(), ("-dash",))
        self.assertTrue(any(row.startswith("build --out: '-dash'") for row in lost), lost[:5])

    def test_a_form_that_trims_a_dash_is_reported(self):
        real = app_tools.argv
        with mock.patch.object(app_tools, "argv", lambda p, c, v: [w.replace("=-", "=") for w in real(p, c, v)]):
            lost, _ = changed_on_the_way(build_parser(), ("-dash",))
        self.assertIn("build --out: '-dash' arrives as 'dash'", lost)


if __name__ == "__main__":
    unittest.main()
