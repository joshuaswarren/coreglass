"""Every help string tells the truth about its parser.

The Tools form shows an option's help text verbatim, so a help that drifts from the parser lies to
the app and the shell alike. Three facts are pinned here:

- a help string renders (no broken `%(...)s` placeholder, whatever the default is),
- an option the help names (`--like-this`) is an option of the same command — the one exception is
  `mtp-audit --server-cmd`, whose help names llama-server's own flags: it audits a command line
  someone else typed, and those flags belong to that command line, not to coreglass,
- a default the help spells out matches the parser's default, close enough to read the same:
  `3` and `3.0` say the same number, `1-8` names a range of values and is not one default,
  and `%(default)s` already IS the parser's value.
"""

import argparse
import math
import re
import unittest

from coreglass.__main__ import build_parser

# Flags of the audited tool that --server-cmd names in its findings text. They are options of the
# command line it audits (llama-server), never options of coreglass.
PASSTHROUGH = {"--spec-type", "--cpu-moe", "--n-cpu-moe", "--n-cpu-ffn", "-ot"}


def commands(parser):
    """(command prefix, subparser) for the root and every subcommand."""
    out = [("", parser)]
    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction):
            for name, sub in act.choices.items():
                out.append((name, sub))
    return out


def options(sub):
    """The option actions of one parser, deepest-first groups aside."""
    return [act for act in sub._actions if not isinstance(act, argparse._SubParsersAction)]


def opt_name(act):
    return act.option_strings[0] if act.option_strings else act.dest


def stripped_of_command_qualified(help_text, command_names):
    """`--diff` mentions that name another command's option (`as `xray --diff` does`) are
    cross-references, not claims about this command: a backtick span that opens with a command
    name is about that command. Outside such a span the option must be this command's own."""
    parts = help_text.split("`")
    keep = []
    for i, part in enumerate(parts):
        first = part.strip().split()
        if i % 2 == 1 and first and first[0] in command_names:
            continue  # a span about another command, e.g. `xray --diff --counter-gate`
        keep.append(part)
    return "`".join(keep)


def numbers_may_differ(claimed, actual):
    """`3` and `3.0` read the same; a non-number claim never matches a number it does not equal."""
    try:
        return math.isclose(float(claimed), float(actual), rel_tol=0, abs_tol=0)
    except ValueError:
        return False


class HelpFacts(unittest.TestCase):
    def test_every_help_string_renders(self):
        """`%(default)s` and friends resolve for the default the parser actually carries."""
        bad = []
        for prefix, sub in commands(build_parser()):
            for act in options(sub):
                try:
                    (act.help or "") % {"default": ""}
                except (KeyError, ValueError) as err:
                    bad.append(f"{prefix} {opt_name(act)}: {err}")
        self.assertEqual(
            bad, [],
            "a help string carries a placeholder its parser cannot fill:\n" + "\n".join(bad))

    def test_an_option_the_help_names_is_an_option_of_its_command(self):
        """A renamed or dropped option must not survive in another option's help text."""
        bad = []
        root = build_parser()
        command_names = {name for name, _ in commands(root)} - {""}
        for prefix, sub in commands(root):
            names = {s for act in options(sub) for s in act.option_strings}
            for act in options(sub):
                text = stripped_of_command_qualified(act.help or "", command_names)
                for opt in re.findall(r"--[a-z][a-z0-9-]*", text):
                    if opt not in names and opt not in PASSTHROUGH:
                        bad.append(f"{prefix} {opt_name(act)}: help names {opt}, "
                                   f"which {prefix or 'coreglass'} has not")
        self.assertEqual(
            bad, [],
            "a help string names an option its command does not have:\n" + "\n".join(bad))

    def test_a_default_the_help_spells_out_matches_the_parser(self):
        """The number the help claims is the number the parser carries (ranges and placeholders aside)."""
        bad = []
        for prefix, sub in commands(build_parser()):
            for act in options(sub):
                if act.default is argparse.SUPPRESS or act.default is None:
                    continue
                for m in re.finditer(r"[Dd]efault[:\s]+([^\s)\"]+)", act.help or ""):
                    claimed = m.group(1).strip('.,;"')
                    if claimed.startswith("%(default"):
                        continue  # the placeholder already carries the parser's value
                    actual = str(act.default)
                    if claimed == actual or numbers_may_differ(claimed, actual):
                        continue
                    if re.fullmatch(r"\d+-\d+", claimed) or not re.fullmatch(
                            r"-?[\d.]+(e-?\d+)?", claimed, re.IGNORECASE):
                        continue  # a range of values, or a claim that is not one number
                    bad.append(f"{prefix} {opt_name(act)}: help claims default {claimed!r}, "
                               f"the parser carries {actual!r}")
        self.assertEqual(
            bad, [],
            "a help string states a default the parser does not carry:\n" + "\n".join(bad))


    def test_the_guard_catches_a_stale_mention(self):
        """Planted control: a help that names an option the command has not is flagged."""
        parser = argparse.ArgumentParser(prog="plant")
        subp = parser.add_subparsers(dest="cmd")
        planted = subp.add_parser("tool")
        planted.add_argument("--real", help="does things")
        planted.add_argument("--gone", help="see --phantom for the other half")
        qualified = subp.add_parser("audit")
        qualified.add_argument("--real", help="as `tool --real` does")
        bad = []
        for prefix, sub in commands(parser):
            names = {s for act in options(sub) for s in act.option_strings}
            for act in options(sub):
                text = stripped_of_command_qualified(act.help or "", {"tool"})
                for opt in re.findall(r"--[a-z][a-z0-9-]*", text):
                    if opt not in names and opt not in PASSTHROUGH:
                        bad.append(f"{prefix} {opt_name(act)}: {opt}")
        self.assertEqual(bad, ["tool --gone: --phantom"],
                         "the guard missed a stale mention, or flagged a cross-command reference")


if __name__ == "__main__":
    unittest.main()
