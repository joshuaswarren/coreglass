"""A command that is kept on several lines means the same in a form, in `--server-cmd` and in a shell.

Also what a real published model needs: the address that people copy from Hugging Face, and more time than one second.
"""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import test_app_dead_ends as dead_ends
import test_gui_forms as forms
import test_gui_parity as gui
import test_mtp_audit_remote as remote
from coreglass import app_mtp, app_tools, apppage, mtp_audit
from coreglass.__main__ import build_parser

PARTS = ("llama-server -m model.gguf", "-ngl 99", "--cpu-moe", "--spec-type draft-mtp")
BREAKS = {"no indent": " \\\n", "one space": " \\\n ", "two spaces": " \\\n  ", "a tab": " \\\n\t", "from Windows": " \\\r\n  "}
HUB = "https://huggingface.co/org/repo"
# It writes the arguments that it got to its first one, and prints what `fused-pass run` wants to read.
PROGRAM = """out=$1; shift; printf '%s\\n' "$#" "$@" > "$out"; echo '{"round_ms": 1, "tau": 1}'\n"""
# For ane-energy: the far side of ssh. It runs the command as the probe on a Mac does, with a shell, and sends no receipt.
SSH = """#!/bin/sh\ncat >/dev/null; for line; do :; done; eval "set -- $line"; exec sh -c "$4" >/dev/null\n"""


def command_options():
    """(command, option) of each option of the CLI that takes one command line."""
    return [(command, app_tools.name_of(a)) for command, parser in gui.cli(build_parser()) for a in parser._actions
            if a.metavar in ("CMD", "COMMAND")]


@forms.needs_node
class Form(unittest.TestCase):
    def test_a_command_line_has_a_field_of_several_lines_and_comes_back_as_typed(self):
        """Pasted into a field of one line, `a \\` with `--fast` below it gave the command the argument " --fast"."""
        options, typed = command_options(), "bench a \\\n --fast"
        self.assertTrue({("abab", "--a"), ("abab", "--b"), ("mtp-audit", "--server-cmd"), ("jitter-race", "--cmd")} <= set(options))
        menu = {"groups": app_tools.catalog(build_parser()), "screens": [], "receipts": [], "files": []}
        (pages,) = dead_ends.page(
            f"menu={json.dumps(menu)};return {json.dumps(options)}.map(([c,name])=>{{cards=[];"
            f"return card(commandOf(c),{{typed:true,values:{{[name]:{json.dumps(typed)}}}}})}})")
        for (command, name), page in zip(options, pages, strict=True):
            with self.subTest(command=command, option=name):
                field = re.search(rf'<(\w+) data-f="{re.escape(name)}"[^>]*>([^<]*)', page)
                # The HTML parser discards the first LF after a textarea opening tag; read the value the browser holds.
                text = field[2][1:] if field[2].startswith("\n") else field[2]
                self.assertEqual((field[1], text), ("textarea", typed))

    def test_the_command_line_below_the_form_keeps_its_lines(self):
        """It is there to be copied into a terminal."""
        self.assertRegex(apppage.CSS, r"\.jobout code\{[^}]*white-space:pre-wrap")

    def test_the_lines_reach_the_command(self):
        typed, parser = "bench a \\\n --fast", build_parser()
        values = {"--a": typed, "--b": typed}
        (sent,) = forms.on_the_page(parser, [("abab", values)])["answers"]
        args = parser.parse_args(app_tools.argv(parser, "abab", sent["values"]))
        self.assertEqual((args.a, args.b), (typed, typed))


@forms.needs_node
class Runs(unittest.TestCase):
    """From the form to the program that the user named, for each option that is run by a shell."""

    COMMANDS = {("abab", "--a", "--b"): {"--load": ["8b"], "--pairs": "5", "--warmup": "0"},
                ("jitter-race", "--cmd", "--control"): {"--runs": "2"},
                ("causal-verify", "--cmd"): {"base": "HEAD", "--red-contains": "r", "--green-contains": "g"},
                ("fused-pass run", "--cmd"): {"--device": "d", "--model": "m", "--out": "sweep.json", "--passes": "1", "--drafts": "1",
                                              "--requests": "1", "--contexts": "1024"},
                ("ane-energy", "--run"): {"--host": "mac", "--seconds": "0.1"}}

    def test_this_runs_every_option_that_takes_a_command(self):
        run = {(command, option) for command, *options in self.COMMANDS for option in options}
        self.assertEqual(run | {("mtp-audit", "--server-cmd")}, set(command_options()), "Add the new option to COMMANDS above")

    def test_the_program_gets_the_arguments_that_a_terminal_gives_it(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "program.sh").write_text(PROGRAM)
            (folder / "ssh").write_text(SSH)
            (folder / "ssh").chmod(0o755)

            def typed(name, command):
                load = " \\\n{load}" if command == "abab" else ""
                return (f"sh {folder}/program.sh {folder}/{name} first \\\n--at-the-margin \\\n  --two 'q  r' \\\n\t--tab \"a \\\nb\"{load}"
                        "  # what it is for")

            path = mock.patch.dict(os.environ, {"PATH": f"{folder}{os.pathsep}{os.environ['PATH']}"})
            with path, gui.served() as (app, port):
                for (command, *options), others in self.COMMANDS.items():
                    values = {**others, **{option: typed(option, command) for option in options}}
                    (sent,) = forms.on_the_page(parser, [(command, values)])["answers"]
                    code, job = gui.call(port, "/api/tools/run", {"command": command, "values": sent["values"]}, {"X-Coreglass-Key": app.key})
                    self.assertEqual(code, 200, job)
                    end = time.monotonic() + 120
                    while (done := app.tools.status(job["id"]))["running"] and time.monotonic() < end:
                        time.sleep(0.05)
                    for option in options:
                        with self.subTest(command=command, option=option):
                            self.assertTrue((folder / option).is_file(), done)
                            got = (folder / option).read_text()
                            subprocess.run(["sh", "-c", typed("terminal", command).replace("{load}", "8b")], check=True, capture_output=True)
                            self.assertEqual(got, (folder / "terminal").read_text())
                            self.assertEqual(got.splitlines()[:5], ["7" if command == "abab" else "6", "first", "--at-the-margin", "--two", "q  r"])


class Tilde(remote.Case):
    """A command is typed in quotes in a shell, so its `~` stays. The form put the home folder of the machine of the app
    there for `--server-cmd`: the receipt named that folder, and its user, where the receipt of a shell has `~`."""

    TYPED = "~/llama.cpp/build/bin/llama-server -m ~/models/model.gguf --spec-type draft-mtp"

    def test_no_option_that_takes_a_command_gets_the_home_folder(self):
        parser = build_parser()
        self.assertIn(("mtp-audit", "--server-cmd"), command_options())
        with mock.patch.dict(os.environ, {"HOME": "/home/me"}):
            for command, name in command_options():
                with self.subTest(command=command, option=name):
                    self.assertEqual(app_tools.argv(parser, command, {name: self.TYPED}), [*command.split(), f"{name}={self.TYPED}"])
            # a file of the same form does get it, so the line above does not pass for want of a home folder
            self.assertEqual(app_tools.argv(parser, "mtp-audit", {"path": "~/m.gguf"}), ["mtp-audit", "--", "/home/me/m.gguf"])

    def test_the_fields_of_several_lines_are_those_that_keep_the_tilde(self):
        """One list names the options that take a command. A new metavar in it has both, or neither."""
        parser = build_parser()
        with mock.patch.dict(os.environ, {"HOME": "/home/me"}):
            for group in app_tools.catalog(parser):
                for card in group["commands"]:
                    for field in card["fields"]:
                        if field["kind"] == "flag" or field["choices"]:
                            continue
                        value = ["~/x", "~/y"][:field["count"] or 1] if field["many"] else "~/x"
                        words = " ".join(app_tools.argv(parser, card["command"], {field["name"]: value}))
                        with self.subTest(command=card["command"], option=field["name"]):
                            self.assertEqual("~/x" in words, field["lines"], words)

    def test_the_receipt_of_the_app_has_the_command_as_it_was_typed(self):
        values = {"path": str(self.local(remote.model())), "--server-cmd": self.TYPED, "--json": True}
        with gui.served() as (app, port):
            code, job = gui.call(port, "/api/tools/run", {"command": "mtp-audit", "values": values}, {"X-Coreglass-Key": app.key})
            self.assertEqual(code, 200, job)
            done = gui.Runner.finish(self, app, job["id"])
        self.assertEqual((done["code"], done["errors"]), (0, ""), done)
        self.assertEqual(shlex.split(job["line"])[1:], ["mtp-audit", f"--server-cmd={self.TYPED}", "--json", "--", values["path"]])
        self.assertEqual(done["json"]["server"]["command"], self.TYPED)
        shell = subprocess.run([sys.executable, "-m", "coreglass", "mtp-audit", values["path"], "--server-cmd", self.TYPED, "--json"],
                               capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent)
        self.assertEqual((shell.returncode, shell.stderr), (0, ""))
        self.assertEqual(done["json"], json.loads(shell.stdout))


class ServerCommand(remote.Case):
    def test_line_continuations_are_read_as_a_shell_reads_them(self):
        path = self.local(remote.model())
        one = mtp_audit.inspect(path, server_cmd=" ".join(PARTS))
        self.assertEqual([f["kind"] for f in one["findings"]], ["cpu-mtp"])
        for name, line_break in BREAKS.items():
            with self.subTest(name):
                several = mtp_audit.inspect(path, server_cmd=line_break.join(PARTS))
                self.assertEqual((several["findings"], several["notes"]), (one["findings"], one["notes"]))

    def test_the_words_are_those_of_a_shell(self):
        for command in (r"-ot 'blk\.40\.ffn_\w+=CUDA0'", r"-m 'C:\models\m.gguf'", "-m m#1.gguf", "-m '#1' \"#2\" \\#3 \\ #4",
                        "-m 'a \\\nb'", '-m "a \\\nb"', "-m m.gguf # it's the \"small\" one", "-m m.gguf \\\n# --cpu-moe", "a\\\\ b"):
            with self.subTest(command):
                shell = subprocess.run(["sh", "-c", f"printf '%s\\0' {command}"], capture_output=True, text=True, check=True).stdout
                self.assertEqual([*shlex.split(mtp_audit._one_line(command)[0]), ""], shell.split("\0"))

    def test_a_comment_is_no_part_of_the_command(self):
        report = mtp_audit.inspect(self.local(remote.model()), server_cmd="# don't use --cpu-moe\n" + " \\\n".join(PARTS[:2] + PARTS[3:]))
        self.assertEqual((report["findings"], report["notes"], report["server"]["program"]), ([], [], "llama-server"))

    def test_a_line_that_a_shell_would_run_by_itself_is_named(self):
        """The backslash is missing, or a space is after it: the server starts without the rest."""
        path = self.local(remote.model())
        for line_break, count in (("\n", "3 more lines"), (" \\ \n", "3 more lines")):
            with self.subTest(line_break):
                (note,) = [n for n in mtp_audit.inspect(path, server_cmd=line_break.join(PARTS))["notes"] if "a shell ends the command" in n]
                self.assertIn(count, note)
        self.assertEqual(mtp_audit._one_line("a b\n\n  # the end\n"), ("a b\n\n  \n", 0))


class Hub(remote.Case):
    def serve_hub(self, *names):
        server = self.serve({})
        server.files = {f"{HUB}/resolve/main/{name}": remote.model() for name in names}
        return server

    def test_the_address_of_the_page_of_a_file_is_the_file(self):
        server = self.serve_hub("q/model.gguf")
        for address in (f"{HUB}/blob/main/q/model.gguf", f"{HUB}/blob/main/q/model.gguf?show_file_info=model.gguf", f"{HUB}/resolve/main/q/model.gguf"):
            with self.subTest(address):
                server.requests.clear()
                self.assertTrue(mtp_audit.inspect(url=address)["ok"])
                self.assertEqual({url.partition("?")[0] for url, *_ in server.requests}, {f"{HUB}/resolve/main/q/model.gguf"})

    def test_other_addresses_stay_as_they_are(self):
        for address in ("https://example.org/org/repo/blob/main/m.gguf", f"{HUB}/resolve/main/blob/m.gguf"):
            with self.subTest(address):
                self.assertEqual(mtp_audit._remote_urls(address), [address])

    def test_the_form_gives_a_real_header_time(self):
        """The header of Qwen4-35B-A3B has more than 8 MiB, and parsing it takes about one second of CPU time alone."""
        cards = [c for c in app_mtp.SCREENS[0]["cards"] if "--url" in c["fields"]]
        self.assertEqual(len(cards), 2)  # "is it the published one", and a llama-server command against a published file
        parser = build_parser()
        for card in cards:
            with self.subTest(card["title"]):
                self.assertIn("--budget-s", card["fields"])  # in sight, and not among the folded options
                args = parser.parse_args(app_tools.argv(parser, "mtp-audit", {**card["values"], "--url": f"{HUB}/resolve/main/m.gguf"}))
                self.assertEqual(args.budget_s, 30)


if __name__ == "__main__":
    unittest.main()
