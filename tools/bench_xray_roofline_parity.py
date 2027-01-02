"""The half of tools/bench_xray_roofline.py that runs in the checkout under test, with its tests/ on the path.

Standard input: [[name, {file: text}, command, form values], ...]. Standard output: how each ended in the app and in a shell.
"""

import json
import sys
import tempfile
from pathlib import Path

import test_app_cli_runs as app_runs
import test_gui_parity as gui

from coreglass.__main__ import build_parser


def main():
    parser, rows = build_parser(), []
    with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
        for name, files, command, values in json.load(sys.stdin):
            content = {key: text.encode() for key, text in files.items()}
            in_app, in_shell = app_runs.both(app, port, parser, Path(tmp), content, command, values)
            rows.append({"name": name, "command": command, "app_exit": in_app[0], "shell_exit": in_shell[0],
                         "same_output": in_app == in_shell, "stderr": in_shell[2], "emitted": in_shell[3]})
    json.dump(rows, sys.stdout)


if __name__ == "__main__":
    main()
