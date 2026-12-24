#!/usr/bin/env python3
"""Regenerate docs/CLI.md from the same catalog the app's screens render (app_tools.catalog).

One source: build_parser() describes every command and option once; the GUI cards and this
page are both derived from it. tests/test_cli_docs.py fails when the page drifts from the
catalog, so a new option without a generated row cannot ship.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coreglass import app_tools
from coreglass.__main__ import build_parser

OUT = Path(__file__).resolve().parents[1] / "docs" / "CLI.md"

KIND = {"flag": "flag", "text": "text", "number": "number"}


def default(field) -> str:
    if field["name"] == "--help":
        return "-"
    value = field["default"]
    if value is None:
        return "-" if field["kind"] == "flag" else "`-`"
    if field["kind"] == "flag":
        return "on" if value in (True, "true", "True") else f"`{value}`"
    return f"`{value}`"


def main() -> None:
    catalog = app_tools.catalog(build_parser())
    lines = [
        "# Every command and option",
        "",
        "Generated from `build_parser()` with `tools/gen-cli-docs.py` — the same catalog the app's screens",
        "render, so this page cannot name an option the CLI does not take. `tests/test_cli_docs.py` fails when a",
        "row here drifts from the catalog. Every command also takes `--json` where a receipt is printed, and",
        "`--help` always names every option of that command.",
        "",
    ]
    for group in catalog:
        lines += [f"## {group['group']}", ""]
        for command in group["commands"]:
            name = command["command"]
            lines += [f"### `{name}`", "", command["help"], ""]
            rows = []
            for field in command["fields"]:
                fname = field["name"]
                label = fname if fname.startswith("--") else f"`{fname}` (argument)"
                if fname == "--help":
                    continue
                help_text = (field["help"] or "").replace("|", "\\|")
                choices = f"; one of {', '.join('`' + c + '`' for c in field['choices'])}" if field.get("choices") else ""
                rows.append(f"| `{label}` | {KIND.get(field['kind'], field['kind'])} | {default(field)} | {help_text}{choices} |")
            if rows:
                lines += ["| option | kind | default | what it does |", "|---|---|---|---|"] + rows + [""]
            else:
                lines += ["No options.", ""]
    OUT.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(catalog)} groups)")


if __name__ == "__main__":
    main()
