#!/usr/bin/env python3
"""Which commands and options of the CLI does the test suite run?

    python3 tools/option_coverage.py [test module ...]

It runs the tests with a hook that notes each command line that coreglass parses and then runs, also in child processes.
Then it lists the options that no command line set, and exits 1 when there is one. The four tests that only look at how a
form is parsed do not count.
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARSE_ONLY = {"test_gui_parity", "test_gui_forms", "test_gui_option_values", "test_gui_help"}
WORKERS = 4
# Python imports a `sitecustomize` from PYTHONPATH by itself, before anything else.
HOOK = '''
import argparse, json, os, sys
real = argparse.ArgumentParser.parse_args

def parse_args(self, args=None, namespace=None):
    given = [str(a) for a in (sys.argv[1:] if args is None else args)]
    found = real(self, args, namespace)
    run = getattr(found, "fn", None)
    if self.prog == "coreglass" and callable(run):
        values = {name: str(value) for name, value in vars(found).items()}
        def noted(*a, **k):
            with open(os.environ["COREGLASS_OPTION_TRACE"], "a", encoding="utf-8") as out:
                out.write(json.dumps([given, values]) + "\\n")
            return run(*a, **k)
        found.fn = noted
    return found

argparse.ArgumentParser.parse_args = parse_args
'''


def run_tests(modules, folder, trace):
    """The names of the test processes that failed."""
    (folder / "sitecustomize.py").write_text(HOOK)
    trace.touch()
    env = {**os.environ, "COREGLASS_OPTION_TRACE": str(trace), "PYTHONPATH": os.pathsep.join(map(str, (folder, ROOT / "tests", ROOT)))}

    def run(part):
        done = subprocess.run([sys.executable, "-m", "unittest", *part], cwd=ROOT, env=env, capture_output=True, text=True, check=False)
        return [line for line in done.stderr.splitlines() if line.startswith(("ERROR: ", "FAIL: "))]

    with ThreadPoolExecutor(WORKERS) as pool:
        return [line for lines in pool.map(run, filter(None, (modules[i::WORKERS] for i in range(WORKERS)))) for line in lines]


def is_set(action, words, values, names):
    """Does a command line set this option? A positional that may be left out counts when it has another value than without."""
    if not action.option_strings:
        return values.get(action.dest) not in (None, "None", "[]", str(action.default))
    # `-DNAME=1` sets -D, but not when the command also has an option of that whole name.
    return any(word == name or word not in names and word.startswith(f"{name}=" if name.startswith("--") else name)
               for word in words for name in action.option_strings)


def unset(lines):
    """({command: options that no line sets, or None when it never ran}, the number of options)."""
    sys.path.insert(0, str(ROOT))
    from coreglass import app_tools
    from coreglass.__main__ import build_parser

    commands = {name: app_tools.options(parser) for name, parser in app_tools.leaves(build_parser())}
    seen = {}
    for words, values in lines:
        name = next((" ".join(words[:n]) for n in (2, 1) if " ".join(words[:n]) in commands), None)
        if name:
            names = {option for action in commands[name].values() for option in action.option_strings}
            seen.setdefault(name, set()).update(field for field, action in commands[name].items()
                                                if is_set(action, words[len(name.split()):], values, names))
    left = {name: sorted(fields.keys() - seen[name]) if name in seen else None for name, fields in commands.items()}
    return {name: options for name, options in left.items() if options or options is None}, sum(map(len, commands.values()))


def main():
    modules = sys.argv[1:] or sorted(p.stem for p in (ROOT / "tests").glob("test_*.py")
                                     if p.stem not in PARSE_ONLY and "import pytest" not in p.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.jsonl"
        failed = run_tests(modules, Path(tmp), trace)
        left, total = unset(map(json.loads, trace.read_text(encoding="utf-8").splitlines()))
    for line in failed:
        print(line)
    for name, options in left.items():
        print(f"{name}: {'never run' if options is None else ' '.join(options)}")
    print(f"{total} options, {sum(len(o or ()) for o in left.values())} not set by a test, {sum(o is None for o in left.values())} commands never run, "
          f"{len(failed)} tests failed")
    raise SystemExit(1 if left or failed else 0)


if __name__ == "__main__":
    main()
