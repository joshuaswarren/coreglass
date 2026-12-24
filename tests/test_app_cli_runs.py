"""What the app runs is what the CLI runs: roofline, inspect-gguf, attunekv and agx-stats with every option, and the context
meter of xray.

tests/test_gui_parity.py proves that each option of a form is parsed. Here the command runs, once from the app and once from
a shell, and both must end alike. tests/test_app_xray_cost.py has the same for shader diffs and cost multipliers.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import test_gui_parity as gui
from test_app_xray_cost import KEY, KSLAB, shader_log
from test_attunekv import ATTENTION, MESSAGES, VALUES, attention_event
from test_model_stats import QWEN_MD, make_gguf

from coreglass import app_tools, xray
from coreglass.__main__ import build_parser

ROOT = Path(__file__).resolve().parent.parent
GGUF = make_gguf(QWEN_MD, [("token_embd.weight", (16, 8), 0), ("blk.0.attn_q.weight", (16, 16), 0), ("output.weight", (16, 8), 0)])
FILES = {"m.gguf": GGUF, "event.json": json.dumps(attention_event(ATTENTION, VALUES, MESSAGES)).encode(),
         "agx.log": shader_log(100).encode(),
         "glm.json": (Path(__file__).parent / "fixtures" / "hf-configs" / "GLM-5.4.json").read_bytes()}
WORK = {"--gpu": "gb10", "--flops": "1e12", "--bytes": "1e10"}
MODEL = {"--gpu": "gb10", "--model": "m.gguf"}
# (command, what is typed into its form, exit code)
RUNS = (
    ("roofline", {"--list": True, "--json": True}, 0),
    ("roofline", {**WORK, "--measured-ms": "50", "--emit": "out.json"}, 0),
    ("roofline", {**WORK, "--stages": "2"}, 2),  # the profile has no time per stage
    ("roofline", {**MODEL, "--context": "4096", "--json": True, "--emit": "out.json"}, 0),
    ("roofline", {**MODEL, "--model": "glm.json", "--json": True}, 0),
    ("roofline", {**MODEL, "--flops": "1"}, 2),
    ("inspect-gguf", {"path": "m.gguf", "--json": True, "--emit": "out.json"}, 0),
    ("inspect-gguf", {"path": "missing.gguf"}, 2),
    ("attunekv", {"path": "event.json", "--recompute": "0.3", "--retention": "0.6", "--score": "attention", "--sweep": True,
                  "--json": True, "--emit": "out.json"}, 0),
    ("attunekv", {"--demo": "7"}, 0),
    ("agx-stats", {"path": "agx.log", "--expect": "3", "--json": True}, 0),
    ("agx-stats", {"path": "agx.log", "--expect": "4"}, 1),
    ("xray", {"--context-meter": "m.gguf", "--context": "4096", "--memory-gb": "16", "--json": True}, 0),
    ("xray", {"--context-meter": "glm.json", "--memory-gb": "16", "--json": True}, 1),  # it does not fit
)


def put(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in FILES.items():
        (folder / name).write_bytes(content)
    (folder / "out.json").unlink(missing_ok=True)


def emitted(folder):
    path = folder / "out.json"
    return path.read_text() if path.exists() else None


class Runs(unittest.TestCase):
    def test_a_run_from_the_app_ends_like_the_same_run_from_a_shell(self):
        parser, env = build_parser(), {**os.environ, "PYTHONPATH": str(ROOT)}
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for command, values, code in RUNS:
                with self.subTest(command=command, values=values):
                    put(app.tools.folder)
                    put(Path(tmp))
                    status, job = gui.call(port, "/api/tools/run", {"command": command, "values": values}, {KEY: app.key})
                    self.assertEqual(status, 200, job)
                    line = [sys.executable, "-m", "coreglass", *app_tools.argv(parser, command, values)]
                    shell = subprocess.run(line, cwd=tmp, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                           timeout=60, check=False)
                    for _ in range(600):
                        done = app.tools.status(job["id"])
                        if not done["running"]:
                            break
                        time.sleep(0.05)
                    out = app.tools.jobs[job["id"]]["out"].read_text()
                    self.assertEqual((done["code"], out, done["errors"], emitted(app.tools.folder)),
                                     (shell.returncode, shell.stdout, shell.stderr, emitted(Path(tmp))))
                    self.assertEqual(done["code"], code, done["errors"])
                    self.assertEqual(emitted(Path(tmp)) is not None, "--emit" in values)

    def test_the_runs_use_every_option(self):
        commands = dict(gui.cli(build_parser()))
        # xray has too many options to run each here. tests/test_gui_parity.py checks that its form passes them on.
        for command in {c for c, _, _ in RUNS} - {"xray"}:
            used = {name for c, values, _ in RUNS if c == command for name in values}
            self.assertEqual(sorted(app_tools.options(commands[command]).keys() - used), [], f"Add a run of {command} with these")


class RooflineReceipt(unittest.TestCase):
    """A roofline receipt is the same JSON at the same path, whether the app or a shell ran the command."""

    def test_the_receipt_path_and_structure_match_between_the_app_and_a_shell(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        runs = (({"--gpu": "gb10", "--flops": "1e12", "--bytes": "1e10", "--emit": "out.json"}, "coreglass/roofline/v1"),
                ({"--gpu": "gb10", "--model": "m.gguf", "--emit": "out.json"}, "coreglass/model-roofline/v1"))
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            for values, schema in runs:
                with self.subTest(values=values):
                    put(app.tools.folder)
                    put(Path(tmp))
                    status, job = gui.call(port, "/api/tools/run", {"command": "roofline", "values": values}, {KEY: app.key})
                    self.assertEqual(status, 200, job)
                    # the shell takes the command as a terminal gets it, not what the app built for it
                    line = [sys.executable, "-m", "coreglass", "roofline", *(f"{k}={v}" for k, v in values.items())]
                    shell = subprocess.run(line, cwd=tmp, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                           timeout=60, check=False)
                    for _ in range(600):
                        done = app.tools.status(job["id"])
                        if not done["running"]:
                            break
                        time.sleep(0.05)
                    self.assertEqual((done["code"], shell.returncode), (0, 0), done["errors"] or shell.stderr)
                    paths = [app.tools.folder / "out.json", Path(tmp) / "out.json"]
                    self.assertEqual([p.exists() for p in paths], [True, True],
                                     "both runs write the receipt at the same path, out.json of the working folder")
                    app_receipt, shell_receipt = [json.loads(p.read_text()) for p in paths]
                    self.assertEqual(app_receipt["schema"], schema)
                    self.assertEqual(app_receipt, shell_receipt)


class Screens(unittest.TestCase):
    """A screen is hidden only when the CLI cannot do its work either."""

    @classmethod
    def setUpClass(cls):
        with gui.served() as (_, port):
            cls.screens = {s["id"]: s["cards"] for s in gui.call(port, "/api/tools")[1]["screens"]}

    def test_the_limits_and_the_memory_of_a_model_have_a_screen(self):
        cards = {c["command"]: c["fields"] for c in self.screens.get("model", [])}
        self.assertEqual(cards, {"roofline": ["--model", "--gpu", "--context"],
                                 "xray": ["--context-meter", "--context", "--memory-gb"]})

    def test_the_k_slab_screen_is_there_when_xray_reads_a_k_slab_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kslab.json"
            path.write_text(json.dumps(KSLAB))
            reads = not xray.load_report(path)["skipped"]
        self.assertEqual("exl3" in self.screens, reads)


if __name__ == "__main__":
    unittest.main()
