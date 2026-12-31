"""What the app runs is what the CLI runs: roofline, inspect-gguf, attunekv, agx-stats and the receipt checks of Workbooks
#332 to #335 with every option, and the context meter of xray.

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
from unittest import mock

import test_ane_energy as tae
import test_attn_grad as tag
import test_b_sweep as tbs
import test_batch_parity as tbp
import test_gui_parity as gui
import test_hard_strata as ths
import test_memory_pareto as tmpar
import test_moe_prune_audit as tmpa
import test_requant_audit as tra
import test_shader_profile as tsp
from test_app_xray_cost import KEY, KSLAB, shader_log
from test_attunekv import ATTENTION, MESSAGES, VALUES, attention_event
from test_model_stats import QWEN_MD, make_gguf

from coreglass import app_tools, quant_pareto, xray
from coreglass.__main__ import build_parser

ROOT = Path(__file__).resolve().parent.parent
GGUF = make_gguf(QWEN_MD, [("token_embd.weight", (16, 8), 0), ("blk.0.attn_q.weight", (16, 16), 0), ("output.weight", (16, 8), 0)])
FILES = {"m.gguf": GGUF, "event.json": json.dumps(attention_event(ATTENTION, VALUES, MESSAGES)).encode(),
         "agx.log": shader_log(100).encode(),
         "glm.json": (Path(__file__).parent / "fixtures" / "hf-configs" / "GLM-5.4.json").read_bytes(),
         "point.json": (Path(__file__).parent / "fixtures" / "ane" / "binary-point-m1.json").read_bytes()}
# One receipt for each check of Workbooks #332 to #335, near enough to its limit that an option decides how it ends.
FILES |= {"pruned-eval.json": json.dumps(tmpa.CALE).encode(), "pruned-clean.json": json.dumps(tmpa.CLEAN).encode()}
FILES |= {name: json.dumps(doc).encode() for name, doc in {
    "grads.json": tag.receipt([tag.SWEEP], [{**tag.SLICE, "grads": tag.grad([1.0, -2.0], [1.0, -2.0002])}]),
    "streams.json": tbp.receipt(tbp.SOLOS, tbp.mixed(a={"logprobs": [-1.0] * 4 + [-1.02] + [-1.0] * 7})),
    "rows.json": tbs.receipt([{"b": 1, "out": [3]}, {"b": 2, "out": [3, 6]}]),
    "energy.json": tae.receipt(),  # its ANE used nothing
    "scores.json": ths.doc(("easy", 90, 88), ("hard", 50, 20)),
    "memory.json": tmpar.LEAKY,
    "quant.json": json.loads(quant_pareto.EXAMPLE),
}.items()}
with tempfile.TemporaryDirectory() as made:
    for i, name in enumerate(("old.gguf", "new.gguf")):
        FILES[name] = tra.gguf_of(made, name, **{"blk.0.w": (tra.Q8_0, [((7 * j + i) % 64 - 32) / 32 for j in range(256)])}).read_bytes()
with tempfile.TemporaryDirectory() as made:
    tsp.make_capture(Path(made))
    FILES.update({p.name: p.read_bytes() for p in Path(made).iterdir()})
HOST = "no-such-host.invalid"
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
    ("attn-grad", {"path": "grads.json"}, 1),
    ("attn-grad", {"path": "grads.json", "--tol": "0.001", "--json": True}, 0),
    ("batch-parity", {"path": "streams.json"}, 0),
    ("batch-parity", {"path": "streams.json", "--tol-nats": "0.001", "--json": True}, 1),
    ("b-sweep", {"path": "rows.json", "--json": True}, 1),
    ("b-sweep", {"--probe": "16", "--dtype": "fp16"}, 0),
    ("b-sweep", {"path": "rows.json", "--dtype": "fp16"}, 2),
    ("requant-audit", {"path": "new.gguf", "--before": "old.gguf", "--resident-bytes": "100", "--blocks": "4", "--json": True}, 1),
    ("requant-audit", {"path": "rows.json", "--resident-bytes": "100"}, 2),  # that one needs a GGUF file
    ("ane-energy", {"path": "energy.json"}, 0),
    ("ane-energy", {"--host": HOST, "--seconds": "0.1", "--run": "true", "--save": "out.json", "--expect-ane": True, "--json": True}, 1),
    ("ane-energy", {"path": "energy.json", "--save": "out.json"}, 2),
    ("ane-binary-point", {"path": "point.json", "--use": "8", "--max-error": "0.001", "--json": True}, 1),
    ("ane-binary-point", {"path": "point.json", "--use": "32"}, 2),
    ("hard-strata", {"path": "scores.json"}, 1),
    ("hard-strata", {"path": "scores.json", "--floor": "0.4", "--json": True, "--emit": "out.json"}, 0),
    ("moe-prune-audit", {"path": "pruned-eval.json"}, 1),
    ("moe-prune-audit", {"path": "pruned-clean.json", "--loop-max": "0.95", "--drop-min": "90", "--cal-gap": "40",
                         "--json": True, "--emit": "out.json"}, 0),
    ("moe-prune-audit", {"path": "rows.json"}, 2),  # that one is not a pruned-MoE eval receipt
    ("moe-prune-audit", {"--negative-control": True, "--json": True}, 0),
    ("memory-pareto", {"path": "memory.json"}, 1),
    ("memory-pareto", {"path": "memory.json", "--candidate": "compact", "--max-leaks": "1", "--json": True, "--emit": "out.json"}, 0),
    ("quant-pareto", {"path": "quant.json"}, 1),
    ("quant-pareto", {"path": "quant.json", "--draws": "200", "--seed": "7", "--margin-score": "0.01",
                      "--margin-ram": "0.25", "--margin-toks": "1", "--json": True, "--emit": "out.json"}, 1),
    ("shader-profile", {"path": "shader-capture.json", "--live": True, "--json": True, "--emit": "out.json"}, 0),
    ("shader-profile", {"path": "shader-capture.json", "--json": True, "--emit": "out.json"}, 0),
)


def put(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (folder / name).write_bytes(content)
    (folder / "out.json").unlink(missing_ok=True)


def fake_ssh(folder):
    """An `ssh` that answers with energy.json, so that no run leaves this machine."""
    (folder / "energy.json").write_bytes(FILES["energy.json"])
    script = folder / "ssh"
    script.write_text(f"#!/bin/sh\ncat >/dev/null\nexec cat '{folder / 'energy.json'}'\n")
    script.chmod(0o755)
    return mock.patch.dict(os.environ, {"PATH": f"{folder}{os.pathsep}{os.environ['PATH']}"})


def emitted(folder):
    path = folder / "out.json"
    return path.read_text() if path.exists() else None


def both(app, port, parser, folder, files, command, values):
    """The same run from the app and from a shell, each in its own folder with `files`. For each of the two: (exit code,
    standard output, standard error, the file it wrote)."""
    for place in (app.tools.folder, folder):
        put(place, files)
    status, job = gui.call(port, "/api/tools/run", {"command": command, "values": values}, {KEY: app.key})
    if status != 200:
        raise AssertionError(f"the app did not start {command}: {status} {job}")
    line = [sys.executable, "-m", "coreglass", *app_tools.argv(parser, command, values)]
    shell = subprocess.run(line, cwd=folder, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=120, check=False)
    until = time.monotonic() + 120
    while (done := app.tools.status(job["id"]))["running"]:
        if time.monotonic() > until:
            raise AssertionError(f"{command} did not end in the app: {done}")
        time.sleep(0.05)
    return ((done["code"], app.tools.jobs[job["id"]]["out"].read_text(), done["errors"], emitted(app.tools.folder)),
            (shell.returncode, shell.stdout, shell.stderr, emitted(folder)))


class Runs(unittest.TestCase):
    def test_a_run_from_the_app_ends_like_the_same_run_from_a_shell(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tools, fake_ssh(Path(tools)), gui.served() as (app, port), \
                tempfile.TemporaryDirectory() as tmp:
            for command, values, code in RUNS:
                with self.subTest(command=command, values=values):
                    in_app, in_shell = both(app, port, parser, Path(tmp), FILES, command, values)
                    self.assertEqual(in_app, in_shell)
                    self.assertEqual(in_app[0], code, in_app[2])
                    self.assertEqual(in_shell[3] is not None, code != 2 and bool({"--emit", "--save"} & set(values)))

    def test_the_runs_use_every_option(self):
        commands = dict(gui.cli(build_parser()))
        # xray has too many options to run each here. tests/test_gui_parity.py checks that its form passes them on.
        for command in {c for c, _, _ in RUNS} - {"xray"}:
            used = {name for c, values, _ in RUNS if c == command for name in values}
            self.assertEqual(sorted(app_tools.options(commands[command]).keys() - used), [], f"Add a run of {command} with these")


class Screens(unittest.TestCase):
    """A screen is hidden only when the CLI cannot do its work either."""

    @classmethod
    def setUpClass(cls):
        with gui.served() as (_, port):
            cls.screens = {s["id"]: s["cards"] for s in gui.call(port, "/api/tools")[1]["screens"]}

    def test_the_limits_and_the_memory_of_a_model_have_a_screen(self):
        cards = [(c["command"], c["fields"]) for c in self.screens.get("model", [])]
        self.assertEqual(cards, [("roofline", ["--model", "--gpu", "--context"]),
                                 ("roofline", ["--gpu", "--flops", "--bytes", "--stages", "--measured-ms"]),
                                 ("roofline", ["--list", "--json"]),
                                 ("xray", ["--context-meter", "--context", "--memory-gb"])])

    def test_the_k_slab_screen_is_there_when_xray_reads_a_k_slab_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kslab.json"
            path.write_text(json.dumps(KSLAB))
            reads = not xray.load_report(path)["skipped"]
        self.assertEqual("exl3" in self.screens, reads)


if __name__ == "__main__":
    unittest.main()
