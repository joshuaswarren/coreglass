"""Run the model audit cards against deterministic local models and receipts."""

import copy
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

import test_gui_parity as gui
import test_requant_audit as requant
from test_app_cli_runs import GGUF
from test_app_output import job, needs_node, page, shown, words
from test_app_xray_cost import KSLAB
from test_attunekv_integration import XrayReadsAMeasuredHandoff
from test_model_kinds import bounds, meters

from coreglass import roofline

ROOT = Path(__file__).resolve().parent.parent


class ModelAuditParity(unittest.TestCase):
    finish = gui.Runner.finish

    def matched(self, app, port, command, form, cli_args, expected):
        status, started = gui.call(port, "/api/tools/run", {"command": command, "values": form},
                                   {"X-Coreglass-Key": app.key})
        self.assertEqual(status, 200, started)
        job = self.finish(app, started["id"])
        shell = subprocess.run([sys.executable, "-m", "coreglass", command, *cli_args],
                               cwd=app.tools.folder, env={**os.environ, "PYTHONPATH": str(ROOT)},
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
        self.assertEqual((job["code"], shell.returncode), (expected, expected), (job["errors"], shell.stderr))
        self.assertEqual(job["errors"], shell.stderr)
        if "json" in job:
            self.assertEqual(job["json"], json.loads(shell.stdout))
            return job["json"]
        self.assertEqual(job["text"], shell.stdout)
        return job["text"]

    def test_k_slab_regression_passes_or_trips_the_same_gate(self):
        slower = copy.deepcopy(KSLAB)
        row, = [r for r in slower["rows"] if r["shape"] == "2560x248320x8"]
        row["samples_us"]["B"] = [1200, 1300, 1400]
        with gui.served() as (app, port):
            folder = app.tools.folder
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "a.json").write_text(json.dumps(KSLAB))
            (folder / "b.json").write_text(json.dumps(slower))
            for gate, code in (("5", 3), ("50", 0)):
                with self.subTest(gate=gate):
                    diff = self.matched(app, port, "xray", {"--diff": ["a.json", "b.json"], "--ci-gate": gate},
                                        ["--diff", "a.json", "b.json", "--fail-on-regression", gate], code)
                    changed, = diff["deltas"]
                    self.assertEqual(changed["label"], "EXL3 GEMV, 2560 in, 248320 out, 8 bits, K-slabs")
                    self.assertAlmostEqual(changed["delta_pct"], -23.08)
                    self.assertIn("2 slabs, 1300.0 us", changed["note"])

    def test_xray_reads_a_measured_attune_handoff(self):
        line = XrayReadsAMeasuredHandoff.line
        events = [line("full_prefill", 1, gold=True), line("default", 1, .01), line("default", 2, .03)]
        with gui.served() as (app, port):
            folder = app.tools.folder
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "handoff.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            report = self.matched(app, port, "xray", {"paths": ["handoff.jsonl"], "--json": True},
                                  ["handoff.jsonl", "--json"], 0)
        row, = report["attribution"]
        self.assertEqual((row["component"], row["unit"], row["prov"]), ("kv", "nats", "measured"))
        self.assertIn("default: KL to a full prefill", row["label"])
        self.assertAlmostEqual(row["value"], .02)

    def test_requant_reads_exl3_safetensors_and_flags_mislabeled_bits(self):
        with gui.served() as (app, port):
            for model, bits, code in (("matches", 4, 0), ("mislabeled", 3, 1)):
                with self.subTest(model=model):
                    requant.exl3_model(app.tools.folder / model, requant.exl3_layers(bits),
                                      relabel=requant.exl3_layers(4) if code else None, bits=4.0, head_bits=6)
                    report = self.matched(app, port, "requant-audit", {"path": model, "--json": True},
                                          [model, "--json"], code)
                    self.assertEqual((report["format"], report["exl3"]["tensors"]), ("safetensors", 5))
                    self.assertEqual({f["kind"] for f in report["findings"]}, {"bits-not-as-labelled"} if code else set())

    def test_eval_from_gui_and_shell_recomputes_a_saved_roofline(self):
        with gui.served() as (app, port):
            folder = app.tools.folder
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "old-floor.json").write_text(json.dumps({
                "schema": "coreglass/roofline/v1",
                "profile": {"name": "Test GPU", "F": 2e12, "BW": 100e9, "tau_graph": 0.001},
                "flops": 4e9, "bytes": 1e8, "stages": 3, "measured_ms": 6, "floor_ms": 0.125,
            }))
            report = self.matched(app, port, "eval", {"paths": ["old-floor.json"], "--json": True},
                                  ["old-floor.json", "--json"], 0)
        self.assertEqual(report["nanoclimb"]["score"], 50)
        self.assertEqual(report["roofline_distance"][0]["y_star"], 3)

    def test_roofline_profile_alias_and_gui_gpu_select_the_same_calibration(self):
        with gui.served() as (app, port):
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            (app.tools.folder / "m.gguf").write_bytes(GGUF)
            report = self.matched(app, port, "roofline",
                                  {"--model": "m.gguf", "--gpu": "gb10", "--context": "4096", "--json": True},
                                  ["--model", "m.gguf", "--profile", "gb10", "--context", "4096", "--json"], 0)
        self.assertEqual((report["schema"], report["prov"]), ("coreglass/model-roofline/v1", "modeled"))
        self.assertTrue(report["decode"])
        self.assertTrue(report["prefill"])

    def test_editable_calibration_path_and_list_work_through_the_runner(self):
        with gui.served() as (app, port):
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            (app.tools.folder / "local chip.json").write_text(json.dumps(
                {"name": "Custom device", "F": 2e12, "BW": 1e11, "tau_graph": 0.001}))
            by_key = self.matched(app, port, "roofline", {"--list": True, "--json": True}, ["--list", "--json"], 0)
            self.assertEqual(set(by_key), set(roofline.profiles()))
            self.assertEqual({p["vendor"] for p in by_key.values()}, {"amd", "apple", "intel", "nvidia"})
            report = self.matched(app, port, "roofline",
                                  {"--gpu": "local chip.json", "--flops": "1e9", "--bytes": "1e8",
                                   "--stages": "2", "--measured-ms": "3", "--json": True},
                                  ["--profile", "local chip.json", "--flops", "1e9", "--bytes", "1e8",
                                   "--stages", "2", "--measured-ms", "3", "--json"], 0)
            self.assertEqual((report["profile"]["name"], report["bound"], report["floor_ms"]), ("Custom device", "launch", 2))
            self.assertEqual(report["speedup_ceiling"], 1.5)
            for form, reason in (({"--list": True}, "--list takes only --json"),
                                 ({"--gpu": "b60", "--flops": "1e12", "--bytes": "1e9"}, "--context only applies to --model")):
                with self.subTest(form=form):
                    given = {**form, "--context": "4096"}
                    status, started = gui.call(port, "/api/tools/run", {"command": "roofline", "values": given},
                                               {"X-Coreglass-Key": app.key})
                    self.assertEqual(status, 200)
                    done = self.finish(app, started["id"])
                    self.assertEqual(done["code"], 2)
                    self.assertIn(reason, done["errors"])


@needs_node
class RooflineBrowser(unittest.TestCase):
    def test_model_and_kernel_cards_suggest_every_profile_without_restricting_the_input(self):
        with gui.served() as (_, port):
            _, catalog = gui.call(port, "/api/tools")
        markup = page(f"""
            menu={json.dumps(catalog)};
            showScreen(menu.screens.findIndex(s=>s.id==='model'));
            return find('#stage').innerHTML;
        """)
        selectors = re.findall(r'<input list="([^"]+)" data-f="--gpu"', markup)
        # The two primary fields and the list card's advanced --gpu alternative.
        self.assertEqual(len(set(selectors)), 3)
        for selector in selectors:
            (items,) = re.findall(rf'<datalist id="{re.escape(selector)}">(.*?)</datalist>', markup)
            self.assertEqual(re.findall(r'<option value="([^"]+)">', items), roofline.profiles())
        list_card = next(card for card in markup.split("</form>") if "Bundled roofline calibrations" in card)
        self.assertIn('data-f="--list" checked', list_card)

    def test_bounded_cache_is_not_mislabeled_as_uncaptured(self):
        model = next(r for r in bounds() if r["model"]["kv_bytes_per_token"] == 0)
        meter = next(r for r in meters() if r["kv_bytes_per_token"] == 0)
        a, b = (words(text) for text in shown(job(command="roofline", json=model), job(command="xray", json=meter)))
        self.assertIn("0 KB KV cache that a token adds beyond the sliding windows", a)
        self.assertIn("KV cache by context", a)
        self.assertIn("KV cache, bounded by the listed windows", b)
        self.assertIn("last 128 tokens", b)
