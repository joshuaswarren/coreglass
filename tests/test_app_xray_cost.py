"""The receipts that `xray` reads and the cost commands in the app, each from X-Ray or its form to the page of a user.

tests/test_gui_parity.py proves that every command, option and receipt type has a place in the app. These tests prove that
the answer arrives: shader logs with the name of the shader in front, and the counter gate that names it; decode A/B logs
with the runs that take a winner away; the cost multipliers of tco, tco-diff and a priced diff; and EXL3 K-slab results,
as soon as `xray` reads them.
"""

import html
import json
import re
import shutil
import time
import unittest
from importlib.util import find_spec
from pathlib import Path

import test_gui_parity as gui
from test_app_output import page, printed
from test_token_ab import run_log
from test_xray_tco import LLMPROBE

from coreglass import app as appmod
from coreglass import app_screens, app_tools, tco, xray
from coreglass.__main__ import build_parser

needs_node = unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
KEY = "X-Coreglass-Key"


def words(page):
    """The text of a page as a reader sees it."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))


def page_of(report):
    (page,) = gui.rendered([report])
    return page


def plain(value):
    """A report as the app gets it: through JSON."""
    return json.loads(json.dumps(value))


class Forms(unittest.TestCase):
    """A form of the app, filled in and run as the real command."""

    def run_form(self, command, values, files=()):
        with gui.served() as (app, port):
            folder = app.tools.folder
            folder.mkdir(parents=True, exist_ok=True)
            for name, content in dict(files).items():
                (folder / name).write_text(content if isinstance(content, str) else json.dumps(content))
            code, job = gui.call(port, "/api/tools/run", {"command": command, "values": values}, {KEY: app.key})
            self.assertEqual(code, 200, job)
            for _ in range(600):
                done = app.tools.status(job["id"])
                if not done["running"]:
                    return done
                time.sleep(0.05)
            self.fail(f"{command} did not end")

    def screens(self):
        with gui.served() as (_, port):
            return {s["id"]: [c["command"] for c in s["cards"]] for s in gui.call(port, "/api/tools")[1]["screens"]}


# -- shader logs with the name of the shader in front -------------------------------------------------------------------

AGX = "CS shader: {} instrs, {} alu, 4292 code size, {} gprs, 78 uniforms, 0 scratch, 1024 threads, 9 loops, 0:0 spills:fills"
NAMES = ("lse_base", "arg2_chunk", "nt k4s8")


def shader_log(registers, instructions=630):
    """The three ways in which a receipt script names a shader in front of its line."""
    return "\n".join(["-- lse_base: " + AGX.format(instructions, 410, registers), "-- arg2_chunk " + AGX.format(479, 363, 77),
                      "shaderdb nt k4s8 " + AGX.format(594, 410, 155)]) + "\n"


SHADER_LOGS = (("before.log", shader_log(49)), ("after.log", shader_log(71, 594)))


class ShaderNames(Forms):
    @staticmethod
    def in_xray():
        for name, text in SHADER_LOGS:
            (appmod.DATA / "xray" / name).write_text(text)

    @needs_node
    def test_a_named_log_opens_in_xray_with_its_names(self):
        with gui.served() as (_, port):
            self.in_xray()
            code, report = gui.call(port, "/api/xray/report?name=before.log")
        self.assertEqual((code, report["skipped"]), (200, []))
        text = words(page_of(report))
        for name in NAMES:
            self.assertIn(name, text)

    @needs_node
    def test_the_diff_of_x_ray_pairs_the_shaders_by_name(self):
        with gui.served() as (_, port):
            self.in_xray()
            code, diff = gui.call(port, "/api/xray/diff?before=before.log&after=after.log")
        self.assertEqual(code, 200, diff)
        counters = diff["kernel_counters"]
        self.assertEqual((counters["compared"], counters["in_order"]), (3, 0))
        self.assertEqual([(r["kernel"], r["paired_by"], r["counter"], r["before"], r["after"], r["change"]) for r in counters["rows"]],
                         [("lse_base", "name", "registers", 49, 71, "worse"), ("lse_base", "name", "instructions", 630, 594, "changed")])
        cells = re.findall(r"<td[^>]*>(.*?)</td>", page_of(diff))
        at = cells.index("Registers")
        self.assertEqual(cells[at - 1:at + 4], ["lse_base", "Registers", "49", "71", "+22 registers"])
        self.assertIn(">worse<", cells[at + 5])

    def test_the_counter_gate_of_the_form_names_the_shader(self):
        values = {"--diff": ["before.log", "after.log"], "--counter-gate": "5", "--json": True}
        done = self.run_form("xray", values, SHADER_LOGS)
        self.assertEqual((done["code"], done["line"]), (3, "coreglass xray --diff before.log after.log --counter-gate=5"))
        self.assertIn("counter-gate: 'lse_base' registers 49 -> 71 registers, worse by 44.9% (threshold 5)", done["errors"])
        self.assertEqual(done["json"]["kernel_counters"]["gate_worst"]["kernel"], "lse_base")
        done = self.run_form("xray", {**values, "--counter-gate": "50"}, SHADER_LOGS)
        self.assertEqual((done["code"], done["errors"]), (0, ""))

    def test_terminal_with_explicit_json_matches_the_typed_cli(self):
        receipt = str(gui.FIXTURES / "cuda-profile.json")
        code, stdout, stderr = printed("xray", "--term", "--json", receipt)
        self.assertEqual((code, stderr), (0, ""))
        values = {"paths": [receipt], "--term": True}
        result = self.run_form("xray", {**values, "--json": True})
        self.assertEqual((result["code"], result["errors"]), (code, stderr))
        self.assertEqual(result.get("json"), json.loads(stdout))
        self.assertIn("--json", result["line"])
        terminal = self.run_form("xray", {**values, "--json": False})
        self.assertNotIn("json", terminal)
        self.assertIn("coreglass x-ray:", terminal["text"])

    @needs_node
    def test_selecting_terminal_unchecks_json_but_json_can_be_selected_again(self):
        parser = build_parser()
        command = next(c for g in app_tools.catalog(parser) for c in g["commands"] if c["command"] == "xray")
        selected, explicit = page(f"""
            const c={json.dumps(command)};
            openStage('tool',()=>card(c));
            const controls=c.fields.map(f=>({{dataset:{{f:f.name}},value:'',checked:f.name==='--json'}}));
            find('#card0').querySelectorAll=()=>controls;
            const term=controls.find(e=>e.dataset.f==='--term'), json=controls.find(e=>e.dataset.f==='--json');
            const change=/<form[^>]* onchange="([^"]+)"/.exec(find('#stage').innerHTML);
            const choose=(e)=>new Function('event',change[1])({{target:e}});
            term.checked=true;
            choose(term);
            const selected=values(0);
            json.checked=true;
            choose(json);
            return [selected, values(0)];
        """)
        self.assertEqual((selected["--term"], selected["--json"]), (True, False))
        self.assertEqual((explicit["--term"], explicit["--json"]), (True, True))

    def test_the_shader_screen_has_the_counter_gate(self):
        self.assertEqual(self.screens().get("shaders"), ["xray", "agx-stats"])
        (shaders,) = [s for s in app_screens.SCREENS if s["id"] == "shaders"]
        self.assertIn("--counter-gate", shaders["cards"][0]["fields"])


# -- decode A/B logs ---------------------------------------------------------------------------------------------------

QUIET = run_log(("f", 17.8), ("o", 18.1), ("o", 18.08), ("f", 17.82))
SLOWED = run_log(("o", 18.063), ("f", 17.842), ("f", 17.881), ("o", 18.593), ("o", 18.060), ("f", 18.35),
                 ("f", 21.379, {"load": 8.42, "die": 110.9}), ("o", 18.015))


class DecodeAB(unittest.TestCase):
    def test_the_type_is_listed_now_that_xray_reads_it(self):
        self.assertNotIn("decode-ab", app_tools.COMING)
        with gui.served() as (_, port):
            types = {r["kind"]: r["name"] for r in gui.call(port, "/api/tools")[1]["receipts"]}
        self.assertEqual(types.get("decode-ab"), "Decode A/B log")

    @needs_node
    def test_a_log_opens_in_xray_with_the_runs_that_take_the_winner_away(self):
        with gui.served() as (_, port):
            (appmod.DATA / "xray" / "ab.log").write_text(SLOWED)
            code, report = gui.call(port, "/api/xray/report?name=ab.log")
        self.assertEqual((code, report["skipped"]), (200, []))
        self.assertEqual({a["tool_kind"].split(":")[1] for a in report["attribution"]}, {"decode-ab"})
        text = words(page_of(report))
        self.assertEqual((sum("slowed:" in f for f in report["flags"]), sum("no winner between" in f for f in report["flags"])), (3, 1))
        for flag in report["flags"]:
            self.assertIn(flag, text)
        self.assertIn("decode 7, arm f: slowed: chat took 21.379 ms per token, 19.8% over the fastest of its arm", text)
        for row in (*report["attribution"], *report["compile"]):
            self.assertIn(row["label"], text)
            self.assertIn(row["note"], text)
        self.assertIn("18.061", text)

    @needs_node
    def test_a_quiet_log_has_a_ratio_and_no_flag(self):
        with gui.served() as (_, port):
            (appmod.DATA / "xray" / "ab.log").write_text(QUIET)
            _, report = gui.call(port, "/api/xray/report?name=ab.log")
        self.assertEqual(report["flags"], [])
        text = words(page_of(report))
        self.assertIn("decode chat, arm o / arm f", text)
        self.assertIn("arm o is faster in 0 of 4 pairs", text)

    @needs_node
    def test_two_logs_are_compared_arm_by_arm(self):
        with gui.served() as (_, port):
            for name, log in (("quiet.log", QUIET), ("slowed.log", SLOWED)):
                (appmod.DATA / "xray" / name).write_text(log)
            code, diff = gui.call(port, "/api/xray/diff?before=quiet.log&after=slowed.log")
        self.assertEqual(code, 200, diff)
        moved = {r["label"]: (r["before"], r["after"]) for r in diff["deltas"]}
        self.assertEqual((moved["decode chat, arm f"], moved["decode chat, arm o"]), ((17.81, 18.116), (18.09, 18.061)))
        text = words(page_of(diff))
        for number in ("17.81", "18.116", "18.09", "18.061"):
            self.assertIn(number, text)


# -- cost multipliers ---------------------------------------------------------------------------------------------------

REFS = ["h100_sxm", "rx_9070"]


class Cost(Forms):
    def test_the_cost_screen_has_all_three_commands(self):
        self.assertEqual(self.screens().get("cost"), ["tco", "tco-diff", "xray"])

    @needs_node
    def test_the_multiplier_against_each_reference_is_on_the_page(self):
        done = self.run_form("tco", {"--tok-s": "50", "--device": "apple_m2_max", "--ref": REFS, "--json": True})
        self.assertEqual((done["code"], done["line"]), (0, "coreglass tco --tok-s=50 --device=apple_m2_max --ref=h100_sxm --ref=rx_9070 --json"))
        (row,) = done["json"]["rows"]
        want = tco.tco_row(50.0, "apple_m2_max", refs=REFS)
        self.assertEqual(done["json"]["refs"], REFS)
        self.assertEqual({d: row["vs"][d]["effective_cluster_cost_multiplier"] for d in REFS},
                         {d: want["vs"][d]["effective_cluster_cost_multiplier"] for d in REFS})
        page = page_of(done["json"])
        heads, cells = re.findall(r"<th>(.*?)</th>", page), re.findall(r"<td[^>]*>(.*?)</td>", page)
        for device in REFS:
            self.assertEqual(cells[heads.index(f"times the tokens per $ of {device}")], str(row["vs"][device]["effective_cluster_cost_multiplier"]))
        self.assertIn(done["json"]["assumptions"]["multiplier"], words(page))

    def test_the_price_of_power_and_the_hours_change_the_multiplier(self):
        base = self.run_form("tco", {"--tok-s": "50", "--device": "apple_m2_max", "--ref": ["h100_sxm"], "--json": True})["json"]
        for option, value in (("--usd-per-kwh", "0.60"), ("--amortization-hours", "8760")):
            with self.subTest(option=option):
                done = self.run_form("tco", {"--tok-s": "50", "--device": "apple_m2_max", "--ref": ["h100_sxm"], option: value, "--json": True})
                self.assertEqual(done["code"], 0, done)
                self.assertEqual(done["json"]["assumptions"][option[2:].replace("-", "_")], float(value))
                self.assertNotEqual(done["json"]["rows"][0]["vs"], base["rows"][0]["vs"])

    @needs_node
    def test_a_rate_that_fell_trips_the_gate_of_tco_diff(self):
        receipts = {f"{name}.json": plain(tco.tco_receipt([tco.tco_row(rate, "apple_m2_max")])) for name, rate in (("base", 50.0), ("new", 40.0))}
        values = {"baseline": "base.json", "candidate": "new.json", "--json": True}
        done = self.run_form("tco-diff", {**values, "--fail-on-regression": "5"}, receipts)
        self.assertEqual(done["code"], 3, done)
        (row,) = done["json"]["rows"]
        self.assertEqual((row["status"], done["json"]["ok"]), ("regressed", False))
        worst = done["json"]["worst_regression_pct"]
        self.assertEqual(worst, row["deltas"]["tokens_per_dollar_pct"])
        self.assertAlmostEqual(worst, -20.0, delta=1e-5)
        text = words(page_of(done["json"]))
        for shown in ("regressed", "apple_m2_max", f"worst_regression_pct {worst}"):
            self.assertIn(shown, text)
        self.assertEqual(self.run_form("tco-diff", {**values, "--fail-on-regression": "25"}, receipts)["code"], 0)

    @needs_node
    def test_a_diff_is_priced_on_one_device_or_on_two(self):
        files = {"probe.json": LLMPROBE}
        same = self.run_form("xray", {"--diff": ["probe.json", "probe.json"], "--device": ["gb10"], "--json": True}, files)
        self.assertEqual((same["code"], same["line"]), (0, "coreglass xray --diff probe.json probe.json --device=gb10"))
        self.assertEqual(same["json"]["tco"]["rows"][0]["reading"], "same speed, same tokens per $")
        self.assertIn("same speed, same tokens per $", words(page_of(same["json"])))
        two = self.run_form("xray", {"--diff": ["probe.json", "probe.json"], "--device": ["gb10", "rx9070"], "--usd-per-kwh": "0", "--json": True}, files)
        (row,) = two["json"]["tco"]["rows"][:1]
        self.assertEqual((two["code"], row["before"]["device"], row["after"]["device"], two["json"]["tco"]["assumptions"]["usd_per_kwh"]),
                         (0, "gb10", "rx_9070", 0.0))
        text = words(page_of(two["json"]))
        for shown in (row["reading"], str(row["multiplier"]), "rx_9070"):
            self.assertIn(shown, text)


# -- EXL3 K-slabs: in the app when coreglass/exl3_kernels.py is there ---------------------------------------------------

# The JSON that exl3_kslab_ab_bench.py writes: 600 MiB fits one slab, 606 MiB does not, and its single pass is slow.
KSLAB = {"provenance": "p", "device": "{'device_name': 'AMD Radeon RX 9070 (RADV GFX1201)'}", "slab_mb": "auto", "rows": [
    {"shape": shape, "bit_diffs": 0, "single_gb_s": -1, "samples_us": {"A": [single - 5, single, single + 9], "B": [slab]}}
    for shape, single, slab in (("2560x245760x8", 990.0, 991.0), ("2560x248320x8", 1150.0, 1000.0))]}
with_exl3 = unittest.skipUnless(find_spec("coreglass.exl3_kernels"), "xray reads EXL3 results when coreglass/exl3_kernels.py is there")


class Exl3(Forms):
    @with_exl3
    @needs_node
    def test_a_k_slab_result_opens_in_xray_with_both_arms(self):
        with gui.served() as (_, port):
            (appmod.DATA / "xray" / "kslab.json").write_text(json.dumps(KSLAB))
            code, report = gui.call(port, "/api/xray/report?name=kslab.json")
        self.assertEqual((code, report["skipped"], report["flags"]), (200, [], []))
        self.assertEqual({a["tool_kind"].split(":")[1] for a in report["attribution"]}, {"exl3-kslab-bench"})
        text = words(page_of(report))
        for row in (*report["attribution"], *report["headroom"]):
            self.assertIn(row["label"], text)
            self.assertIn(row["note"], text)
        self.assertIn("EXL3 GEMV, 2560 in, 248320 out, 8 bits, K-slabs", text)
        self.assertIn("2 slabs, 1000.0 us, -13.04% time: faster", text)

    @with_exl3
    def test_the_card_of_the_screen_reads_a_result(self):
        done = self.run_form("xray", {"paths": ["kslab.json"], "--top": "3", "--json": True}, {"kslab.json": KSLAB})
        self.assertEqual((done["code"], done["errors"], done["line"]), (0, "", "coreglass xray --json --top=3 -- kslab.json"))
        self.assertEqual({a["tool_kind"].split(":")[1] for a in done["json"]["attribution"]}, {"exl3-kslab-bench"})

    def test_the_screen_is_there_only_with_the_module(self):
        cards = self.screens().get("exl3")
        self.assertEqual(cards, ["xray", "xray"] if find_spec("coreglass.exl3_kernels") else None)

    def test_the_types_are_listed_only_when_xray_reads_them(self):
        made = gui.receipt_types(Path(xray.__file__).read_text())[0]
        with gui.served() as (_, port):
            listed = {r["kind"] for r in gui.call(port, "/api/tools")[1]["receipts"]}
        for kind in ("exl3-kslab-bench", "sandwich-norm-bench"):
            self.assertEqual(kind in listed, kind in made, kind)


if __name__ == "__main__":
    unittest.main()
