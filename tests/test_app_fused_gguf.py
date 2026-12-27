"""fused-pass and inspect-gguf in the app: a screen for each, and a view that starts with the verdict (#17041).

No test here starts the app: the screens are read from the registry and the views are run on reports of the commands.
"""

import html as htmllib
import shutil
import tempfile
import unittest
from pathlib import Path

import test_gui_parity as gui
from test_fused_pass import sweep
from test_model_stats import QWEN_MD, make_gguf

from coreglass import app_fused_gguf, app_screens, app_tools, fused_pass, gguf_inspect
from coreglass.__main__ import build_parser

COMMANDS = {name for name, _ in app_tools.leaves(build_parser())}
FUSED = {"fused-pass report", "fused-pass model", "fused-pass run"}
# The longest tau (M=6) is not the fastest (M=1), and the round time steps up at M=4.
STAIRS = sweep([4.8, 5.0, 5.1, 6.4, 6.5, 7.9], taus=[6.1, 6.6, 6.9, 7.1, 7.3, 7.4])


def cards(have):
    return {s["id"]: [c["command"] for c in s["cards"]] for s in app_screens.screens(have)}


def with_hole():
    doc = sweep([4.8, 5.0, 5.1, 6.4, 6.5, 7.9], taus=[6.1, 6.6, 6.9, 7.1, 7.3, 7.4])
    del doc["cells"][2]
    return fused_pass.analyze([doc])


def gguf_report(metadata):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.gguf"
        path.write_bytes(make_gguf(metadata, []))
        return gguf_inspect.inspect(path)


class Screens(unittest.TestCase):
    def test_both_screens_are_in_the_registry(self):
        self.assertIn(app_fused_gguf, app_screens.MODULES)
        found = cards(COMMANDS)
        self.assertEqual(set(found["fused"]), FUSED)
        self.assertEqual(found["gguf"], ["inspect-gguf"])

    def test_the_fused_pass_screen_is_only_there_when_the_command_is(self):
        found = cards(COMMANDS - FUSED)
        self.assertNotIn("fused", found)
        self.assertIn("gguf", found)

    def test_a_card_is_kept_for_each_fused_pass_command_that_is_there(self):
        self.assertEqual(cards(COMMANDS - {"fused-pass run", "fused-pass model"})["fused"], ["fused-pass report"])

    def test_no_option_of_inspect_gguf_is_folded_away(self):
        (card,) = app_fused_gguf.SCREENS[1]["cards"]
        self.assertEqual(set(card["fields"]), set(app_tools.options(dict(app_tools.leaves(build_parser()))["inspect-gguf"])))


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class FusedPassView(unittest.TestCase):
    def test_the_ridge_and_the_cliffs_of_each_slice_are_shown(self):
        report = fused_pass.analyze([STAIRS])
        (found,) = report["slices"]
        (html,) = gui.rendered([report])
        self.assertIn('<div class="res "><b>0</b><span>findings</span></div>', html)
        self.assertIn("<b>1</b><span>slice: one context and one number of requests</span>", html)
        self.assertTrue(found["cliffs"])
        row = [found["context"], found["b_req"], f"{found['ridge_m']}{'' if found['ridge_crossed'] else '+'}", found["shape"],
               ", ".join(map(str, found["cliffs"])), f"M={found['best_tau_m']}", f"M={found['best_m']}"]
        self.assertIn("".join(f'<td class="">{c}</td>' for c in row), html)

    def test_a_longer_tau_that_is_slower_is_said_in_words(self):
        report = fused_pass.analyze([STAIRS])
        (found,) = report["slices"]
        self.assertNotEqual(found["best_m"], found["best_tau_m"])
        (html,) = gui.rendered([report])
        self.assertIn(f"M={found['best_tau_m']} accepts {found['tau_gain_pct']:.1f}% more than M={found['best_m']} "
                      f"but gives {found['tok_s_loss_pct']:.1f}% fewer tok/s", html)

    def test_each_measured_round_has_a_row(self):
        report = fused_pass.analyze([STAIRS])
        (html,) = gui.rendered([report])
        for row in report["slices"][0]["rows"]:
            self.assertIn(f'<td class="">{row["m"]}</td><td class="">{row["round_ms"]:.4g}</td>', html)
            self.assertIn(f'<td class="">{row["tau"]:.4g}</td><td class="">{row["tok_s"]:.4g}</td>', html)

    def test_of_several_slices_the_largest_loss_is_the_one_named(self):
        mild = sweep([4.8, 4.9, 5.0], taus=[6.1, 6.15, 6.2], b_req=2)
        report = fused_pass.analyze([{**STAIRS, "cells": STAIRS["cells"] + mild["cells"]}])
        apart = [s for s in report["slices"] if s["best_m"] != s["best_tau_m"]]
        self.assertEqual(len(apart), 2)
        worst = max(apart, key=lambda s: s["tok_s_loss_pct"])
        self.assertEqual(worst["b_req"], 1)
        (html,) = gui.rendered([report])
        self.assertIn("the longest tau is not the fastest in 2 of 2 rows. Largest loss: context 1024, 1 request, where "
                      f"M={worst['best_tau_m']} accepts {worst['tau_gain_pct']:.1f}% more", html)

    def test_a_cliff_is_marked_in_its_row_and_no_other_step_is(self):
        report = fused_pass.analyze([STAIRS])
        (found,) = report["slices"]
        (html,) = gui.rendered([report])
        self.assertEqual(html.count('<td class="hot">'), len(found["cliffs"]))
        for row in found["rows"]:
            if row["m"] in found["cliffs"]:
                self.assertIn(f'<td class="hot">+{row["step_pct"]:.1f}% cliff</td>', html)

    def test_a_modeled_sweep_says_that_its_times_are_floors(self):
        report = fused_pass.analyze([STAIRS])
        (measured,) = gui.rendered([report])
        self.assertNotIn("floors, not measurements", measured)
        report["sweeps"][0].update(prov="modeled", unmodeled=["the sampler", "the tokenizer"])
        (html,) = gui.rendered([report])
        self.assertIn("floors, not measurements. Not modeled: the sampler; the tokenizer", html)

    def test_a_shape_that_the_command_could_not_name_is_not_shown_as_missing(self):
        report = fused_pass.analyze([STAIRS])
        report["slices"][0]["shape"] = None
        (html,) = gui.rendered([report])
        self.assertIn('<td class="">noise, or no step</td>', html)

    def test_a_hole_in_the_sweep_is_shown_first(self):
        report = with_hole()
        (finding,) = report["findings"]
        (html,) = gui.rendered([report])
        self.assertIn('<div class="res warn"><b>1</b><span>finding</span></div>', html)
        self.assertIn(f'<div class="why"><b>hole</b> · {finding["detail"]}</div>', html)
        self.assertLess(html.index('class="why"'), html.index("<table"))

    def test_a_report_without_slices_says_so(self):
        report = {**fused_pass.analyze([STAIRS]), "slices": [], "contexts": []}
        (html,) = gui.rendered([report])
        self.assertIn("no cell of these sweeps was timed, so there is no ridge to report", html)


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class GgufView(unittest.TestCase):
    def test_without_a_file_only_the_canary_ran_and_the_view_says_so(self):
        report = gguf_inspect.inspect()
        (html,) = gui.rendered([report])
        self.assertIn("no file was given: only the canary ran", html)
        self.assertIn('<div class="res "><b>passed</b><span>RMSNorm canary</span></div>', html)
        self.assertIn(htmllib.escape(report["rmsnorm_canary"]["detail"]), html)

    def test_the_header_of_a_file_is_shown(self):
        report = gguf_report(QWEN_MD)
        (html,) = gui.rendered([report])
        self.assertIn(f"<th>metadata_keys</th><td>{report['header']['metadata_keys']}</td>", html)
        self.assertIn('<div class="res "><b>0</b><span>findings</span></div>', html)

    def test_a_finding_is_shown_first_with_its_rule(self):
        report = gguf_report({**QWEN_MD, "general.file_type": (4, 999)})
        (finding,) = report["findings"]
        (html,) = gui.rendered([report])
        self.assertIn('<div class="res warn"><b>1</b><span>finding</span></div>', html)
        self.assertIn(f'<div class="why"><b>{finding["rule"]}</b> · {finding["detail"]}</div>', html)
        self.assertLess(html.index('class="why"'), html.index("<table"))

    def test_a_canary_outside_its_band_is_marked(self):
        report = gguf_inspect.inspect()
        report = {**report, "ok": False, "rmsnorm_canary": {**report["rmsnorm_canary"], "ok": False}}
        (html,) = gui.rendered([report])
        self.assertIn('<div class="res warn"><b>FAILED</b><span>RMSNorm canary</span></div>', html)


if __name__ == "__main__":
    unittest.main()
