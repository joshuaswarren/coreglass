"""fused-pass: ridge, cliffs and tau against tok/s of a self-speculative verify-and-draft pass (Workbook #328).

fusespec-fig3.json and fusespec-fig9.json hold the points of Figures 3 and 9 of arXiv 2612.37709v1, read from the
vector plots. The numbers these tests expect of them are the ones the paper prints."""

import contextlib
import io
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import __main__ as cli
from coreglass import fused_pass as fp
from coreglass import guards, roofline

FIXTURES = Path(__file__).parent / "fixtures" / "fused-pass"
GPU = {"name": "Unit GPU", "F": 1e12, "BW": 1e11}
# 1 GB of weights, 1 G parameters: 10 ms to read, 2 ms of compute for each row
STATS = {"file": "/private/dir/m.gguf", "model": "unit", "per_token_bytes": 10**9, "per_token_params": 10**9,
         "kv_bytes_per_token": 0, "dims": {}, "assumptions": [], "unmodeled": []}


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main(["fused-pass", *argv])
        except SystemExit as exc:
            return exc.code, out.getvalue(), err.getvalue()
    raise AssertionError("fused-pass exits explicitly")


def sweep(rounds, taus=None, b_req=1, context=1024, **extra):
    taus = taus or [None] * len(rounds)
    return {"device": "d", "model": "m", **extra,
            "cells": [{"m": i + 1, "b_req": b_req, "context": context, "round_ms": ms, "tau": tau}
                      for i, (ms, tau) in enumerate(zip(rounds, taus, strict=True))]}


def one(doc, **kw):
    (found,) = fp.analyze([doc], **kw)["slices"]
    return found


def kinds(report):
    return [f["kind"] for f in report["findings"]]


class PublishedCurves(unittest.TestCase):
    def test_figure_3_points_match_the_gains_printed_on_the_figure(self):
        rows = one(fp.load(FIXTURES / "fusespec-fig3.json")[0])["rows"]
        ms, tau = [r["round_ms"] for r in rows], [r["tau"] for r in rows]
        self.assertEqual([round(100 * (ms[7] / ms[i] - 1)) for i in (0, 4)], [57, 34])
        self.assertEqual(round(100 * (tau[7] / tau[4] - 1), 1), 1.2)

    def test_figure_3_the_longest_acceptance_is_not_the_fastest(self):
        s = one(fp.load(FIXTURES / "fusespec-fig3.json")[0])
        self.assertEqual((s["best_tau_m"], s["best_m"], s["ridge_m"], s["cliffs"]), (8, 2, 4, [3, 6, 8]))
        self.assertAlmostEqual(s["tok_s_loss_pct"], 28.4, places=1)
        self.assertAlmostEqual(s["tau_gain_pct"], 10.8, places=1)

    def test_figure_8_tau_grows_much_more_than_the_speed(self):
        # "increases acceptance per target forward by 20-25% and decoding throughput by 1.5-4.8%". The figure prints tau
        # and the speedup over plain decoding, so tau / speedup is the round in units of one plain decode step.
        for context, one_draft, selected, gains in ((16384, (4.64, 3.80), (5.79, 3.98), (24.8, 4.7)),
                                                    (32768, (4.11, 3.34), (4.92, 3.39), (19.7, 1.5))):
            doc = sweep([t / x for t, x in (one_draft, selected)], [one_draft[0], selected[0]], context=context,
                        ar=[{"b_req": 1, "context": context, "round_ms": 1.0}])
            a, b = one(doc)["rows"]
            self.assertAlmostEqual(b["speedup"], selected[1])
            self.assertAlmostEqual(100 * (b["tau"] / a["tau"] - 1), gains[0], places=1)
            self.assertAlmostEqual(100 * (b["tok_s"] / a["tok_s"] - 1), gains[1], places=1)

    def test_figure_9_the_hybrid_is_a_ramp_and_the_others_are_stairs(self):
        report = fp.analyze(fp.load(FIXTURES / "fusespec-fig9.json"))
        found = {s["model"].split(" ")[0]: (s["ridge_m"], s["shape"], s["cliffs"]) for s in report["slices"]}
        # the paper gives Qwen3.8-27B M in {1, 2} and says the others hold their latency up to M = 2 to 3
        self.assertEqual(found, {"Qwen3-8B": (3, "stairs", [4]), "Qwen3-14B": (3, "stairs", [3, 5]),
                                 "Qwen3.8-27B": (2, "ramp", []), "Gemma4-26B-A4B": (3, "stairs", [4])})
        self.assertTrue(report["ok"])

    def test_a_step_on_the_free_limit_is_free_and_so_is_a_faster_pass(self):
        def step(before, after):
            return fp._step(*({"round_ms": sum(t) / len(t), "times": t} for t in (before, after)), 3)["step"]

        self.assertEqual([step([100], [103]), step([100], [103.1])], ["free", "paid"])
        self.assertEqual(step([10, 10.1], [5, 5.1]), "free")  # the runs do not overlap, so this is not noise
        self.assertEqual([step([10, 11], [10.9, 12]), step([10, 11], [11.1, 12])], ["noise", "paid"])

    def test_a_curve_without_tau_gives_no_throughput(self):
        report = fp.analyze(fp.load(FIXTURES / "fusespec-fig9.json"))
        for s in report["slices"]:
            self.assertEqual((s["best_m"], s["best_tau_m"], {r["tok_s"] for r in s["rows"]}), (None, None, {None}))
        self.assertIsNone(report["contexts"][0]["best"])
        self.assertIn("no tau", fp.describe(report))


class Sweeps(unittest.TestCase):
    def test_throughput_break_even_and_rows(self):
        s = one({**sweep([10.0, 20.0], [4.0, 6.0], b_req=2), "proposal": 8})
        a, b = s["rows"]
        self.assertEqual((a["rows"], b["rows"]), (32, 48))  # 2 requests x 8 rows x (1 + M)
        self.assertEqual((a["tok_s"], a["tok_s_total"], b["tok_s"]), (400.0, 800.0, 300.0))
        self.assertEqual((s["best_m"], s["best_tau_m"]), (1, 2))
        self.assertAlmostEqual(b["break_even_tau"], 8.0)  # what M=2 would have to accept to be as fast

    def test_ridge_at_the_end_of_the_sweep_is_open(self):
        s = one(sweep([10, 10.1, 10.2]))
        self.assertEqual((s["ridge_m"], s["ridge_crossed"], s["shape"], s["cliffs"]), (3, False, "flat", []))
        self.assertIn("     3+  ", fp.describe(fp.analyze([sweep([10, 10.1, 10.2])])))

    def test_the_ridge_follows_the_spec_cliff_guard(self):
        for rounds in ([10, 5, 11], [10, 10.5, 11.6], [10, 9, 10.3, 10.4], [10, 11.4, 11.5]):
            found = one(sweep(rounds))
            ok, reasons = guards.spec_verify_cliff([{"batch": i + 1, "ms": ms} for i, ms in enumerate(rounds)],
                                                   widths=range(1, len(rounds) + 1))
            with self.subTest(rounds=rounds):
                self.assertEqual(found["ridge_crossed"], not ok)
                self.assertIn(f"B={found['ridge_m'] + 1}:" if not ok else "", (reasons or [""])[0])

    def test_a_sweep_may_start_above_one_draft(self):
        doc = sweep([10, 11, 12, 13])
        doc["cells"] = doc["cells"][2:]
        report = fp.analyze([doc])
        self.assertEqual((report["ok"], report["slices"][0]["ridge_m"]), (True, 4))

    def test_the_limits_are_settings(self):
        doc = sweep([10, 10.5, 11.6])
        self.assertEqual((one(doc)["ridge_m"], one(doc)["shape"]), (2, "ramp"))
        self.assertEqual((one(doc, ridge_pct=20)["ridge_m"], one(doc, free_pct=6)["cliffs"]), (3, [3]))
        for bad in ({"ridge_pct": 0}, {"free_pct": -1}, {"ridge_pct": float("nan")}):
            with self.assertRaises(ValueError):
                fp.analyze([doc], **bad)

    def test_a_cliff_costs_twice_the_step_before(self):
        # paid at every step, and still the third draft is where it breaks
        self.assertEqual((one(sweep([10, 11, 13]))["shape"], one(sweep([10, 11, 13]))["cliffs"]), ("ramp", [3]))
        self.assertEqual(one(sweep([10, 11, 12.9]))["cliffs"], [])
        self.assertEqual(one(sweep([10, 9.9, 11]))["cliffs"], [3])  # after a step that got faster
        self.assertEqual(one(sweep([100, 100.1, 100.5]))["cliffs"], [])  # four times as much, but free

    def test_a_step_inside_the_noise_is_neither_free_nor_paid(self):
        s = one(sweep([[10, 11, 12], [11, 12, 13], [20, 21, 22]]))
        self.assertEqual([r["step"] for r in s["rows"]], [None, "noise", "paid"])
        self.assertEqual((s["shape"], s["cliffs"]), (None, []))

    def test_holes_and_failed_cells_are_findings(self):
        doc = sweep([10, 11, 12, 13], [1, 2, 3, 4])
        del doc["cells"][1]
        report = fp.analyze([doc])
        self.assertEqual((kinds(report), report["ok"]), (["hole"], False))
        self.assertIsNone(report["slices"][0]["rows"][1]["step"])  # M=3 has no M=2 to compare with
        doc = sweep([10, 11, 12])
        doc["cells"][2] = {"m": 3, "b_req": 1, "context": 1024, "round_ms": None, "error": "exit code 1"}
        report = fp.analyze([doc])
        self.assertEqual(kinds(report), ["failed-cell"])
        self.assertEqual([r["m"] for r in report["slices"][0]["rows"]], [1, 2])

    def test_a_group_where_every_cell_failed_is_only_a_finding(self):
        doc = sweep([10, 11])
        doc["cells"] += [{"m": 1, "b_req": 8, "context": 1024, "round_ms": None, "error": "exit code 1"}]
        report = fp.analyze([doc])
        self.assertEqual((len(report["slices"]), kinds(report)), (1, ["failed-cell"]))
        doc["cells"] = doc["cells"][2:]
        self.assertIn("failed-cell", fp.describe(fp.analyze([doc])))

    def test_the_request_axis(self):
        docs = sweep([10, 11], [4, 5])
        docs["cells"] += sweep([11, 20], [4, 5], b_req=2)["cells"] + sweep([20, 40], [4, 5], b_req=3)["cells"]
        (found,) = fp.analyze([docs])["contexts"]
        self.assertEqual(found["ridge_b_req"], {"1": 2, "2": 1})
        self.assertEqual((found["best"]["m"], found["best"]["b_req"]), (1, 2))  # 2 x 4 tokens in 11 ms
        self.assertAlmostEqual(found["best"]["tok_s_total"], 8000 / 11)

    def test_input_that_cannot_be_a_sweep_is_refused(self):
        good = sweep([10, 11], [2, 3])
        bad = [{**good, "schema": "coreglass/spc/v1"}, {**good, "device": " "}, {**good, "cells": []}, [], {**good, "proposal": 0},
               sweep([10, 0]), sweep([10, "11"]), sweep([10, []]), sweep([10, True]), sweep([10, 11], [2, 17.5]),
               sweep([10, 11], [2, 0]), sweep([10], b_req=0), sweep([10], context=1.5),
               {**good, "cells": good["cells"] * 2}, {**good, "ar": [1]},
               {**good, "cells": [{**good["cells"][0], "state_ms": "1"}]}]
        for doc in bad:
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                fp.analyze([doc])
        with self.assertRaises(ValueError):
            fp.analyze([])

    def test_a_baseline_error_is_never_read_as_a_time(self):
        report = fp.analyze([sweep([10, 11], [2, 3], ar=[{"b_req": 1, "context": 1024, "error": 7}])])
        self.assertEqual((kinds(report), report["slices"][0]["rows"][0]["speedup"]), (["failed-baseline"], None))

    def test_two_runs_of_one_model_and_device_stay_apart(self):
        report = fp.analyze([sweep([10, 11], [2, 3]), sweep([5, 6], [2, 3])])
        self.assertEqual([(s["sweep"], s["rows"][0]["round_ms"]) for s in report["slices"]], [(0, 10), (1, 5)])
        first, second = fp.describe(report).split("\n\n")
        self.assertIn("272.7", first)  # 3 tokens in 11 ms
        self.assertIn("500", second)


class RooflineModel(unittest.TestCase):
    def cells(self, stats=STATS, gpu=GPU, **kw):
        kw = {"drafts": (1, 2, 3), "requests": (1,), "contexts": (1000,), "proposal": 1, **kw}
        doc = fp.model_sweep(gpu, stats, **kw)
        return doc, {(c["context"], c["b_req"], c["m"]): c for c in doc["cells"]}

    def test_memory_and_compute_time_by_hand(self):
        _, cells = self.cells(drafts=(1, 4, 5))
        self.assertEqual([(cells[1000, 1, m]["round_ms"], cells[1000, 1, m]["bound"]) for m in (1, 4, 5)],
                         [(10.0, "memory"), (10.0, "balanced"), (12.0, "compute")])  # 2, 5 and 6 rows of 2 ms

    def test_drafts_share_the_kv_cache_and_requests_do_not(self):
        _, cells = self.cells({**STATS, "kv_bytes_per_token": 10**5}, {**GPU, "F": 1e15}, requests=(1, 2))
        # 1 GB of weights and 0.1 GB of KV cache for each request at 100 GB/s
        self.assertEqual({round(cells[1000, 1, m]["round_ms"], 6) for m in (1, 2, 3)}, {11.0})
        self.assertAlmostEqual(cells[1000, 2, 1]["round_ms"], 12.0)

    def test_each_draft_and_request_moves_its_own_recurrent_state(self):
        hybrid = {**STATS, "recurrent": {"layers": 3, "state_bytes": 5 * 10**7}}
        fast = {**GPU, "F": 1e15}
        doc, cells = self.cells(hybrid, fast, requests=(1, 2))
        # 2 x 50 MB for the proposal and for each draft: 1 ms
        self.assertEqual([round(cells[1000, 1, m]["round_ms"], 6) for m in (1, 2, 3)], [12.0, 13.0, 14.0])
        self.assertEqual([round(cells[1000, 2, m]["state_ms"], 6) for m in (1, 2, 3)], [4.0, 6.0, 8.0])
        self.assertEqual((one({**doc, "cells": doc["cells"][:3]})["shape"], doc["recurrent_layers"]), ("ramp", 3))
        plain, _ = self.cells(STATS, fast)
        self.assertEqual(one(plain)["shape"], "flat")
        self.assertNotIn("state_ms", plain["cells"][0])

    def test_the_compute_cliff_shows_through_the_ramp_of_a_hybrid(self):
        # 0.4 ms of state a draft and 10.8 ms at M=1; from 6 rows on, compute takes 2 ms a row
        hybrid = {**STATS, "recurrent": {"layers": 3, "state_bytes": 2 * 10**7}}
        doc, cells = self.cells(hybrid, drafts=tuple(range(1, 8)))
        self.assertEqual([round(c["round_ms"], 6) for c in doc["cells"]], [10.8, 11.2, 11.6, 12.0, 12.4, 14.0, 16.0])
        s = one(doc)
        self.assertEqual((s["shape"], s["cliffs"], s["ridge_m"]), ("ramp", [6], 5))
        self.assertEqual(cells[1000, 1, 6]["bound"], "compute")

    def test_the_request_count_where_the_state_alone_makes_drafts_paid(self):
        hybrid = {**STATS, "recurrent": {"layers": 3, "state_bytes": 10**7}}  # 0.2 ms a draft and request, 10 ms of weights
        doc, _ = self.cells(hybrid, {**GPU, "F": 1e15}, requests=(1, 2, 3))
        report = fp.analyze([doc])
        self.assertEqual(report["contexts"][0]["state_cliff_b_req"], 2)
        self.assertIn("recurrent state: 0.2 ms for each draft and request; it alone makes the first extra draft cost more than 3% "
                      "from 2 requests at context 1000", fp.describe(report))
        slow, _ = self.cells(hybrid, requests=(8,))  # compute sets the time, so the state does not
        report = fp.analyze([slow])
        self.assertIsNone(report["contexts"][0]["state_cliff_b_req"])
        self.assertIn("alone it never makes the first extra draft cost more", fp.describe(report))

    def test_attention_over_the_context_counts_only_attention_layers(self):
        dims = {"heads": 2, "head_dim": 10, "layers": 5}
        stats = {**STATS, "per_token_bytes": 1, "dims": dims, "recurrent": {"layers": 4, "state_bytes": None}}
        doc, cells = self.cells(stats)
        # one attention layer: 4 x 2 heads x 10 x 1000 tokens = 80 kFLOP a row on top of 2 GFLOP
        self.assertAlmostEqual(cells[1000, 1, 1]["round_ms"], 2 * (2e9 + 8e4) / 1e12 * 1e3)
        self.assertFalse(any("attention over" in u for u in doc["unmodeled"]))

    def test_more_rows_read_more_experts(self):
        moe = {**STATS, "per_token_bytes": 10**9 + 10**8, "expert_bytes": 4 * 10**8, "dims": {"experts": 4, "experts_used": 1}}
        doc, cells = self.cells(moe, {**GPU, "F": 1e15})
        # 2 rows read 1 - 0.75^2 of the experts, 4 rows 1 - 0.75^4
        for m in (1, 3):
            self.assertAlmostEqual(cells[1000, 1, m]["round_ms"], (1e9 + 4e8 * (1 - 0.75 ** (1 + m))) / 1e11 * 1e3)
        self.assertTrue(any("experts" in a for a in doc["assumptions"]))

    def test_an_empty_grid_is_refused(self):
        for key in ("drafts", "requests", "contexts"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.cells(**{key: ()})

    def test_missing_shapes_are_named_and_private_paths_stay_out(self):
        doc, _ = self.cells({**STATS, "kv_bytes_per_token": None, "model": None})
        self.assertTrue(any("KV cache reads" in u for u in doc["unmodeled"]))
        self.assertTrue(any("attention over" in u for u in doc["unmodeled"]))
        self.assertEqual(doc["model"], "m.gguf")
        self.assertNotIn("private", json.dumps(doc))

    def test_tau_of_one_device_gives_ceilings_on_another(self):
        measured = sweep([10, 11, 12], [2.0, 3.0, 3.1], context=1000)
        doc, cells = self.cells(STATS, {**GPU, "F": 1e15}, tau=fp.tau_curve([measured]), contexts=(1000, 2000), proposal=4)
        self.assertEqual([cells[1000, 1, m]["tau"] for m in (1, 2, 3)], [2.0, 3.0, 3.1])
        self.assertNotIn("tau", cells[2000, 1, 1])  # not measured at this context, so not filled in
        report = fp.analyze([doc])
        self.assertEqual([s["best_m"] for s in report["slices"]], [3, None])
        self.assertIn("tau measured on d with m", fp.describe(report))
        with self.assertRaises(ValueError):
            self.cells(tau=fp.tau_curve([measured]), contexts=(2000,))  # nothing to carry over
        for bad in ([measured, measured], [sweep([1, 2])]):
            with self.assertRaises(ValueError):
                fp.tau_curve(bad)

    def test_every_bundled_gpu_on_the_full_grid(self):
        docs = [fp.model_sweep(roofline.load_profile(k), STATS) for k in roofline.profiles()]
        report = fp.analyze(docs)
        self.assertEqual({roofline.load_profile(k)["vendor"] for k in roofline.profiles()}, {"apple", "nvidia", "amd", "intel"})
        self.assertIn("NVIDIA DGX Spark GB10", {s["device"] for s in report["slices"]})
        self.assertEqual({(len(d["cells"]), d["prov"]) for d in docs}, {(8 * 8 * 6, "modeled")})
        self.assertTrue(report["ok"])
        self.assertIn("floors, not measurements", fp.describe(report))


ENGINE = """
import json, os, sys
m, req, ctx = (int(os.environ["COREGLASS_FUSED_" + k]) for k in ("M", "REQUESTS", "CONTEXT"))
open(sys.argv[1], "a").write(f"{ctx}/{req}/{m} ")
if (req, m) in ((2, 3), (3, 0)):
    sys.exit(7)
print("loading model")
print(json.dumps({"round_ms": [4.0 + m, 4.2 + m], "tau": 1.0 + m} if m else {"round_ms": 4.0}))
print("done")
"""


class EngineCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "engine.py").write_text(ENGINE)
        self.log = self.dir / "log"
        self.cmd = shlex.join([sys.executable, str(self.dir / "engine.py"), str(self.log)])


class Runner(EngineCase):
    def run_sweep(self, cmd=None, **kw):
        return fp.run(cmd or self.cmd, "d", "m", **{"drafts": (1, 2, 3), "requests": (1,), "contexts": (1024,), **kw})

    def test_every_second_pass_runs_m_downwards(self):
        doc = self.run_sweep()
        self.assertEqual(self.log.read_text().split(), [f"1024/1/{m}" for m in (1, 2, 3, 3, 2, 1)])
        self.assertEqual((doc["cells"][0]["round_ms"], doc["cells"][0]["tau"]), ([5.0, 5.2, 5.0, 5.2], 2.0))
        self.assertEqual((doc["prov"], fp.analyze([doc])["ok"]), ("measured", True))

    def test_a_failed_cell_is_recorded_once_and_the_rest_goes_on(self):
        doc = self.run_sweep(requests=(1, 2))
        self.assertEqual(self.log.read_text().split().count("1024/2/3"), 1)
        report = fp.analyze([doc])
        self.assertEqual([(f["kind"], f["b_req"], f["m"]) for f in report["findings"]], [("failed-cell", 2, 3)])
        self.assertIn("exit code 7", report["findings"][0]["detail"])

    def test_baseline_gives_the_speedup_and_its_failure_is_a_finding(self):
        report = fp.analyze([self.run_sweep(requests=(1, 3), baseline=True)])
        self.assertAlmostEqual(report["slices"][0]["rows"][0]["speedup"], 2.0 * 4.0 / 5.1)
        self.assertIsNone(report["slices"][1]["rows"][0]["speedup"])
        self.assertEqual(kinds(report), ["failed-baseline"])

    def test_a_stopped_run_keeps_the_groups_it_finished(self):
        saved, measure = [], fp._measure

        def interrupted(cmd, m, b_req, *rest):
            if b_req == 2:
                raise KeyboardInterrupt
            return measure(cmd, m, b_req, *rest)

        with mock.patch.object(fp, "_measure", interrupted), self.assertRaises(KeyboardInterrupt):
            self.run_sweep(requests=(1, 2), save=lambda doc: saved.append(json.loads(json.dumps(doc))))
        self.assertEqual([len(d["cells"]) for d in saved], [3])
        self.assertEqual(len(fp.analyze(saved)["slices"]), 1)

    def test_unusable_output_fails_the_cell_and_not_the_sweep(self):
        for m2, reason in (("echo hello", "no {"), ("echo '{\"round_ms\": 0}'", "above 0"),
                           ("echo '{\"round_ms\": 5, \"tau\": 40}'", "more than a pass"), ("sleep 30", "timeout after 2 s")):
            with self.subTest(m2=m2):
                doc = self.run_sweep(f'if [ "$COREGLASS_FUSED_M" = 2 ]; then {m2}; else echo \'{{"round_ms": 5}}\'; fi',
                                     timeout=2, passes=1)
                report = fp.analyze([doc])  # the saved sweep stays readable
                self.assertEqual([(f["kind"], f["m"]) for f in report["findings"]], [("failed-cell", 2)])
                self.assertIn(reason, doc["cells"][1]["error"])

    def test_an_engine_that_ends_while_it_is_stopped_fails_only_its_cell(self):
        kill = fp.os.killpg

        def late(pid, sig):
            kill(pid, sig)
            raise ProcessLookupError

        with mock.patch.object(fp.os, "killpg", late):
            doc = self.run_sweep('if [ "$COREGLASS_FUSED_M" = 2 ]; then sleep 30; else echo \'{"round_ms": 5}\'; fi',
                                 timeout=1, passes=1)
        self.assertIn("timeout after 1 s", doc["cells"][1]["error"])

    def test_a_command_that_never_works_stops_at_the_first_request_count(self):
        saved = []
        for baseline in (False, True):
            with self.subTest(baseline=baseline), self.assertRaisesRegex(ValueError, "exit code 127"):
                self.run_sweep("no-such-engine-for-coreglass 2>/dev/null", requests=(1, 2, 3), baseline=baseline, save=saved.append)
        self.assertEqual(saved, [])  # nothing was measured, so an older file stays as it is

    def test_a_working_baseline_is_kept_when_every_fused_cell_fails(self):
        out = self.dir / "sweep.json"
        with self.assertRaisesRegex(ValueError, "exit code 3"):
            self.run_sweep('[ "$COREGLASS_FUSED_M" = 0 ] || exit 3; echo \'{"round_ms": 5}\'', requests=(1, 2), baseline=True,
                           save=lambda doc: out.write_text(json.dumps(doc)))
        doc, = fp.load(out)
        self.assertEqual(doc["ar"], [{"b_req": 1, "context": 1024, "round_ms": [5.0]}])
        self.assertEqual(kinds(fp.analyze([doc])), ["failed-cell"] * 3)

    def test_the_last_result_line_counts(self):
        two = "echo '{\"round_ms\": 1}'; echo '{\"round_ms\": 2, \"tau\": 3}'; echo '{\"other\": 9}'"
        cell = self.run_sweep(two, drafts=(1,), passes=1)["cells"][0]
        self.assertEqual((cell["round_ms"], cell["tau"]), ([2.0], 3.0))


class Command(EngineCase):
    def test_report_exit_codes(self):
        code, out, _ = run_cli("report", str(FIXTURES / "fusespec-fig3.json"), "--curves")
        self.assertEqual(code, 0)
        self.assertIn("M=3 5.265 ms (+7.8% cliff) tau 7.05 = 1340 tok/s", out)
        self.assertIn("M=8 accepts 10.8% more than M=2 but gives 28.4% fewer tok/s", out)
        holes = sweep([10, 11, 12])
        del holes["cells"][1]
        (self.dir / "holes.json").write_text(json.dumps(holes))
        self.assertEqual(run_cli("report", str(self.dir / "holes.json"))[0], 1)
        self.assertEqual(run_cli("report", str(self.dir / "missing.json"))[0], 2)

    def test_two_devices_in_one_report(self):
        for name in ("a", "b"):
            (self.dir / f"{name}.json").write_text(json.dumps({**sweep([10, 11], [2, 3]), "device": name}))
        code, out, _ = run_cli("report", str(self.dir / "a.json"), str(self.dir / "b.json"), "--json")
        self.assertEqual((code, [s["device"] for s in json.loads(out)["slices"]]), (0, ["a", "b"]))

    def test_run_writes_the_sweep_that_report_reads(self):
        out = self.dir / "sweep.json"
        args = ["run", "--cmd", self.cmd, "--device", "d", "--model", "m", "--drafts", "1-3", "--requests", "1", "--contexts", "1024"]
        code, text, err = run_cli(*args, "--out", str(out))
        self.assertEqual((code, err), (0, "measured context 1024, b_req 1\n"))
        self.assertEqual(run_cli("report", str(out))[1], text)
        self.assertEqual(run_cli(*args, "--out", str(self.dir))[0], 2)

    def test_lists_of_numbers(self):
        self.assertEqual(cli._whole_numbers("1-3,8,2"), (1, 2, 3, 8))
        for bad in ("", "0-2", "3-1", "a", "1-", "-2", "1.5"):
            with self.subTest(bad=bad), self.assertRaises(cli.argparse.ArgumentTypeError):
                cli._whole_numbers(bad)


if __name__ == "__main__":
    unittest.main()
