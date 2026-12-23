"""race-diverge, stage-repeat, cache-place and jitter-race (Workbook #298, #300, #312)."""

import contextlib
import io
import json
import random
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import cache_place, jitter_race, stage_repeat
from coreglass import repeatability as rep


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            cli.main(list(argv))
        except SystemExit as exc:
            return exc.code, out.getvalue()
    raise AssertionError("these commands exit explicitly")


def kinds(report):
    return [f["kind"] for f in report["findings"]]


class TempCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def file(self, name, content):
        path = Path(self.dir.name) / name
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        return str(path)


def series(base, gain_pct, noise, better="lower", n=12, load="l", seed=1):
    """ABAB pairs where B gains ``gain_pct`` percent over A, with uniform noise."""
    rng = random.Random(seed)
    sign = -1 if better == "lower" else 1
    return {"better": better, "metric": "ms", "loads": [{"load": load, "pairs": [
        [base + rng.uniform(-noise, noise), base * (1 + sign * gain_pct / 100) + rng.uniform(-noise, noise)]
        for _ in range(n)]}]}


class DivergeTest(TempCase):
    KERNEL = series(100.0, 20.0, 0.5, load="kernel")

    def verdict(self, isolated, decode, **kw):
        report = rep.divergence(isolated, decode, **kw)
        return report["rows"][0]["verdict"], report

    def test_a_win_that_transfers(self):
        verdict, report = self.verdict(self.KERNEL, series(45.0, 2.0, 0.05), share=0.1)
        self.assertEqual(verdict, "transfers")
        self.assertAlmostEqual(report["rows"][0]["predicted_decode_gain_pct"], 2.0, delta=0.1)
        self.assertTrue(report["ok"])

    def test_a_win_that_reverses(self):
        verdict, report = self.verdict(self.KERNEL, series(45.0, -1.0, 0.05))
        self.assertEqual((verdict, report["ok"]), ("reversed", False))

    def test_a_flat_decode_is_a_miss_only_when_the_share_says_it_should_show(self):
        flat = series(45.0, 0.0, 0.05)
        self.assertEqual(self.verdict(self.KERNEL, flat)[0], "not-shown")
        self.assertEqual(self.verdict(self.KERNEL, flat, share=0.1)[0], "shrinks")
        self.assertEqual(self.verdict(self.KERNEL, flat, share=0.001)[0], "not-shown")

    def test_a_gain_below_half_of_the_prediction_shrinks(self):
        self.assertEqual(self.verdict(self.KERNEL, series(45.0, 0.5, 0.02), share=0.1)[0], "shrinks")
        self.assertEqual(self.verdict(self.KERNEL, series(45.0, 1.6, 0.02), share=0.1)[0], "transfers")

    def test_a_loss_is_held_to_the_same_rule(self):
        slow = series(100.0, -50.0, 0.3, load="kernel")
        verdict, report = self.verdict(slow, series(45.0, -2.0, 0.01), share=1.0)
        self.assertEqual((verdict, report["ok"]), ("shrinks", False))
        self.assertEqual(self.verdict(slow, series(45.0, -5.0, 0.02), share=0.1)[0], "transfers")

    def test_an_isolated_interval_that_cannot_predict(self):
        wild = {"better": "lower", "loads": [{"load": "k", "pairs": [[100.0, 1.0], [300.0, 1.0], [5.0, 1.0], [900.0, 1.0],
                                                                      [100.0, 1.0]]}]}
        with self.assertRaisesRegex(ValueError, "too wide"):
            rep.divergence(wild, series(45.0, 2.0, 0.05, better="higher"), share=1.0)

    def test_an_unclear_isolated_race(self):
        self.assertEqual(self.verdict(series(100.0, 0.0, 3.0), series(45.0, 2.0, 0.05))[0], "isolated-unclear")

    def test_throughput_and_time_metrics_mix(self):
        # 25% more throughput saves 20% of the kernel's time, which is 10% of the decode
        fast = series(100.0, 25.0, 0.2, better="higher", load="kernel")
        self.assertAlmostEqual(rep.divergence(fast, series(45.0, 2.0, 0.05), share=0.1)["rows"][0]
                               ["predicted_decode_gain_pct"], 2.0, delta=0.05)

    def test_every_decode_load_is_judged(self):
        decode = series(45.0, 2.0, 0.05, load="long")
        decode["loads"] += series(45.0, -2.0, 0.05, load="short")["loads"]
        report = rep.divergence(self.KERNEL, decode)
        self.assertEqual([r["verdict"] for r in report["rows"]], ["transfers", "reversed"])
        self.assertFalse(report["ok"])

    def test_cli(self):
        paths = self.file("i.json", self.KERNEL), self.file("d.json", series(45.0, 0.0, 0.05))
        self.assertEqual(run_cli("race-diverge", *paths, "--share", "0.1")[0], 1)
        self.assertIn("predicted +2.0", run_cli("race-diverge", *paths, "--share", "0.1")[1])
        self.assertEqual(run_cli("race-diverge", *paths, "--share", "1.5")[0], 2)
        self.assertEqual(run_cli("race-diverge", paths[0], self.file("bad.json", "{}"))[0], 2)


class StageRepeatTest(TempCase):
    @staticmethod
    def doc(**stages):
        return {"unit": "ms", "stages": [{"stage": k, "x1": a, "xn": b} for k, (a, b) in stages.items()]}

    def test_the_cost_is_the_extra_time_over_four(self):
        row = stage_repeat.analyze(self.doc(moe=([100.0, 101.0, 99.0], [140.0, 141.0, 139.0])))["stages"][0]
        self.assertAlmostEqual(row["cost"], 10.0)
        self.assertEqual((row["repeat"], row["verdict"]), (5, "resolved"))
        self.assertAlmostEqual(row["share_pct"], 10.0)

    def test_the_repeat_count_is_used(self):
        doc = self.doc(moe=([100.0, 101.0, 99.0], [140.0, 141.0, 139.0]))
        self.assertAlmostEqual(stage_repeat.analyze({**doc, "repeat": 3})["stages"][0]["cost"], 20.0)

    def test_findings(self):
        cases = {"below-noise": ([100.0, 110.0, 90.0], [102.0, 111.0, 93.0]),
                 "negative": ([100.0, 100.1, 99.9], [80.0, 80.1, 79.9]),
                 "larger-than-run": ([10.0, 10.1, 9.9], [90.0, 90.1, 89.9])}
        for kind, samples in cases.items():
            with self.subTest(kind):
                self.assertIn(kind, kinds(stage_repeat.analyze(self.doc(s=samples))))

    def test_overlapping_stages(self):
        half = ([100.0, 100.1, 99.9], [340.0, 340.1, 339.9])  # 60 ms of a 100 ms run
        self.assertEqual(kinds(stage_repeat.analyze(self.doc(a=half, b=half))), ["stages-exceed-run"])

    def test_bad_input(self):
        good = ([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
        for doc in ({}, {"unit": "ms", "stages": []}, {**self.doc(a=good), "unit": None}, {**self.doc(a=good), "repeat": 1},
                    self.doc(a=([1.0, 1.0], [2.0, 2.0, 2.0])), self.doc(a=([1.0, 1.0, float("nan")], good[1])),
                    {"unit": "ms", "stages": self.doc(a=good)["stages"] * 2}):
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                stage_repeat.analyze(doc)

    def test_cli(self):
        path = self.file("s.json", self.doc(moe=([100.0, 101.0, 99.0], [140.0, 141.0, 139.0])))
        code, out = run_cli("stage-repeat", path)
        self.assertEqual(code, 0)
        self.assertIn("10.0% of the run", out)
        self.assertEqual(run_cli("stage-repeat", path, "--emit", self.dir.name)[0], 2)


class PlacementTest(TempCase):
    GEOMETRY = {"ways": 16, "sets": 65536, "line_bytes": 128, "resident_bytes": 110_000_000}

    @staticmethod
    def search(effect, noise, places=32, repeats=8, seed=3, **extra):
        rng = random.Random(seed)
        offsets = [rng.uniform(0, effect) for _ in range(places)]
        return {"cache": "L2", "unit": "us", "placements": [
            {"page": p, "times": [100 * (1 + offsets[p] + rng.uniform(-noise, noise)) for _ in range(repeats)]}
            for p in range(places)], **extra}

    def test_a_real_placement_effect(self):
        report = cache_place.placement(self.search(0.05, 0.004, **self.GEOMETRY))
        self.assertEqual((report["verdict"], kinds(report)), ("placement-matters", ["set-conflict"]))
        self.assertGreater(report["spread_pct"], 3)
        self.assertAlmostEqual(report["geometry"]["even_ways"], 13.1, delta=0.05)

    def test_the_smallest_accepted_search_can_show_an_effect(self):
        self.assertEqual(cache_place.placement(self.search(0.05, 0.002, places=16, repeats=4))["verdict"], "placement-matters")

    def test_chance_is_named_in_the_text(self):
        text = cache_place.describe(cache_place.placement(self.search(0.0, 0.02)))
        self.assertIn("not-shown", text)
        self.assertIn("these are chance", text)

    def test_noise_is_not_a_placement_effect(self):
        verdicts = [cache_place.placement(self.search(0.0, 0.02, seed=s))["verdict"] for s in range(200)]
        self.assertLessEqual(verdicts.count("placement-matters"), 4)  # a one-sided 0.5% test

    def test_the_gain_is_read_from_runs_that_did_not_pick_it(self):
        gains = [cache_place.placement(self.search(0.0, 0.02, seed=s))["gain_over_median_pct"] for s in range(200)]
        self.assertAlmostEqual(sum(gains) / len(gains), 0.0, delta=0.2)

    def test_data_larger_than_the_cache(self):
        report = cache_place.placement(self.search(0.05, 0.004, **{**self.GEOMETRY, "resident_bytes": 2 ** 28}))
        self.assertEqual(kinds(report), ["over-capacity"])

    def test_bad_input(self):
        good = self.search(0.05, 0.004)
        for doc in ({}, {"placements": good["placements"][:15]}, {**good, "ways": 16},
                    {"placements": [good["placements"][0]] * 16}, self.search(0.05, 0.004, repeats=3)):
            with self.assertRaises(ValueError):
                cache_place.placement(doc)


class EvictPolicyTest(TempCase):
    PREFIX = "smsp__sass_inst_executed_memdesc_explicit_"

    def test_wide_ncu_csv(self):
        text = ("==PROF== Connected\n" f'"ID","Kernel Name","{self.PREFIX}hitprop_evict_first","{self.PREFIX}hitprop_evict_last",'
                f'"{self.PREFIX}missprop_evict_first"\n"","","inst","inst","inst"\n"0","step","3,000","1,000","500"\n')
        report = cache_place.inspect(self.file("n.csv", text))
        self.assertEqual(report["kernels"][0]["hit_share_pct"], {"first": 75.0, "last": 25.0})
        self.assertEqual(report["kernels"][0]["miss_policy"], {"first": 500.0})
        self.assertTrue(report["ok"])

    def test_long_ncu_csv_and_the_longer_metric_name(self):
        text = ('"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
                f'"0","step","{self.PREFIX}hitprop_evict_normal_demote.sum","inst","8"\n'
                f'"0","step","{self.PREFIX}hitprop_evict_normal.sum","inst","2"\n')
        self.assertEqual(cache_place.inspect(self.file("n.csv", text))["kernels"][0]["hit_policy"],
                         {"normal_demote": 8.0, "normal": 2.0})

    def test_findings(self):
        doc = {"kernels": [{"name": "pinned", "metrics": {self.PREFIX + "hitprop_evict_last": 9,
                                                          self.PREFIX + "hitprop_evict_first": 0}},
                           {"name": "unused", "metrics": {self.PREFIX + "hitprop_evict_first": 0}}]}
        report = cache_place.inspect(self.file("n.json", doc))
        self.assertEqual([(f["kernel"], f["kind"]) for f in report["findings"]],
                         [("pinned", "all-evict-last"), ("unused", "no-explicit-policy")])

    def test_ptx(self):
        ptx = """
        createpolicy.fractional.L2::evict_first.b64 %rd1, 1.0;
        createpolicy.fractional.L2::evict_last.b64 %rd2, 1.0;
        // ld.global.L2::cache_hint.u32 %r9, [%rd9], %rd2;
        ld.global.L2::cache_hint.u32 %r1, [%rd4], %rd1;
        ld.global.L2::cache_hint.u32 %r2, [%rd4+4], %rd1;
        st.global.L2::cache_hint.u32 [%rd5], %r1, %rd8;
        ld.global.u32 %r3, [%rd6];
        """
        report = cache_place.inspect(self.file("k.ptx", ptx))
        self.assertEqual(report["accesses"], {"first": 2, "last": 0})
        self.assertEqual(report["accesses_with_unknown_policy"], 1)
        self.assertEqual(kinds(report), ["unused-policy"])

    def test_files_without_a_policy_are_rejected(self):
        self.assertEqual(run_cli("cache-place", self.file("k.ptx", "ld.global.u32 %r3, [%rd6];"))[0], 2)
        self.assertEqual(run_cli("cache-place", self.file("n.csv", '"ID","Kernel Name"\n"0","k"\n'))[0], 2)


class JitterTest(TempCase):
    """A stand-in kernel: with ``racy`` its output depends on the delays."""

    SCRIPT = """
import os, sys
delay, seed = int(os.environ["COREGLASS_JITTER_NS"]), int(os.environ["COREGLASS_JITTER_SEED"])
mode = sys.argv[1]
print("time", os.getpid())
if mode == "crash" and delay: sys.exit(3)
if mode == "always": print("out 9")
elif mode == "racy" and delay and seed % 3 == 0: print("out 2")
else: print("out 1")
"""

    def cmd(self, mode):
        return f"{shlex.quote(sys.executable)} {shlex.quote(self.file('kernel.py', self.SCRIPT))} {mode}"

    def verify(self, test, control=None, **kw):
        return jitter_race.verify(self.cmd(test), self.cmd(control) if control else None,
                                  **{"runs": 6, "regex": r"out (\d)", **kw})

    def test_a_race_is_found(self):
        report = self.verify("racy", "racy")
        self.assertEqual((report["verdict"], report["changed"]), ("race", 2))

    def test_a_pass_needs_a_control_that_fails(self):
        self.assertEqual(self.verify("safe")["verdict"], "unproven")
        self.assertEqual(self.verify("safe", "safe")["verdict"], "unproven")
        report = self.verify("safe", "racy")
        self.assertEqual((report["verdict"], report["ok"]), ("no-race-seen", True))
        self.assertAlmostEqual(report["undetected_rate_max95"], 1 - 0.05 ** (1 / 6))

    def test_a_control_that_is_wrong_without_delays_proves_nothing(self):
        self.assertEqual(self.verify("safe", "always")["verdict"], "unproven")

    def test_a_control_that_cannot_run_is_an_error_not_a_catch(self):
        with self.assertRaisesRegex(ValueError, "without delays"):
            jitter_race.verify(self.cmd("safe"), "exit 127", runs=2, regex=r"out (\d)")

    def test_a_crash_under_delay_counts_as_a_change(self):
        self.assertEqual(self.verify("crash", "racy")["changed"], 6)

    def test_an_output_that_always_changes(self):
        self.assertEqual(self.verify("safe", regex=None)["verdict"], "unstable-reference")

    def test_recorded_digests(self):
        good = {"reference": ["a", "a"], "jitter": ["a"] * 30, "control_reference": "a", "control": ["a"] * 29 + ["b"]}
        self.assertEqual(jitter_race.analyze(good)["verdict"], "no-race-seen")
        self.assertEqual(run_cli("jitter-race", "--samples", self.file("d.json", good))[0], 0)
        for bad in ({}, {**good, "reference": ["a"]}, {**good, "jitter": []}, {**good, "control_reference": None}):
            with self.assertRaises(ValueError):
                jitter_race.analyze(bad)

    def test_cli(self):
        code, out = run_cli("jitter-race", "--cmd", self.cmd("safe"), "--runs", "2", "--output-regex", r"out (\d)")
        self.assertEqual(code, 1)
        self.assertIn("no control", out)
        self.assertEqual(run_cli("jitter-race")[0], 2)


if __name__ == "__main__":
    unittest.main()
