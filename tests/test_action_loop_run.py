"""G26: a run of the desktop action loop — p95 latency and peak RAM of the loop's process tree.

`tools/ci/action_loop_budget.py` measures a run on a virtual display; `action_loop.analyze_run`
gates it. The live loop is the CI job's; here every turn is a fake, so no display, no tesseract
and no xdotool are needed.
"""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import action_loop

from tools.ci import action_loop_budget as harness

GIB = 1024 ** 3
TURNS = 20


def doc(turns=TURNS, latencies=None, lost=(), failed=(), cpus=4, memory_bytes=8 * GIB, rss=300_000_000):
    """A run that holds every budget: 4 CPUs, 8 GiB, and a click that landed on every turn."""
    rows = []
    for n in range(turns):
        row = {"n": n, "total_ms": latencies[n] if latencies else 500.0 + n,
               "stages_ms": {"capture": 20.0, "ocr": 400.0, "decide": 0.1, "click": 80.0},
               "click": {"x": 402, "y": 335, "verified": [402, 335]}, "rss_bytes": rss + n}
        if n in lost:
            row["click"]["verified"] = [10, 10]  # the pointer is somewhere else: the click did not land
        if n in failed:
            row |= {"stages_ms": {}, "click": {"x": None, "y": None, "verified": None},
                    "error": "no OCR word matches 'APPLY NOW'"}  # the turn did not complete
        rows.append(row)
    return {"schema": action_loop.RUN_SCHEMA, "prov": "measured", "text": "APPLY NOW",
            "machine": {"cpus": cpus, "memory_bytes": memory_bytes, "memory_limit": "cgroup v2 memory.max",
                        "cpu_limit": "cgroup v2 cpu.max"},
            "turns": rows}


def kinds(report):
    return [f["kind"] for f in report["findings"]]


class GateTest(unittest.TestCase):
    def test_the_percentiles_are_nearest_rank(self):
        report = action_loop.analyze_run(doc(latencies=[float(2 * n + 2) for n in range(TURNS)]))  # 2 .. 40 ms
        self.assertEqual((report["p50_ms"], report["p95_ms"], report["max_ms"]), (20.0, 38.0, 40.0))
        report = action_loop.analyze_run(doc(latencies=[float(n + 1) for n in range(TURNS)]))  # rank ceil(19) of 20
        self.assertEqual((report["p50_ms"], report["p95_ms"]), (10.0, 19.0))
        self.assertEqual((report["lost_clicks"], report["ok"]), (0, True))

    def test_the_budgets_hold(self):
        self.assertEqual(kinds(action_loop.analyze_run(doc())), [])
        self.assertEqual(kinds(action_loop.analyze_run(doc(latencies=[999.0] * (TURNS - 2) + [1500.0, 1500.0]))),
                         ["p95-over-budget"])
        self.assertEqual(kinds(action_loop.analyze_run(doc(rss=2 * GIB))), ["peak-ram-over-budget"])
        self.assertEqual(kinds(action_loop.analyze_run(doc(memory_bytes=9 * GIB))), ["machine-too-big"])
        self.assertEqual(kinds(action_loop.analyze_run(doc(cpus=16))), ["machine-too-big"])
        self.assertEqual(kinds(action_loop.analyze_run(doc(turns=5))), ["too-few-turns"])

    def test_a_click_that_did_not_land_is_a_finding(self):
        report = action_loop.analyze_run(doc(lost={3}))
        self.assertEqual(kinds(report), ["click-not-landed"])
        self.assertEqual(report["lost_clicks"], 1)
        self.assertIn("turn 3", report["findings"][0]["stage"])
        nowhere = doc()
        nowhere["turns"][2]["click"]["verified"] = None  # the display acknowledged nothing
        self.assertEqual(kinds(action_loop.analyze_run(nowhere)), ["click-not-landed"])

    def test_a_turn_that_did_not_complete_is_a_finding(self):
        report = action_loop.analyze_run(doc(failed={4}))
        self.assertEqual(kinds(report), ["turn-failed"])
        self.assertEqual((report["failed_turns"], report["lost_clicks"]), (1, 0))
        self.assertIn("no OCR word matches", report["findings"][0]["detail"])

    def test_the_summary_must_agree_with_the_turns(self):
        wrong = doc()
        wrong["summary"] = {"turns": TURNS, "p50_ms": 1.0, "p95_ms": 100.0, "max_ms": 2.0,
                            "peak_rss_bytes": 1.0, "lost_clicks": 0, "failed_turns": 0}
        self.assertEqual(kinds(action_loop.analyze_run(wrong)), ["summary-mismatch"] * 4)
        right = doc()
        right["summary"] = {"turns": TURNS, "p50_ms": 509.0, "p95_ms": 518.0, "max_ms": 519.0,
                            "peak_rss_bytes": 300_000_000 + TURNS - 1, "lost_clicks": 0, "failed_turns": 0}
        self.assertEqual(kinds(action_loop.analyze_run(right)), [])

    def test_only_a_measured_run_holds_a_budget(self):
        played = doc()
        played["prov"] = "demo"
        self.assertEqual(kinds(action_loop.analyze_run(played)), ["not-measured"])

    def test_bad_input(self):
        good = doc()
        cases = (None, {}, {**good, "schema": "coreglass/action-loop/v1"}, {**good, "prov": "invented"},
                 {**good, "machine": None}, {k: v for k, v in good.items() if k != "machine"},
                 {k: v for k, v in good.items() if k != "turns"}, {**good, "turns": []},
                 {**good, "turns": ["a turn"]}, {**good, "turns": [{**good["turns"][0], "total_ms": "slow"}]},
                 {**good, "turns": [{**good["turns"][0], "total_ms": 0.0}]},
                 {**good, "turns": [{**good["turns"][0], "total_ms": float("nan")}]},
                 {**good, "turns": [{**good["turns"][0], "total_ms": 10 ** 400}]},
                 {**good, "turns": [{**good["turns"][0], "rss_bytes": None}]},
                 {**good, "turns": [{**good["turns"][0], "rss_bytes": -1}]},
                 {**good, "turns": [{**good["turns"][0], "click": None}]},
                 {**good, "turns": [{**good["turns"][0], "click": {"x": 1, "y": 2, "verified": "here"}}]},
                 {**good, "turns": [{**good["turns"][0], "error": 7}]},
                 {**good, "summary": []})
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                action_loop.analyze_run(bad)
        for budget in ({"p95_budget_ms": 0}, {"ram_budget_bytes": -1}, {"cpus": 0}, {"memory_bytes": 0},
                       {"min_turns": 0}, {"min_turns": 2.5}):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                action_loop.analyze_run(good, **budget)

    def test_markdown_run(self):
        text = action_loop.markdown_run(action_loop.analyze_run(doc()))
        self.assertIn("20 turns on 4 CPUs and 8.00 GiB", text)
        self.assertIn("p95 518.0 ms", text)
        self.assertIn("20 of 20 turns read their token and clicked it", text)
        self.assertIn("under budget", text)
        self.assertIn("OVER BUDGET", action_loop.markdown_run(action_loop.analyze_run(doc(rss=2 * GIB))))

    def test_a_resident_set_of_zero_is_a_sample(self):
        report = action_loop.analyze_run(doc(rss=0))
        self.assertEqual(report["peak_rss_bytes"], TURNS - 1)


class MeasureTest(unittest.TestCase):
    def test_a_run_keeps_its_turns_and_leaves_the_warm_up_out(self):
        clicks = []
        words = [{"text": "APPLY", "conf": 96.0, "box": [330, 305, 144, 50]}]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(action_loop, "ocr", return_value=words):
            run = action_loop.measure("APPLY", turns=3, warmup=1, image=Path(tmp, "screen.png"),
                                      capture_fn=lambda path: Path(path).write_bytes(b"fake screen"),
                                      click_fn=lambda x, y: clicks.append((x, y)) or [x, y])
        self.assertEqual((run["schema"], run["prov"], run["warmup_turns"]), (action_loop.RUN_SCHEMA, "measured", 1))
        self.assertEqual([row["n"] for row in run["turns"]], [0, 1, 2])
        self.assertEqual(clicks, [(402, 330)] * 4)  # the warm-up turn clicks too; it is only left out of the receipt
        for row in run["turns"]:
            self.assertEqual(row["click"], {"x": 402, "y": 330, "verified": [402, 330]})
            self.assertGreater(row["total_ms"], 0)
            self.assertGreater(row["rss_bytes"], 0)  # this process, at least
            self.assertEqual(set(row["stages_ms"]), {"capture", "ocr", "decide", "click"})

    def test_a_turn_that_cannot_complete_is_recorded_and_the_run_goes_on(self):
        words = [{"text": "APPLY", "conf": 96.0, "box": [330, 305, 144, 50]}]
        reads = [words, action_loop.ActionLoopError("no OCR word matches 'APPLY NOW'"), words]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(action_loop, "ocr", side_effect=reads):
            run = action_loop.measure("APPLY", turns=3, warmup=0, image=Path(tmp, "screen.png"),
                                      capture_fn=lambda path: Path(path).write_bytes(b"fake screen"),
                                      click_fn=lambda x, y: [x, y])
        self.assertEqual([row["n"] for row in run["turns"]], [0, 1, 2])  # the second turn failed; the run went on
        failed = run["turns"][1]
        self.assertEqual(failed["click"], {"x": None, "y": None, "verified": None})
        self.assertIn("no OCR word matches", failed["error"])
        self.assertGreater(failed["total_ms"], 0)
        self.assertGreater(failed["rss_bytes"], 0)
        self.assertNotIn("error", run["turns"][2])
        report = action_loop.analyze_run({**run, "machine": {"cpus": 4, "memory_bytes": 8 * GIB}})
        self.assertEqual(kinds(report), ["turn-failed", "too-few-turns"])

    def test_the_resident_set_of_a_tree(self):
        self.assertGreater(action_loop.tree_rss_bytes(os.getpid()), 0)
        self.assertEqual(action_loop.tree_rss_bytes(-1), 0)  # a pid that is gone has no resident set

    def test_the_sampler_brackets_the_run_and_reads_the_tree_while_it_runs(self):
        with action_loop.TreeSampler(os.getpid(), interval=0.001) as sampler:
            self.assertEqual(len(sampler.samples), 1)  # one sample when it starts
            start = time.perf_counter()
            time.sleep(0.02)
            peak = sampler.peak_between(start, time.perf_counter())
        self.assertGreater(peak, 0)
        self.assertGreaterEqual(len(sampler.samples), 3)  # and one when it stops)

    def test_a_capture_that_is_not_installed_names_the_binary(self):
        with mock.patch.object(action_loop.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(action_loop.ActionLoopError, "scrot not found on PATH"):
                action_loop.scrot("screen.png")


class HarnessTest(unittest.TestCase):
    def test_the_machine_names_its_budget(self):
        facts = harness.machine()
        self.assertGreaterEqual(facts["cpus"], 1)
        self.assertGreater(facts["memory_bytes"], 0)
        self.assertTrue(facts["memory_limit"] and facts["cpu_limit"] and facts["kernel"])

    def test_a_cgroup_limit_wins_over_what_the_machine_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, cgroup = Path(tmp, "proc"), Path(tmp, "cgroup")
            proc.mkdir()
            cgroup.mkdir()
            (proc / "meminfo").write_text("MemTotal:       8388608 kB\n")  # 8 GiB
            (cgroup / "memory.max").write_text("8589934592\n")  # the same 8 GiB as a limit
            (cgroup / "cpu.max").write_text("400000 100000\n")
            facts = harness.machine(proc, cgroup)
            self.assertEqual((facts["memory_bytes"], facts["memory_limit"]), (8 * GIB, "cgroup v2 memory.max"))
            self.assertEqual((facts["cpus"], facts["cpu_limit"]), (4.0, "cgroup v2 cpu.max"))
            (cgroup / "memory.max").write_text("max\n")
            (cgroup / "cpu.max").write_text("max 100000\n")
            facts = harness.machine(proc, cgroup)
            self.assertEqual((facts["memory_bytes"], facts["memory_limit"]), (8 * GIB, "MemTotal"))
            self.assertEqual(facts["cpu_limit"], "affinity")

    def test_a_free_display_is_a_number(self):
        with mock.patch.object(harness.Path, "exists", return_value=False):
            self.assertRegex(harness.free_display(), r"^:\d+$")

    def test_the_harness_answers_2_when_the_loop_cannot_run(self):
        with mock.patch.object(harness, "run", side_effect=action_loop.ActionLoopError("no display")):
            self.assertEqual(harness.main(["--turns", "1"]), 2)
        with self.assertRaises(SystemExit) as refused:  # argparse refuses it
            harness.main(["--turns", "0"])
        self.assertEqual(refused.exception.code, 2)

    def test_the_receipt_is_json(self):
        receipt = doc()
        self.assertEqual(json.loads(json.dumps(receipt))["schema"], action_loop.RUN_SCHEMA)


if __name__ == "__main__":
    unittest.main()
