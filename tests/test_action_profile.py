"""The RAM and CPU profile of the screen-seeing loop (G26): its readings, its gate and the committed receipt.

Everything here runs without a display, without tesseract and without /proc: the readings work on a
fake /proc, the census on a mocked VmHWM, and the gate on receipts made from synthetic turns.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from coreglass import action_profile as ap
from tools import bench_action_profile as bench

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "receipts" / "action-loop-footprint" / "receipt.json"
GIB = 1024 ** 3
MIB = 1024 ** 2
PYTHON = [sys.executable, "-I", "-S", "-c", "pass"]


def fake_proc(folder, rows):
    """A /proc of synthetic processes: {pid: (ppid, cpu ticks, rss pages, [children], VmHWM KiB or None)}."""
    for pid, (ppid, ticks, pages, kids, hwm) in rows.items():
        task = folder / str(pid) / "task" / str(pid)
        task.mkdir(parents=True)
        stat = f"{pid} (a name) S {ppid} " + "0 " * 9 + f"{ticks} " + "0 " * 9 + f"{pages} 0\n"
        (folder / str(pid) / "stat").write_text(stat)
        (task / "children").write_text(" ".join(str(kid) for kid in kids))
        if hwm is not None:
            (folder / str(pid) / "status").write_text(f"State:\tS (sleeping)\nVmHWM:\t{hwm} kB\n")


# --- synthetic turns ---------------------------------------------------------------------


def stage(wall, cpu, rss, profiler=0.5, surface=0.0, middle=None):
    """One stage row as the profiler writes it: the runner's threads take the CPU, no child does.

    `rss` is the resident set at the start and at the end; `middle` is one reading inside.
    """
    gross = cpu + profiler
    return {"wall_ms": wall, "self_cpu_ms": round(gross, 3), "children_cpu_ms": 0.0,
            "profiler_cpu_ms": round(profiler, 3), "cpu_ms": round(gross - profiler, 3),
            "surface_cpu_ms": surface, "surface_rss_bytes": 80 * MIB, "runner_rss_bytes": 25 * MIB,
            "rss": [[0, rss[0]], *([middle] if middle else []), [wall, rss[1]]]}


def turn(index, walls=(30.0, 230.0, 0.6, 108.0, 420.0), scale=1.0, task=None):
    """One passed turn: five stages in order, the latency of capture to click, the cycle of all five.

    scrot and tesseract take nearly a core while they run, the pointer and the settle of verify
    mostly wait; tesseract is the memory of the loop, and it is gone again before verify.
    """
    cpus = (0.9 * walls[0], 0.87 * walls[1], 0.15, 0.07 * walls[3], 0.6 * walls[4])
    rss = [(25 * MIB, 30 * MIB), (25 * MIB, 60 * MIB), (25 * MIB, 25 * MIB), (25 * MIB, 28 * MIB), (25 * MIB, 60 * MIB)]
    scene = bench.action_tasks.task(task or f"d{index % 10 + 1:02d}")
    stages = {name: stage(wall * scale, cpu * scale, (a, round(b * scale)),
                          middle=[wall * scale / 2, (a + b * scale) // 2] if wall > 50 else None)
              for name, wall, cpu, (a, b) in zip(ap.STAGES, walls, cpus, rss)}
    return {"task": scene["id"], "round": index // 10, "surface": "desktop",
            "instruction": scene["instruction"], "expect": scene["expect"], "passed": True, "stages": stages,
            "cycle_ms": round(sum(walls) * scale, 1), "latency_ms": round(sum(walls[:4]) * scale, 1),
            "stages_ms": {"capture": walls[0] * scale, "ocr": walls[1] * scale, "decide": walls[2] * scale,
                          "click": walls[3] * scale},
            "clicked_label": scene["instruction"], "click": {"x": 203, "y": 170, "verified": [203, 170]},
            "verify_attempts": 1, "result_text": f"Report Status {scene['expect']}"}


def census():
    def program(name, peak, cpu, runs=2):
        return {"command": ["/usr/bin/" + name.split()[0]], "runs": runs, "exit": [0] * runs,
                "ram_source": "/proc/PID/status VmHWM of the child, read until it exited",
                "peak_rss_bytes": {"max": peak, "mean": peak}, "cpu_ms": {"max": cpu, "mean": cpu}}
    return {"scrot": program("scrot", 7 * MIB, 27.0), "tesseract": program("tesseract", 37 * MIB, 260.0),
            "xdotool click": program("xdotool", 3 * MIB, 3.0), "xdotool pointer": program("xdotool", 3 * MIB, 3.0),
            "runner": {"command": [sys.executable], "runs": None, "peak_rss_bytes": {"max": 26 * MIB},
                       "cpu_ms": None}}


def receipt(turns=None, **changes):
    """A receipt the gate passes: the summary and the curve are made from its turns."""
    turns = turns if turns is not None else [turn(i) for i in range(20)]
    doc = {"schema": ap.SCHEMA, "prov": "measured", "machine": {"cpus": 4, "memory_bytes": 8 * GIB},
           "tasks": sorted({row["task"] for row in turns}), "rounds": 1 + max(row["round"] for row in turns),
           "turns": turns, "processes": census()}
    doc["stages"] = ap.summarize(turns)
    doc["curve"] = ap.curve(turns)
    doc.update(changes)
    return doc


def restated(doc):
    """The receipt with its summary and its curve made again, after a change to its turns."""
    doc["stages"] = ap.summarize(doc["turns"])
    doc["curve"] = ap.curve(doc["turns"])
    return doc


def failures(doc, **gate):
    return ap.analyze(doc, **gate)["failures"]


# --- readings ----------------------------------------------------------------------------


class Readings(unittest.TestCase):
    def setUp(self):
        self.proc = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fake_proc(self.proc, {1: (0, 10, 100, [2, 3], 100), 2: (1, 5, 50, [4], 50), 3: (1, 1, 70, [], 70),
                              4: (2, 0, 10, [], 10)})

    def test_one_process_from_its_stat_file(self):
        page = ap.PAGE
        self.assertEqual(ap.process(self.proc, 2), (1, 5, 50 * page))
        self.assertIsNone(ap.process(self.proc, 99))
        (self.proc / "2/stat").write_text("2 (broken")  # a process that left while being read
        self.assertIsNone(ap.process(self.proc, 2))

    def test_the_tree_follows_the_children_files_and_scans_without_them(self):
        self.assertEqual(sorted(ap.tree(self.proc, 1)), [1, 2, 3, 4])
        self.assertEqual(sorted(ap.tree(self.proc, 2)), [2, 4])
        (self.proc / "1/task/1/children").unlink()
        self.assertEqual(sorted(ap.tree(self.proc, 1)), [1, 2, 3, 4])  # every stat read for its parent
        (self.proc / "2/task/2/children").unlink()  # a kernel with no children file at all
        (self.proc / "3/task/3/children").unlink()
        self.assertEqual(sorted(ap.tree(self.proc, 1)), [1, 2, 3, 4])

    def test_the_high_water_mark_of_a_live_process_and_none_for_a_zombie(self):
        self.assertEqual(ap.high_water(self.proc, 3), 70 * 1024)
        (self.proc / "3/status").write_text("State:\tZ (zombie)\n")
        self.assertIsNone(ap.high_water(self.proc, 3))
        self.assertIsNone(ap.high_water(self.proc, 99))

    def test_the_tree_reading_splits_the_loop_from_the_surface(self):
        profiler = ap.Profiler(outside={3}, proc=self.proc, root=1)
        self.assertEqual(profiler._read(), ((100 + 50 + 10) * ap.PAGE, 70 * ap.PAGE, 1))
        with self.assertRaisesRegex(ValueError, "cannot read the resident set of pid 99"):
            ap.Profiler(proc=self.proc, root=99)._read()

    def test_machine_limits_come_from_the_own_cgroup(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.proc / "meminfo").write_text("MemTotal:       18874368 kB\nMemFree:        17047745 kB\n")
        (self.proc / "cpuinfo").write_text("processor\t: 0\nmodel name\t: AMD FX-8370 Eight-Core Processor\n")
        self.enterContext(mock.patch.object(ap.os, "sched_getaffinity", return_value={0, 1}, create=True))
        affinity = 2.0  # a quota of one CPU narrows it, also where the test itself has only one
        whole = ap.machine(self.proc, base, os_release=str(self.proc / "none"))  # no cgroup: the machine
        self.assertEqual((whole["cpus"], whole["cpu_limit"], whole["memory_limit"]), (affinity, "affinity", "MemTotal"))
        (self.proc / "self").mkdir()
        (self.proc / "self/cgroup").write_text("0::/user.slice/scope\n")
        scope = base / "user.slice/scope"
        scope.mkdir(parents=True)
        (scope / "cpu.max").write_text("100000 100000\n")  # one CPU, whichever the machine has
        (scope / "memory.max").write_text("max\n")
        got = ap.machine(self.proc, base, os_release=str(self.proc / "none"))
        self.assertEqual((got["cpus"], got["cpu_limit"], got["memory_limit"]),
                         (1.0, "cgroup v2 cpu.max", "MemTotal"))
        (scope / "cpu.max").write_text("max 100000\n")  # no quota: the affinity is the limit
        (scope / "memory.max").write_text("8589934592\n")
        got = ap.machine(self.proc, base, os_release=str(self.proc / "none"))
        self.assertEqual((got["cpus"], got["cpu_limit"], got["memory_bytes"], got["memory_limit"]),
                         (affinity, "affinity", 8 * GIB, "cgroup v2 memory.max"))
        self.assertEqual((got["cpu"], got["host_memory_bytes"]), ("AMD FX-8370 Eight-Core Processor", 18874368 * 1024))
        (scope / "memory.max").write_text(str(32 * GIB))  # a limit above the machine is the machine
        got = ap.machine(self.proc, base, os_release=str(self.proc / "none"))
        self.assertEqual((got["memory_bytes"], got["memory_limit"]), (18874368 * 1024, "MemTotal"))


class Marks(unittest.TestCase):
    """The rows of one turn from its boundaries: CPU by rusage deltas, RSS by readings."""

    @staticmethod
    def marks(sampler_per_s=1e6, overhead_ns=200_000):
        """Capture 1 ms, ocr 10 ms, decide 0.01 ms, click 4 ms, verify 20 ms; the runner uses 0.5 CPU per
        ms of wall and its children 0.1; the surface 1 tick per ms; the sampler `sampler_per_s` per s."""
        t, marks = 0.0, []
        for name, scale in zip(ap.STAGES, (1.0, 10.0, 0.01, 4.0, 20.0)):
            marks.append(ap.Mark(t, name, t * 0.5, t * 0.1, 20 * MIB, 80 * MIB, int(t * 1000),
                                 int(t * sampler_per_s), overhead_ns))
            t += scale / 1000
        return [*marks, ap.Mark(t, None, t * 0.5, t * 0.1, 21 * MIB, 81 * MIB, int(t * 1000),
                                int(t * sampler_per_s), 0)]

    def test_each_stage_takes_its_cpu_from_the_counters_at_its_boundaries(self):
        rows = ap.turn_rows(self.marks(), [])["stages"]
        self.assertEqual(list(rows), list(ap.STAGES))
        # 10 ms of wall: the runner 5 ms, the children 1, the sampler 0.01 and the boundary reading 0.2.
        self.assertEqual((rows["ocr"]["wall_ms"], rows["ocr"]["self_cpu_ms"], rows["ocr"]["children_cpu_ms"]),
                         (10.0, 5.0, 1.0))
        self.assertEqual((rows["ocr"]["profiler_cpu_ms"], rows["ocr"]["cpu_ms"]), (0.21, 5.79))
        # 1 ms of wall and no sampler at all: 0.5 + 0.1 is the loop's own.
        rows = ap.turn_rows(self.marks(sampler_per_s=0, overhead_ns=0), [])["stages"]
        self.assertEqual((rows["capture"]["profiler_cpu_ms"], rows["capture"]["cpu_ms"]), (0.0, 0.6))
        # A sampler that used more than the stage's CPU: the loop keeps zero, never less, and the two add up.
        rows = ap.turn_rows(self.marks(sampler_per_s=1e9), [])["stages"]
        self.assertEqual((rows["ocr"]["profiler_cpu_ms"], rows["ocr"]["cpu_ms"]), (6.0, 0.0))
        for name in ap.STAGES:
            row = rows[name]
            self.assertAlmostEqual(row["cpu_ms"] + row["profiler_cpu_ms"], row["self_cpu_ms"] + row["children_cpu_ms"],
                                   places=2)

    def test_rss_runs_from_the_start_reading_to_the_end_reading_with_the_samples_inside(self):
        marks = self.marks()
        start = marks[1].t
        # One before the turn, two in OCR, one at the very boundary of OCR and decide, one after the turn.
        samples = [(-0.001, 99), (start + 0.005, 40 * MIB), (start + 0.008, 50 * MIB), (marks[2].t, 60 * MIB),
                   (marks[-1].t + 0.01, 70 * MIB)]
        rows = ap.turn_rows(marks, samples)["stages"]
        self.assertEqual([[[round(o, 6), b] for o, b in rows[name]["rss"]] for name in ("ocr", "capture")],
                         [[[0, 20 * MIB], [5.0, 40 * MIB], [8.0, 50 * MIB], [10.0, 20 * MIB]],
                          [[0, 20 * MIB], [1.0, 20 * MIB]]])  # the reading at each boundary
        self.assertEqual(rows["decide"]["rss"][1], [0.0, 60 * MIB])  # a boundary begins the next stage
        self.assertEqual(sum(len(row["rss"]) - 2 for row in rows.values()), 3)  # each reading is in one stage
        self.assertEqual((rows["ocr"]["surface_rss_bytes"], rows["ocr"]["runner_rss_bytes"]), (80 * MIB, 20 * MIB))

    def test_a_reading_just_before_the_end_of_a_stage_does_not_lie_behind_it(self):
        first, last = (ap.Mark(t, name, 0, 0, 20 * MIB, 80 * MIB, 0, 0, 0)
                       for t, name in ((0.0, "ocr"), (0.10007, None)))
        row = ap.turn_rows([first, last], [(0.10006, 30 * MIB)])["stages"]["ocr"]  # 100.06 rounds to 100.1
        self.assertEqual([round(offset, 6) for offset, _ in row["rss"]], [0, 100.07, 100.07])
        ap._check_stage("ocr", row, 4)

    def test_a_tick_of_the_surface_in_a_stage_shorter_than_a_tick_is_a_number_of_the_kernel(self):
        first, last = (ap.Mark(t, name, 0, 0, 20 * MIB, 80 * MIB, ticks, 0, 0)
                       for t, name, ticks in ((0.0, "decide", 0), (0.0007, None, 1)))
        row = ap.turn_rows([first, last], [])["stages"]["decide"]
        self.assertAlmostEqual(row["surface_cpu_ms"], ap.TICK_S * 1000)
        ap._check_stage("decide", row, 4)
        row["surface_cpu_ms"] = 3.5 * ap.TICK_S * 1000
        with self.assertRaisesRegex(ValueError, "not a whole number"):
            ap._check_stage("decide", row, 4)
        row["surface_cpu_ms"] = 10 * ap.TICK_S * 1000
        with self.assertRaisesRegex(ValueError, "4 CPUs can do"):
            ap._check_stage("decide", row, 4)

    def test_the_surface_cpu_is_counted_in_ticks_and_the_cycle_is_the_sum(self):
        rows = ap.turn_rows(self.marks(), [])["stages"]
        self.assertAlmostEqual(rows["click"]["surface_cpu_ms"], 4 * ap.TICK_S * 1000)
        self.assertAlmostEqual(ap.turn_rows(self.marks(), [])["cycle_ms"], 35.0)


class ProfilerOnAFakeProc(unittest.TestCase):
    def setUp(self):
        self.proc = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fake_proc(self.proc, {7: (0, 0, 100, [8], 100), 8: (7, 0, 50, [], 50)})

    def test_a_turn_is_delimited_by_its_boundaries_and_sampled_in_between(self):
        profiler = ap.Profiler(outside={8}, proc=self.proc, root=7, interval=0.005)
        with profiler:
            time.sleep(0.03)
            profiler.start()
            profiler.enter("capture")
            time.sleep(0.06)
            deadline = time.monotonic() + 10  # a busy machine may wake the sampler late
            begun = profiler.marks[0].t
            while sum(t >= begun for t, _ in list(profiler.samples)) < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            profiler.enter("ocr")
            profiler.enter("verify")
            row = profiler.finish()
        self.assertEqual(list(row["stages"]), ["capture", "ocr", "verify"])  # verify ended at once
        capture = row["stages"]["capture"]
        self.assertEqual(capture["rss"][0], [0, 100 * ap.PAGE])
        self.assertGreater(len(capture["rss"]), 3)  # the sampler read inside the stage
        self.assertGreater(capture["wall_ms"], 50)
        self.assertGreater(capture["profiler_cpu_ms"], 0)  # the boundary reading is the observer's
        self.assertEqual(row["stages"]["ocr"]["surface_rss_bytes"], 50 * ap.PAGE)
        # The cycle is the whole span; the stages are rounded one by one, so the sum may differ by a tenth.
        self.assertAlmostEqual(row["cycle_ms"], sum(s["wall_ms"] for s in row["stages"].values()), delta=0.2)
        self.assertEqual(profiler.marks, [])

    def test_a_boundary_waits_for_the_reading_under_way(self):
        # A reading that spans a boundary would leave its CPU to the stage after the one it ran in.
        profiler = ap.Profiler(outside={8}, proc=self.proc, root=7, interval=0.001)
        reading, go_on, read = threading.Event(), threading.Event(), profiler._read

        def slow():
            if threading.current_thread() is profiler._thread and not go_on.is_set():
                reading.set()
                go_on.wait(10)
            return read()

        with mock.patch.object(profiler, "_read", side_effect=slow), profiler:
            self.assertTrue(reading.wait(10))
            released = []
            timer = threading.Timer(0.3, lambda: (released.append(time.perf_counter()), go_on.set()))
            timer.start()
            profiler.enter("ocr")
            self.assertTrue(go_on.is_set())
            timer.join()
        # The stage ended when it was told so: the loop's own clock does not see the wait either.
        self.assertLess(profiler.marks[0].t, released[0])
        self.assertLess(profiler.samples[0][0], profiler.marks[0].t)
        self.assertGreater(profiler.marks[0].sampler_ns, 0)

    def test_a_turn_that_broke_is_not_profiled_and_a_lost_sampler_is_named(self):
        profiler = ap.Profiler(proc=self.proc, root=7)
        profiler.enter("capture")
        profiler.discard()
        self.assertEqual(profiler.marks, [])
        (self.proc / "7/stat").unlink()
        with self.assertRaisesRegex(ValueError, "cannot read the resident set of pid 7"):
            profiler.enter("ocr")
        lost = ap.Profiler(proc=self.proc, root=7, interval=0.001)
        with self.assertRaisesRegex(ValueError, "the sampler stopped"):
            with lost:
                time.sleep(0.05)  # the thread meets the missing root and stops; leaving names it
        self.assertEqual(lost.samples, [])


# --- the census --------------------------------------------------------------------------


class Census(unittest.TestCase):
    @staticmethod
    def read(per_run, runs=1):
        """A VmHWM that grows through `per_run` on every run and then is gone: the child has exited."""
        return mock.patch.object(ap, "high_water", side_effect=[*per_run, None] * runs)

    def test_the_peak_is_the_last_high_water_mark_and_the_cpu_is_the_kernel_s(self):
        with self.read([4 * MIB, 9 * MIB]) as hwm:
            status, peak, cpu = ap.spawn(PYTHON)
        self.assertEqual((status, peak), (0, 9 * MIB))
        self.assertGreaterEqual(cpu, 0)
        self.assertEqual(hwm.call_count, 3)

    def test_a_child_that_exits_before_one_reading_is_no_measurement(self):
        with self.read([]):
            self.assertIsNone(ap.spawn(PYTHON)[0])
        with self.read([]):
            got = ap.census(PYTHON, runs=1)
        self.assertEqual(got["exit"], [None])
        self.assertEqual((got["peak_rss_bytes"]["max"], got["cpu_ms"]["mean"]), (0, 0))

    def test_a_failing_child_and_one_that_hangs_are_failed_runs(self):
        with self.read([4 * MIB]):
            self.assertEqual(ap.spawn([*PYTHON[:-1], "import sys; sys.exit(3)"])[0], 3)
        hang = [sys.executable, "-I", "-S", "-c", "import time; time.sleep(30)"]
        with mock.patch.object(ap, "high_water", return_value=4 * MIB) as hwm:
            started = time.monotonic()
            self.assertIsNone(ap.spawn(hang, timeout=0.2)[0])
        self.assertLess(time.monotonic() - started, 5)
        self.assertGreater(hwm.call_count, 1)

    def test_the_census_counts_runs_and_leaves_failed_ones_out_of_the_numbers(self):
        with self.read([4 * MIB, 6 * MIB], runs=3):
            got = ap.census(PYTHON, runs=3)
        self.assertEqual(got["exit"], [0, 0, 0])
        self.assertEqual(got["peak_rss_bytes"], {"max": 6 * MIB, "mean": 6 * MIB})
        self.assertEqual(got["runs"], 3)
        self.assertIn("VmHWM", got["ram_source"])
        with self.read([4 * MIB, 2 * MIB], runs=2):
            got = ap.census([*PYTHON[:-1], "import sys; sys.exit(1)"], runs=2)
        self.assertEqual(got["exit"], [1, 1])
        self.assertEqual(got["peak_rss_bytes"], {"max": 0, "mean": 0})
        with self.assertRaises(OSError):
            ap.spawn(["no-such-binary-anywhere"])


# --- the summary -------------------------------------------------------------------------


class Summary(unittest.TestCase):
    def test_times_are_added_the_same_way_on_every_python(self):
        # Ten times 0.1 is 0.9999999999999999 with the `sum` of Python 3.11 and 1.0 with the one of 3.12.
        row = {"stages": {f"s{i}": stage(0.1, 0.1, (MIB, MIB), profiler=0.1) for i in range(10)}}
        window = ap._window(row, list(row["stages"]))
        self.assertEqual((window["wall_ms"], window["cpu_ms"], window["profiler_cpu_ms"]), (1.0, 1.0, 1.0))

    def test_the_stage_summary_is_made_from_the_turns(self):
        turns = [turn(0), turn(1, scale=2.0), turn(2, walls=(10.0, 100.0, 0.5, 50.0, 300.0))]
        stages = ap.summarize(turns)
        self.assertEqual(list(stages), [*ap.STAGES, "turn", "cycle"])
        ocr = stages["ocr"]
        self.assertEqual(ocr["turns"], 3)
        self.assertEqual(ocr["wall_ms"], {"p50": 230.0, "p95": 460.0, "mean": round(790 / 3, 2), "max": 460.0})
        self.assertEqual(ocr["cpu_pct"], 87.0)
        self.assertEqual(ocr["rss_bytes"], {"mean": round(52.5 * MIB), "peak": 120 * MIB})  # 42.5, 72.5, 42.5
        self.assertAlmostEqual(sum(stages[name]["share"] for name in ap.STAGES), 1.0, places=4)
        self.assertEqual(stages["cycle"]["share"], 1.0)
        self.assertEqual(stages["cycle"]["wall_ms"]["p50"], 788.6)
        self.assertEqual(stages["cycle"]["rss_bytes"]["peak"], 120 * MIB)  # the widest reading of any stage

    def test_the_turn_is_capture_to_click_and_the_cycle_capture_to_verify(self):
        stages = ap.summarize([turn(0)])
        self.assertEqual(stages["turn"]["wall_ms"]["p50"], 368.6)
        self.assertEqual(stages["cycle"]["wall_ms"]["p50"], 788.6)
        self.assertAlmostEqual(stages["turn"]["cpu_ms"]["p50"] + stages["verify"]["cpu_ms"]["p50"],
                               stages["cycle"]["cpu_ms"]["p50"], places=1)
        self.assertEqual(stages["turn"]["rss_bytes"]["peak"], 60 * MIB)

    def test_the_curve_leaves_out_the_reading_at_the_end_of_a_stage(self):
        turns = [turn(0)]
        for name in ("ocr", "verify"):
            turns[0]["stages"][name]["rss"].insert(1, [25.0, 50 * MIB])
        got = ap.curve(turns)
        self.assertEqual(got["bucket_ms"], 25)
        self.assertEqual(got["stages"]["ocr"], [[0, 25 * MIB], [25, 50 * MIB], [100, 44564480]])  # the middle reading
        self.assertEqual(got["stages"]["decide"], [[0, 25 * MIB]])
        self.assertEqual(ap.curve([])["stages"], {name: [] for name in ap.STAGES})

    def test_the_peak_is_the_largest_reading_of_any_turn(self):
        turns = [turn(0), turn(1, scale=3.0)]
        self.assertEqual(ap.peak_rss(turns), 180 * MIB)
        self.assertEqual(ap.peak_rss(turns, stages=("decide",)), 75 * MIB)


# --- the gate ----------------------------------------------------------------------------


class Gate(unittest.TestCase):
    def test_a_receipt_the_profiler_wrote_passes_and_its_numbers_are_made_again(self):
        report = ap.analyze(receipt())
        self.assertEqual(report["failures"], [])
        self.assertTrue(report["ok"])
        self.assertEqual((report["turns"], report["passed"]), (20, 20))
        self.assertEqual(report["peak_rss_bytes"], 60 * MIB)
        self.assertEqual(report["baseline"], None)
        self.assertEqual(report["budgets"]["ram_headroom"], 1.0)
        self.assertEqual(report["cycle_cpu_pct"], receipt()["stages"]["cycle"]["cpu_pct"])
        self.assertGreaterEqual(report["profiler_share"], 0)

    def test_a_changed_summary_number_is_found(self):
        doc = receipt()
        doc["stages"]["ocr"]["cpu_pct"] = 1.0
        self.assertIn("stages.ocr.cpu_pct: the receipt says 1.0, its turns give 87.0", failures(doc))
        doc = receipt()
        doc["stages"]["cycle"]["rss_bytes"]["peak"] = 1
        self.assertIn("stages.cycle.rss_bytes.peak: the receipt says 1, its turns give 62914560", failures(doc))
        doc = receipt()
        doc["curve"]["stages"]["ocr"][0][1] = 1
        self.assertIn("curve.stages.ocr[0][1]: the receipt says 1, its turns give 26214400", failures(doc))
        doc = receipt(stages=None, curve=None)
        self.assertEqual([f.startswith(prefix) for f in failures(doc) if f.startswith(("stages", "curve"))
                          for prefix in [f.split(",")[0]]],
                         [True, True])  # "stages: the receipt says None" and the same for the curve

    def test_a_turn_that_did_not_pass_fails_and_is_left_out_of_the_numbers(self):
        doc = receipt()
        doc["turns"][3].update(passed=False, error="no OCR word matches 'Apply'")
        found = failures(doc)
        self.assertIn("turn-failed: turns[3] (d04) did not pass: no OCR word matches 'Apply'", found)
        self.assertIn("stages.ocr.turns: the receipt says 20, its turns give 19", found)

    def test_a_receipt_where_every_turn_failed_names_the_turns_and_nothing_else(self):
        doc = receipt()
        for row in doc["turns"]:
            row.update(passed=False, error="click did not land")
        report = ap.analyze(doc)
        self.assertEqual(report["failures"], [f"turn-failed: turns[{i}] (d{i % 10 + 1:02d}) did not pass: "
                                             f"click did not land" for i in range(20)])
        self.assertEqual((report["ok"], report["passed"], report["peak_rss_bytes"]), (False, 0, 0))
        self.assertEqual(report["cycle_cpu_pct"], 0.0)

    def test_a_missing_stage_fails_the_turn(self):
        for name in ap.STAGES:
            doc = receipt()
            del doc["turns"][5]["stages"][name]
            found = failures(doc)
            self.assertIn(f"stage-missing: turns[5] ({doc['turns'][5]['task']}) has no {name}", found)
        doc = receipt()
        doc.update(turns=[{"task": "d01", "round": 0}], tasks=["d01"], rounds=1)
        self.assertEqual(failures(doc), ["stage-missing: turns[0] is not a turn with stages",
                                          "too-few-turns: 1 turns in the receipt; a profile needs 20 or more"])

    def test_a_number_a_stopwatch_cannot_have_produced_fails(self):
        def broken(change, where, text):
            doc = receipt()
            change(doc["turns"][2]["stages"]["ocr"])
            found = failures(doc)
            self.assertTrue(any(f.startswith(f"stage-number: turns[2] ocr {where}: ") and text in f for f in found),
                            found)

        broken(lambda s: s.update(cpu_ms=-0.5), "cpu_ms", "non-negative")
        broken(lambda s: s.update(wall_ms=0), "wall_ms", "positive")
        broken(lambda s: s.update(cpu_ms=float("nan")), "cpu_ms", "finite")
        broken(lambda s: s.update(cpu_ms="12"), "cpu_ms", "a number")
        broken(lambda s: s.update(profiler_cpu_ms=100.0), "cpu_ms", "is not self")
        broken(lambda s: s.update(self_cpu_ms=10_000.0, cpu_ms=9_999.5), "cpu_ms", "4 CPUs can do")
        broken(lambda s: s.update(surface_cpu_ms=5000.0), "surface_cpu_ms", "4 CPUs can do")
        broken(lambda s: s.update(rss=[[5, 1], [10, 2]]), "rss", "it runs 5.0 to 10.0 ms")
        broken(lambda s: s.update(rss=[[0, 1], [200, 2], [100, 3]]), "rss[2]", "begins before")
        broken(lambda s: s.update(rss=[[0, 1]]), "rss", "a reading at the start and at the end")
        broken(lambda s: s.update(rss=[[0, -1], [230, 2]]), "rss[0] bytes", "positive")
        broken(lambda s: s.update(rss=[[0, 0], [230, 0]]), "rss[0] bytes", "positive")
        broken(lambda s: s.update(runner_rss_bytes=7), "runner_rss_bytes", "not the first reading")
        broken(lambda s: s.update(surface_rss_bytes=None), "surface_rss_bytes", "a number")
        broken(lambda s: s["rss"].__setitem__(-1, [229.0, 2]), "rss", "it runs 0.0 to 229.0 ms, the stage 0 to 230.0 ms")
        broken(lambda s: s["rss"].__setitem__(-1, [230.06, 2]), "rss", "the stage 0 to 230.0 ms")

    def test_the_latency_is_capture_to_click_and_the_cycle_is_the_sum(self):
        doc = receipt()
        doc["turns"][1]["latency_ms"] = 500.0
        self.assertIn("stage-number: turns[1] latency_ms: 500.0 is not the 368.60 ms of capture to click",
                      failures(doc))
        doc = receipt()
        doc["turns"][1]["latency_ms"] = 371.0  # a scheduler stretched the gap before the first boundary
        self.assertEqual(failures(doc), [])
        doc = receipt()
        doc["turns"][1]["cycle_ms"] = 500.0
        self.assertIn("stage-number: turns[1] cycle_ms: 500.0 is not the sum of its stages", failures(doc))

    def test_too_few_turns_a_receipt_not_measured_and_a_machine_too_big(self):
        self.assertTrue(any(f.startswith("too-few-turns: 3 turns") for f in
                            failures(receipt(turns=[turn(i) for i in range(3)]))))
        self.assertIn('not-measured: the receipt is "demo"; only a measured loop has a footprint',
                      failures(receipt(prov="demo")))
        self.assertIn("machine-too-big: the loop ran on 6 CPUs; the budget is 4",
                      failures(receipt(machine={"cpus": 6, "memory_bytes": 8 * GIB})))
        self.assertIn("machine-too-big: the loop ran with 18.00 GiB of memory; the budget is 8.00 GiB",
                      failures(receipt(machine={"cpus": 4, "memory_bytes": 18 * GIB})))
        self.assertEqual(failures(receipt(), cpus=8, memory_bytes=32 * GIB), [])

    def test_the_peak_over_the_ram_budget_and_a_profiler_that_cost_too_much(self):
        doc = receipt()
        for row in doc["turns"]:
            row["stages"]["ocr"]["rss"][-1][1] = 3 * GIB
        found = failures(restated(doc))
        self.assertIn("peak-ram-over-budget: the loop's tree peaked at 3.000 GiB; the budget is under 2.00 GiB",
                      found)
        self.assertEqual(failures(restated(doc), ram_budget_bytes=4 * GIB), [])
        doc = receipt()
        for row in doc["turns"]:
            for name in ap.STAGES:
                s = row["stages"][name]
                s.update(cpu_ms=0.0, profiler_cpu_ms=round(s["self_cpu_ms"] + s["children_cpu_ms"], 3))
        doc = restated(doc)
        spent = doc["stages"]["cycle"]["profiler_cpu_ms"]["mean"]
        self.assertIn(f"profiler-too-costly: the profiler used {spent:.1f} ms of every {spent:.1f} ms of cycle "
                      "CPU, more than a tenth", failures(doc))

    def test_the_census_needs_every_program_with_clean_runs(self):
        doc = receipt(processes={})
        self.assertEqual([f for f in failures(doc) if f.startswith("census-missing")],
                         ["census-missing: no measurement of scrot", "census-missing: no measurement of tesseract",
                          "census-missing: no measurement of xdotool", "census-missing: no measurement of runner"])
        self.assertIn("census-missing: processes is missing", failures(receipt(processes=[])))
        for change, text in ((lambda p: p["scrot"].update(exit=[0, 1]), "a run of the census failed: [0, 1]"),
                             (lambda p: p["tesseract"].update(runs=0), "runs must be a whole number of 1 or more"),
                             (lambda p: p["xdotool click"].update(runs=3), "a run of the census failed: [0, 0]"),
                             (lambda p: p["xdotool pointer"]["peak_rss_bytes"].update(max=0),
                              "peak: expected a finite positive"),
                             (lambda p: p["scrot"].update(cpu_ms={"mean": -1}),
                              "cpu_ms: expected a finite non-negative")):
            doc = receipt()
            change(doc["processes"])
            found = failures(doc)
            self.assertTrue(any(f.startswith("census-failed:") and text in f for f in found), found)
        doc = receipt()
        del doc["processes"]["xdotool pointer"]  # one census of xdotool is enough for the program
        self.assertEqual(failures(doc), [])

    def test_a_receipt_that_cannot_be_read_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "expected a"):
            ap.analyze({"schema": "coreglass/action-loop/v1"})
        with self.assertRaisesRegex(ValueError, '"prov" is'):
            ap.analyze(receipt(prov="guess"))
        with self.assertRaisesRegex(ValueError, '"prov" is None'):
            doc = receipt()
            del doc["prov"]
            ap.analyze(doc)
        with self.assertRaisesRegex(ValueError, '"machine" is missing'):
            ap.analyze(receipt(machine=None))
        with self.assertRaisesRegex(ValueError, 'machine "cpus"'):
            ap.analyze(receipt(machine={"cpus": 0, "memory_bytes": 8 * GIB}))
        with self.assertRaisesRegex(ValueError, '"turns" is empty'):
            doc = receipt()
            doc["turns"] = []
            ap.analyze(doc)
        with self.assertRaisesRegex(ValueError, "--min-turns"):
            ap.analyze(receipt(), min_turns=0)
        with self.assertRaisesRegex(ValueError, "--ram-headroom"):
            ap.analyze(receipt(), ram_headroom=-1)

    def test_the_turns_are_the_declared_tasks_in_the_declared_rounds(self):
        doc = receipt()
        doc["turns"][10:] = [dict(row) for row in doc["turns"][:10]]  # the first round, twice
        self.assertEqual(failures(restated(doc)),
                         ["turns-not-declared: the 20 turns are not 10 tasks once in each of 2 rounds"])
        for change in ({"rounds": 3}, {"tasks": ["d01"]}, {"tasks": None}, {"rounds": None}):
            found = failures(receipt(**change))
            self.assertEqual([f.split(":")[0] for f in found], ["turns-not-declared"], found)

    def test_a_turn_the_sampler_never_read_is_no_profile(self):
        doc = receipt()
        for row in doc["turns"][4]["stages"].values():
            row["rss"] = [row["rss"][0], row["rss"][-1]]
        self.assertIn("stage-number: turns[4] rss: the sampler read nothing in the 788.6 ms between the boundaries",
                      failures(doc))

    def test_a_field_of_the_wrong_shape_is_a_finding(self):
        doc = receipt()
        doc["turns"][0]["stages"]["ocr"] = None
        self.assertIn("stage-number: turns[0] ocr: expected a stage, got None", failures(doc))
        for key in ("peak_rss_bytes", "cpu_ms"):
            doc = receipt()
            doc["processes"]["scrot"][key] = 5
            self.assertEqual([f.split(":")[0] for f in failures(doc)], ["census-failed"])

    def test_a_mean_written_into_a_stage_is_not_read(self):
        doc = receipt()
        doc["turns"][0]["stages"]["ocr"]["mean_rss"] = 10 * GIB
        self.assertEqual(ap.summarize(doc["turns"]), doc["stages"])

    def test_a_passed_turn_shows_its_click_and_its_result(self):
        for change, text in (({"clicked_label": "Cancel"}, "clicked_label: 'Cancel' does not show 'Apply'"),
                             ({"result_text": "Report Cancelled"}, "does not show 'Applied'"),
                             ({"result_text": None}, "result_text: None does not show 'Applied'"),
                             ({"click": {"x": 1, "y": 2, "verified": [3, 4]}}, "the pointer was not read back"),
                             ({"click": None}, "the pointer was not read back"),
                             ({"task": "d99"}, "task: 'd99' is not a task of the suite")):
            doc = receipt()
            doc["turns"][0].update(change)
            found = failures(doc)
            self.assertTrue(any(f.startswith("turn-unproven: turns[0]") and text in f for f in found), found)

    def test_a_baseline_without_a_peak_is_unreadable(self):
        self.assertEqual(failures(receipt(), baseline={}),
                         ["baseline-unreadable: the baseline is not a coreglass/action-profile/v1 receipt"])
        for change in (lambda b: b.pop("stages"), lambda b: b.update(stages=["ocr"]), lambda b: b.pop("processes"),
                       lambda b: b["stages"].pop("ocr"), lambda b: b["stages"]["ocr"]["rss_bytes"].update(peak=0),
                       lambda b: b["processes"].pop("runner"), lambda b: b["processes"].update(scrot=[]),
                       lambda b: b["processes"].pop("xdotool pointer")):
            baseline = receipt()
            change(baseline)
            found = failures(receipt(), baseline=baseline)
            self.assertEqual([f.split(":")[0] for f in found], ["baseline-unreadable"], found)

    def test_a_baseline_admits_twice_its_ram_and_no_more(self):
        baseline = receipt(path="receipts/action-loop-footprint/receipt.json")
        self.assertEqual(failures(receipt(), baseline=baseline), [])
        bigger = receipt()
        for row in bigger["turns"]:
            row["stages"]["ocr"]["rss"][-1][1] = 121 * MIB
        found = failures(restated(bigger), baseline=baseline)
        self.assertEqual([f for f in found if f.startswith("ram-regression")],
                         ["ram-regression: ocr peaks at 121.0 MiB; the baseline's 60.0 MiB plus 100% is 120.0 MiB"])
        self.assertEqual(failures(restated(bigger), baseline=baseline, ram_headroom=1.5), [])
        program = receipt()
        program["processes"]["scrot"]["peak_rss_bytes"]["max"] = 15 * MIB
        self.assertIn("ram-regression: scrot peaks at 15.0 MiB; the baseline's 7.0 MiB plus 100% is 14.0 MiB",
                      failures(program, baseline=baseline))
        self.assertIn("baseline-unreadable: the baseline is not a coreglass/action-profile/v1 receipt",
                      failures(receipt(), baseline={"path": "x.json", "error": "no such file"}))
        self.assertEqual(ap.analyze(receipt(), baseline=baseline)["baseline"], {"path": baseline["path"]})
        # A leaf that is null in the baseline is no number to compare with: the gate says so and does not pass.
        sparse = {"schema": ap.SCHEMA, "stages": {"ocr": {"rss_bytes": None}},
                  "processes": {"scrot": None, "tesseract": {"peak_rss_bytes": None}}}
        self.assertEqual(failures(receipt(), baseline=sparse), [
            "baseline-unreadable: the baseline's processes scrot peak_rss_bytes max: expected a number, got None"])

    def test_markdown_prints_every_stage_the_census_and_the_verdict(self):
        doc = receipt()
        doc["machine"] = {"cpus": 4, "memory_bytes": 8 * GIB, "cpu": "AMD FX-8370", "os": "Debian GNU/Linux 12"}
        doc["gate"] = ap.analyze(doc)
        text = ap.markdown(doc)
        for name in (*ap.STAGES, "turn", "cycle"):
            self.assertIn(f"| {name} |", text)
        self.assertIn("| tesseract | 2 | 37.0 | 260.0 |", text)
        self.assertIn("| runner | None | 26.0 | - |", text)
        self.assertIn("4 CPUs and 8.00 GiB (AMD FX-8370, Debian GNU/Linux 12)", text)
        self.assertIn("gate passed", text)
        doc["gate"] = {"ok": False, "failures": ["turn-failed: turns[0]"]}
        self.assertIn("GATE FAILED", ap.markdown(doc))
        self.assertNotIn("GATE FAILED", ap.markdown({"schema": ap.SCHEMA}))


# --- the committed receipt ---------------------------------------------------------------


class CommittedReceipt(unittest.TestCase):
    def test_the_baseline_profile_of_the_mid_range_machine_holds(self):
        doc = json.loads(RECEIPT.read_text())
        self.assertEqual((doc["schema"], doc["prov"]), (ap.SCHEMA, "measured"))
        self.assertEqual((doc["surface"], doc["screen"], doc["rounds"]), ("desktop", [800, 520], 3))
        self.assertEqual(sorted(doc["tasks"]), [f"d{n:02d}" for n in range(1, 11)])
        machine = doc["machine"]
        self.assertLessEqual(machine["cpus"], 4)
        self.assertLessEqual(machine["memory_bytes"], 8 * GIB)
        self.assertEqual((machine["cpu_limit"], machine["memory_limit"]), ("cgroup v2 cpu.max", "cgroup v2 memory.max"))
        self.assertEqual(len(doc["loadavg_at_start"]), 3)  # the load of the machine, read when the run began
        self.assertNotIn("/home/", RECEIPT.read_text())  # no path of the machine is in the repository
        self.assertTrue(all(word in machine["cpu"] for word in ("AMD", "FX-8370")), machine)
        for tool in ("tesseract", "scrot", "xdotool", "xvfb"):
            self.assertNotEqual(doc["tools"][tool], "unknown", tool)
        report = ap.analyze(doc)
        self.assertEqual(report["failures"], [])
        self.assertEqual((report["turns"], report["passed"]), (30, 30))
        self.assertTrue(all(row["passed"] and row["click"]["verified"] == [row["click"]["x"], row["click"]["y"]]
                            for row in doc["turns"]))
        self.assertTrue(all(row["expect"] in row["result_text"] for row in doc["turns"]))
        stages = doc["stages"]
        for name in ap.STAGES:
            self.assertGreater(stages[name]["wall_ms"]["mean"], 0)
            self.assertGreater(stages[name]["rss_bytes"]["peak"], stages[name]["rss_bytes"]["mean"])
            self.assertLessEqual(stages[name]["cpu_pct"], 100 * machine["cpus"])
        self.assertLess(stages["turn"]["wall_ms"]["p95"], ap.action_loop.DEFAULT_BUDGET_MS)
        self.assertLess(report["peak_rss_bytes"], ap.DEFAULT_RAM_BYTES)
        self.assertGreater(stages["ocr"]["share"], stages["decide"]["share"])
        self.assertEqual(list(doc["curve"]["stages"]), list(ap.STAGES))
        for name in ("scrot", "tesseract", "xdotool click", "xdotool pointer"):
            self.assertGreater(doc["processes"][name]["peak_rss_bytes"]["max"], 0)
        self.assertGreater(doc["processes"]["tesseract"]["peak_rss_bytes"]["max"],
                           doc["processes"]["scrot"]["peak_rss_bytes"]["max"])
        self.assertIn("gate passed", ap.markdown(doc))


# --- the driver --------------------------------------------------------------------------


class FakeProfiler:
    """Stands in for the profiler: the sequence of the stages it was told, and canned rows."""

    def __init__(self):
        self.calls = []
        self.outside = None

    def start(self):
        self.calls.append("start")

    def enter(self, stage):
        self.calls.append(stage)

    def finish(self):
        self.calls.append("finish")
        row = turn(0)
        return {"stages": row["stages"], "cycle_ms": row["cycle_ms"]}

    def discard(self):
        self.calls.append("discard")


class FakeSurface:
    name = "desktop"

    def __init__(self):
        self.clicks = []

    def pids(self):
        return {11, 12}

    def start(self, scene, tmp):
        self.scene = scene

    def capture(self, path):
        Path(path).write_text("pixels")

    def click(self, x, y):
        self.clicks.append([x, y])
        return [x, y]


WORDS = [{"text": "Report", "conf": 90.0, "box": [10, 10, 100, 30]},
         {"text": "Apply", "conf": 95.0, "box": [500, 400, 60, 20]}]
AFTER = [*WORDS, {"text": "Applied", "conf": 93.0, "box": [120, 75, 80, 20]}]


class Turn(unittest.TestCase):
    def run_turn(self, after=AFTER, before=WORDS):
        shots = {name: (after if name.endswith("after.png") else before)
                 for name in ("d01-before.png", "d01-after.png")}
        surface, profiler = FakeSurface(), FakeProfiler()
        scene = bench.action_tasks.task("d01")
        with mock.patch.object(bench.action_loop, "ocr", side_effect=lambda image: shots[Path(image).name]), \
                mock.patch.object(bench.suite, "wait_for_text"), mock.patch.object(bench.time, "sleep"), \
                tempfile.TemporaryDirectory() as tmp:
            row = bench.turn(surface, scene, tmp, profiler, {"task": "d01", "round": 0})
        return row, surface, profiler

    def test_the_profiled_window_runs_from_capture_to_the_verified_result(self):
        row, surface, profiler = self.run_turn()
        self.assertEqual(profiler.calls, ["start", "capture", "ocr", "decide", "click", "verify", "finish"])
        self.assertEqual(profiler.outside, {11, 12})
        self.assertTrue(row["passed"])
        self.assertEqual(row["verify_attempts"], 1)
        self.assertEqual(list(row["stages"]), list(ap.STAGES))
        self.assertAlmostEqual(row["latency_ms"], sum(row["stages_ms"].values()), delta=0.5)
        self.assertEqual(surface.clicks, [[530, 410]])
        self.assertIn("Applied", row["result_text"])

    def test_a_label_that_is_not_on_screen_is_not_profiled(self):
        row, surface, profiler = self.run_turn(before=WORDS[:1])
        self.assertEqual(profiler.calls, ["start", "capture", "ocr", "decide", "discard"])
        self.assertFalse(row["passed"])
        self.assertNotIn("stages", row)
        self.assertEqual(surface.clicks, [])
        self.assertIn("no OCR word matches 'Apply'", row["error"])

    def test_a_screen_that_never_shows_the_result_fails_after_three_settles(self):
        row, surface, profiler = self.run_turn(after=WORDS)
        self.assertEqual(profiler.calls[-1], "finish")
        self.assertFalse(row["passed"])
        self.assertEqual(row["verify_attempts"], 3)
        self.assertIn("the screen never read 'Applied'", row["error"])

    def test_a_broken_surface_fails_the_row_and_resets_the_profiler(self):
        class Broken(FakeSurface):
            def start(self, scene, tmp):
                raise bench.suite.SuiteError("the desktop fixture exited")

        profiler = FakeProfiler()
        with tempfile.TemporaryDirectory() as tmp:
            row = bench.attempt(Broken(), bench.action_tasks.task("d01"), 1, tmp, profiler)
        self.assertEqual(profiler.calls, ["discard"])
        self.assertFalse(row["passed"])
        self.assertNotIn("stages", row)
        self.assertEqual((row["task"], row["round"]), ("d01", 1))
        self.assertIn("the desktop fixture exited", row["error"])

    def test_a_turn_that_breaks_after_its_result_was_read_did_not_pass(self):
        def breaks(surface, scene, tmp, profiler, row):
            row["passed"] = True
            raise ValueError("cannot read the resident set of pid 7")

        with mock.patch.object(bench, "turn", side_effect=breaks):
            row = bench.attempt(FakeSurface(), bench.action_tasks.task("d01"), 0, ".", FakeProfiler())
        self.assertEqual((row["passed"], row["error"]), (False, "ValueError: cannot read the resident set of pid 7"))

    def test_the_census_runs_each_program_of_the_loop(self):
        with mock.patch.object(bench.action_profile, "census",
                               side_effect=lambda cmd, runs, env: {"command": cmd, "runs": runs}) as census, \
                mock.patch.object(bench.shutil, "which", side_effect=lambda name: "/usr/bin/" + name), \
                mock.patch.object(bench.action_profile, "high_water", return_value=26 * MIB), \
                mock.patch.dict(os.environ, {"DISPLAY": ":90"}):
            got = bench.census("census.png", 203, 170, 3)
        self.assertEqual(list(got), ["scrot", "tesseract", "xdotool click", "xdotool pointer", "runner"])
        self.assertEqual(got["scrot"]["command"], ["/usr/bin/scrot", "-o", "census.png"])
        self.assertEqual(got["tesseract"]["command"][1:], ["census.png", "-", "--psm", "11", "tsv"])
        self.assertEqual(got["xdotool click"]["command"], ["/usr/bin/xdotool", "mousemove", "203", "170", "click", "1"])
        self.assertEqual(got["xdotool pointer"]["command"], ["/usr/bin/xdotool", "getmouselocation", "--shell"])
        self.assertEqual(census.call_args_list[0].args[2]["OMP_THREAD_LIMIT"], "1")
        self.assertEqual(got["runner"]["peak_rss_bytes"], {"max": 26 * MIB})
        self.assertIsNone(got["runner"]["runs"])


class Driver(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.tmp / "receipt.json"

    def test_a_missing_binary_ends_the_run_before_any_receipt(self):
        self.out.write_text("an earlier receipt")
        with mock.patch.object(bench.shutil, "which", return_value=None), \
                mock.patch.object(bench.importlib.util, "find_spec", return_value=object()), \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(bench.main(["-o", str(self.out)]), 2)
        said = err.getvalue()
        self.assertTrue(said.startswith("bench_action_profile: ProfileError: needs local tesseract, xdotool, scrot, "
                                        "Xvfb, xdpyinfo"), said)  # then tkinter too, where it is not installed
        self.assertTrue(said.rstrip().endswith("no cloud fallback"), said)
        self.assertFalse(self.out.exists())
        with mock.patch.object(bench.importlib.util, "find_spec", return_value=None), \
                mock.patch.object(bench.shutil, "which", return_value="/bin/x"), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(bench.main(["-o", str(self.out)]), 2)
        self.assertIn("needs local python3-tk (tkinter); no cloud fallback", err.getvalue())
        self.assertFalse(self.out.exists())

    def test_the_receipt_is_written_with_its_verdict_and_the_exit_status_follows(self):
        doc = receipt()
        with mock.patch.object(bench, "run", return_value=doc), redirect_stdout(io.StringIO()):
            self.assertEqual(bench.main(["-o", str(self.out), "--min-turns", "10"]), 0)
            self.assertEqual(bench.main(["-o", str(self.out), "--min-turns", "30"]), 1)
        written = json.loads(self.out.read_text())
        self.assertFalse(written["gate"]["ok"])
        self.assertEqual(written["gate"]["failures"],
                         ["too-few-turns: 20 turns in the receipt; a profile needs 30 or more"])
        self.assertNotIn("baseline", written)

    def run_with(self, rows, *options):
        """`main` over canned turns: everything of the run is real but the desktop and the programs."""
        doc = receipt()
        rows = iter(rows)
        with mock.patch.object(bench, "require_binaries"), mock.patch.object(bench.suite, "Desktop"), \
                mock.patch.object(bench.action_profile, "Profiler"), \
                mock.patch.object(bench, "attempt", side_effect=lambda *_: next(rows)), \
                mock.patch.object(bench, "census", return_value=doc["processes"]), \
                mock.patch.object(bench, "tool_versions", return_value={}), \
                mock.patch.object(bench.action_profile, "machine", return_value=doc["machine"]), \
                redirect_stdout(io.StringIO()):
            status = bench.main(["-o", str(self.out), "--warmup", "0", *options])
        return status, json.loads(self.out.read_text())["gate"]["failures"]

    def test_a_failed_turn_is_exit_1_with_a_receipt_that_names_only_that_turn(self):
        self.assertEqual(self.run_with([turn(i) for i in range(30)]), (0, []))
        broke = {"task": "d04", "round": 0, "passed": False, "error": "no OCR word matches 'Save'"}
        unread = {**turn(3), "passed": False, "error": "the screen never read 'Saved'"}
        for failed in (broke, unread):  # one without stages, one with them
            rows = [turn(i) for i in range(30)]
            rows[3] = failed
            self.assertEqual(self.run_with(rows), (1, [f"turn-failed: turns[3] (d04) did not pass: {failed['error']}"]))
        status, found = self.run_with([{**broke, "task": f"d{i % 10 + 1:02d}", "round": i // 10} for i in range(30)])
        # With no click there is no last screen to run the census on, so each program is missing too.
        self.assertEqual((status, [f.split(":")[0] for f in found]), (1, ["turn-failed"] * 30 + ["census-missing"] * 4))

    def test_a_baseline_that_is_not_an_object_is_unreadable(self):
        baseline = self.tmp / "baseline.json"
        for text in ("[]", "null", "3"):
            baseline.write_text(text)
            status, found = self.run_with([turn(i) for i in range(30)], "--baseline", str(baseline))
            self.assertEqual(status, 1)
            self.assertTrue(found[0].startswith("baseline-unreadable"), found)

    def test_a_baseline_is_read_before_the_run_and_compared_by_ram(self):
        baseline = self.tmp / "baseline.json"
        baseline.write_text(json.dumps(receipt(path="receipts/action-loop-footprint/receipt.json")))
        with mock.patch.object(bench, "run", return_value=receipt()), redirect_stdout(io.StringIO()):
            self.assertEqual(bench.main(["-o", str(self.out), "--min-turns", "10", "--baseline", str(baseline)]), 0)
        self.assertEqual(json.loads(self.out.read_text())["baseline"], {"path": str(baseline)})
        bigger = receipt()
        for row in bigger["turns"]:
            row["stages"]["ocr"]["rss"][-1][1] = 200 * MIB
        with mock.patch.object(bench, "run", return_value=restated(bigger)), redirect_stdout(io.StringIO()):
            self.assertEqual(bench.main(["-o", str(self.out), "--min-turns", "10", "--baseline", str(baseline)]), 1)
        self.assertIn("ram-regression: ocr", json.loads(self.out.read_text())["gate"]["failures"][0])
        with mock.patch.object(bench, "run", return_value=receipt()), redirect_stdout(io.StringIO()):
            self.assertEqual(bench.main(["-o", str(self.out), "--baseline", str(self.tmp / "none.json")]), 1)
        self.assertTrue(json.loads(self.out.read_text())["gate"]["failures"][0].startswith("baseline-unreadable"))

    def test_a_run_that_cannot_happen_leaves_no_receipt(self):
        self.out.write_text("an earlier receipt")
        with mock.patch.object(bench, "run", side_effect=bench.suite.SuiteError("no Xvfb display came up")), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(bench.main(["-o", str(self.out)]), 2)
        self.assertFalse(self.out.exists())
        self.out.write_text("an earlier receipt")
        # A fault of the driver itself is still a run that could not happen: no traceback, no receipt.
        with mock.patch.object(bench, "run", side_effect=KeyError("stages")), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(bench.main(["-o", str(self.out)]), 2)
        self.assertIn("bench_action_profile: KeyError: 'stages'", err.getvalue())
        self.assertFalse(self.out.exists())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
            bench.main(["--rounds", "0"])
        self.assertEqual(stopped.exception.code, 2)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
            bench.main(["--task", "d99"])
        self.assertEqual(stopped.exception.code, 2)
        self.out.write_text("an earlier receipt")
        for wrong in (["--min-turns", "0"], ["--ram-headroom", "-1"], ["--ram-headroom", "nan"], ["--cpus", "0"],
                      ["--memory-bytes", "inf"], ["--ram-budget-bytes", "-5"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                bench.main(["-o", str(self.out), *wrong])
            self.assertEqual((stopped.exception.code, self.out.read_text()), (2, "an earlier receipt"))
        with mock.patch.object(bench, "run") as run, redirect_stderr(io.StringIO()):
            self.assertEqual(bench.main(["-o", str(self.tmp)]), 2)  # a folder cannot be replaced by a receipt
        run.assert_not_called()

    def test_the_ten_desktop_tasks_are_the_workflow(self):
        self.assertEqual([scene["id"] for scene in bench.DESKTOP_TASKS], [f"d{n:02d}" for n in range(1, 11)])
        self.assertTrue(all(scene["surface"] == "desktop" for scene in bench.DESKTOP_TASKS))
        self.assertEqual(bench.DEFAULT_OUT, ROOT / "out" / "action-profile.json")  # never the baseline


if __name__ == "__main__":
    unittest.main()
