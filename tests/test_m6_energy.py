"""Test the two-boot G42 energy protocol with a simulated clock, meter and workloads."""

import contextlib
import io
import json
import os
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.ci import m6_energy as suite


class EnergyTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(b"clip")

    def capture(self, system, *, size="1920x1080", progress=34_800_000, stopped=False, slow=False, bad_meter=False,
                rate=100):
        linux = system == "linux"
        watts = [2, 3] + [2.5] * 28 + [5] * 30 + [30] * 30 if linux else [3.59] * 30 + [8] * 30 + [60] * 30
        output = self.root / f"{system}.json"
        clock, reads, self.children, burns = 0, [], [], []

        def advance(seconds):
            nonlocal clock
            clock += seconds
            for fd, worker in burns:
                os.pwrite(fd, int(clock * rate).to_bytes(8, "little"), 8 * worker)

        def command(tool, *args, **kwargs):
            if tool == "ffmpeg":
                self.assertEqual(args, ("-version",))
                return "ffmpeg version 8.0 Copyright"
            if tool == "ffprobe":
                self.assertEqual(args[-1], self.video)
                return size + "\n"
            self.assertEqual((tool, *args), ("meter", "private address"))
            reads.append(clock)
            if bad_meter and len(reads) == 61:
                raise subprocess.TimeoutExpired(args, 2)
            advance(1.1 if slow and len(reads) == 31 else 0.125)
            value = watts[len(reads) - 1]
            return json.dumps({"apower": value} if linux else value)

        def spawn(argv, stdout):
            if not self.children:
                self.assertEqual(argv[0], "ffmpeg")
                self.assertIn("-re", argv)
                self.assertIn("+vaapi" if linux else "+videotoolbox_vld", argv)
                self.assertEqual(argv[argv.index("-hwaccel") + 1], "vaapi" if linux else "videotoolbox")
                self.assertEqual("/dev/dri/custom" in argv, linux)
                stdout.write(f"out_time_us={progress}\n")
            else:
                self.assertEqual(argv[:2], [sys.executable, "-c"])
                self.assertIn("math.factorial", argv[2])
                self.assertEqual(int(argv[3]), len(burns))
                burns.append((stdout.fileno(), len(burns)))
            child = mock.Mock()
            child.poll.return_value = 1 if stopped else None
            self.children.append(child)
            return child

        argv = ["m6_energy", "run", "--video", str(self.video), "--watts-cmd", "meter 'private address'",
                "--rig-id", "a" * 32, "--vaapi-device", "/dev/dri/custom", "-o", str(output)]
        self.stderr = io.StringIO()
        with (mock.patch.object(sys, "argv", argv), mock.patch.object(os, "cpu_count", return_value=4),
              mock.patch.object(os, "getloadavg", return_value=(0.25, 0, 0)),
              mock.patch.object(suite.bench, "target", return_value=(system, "M6")),
              mock.patch.object(suite.platform, "mac_ver", return_value=("27.2.1", "", "")),
              mock.patch.object(suite.bench.shutil, "which", return_value="meter"),
              mock.patch.object(suite.bench, "command", command), mock.patch.object(subprocess, "Popen", spawn),
              mock.patch.object(suite.bench.time, "monotonic", lambda: clock),
              mock.patch.object(suite.bench.time, "sleep", advance), contextlib.redirect_stderr(self.stderr)):
            self.assertEqual(suite.main(), 0)
        self.assertEqual(reads, [start + i for start in (5, 40, 75) for i in range(30)])
        self.assertEqual(clock, 105)
        self.assertEqual(len(self.children), 5)
        for child in self.children:
            child.wait.assert_called_once()
        self.assertNotIn("private address", output.read_text())
        self.assertNotIn(str(self.root), output.read_text())
        return json.loads(output.read_text())

    def compare_cli(self, *extra):
        return subprocess.run([sys.executable, suite.__file__, "compare", "--linux", "linux.json",
                               "--macos", "macos.json", *extra], cwd=self.root, check=False, capture_output=True, text=True)

    def test_raw_power_joules_and_inclusive_inverse_gate(self):
        linux, macos = self.capture("linux"), self.capture("macos")
        self.assertEqual(linux["phases"]["idle"], {"samples_w": [2, 3] + [2.5] * 28, "mean_w": 2.5, "joules": 75})
        self.assertEqual(macos["phases"]["decode_1080p"]["playback_us"], 34_800_000)
        self.assertEqual(macos["phases"]["all_core"]["joules"], 1800)
        # 4 workers * 100/s * 30 s: the warmup's iterations are not counted.
        self.assertEqual(macos["phases"]["all_core"]["iterations"], 12000)
        self.assertEqual(macos["phases"]["all_core"]["joules_per_iteration"], 0.15)
        self.assertEqual(macos["load1"], 0.25)
        proc = self.compare_cli()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertEqual((result["linux"], result["macos"]), (linux, macos))
        self.assertEqual(result["target_pct"], 143.6)
        self.assertEqual(result["percentages"], {"idle": 143.6, "decode_1080p": 160, "all_core": 200})
        self.assertEqual(result["energy_pct"], round(statistics.geometric_mean([143.6, 160, 200]), 2))
        self.assertTrue(result["ok"])

    def test_half_the_power_for_half_the_work_is_not_more_efficient(self):
        result = suite.compare(self.capture("linux", rate=50), self.capture("macos"))
        self.assertEqual(result["percentages"]["all_core"], 100)
        self.assertEqual(result["passed"], {"idle": True, "decode_1080p": True, "all_core": False})
        self.assertFalse(result["ok"])

    def test_real_workers_count_iterations(self):
        playback = [sys.executable, "-c", "import time; print('out_time_us=99000000', flush=True); time.sleep(60)"]
        with (mock.patch.object(suite.bench, "WARMUP", 1), mock.patch.object(suite.bench, "ENERGY_SECONDS", 1),
              contextlib.redirect_stderr(io.StringIO())):
            phases = suite.bench.energy_phases(["echo", "5"], playback, 2)
        self.assertGreater(phases["all_core"]["iterations"], 1)
        self.assertNotIn("iterations", phases["idle"])

    def test_one_miss_fails_before_rounding_and_saves_both_boots(self):
        linux, macos = self.capture("linux"), self.capture("macos")
        for name, watts in (("idle", 3.58999), ("decode_1080p", 7.17999), ("all_core", 43.07999)):
            with self.subTest(phase=name):
                phase = macos["phases"][name] | {"samples_w": [watts] * 30}
                phase.update(suite.totals(name, phase)[1])
                bad = macos | {"phases": macos["phases"] | {name: phase}}
                result = suite.compare(linux, bad)
                self.assertGreater(result["energy_pct"], 143.6)
                self.assertEqual(round(result["percentages"][name], 2), 143.6)
                self.assertEqual([k for k, ok in result["passed"].items() if not ok], [name])
                self.assertFalse(result["ok"])
        (self.root / "macos.json").write_text(json.dumps(bad))
        self.assertEqual(self.compare_cli("-o", "miss.json").returncode, 1)
        self.assertEqual(json.loads((self.root / "miss.json").read_text()), result)

    def test_reject_unpaired_or_unmeasured_runs(self):
        linux, macos = self.capture("linux"), self.capture("macos")
        for change in ({"chip": "M6 Pro"}, {"cores": 12}, {"cores": True}, {"rig_id": "b" * 32},
                       {"video_sha256": "0" * 64}, {"window": {}}, {"python_version": "3.11.1"}, {"ffmpeg_version": "7"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                suite.compare(linux | {"inputs": linux["inputs"] | change}, macos)
        for change in ({"os": "macos"}, {"prov": "demo"}, {"decoder": "software"}, {"schema": "other"},
                       {"os_version": ""}, {"started_utc": "2026-12-30"}, {"load1": -1}, {"load1": None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                suite.compare(linux | change, macos)

    def test_invalid_samples_or_stale_summary_do_not_score(self):
        linux, macos = self.capture("linux"), self.capture("macos")
        playback = linux["phases"]["decode_1080p"]
        for bad in (0, -1, True, "5", None, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                suite.totals("decode_1080p", playback | {"samples_w": [bad] * 30})
        for change in ({"samples_w": [5] * 29}, {"samples_w": [5] * 31}, {"samples_w": [6] * 30},
                       {"mean_w": 12}, {"joules": 100}, {"playback_us": 100}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                linux["phases"]["decode_1080p"] = playback | change
                suite.compare(linux, macos)
        linux["phases"]["decode_1080p"] = playback
        all_core = linux["phases"]["all_core"]
        for change in ({"iterations": 0}, {"iterations": True}, {"iterations": 1.5}, {"iterations": 6000},
                       {"joules_per_iteration": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                linux["phases"]["all_core"] = all_core | change
                suite.compare(linux, macos)
        del linux["phases"]["all_core"]
        (self.root / "linux.json").write_text(json.dumps(linux))
        proc = self.compare_cli("-o", "bad.json")
        self.assertEqual((proc.returncode, proc.stdout), (2, ""))
        self.assertIn("all_core", proc.stderr)
        self.assertFalse((self.root / "bad.json").exists())

    def test_failed_capture_reaps_all_children_and_produces_no_receipt(self):
        for options, count, message in (({"size": "1280x720"}, 0, "1920x1080"), ({"slow": True}, 1, "deadline"),
                                        ({"progress": 10_000_000}, 1, "real time"), ({"stopped": True}, 1, "stopped"),
                                        ({"bad_meter": True}, 5, "wall watts")):
            with self.subTest(options=options):
                with self.assertRaises(SystemExit) as error:
                    self.capture("linux", **options)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, self.stderr.getvalue())
                self.assertNotIn("private address", self.stderr.getvalue())
                self.assertFalse((self.root / "linux.json").exists())
                self.assertEqual(len(self.children), count)
                for child in self.children:
                    child.kill.assert_called_once()
                    child.wait.assert_called_once()
