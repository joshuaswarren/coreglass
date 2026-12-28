"""Exercise both boots without a GPU, wall meter, NVMe writes or browser network requests."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import m6_mini_bench as bench

SCRIPT = Path(bench.__file__)


class MiniRunnerTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = self.root / "video.mp4"
        self.model = self.root / "model.gguf"
        self.video.write_bytes(b"clip")
        self.model.write_bytes(b"model")

    def capture(self, system):
        """Run the actual orchestration and parsers; substitute only external interfaces and time."""
        linux = system == "linux"
        clock = 0
        children = []
        watts = iter([3] * 30 + [6] * 30 + [24] * 30)
        output = self.root / f"{system}.json"
        device = "Vulkan0" if linux else "MTL0"
        pixel = "vaapi" if linux else "videotoolbox_vld"

        def advance(seconds):
            nonlocal clock
            clock += seconds

        def spawn(argv, stdout):
            if argv[0] == "ffmpeg":
                self.assertIn("-re", argv)
                self.assertIn("+" + pixel, argv)
                stdout.write("out_time_us=34800000\n")
            child = mock.Mock()
            child.poll.return_value = None
            children.append(child)
            return child

        def command(tool, *args, **kwargs):
            if tool == "meter":
                return json.dumps({"apower": next(watts)})
            if tool == "ffmpeg":
                self.assertNotIn("-re", args)
                self.assertIn("+" + pixel, args)
                advance(6)
                return "frame=1800\nprogress=end\n"
            if tool == "fio":
                self.assertEqual(Path(kwargs["cwd"]).parent, self.root)
                self.assertIn("--filename=data", args)
                op = "write" if "--rw=write" in args else "read"
                return json.dumps({"jobs": [{"error": 0, op: {"io_bytes": 2**31, "bw_bytes": 5000000}}]})
            if tool == "llama-bench":
                self.assertEqual(args[args.index("-dev") + 1], device)
                return json.dumps([{"devices": device, "backends": "Vulkan" if linux else "MTL", "gpu_info": "Apple M6",
                                    "n_gpu_layers": 99, "n_gen": 128, "n_prompt": 0, "build_commit": "deadbeef",
                                    "samples_ts": [20] * 5, "avg_ts": 20}])
            return {"ffprobe": "1920x1080\n", "stream": "Triad:  12345.6  0.001\nSolution Validates: avg error",
                    "coremark": "Iterations/Sec   : 1234.5\nCorrect operation validated.",
                    "7zz": "Tot:     1105     5349     59685\n"}[tool]

        pages = []

        def driver(method, path, data=None):
            if path == "/status":
                return {"ready": True}
            if path == "/session":
                return {"sessionId": "one", "capabilities": {"browserVersion": "140.0.1"}}
            if path.endswith("/url"):
                pages.append(data["url"])
            if path.endswith("/execute/sync"):
                if not data["args"]:
                    return [1920, 1080, 1]
                if "click()" in data["script"]:
                    return True
                return {"#summary #result-number": "30.5", "#result-summary.done .score": "200.1",
                        "#results .score": "4321.80 @ 60fps"}[data["args"][0]]

        argv = [str(SCRIPT), "run", "--video", str(self.video), "--model", str(self.model), "--watts-cmd", "meter",
                "--nvme-dir", str(self.root), "-o", str(output)]
        with (mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, COREGLASS_AIR_GAPPED="0"),
              mock.patch.object(bench, "target", return_value=(system, "M6")), mock.patch.object(os, "cpu_count", return_value=4),
              mock.patch.object(bench.shutil, "disk_usage", return_value=mock.Mock(free=2**33)),
              mock.patch.object(bench.shutil, "which", side_effect=lambda name: name),
              mock.patch.object(bench.time, "monotonic", side_effect=lambda: clock), mock.patch.object(bench.time, "sleep", advance),
              mock.patch.object(bench, "command", command), mock.patch.object(bench.subprocess, "Popen", spawn),
              mock.patch.object(bench, "webdriver", side_effect=driver) as requests, contextlib.redirect_stderr(io.StringIO())):
            bench.main()
        self.assertEqual(pages, [f"https://browserbench.org/{v}/" for v in ("Speedometer3.1", "JetStream2.2", "MotionMark1.3.1")])
        requests.assert_called_with("DELETE", "/session/one")
        self.assertEqual(len(children), 5)
        for child in children:
            child.wait.assert_called_once()
        self.assertFalse(any(p.is_dir() for p in self.root.iterdir()))
        return json.loads(output.read_text())

    def test_two_runs_and_executable_comparison(self):
        linux = self.capture("linux")
        macos = self.capture("macos")
        self.assertEqual(macos["metrics"], {
            "decode_fps": 300, "idle_j": 90, "decode_1080p_j": 180, "all_core_j": 720,
            "read_bytes_s": 5000000, "write_bytes_s": 5000000, "tg128_tokens_s": 20, "triad_mb_s": 12345.6,
            "coremark_iterations_s": 1234.5, "7zip_mips": 59685, "speedometer": 30.5, "jetstream": 200.1, "motionmark": 4321.8,
        })
        linux["metrics"].update(decode_fps=150, all_core_j=90, write_bytes_s=1250000, speedometer=122, tg128_tokens_s=25)
        (self.root / "linux.json").write_text(json.dumps(linux))
        proc = subprocess.run([SCRIPT, "compare", "--linux", "linux.json", "--macos", "macos.json"],
                              cwd=self.root, check=True, capture_output=True, text=True)
        receipt = json.loads(proc.stdout)
        self.assertEqual(receipt["percentages"], {
            "vaapi_decode": 50, "energy": 200, "fio_nvme": 50, "llama_cpp_vulkan": 125, "stream": 100,
            "coremark_7zip": 100, "speedometer_jetstream": 200, "motionmark": 100,
        })
        self.assertEqual(receipt["metric_percentages"]["all_core_j"], 800)
        self.assertEqual(receipt["macos"], macos)

    def test_no_partial_or_unpaired_score(self):
        linux, macos = self.capture("linux"), self.capture("macos")
        for bad in (0, -1, True, None, "1", float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "idle_j"):
                bench.compare(linux | {"metrics": linux["metrics"] | {"idle_j": bad}}, macos)
        with self.assertRaisesRegex(ValueError, "model_sha256"):
            bench.compare(linux | {"inputs": linux["inputs"] | {"model_sha256": "9" * 64}}, macos)
        with self.assertRaisesRegex(ValueError, "macos"):
            bench.compare(linux, linux)
        del linux["metrics"]["motionmark"]
        (self.root / "linux.json").write_text(json.dumps(linux))
        proc = subprocess.run([SCRIPT, "compare", "--linux", "linux.json", "--macos", "macos.json"],
                              cwd=self.root, check=False, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "")
        self.assertIn("motionmark", proc.stderr)

    def test_meter_failure_reaps_the_workload(self):
        with (mock.patch.object(bench.time, "sleep"), mock.patch.object(bench.subprocess, "Popen") as spawn,
              mock.patch.object(bench, "command", side_effect=["3"] * 30 + ["NaN"]), contextlib.redirect_stderr(io.StringIO()),
              self.assertRaisesRegex(ValueError, "wall watts")):
            bench.energy(["meter"], ["ffmpeg"], 4)
        spawn.return_value.kill.assert_called_once()
        spawn.return_value.wait.assert_called_once()

    def test_incomplete_decode_or_cpu_fallback_is_not_a_gpu_measurement(self):
        with mock.patch.object(bench, "command", return_value="frame=12\nprogress=end\n"), self.assertRaises(ValueError):
            bench.decode(["ffmpeg"])
        with mock.patch.object(bench, "command", return_value='[{"devices":"CPU","samples_ts":[1]}]'), self.assertRaises(ValueError):
            bench.llama("linux", self.model)
