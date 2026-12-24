"""The daily ledger's pure machinery (ledger.py) and build.py's render pipeline.

test_ledger_commit covers the installed commit script; this file covers the
functions inside the ledger run itself: the shifted ledger day, the metric
name/run expansion, the capture-to-metrics extraction, the loaded-power rails,
the two-power-state gate, and quiet_window's reserve/clear contract, plus the
end-to-end build of the packaged reference bundle."""
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import build, ledger
from coreglass.__main__ import main

CFG = {
    "base": "/srv/models",
    "baseline_s": 6,
    "models": [{"label": "Q8", "dir": "q8"}],
    "engines": [{"label": "mlx", "engine": "in-process"},
                {"label": "vulkan", "engine": "in-process", "overlay": "vk-py"}],
    "checks": [{"label": "gdn", "model": "q8", "prompt_tokens": 640, "gen_tokens": 32}],
}


def write_capture(folder):
    """A capture + its .run.json: idle samples, then an LLM step, a matmul, a
    check, and a failed step — with heatpipe samples for the rail math."""
    capture = Path(folder) / "run.jsonl"
    samples = []
    for i in range(12):
        samples.append({"t": float(i), "cpu": [0.1, 0.1, 0.9, 0.9], "c": {},
                        "w": {"power4 heatpipe": 5.0 + i}, "irq": {}, "gpu": {},
                        "khz": {"P": 2400000, "E": 1600000},
                        "eng": {"ane": {"busy": 0.5, "jobs_s": 2.0}}})
    meta = {"meta": {"host": "lab", "model": "lab-soc", "kernel": "lab", "hz": 2,
                     "rails": ["power4 heatpipe"],
                     "irq": [], "engines": ["ane"],
                     "clusters": [{"label": "P", "cpus": [0, 1], "max_khz": 3000000},
                                  {"label": "E", "cpus": [2, 3], "max_khz": 2000000}]}}
    capture.write_text("\n".join(json.dumps(m) for m in [meta] + samples) + "\n")
    manifest = {
        "steps": [
            {"label": "ANE", "t_start": 2.0, "t_end": 4.0, "rc": 0, "kernel": []},
            {"label": "Q8 · mlx", "t_start": 5.0, "t_end": 8.0, "rc": 0,
             "kernel": ["warn1"],
             "result": {"prefill_tok_s": 100.0, "ttft_ms": 50.0, "model": "lab-q8",
                        "decode_tok_s": 20.0, "tokens_sha": "aa"}},
            {"label": "GPU matmul", "t_start": 8.5, "t_end": 9.5, "rc": 0,
             "kernel": [], "stdout_tail": "done tflops=12.5 ok"},
            {"label": "check · gdn", "t_start": 9.5, "t_end": 10.0, "rc": 0,
             "kernel": [], "result": {"tokens_sha": "aa"}},
            {"label": "broke", "t_start": 10.5, "t_end": 11.0, "rc": 1,
             "kernel": ["w1", "w2"]},
        ]}
    capture.with_suffix(".run.json").write_text(json.dumps(manifest))
    return str(capture)


class LedgerDayTests(unittest.TestCase):
    def test_the_ledger_day_turns_at_ten_utc(self):
        noon = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
        early = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
        edge = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)
        self.assertEqual(ledger.ledger_day(noon), "2026-11-28")
        self.assertEqual(ledger.ledger_day(early), "2026-11-27")
        self.assertEqual(ledger.ledger_day(edge), "2026-11-28")


class NameTests(unittest.TestCase):
    def test_metric_names_and_llm_runs_expand_the_suite(self):
        names = ledger.metric_names(CFG)
        self.assertEqual(names[:3], ["Q8 · mlx · prefill tok/s",
                                     "Q8 · mlx · TTFT ms",
                                     "Q8 · mlx · decode tok/s"])
        self.assertEqual(names[-2:], ["GPU matmul TFLOPS", "ANE jobs/s"])
        self.assertEqual(len(names), 3 * 1 * 2 + 2)

        stack = {"overlay": "vk-py", "label": "vulkan"}
        runs = ledger.llm_runs(CFG, CFG["base"], stack)
        labels = [r["label"] for r in runs]
        self.assertEqual(labels, ["Q8 · mlx", "Q8 · vulkan", "check · gdn"])
        self.assertEqual(runs[0]["model"], "/srv/models/q8")
        self.assertNotIn("env", runs[0])
        self.assertEqual(runs[1]["env"]["PYTHONPATH"], "/srv/models/vk-py")
        self.assertEqual(runs[-1]["env"]["PYTHONPATH"], "/srv/models/vk-py")
        self.assertEqual(runs[-1]["prompt_tokens"], 640)
        self.assertEqual(runs[-1]["engine"], "in-process")


class CaptureTests(unittest.TestCase):
    def test_capture_metrics_extracts_results_digests_and_warnings(self):
        with TemporaryDirectory() as d:
            metrics, warnings, failed, idle_w, digests = \
                ledger.capture_metrics(write_capture(d))
        self.assertEqual(metrics["Q8 · mlx · decode tok/s"], 20.0)
        self.assertEqual(metrics["GPU matmul TFLOPS"], 12.5)
        self.assertEqual(metrics["ANE jobs/s"], 2.0)
        self.assertEqual(metrics["Heatpipe W"], 13.5)
        self.assertNotIn("check · gdn · decode tok/s", metrics)
        self.assertEqual(warnings, 3)
        self.assertEqual(failed, ["broke"])
        self.assertEqual(idle_w, 6.0)
        self.assertEqual(digests, {"Q8 · mlx": "aa", "check · gdn": "aa"})

    def test_rail_math_and_power_state_fields(self):
        with TemporaryDirectory() as d:
            self.assertEqual(
                ledger.rail_loaded_w(write_capture(d))["Heatpipe W"], 13.5)
        one = {"System power W": {"median": 30.0, "min": 29.0, "max": 31.0}}
        two = {"System power W": {"median": 30.0, "min": 20.0, "max": 30.0}}
        self.assertEqual(ledger.power_fields(one)["power_state"], "one state 30 W")
        noisy = ledger.power_fields(two)
        self.assertTrue(noisy["noisy"].startswith("two states"))
        self.assertEqual(ledger.power_fields({}), {})


class RepMathTests(unittest.TestCase):
    def test_summarize_digest_sets_valid_and_baseline(self):
        reps = [{"a": 1.0, "b": 2.0}, {"a": 3.0}]
        s = ledger.summarize(reps)
        self.assertEqual(s["a"], {"median": 2.0, "min": 1.0, "max": 3.0, "n": 2})
        self.assertEqual(s["b"]["n"], 1)
        sets = ledger.digest_sets([{"x": "aa"}, {"x": "bb"}, {"x": "aa"}])
        self.assertEqual(sets, {"x": ["aa", "bb"]})
        self.assertTrue(ledger.valid({"idle_w_max": 6.0}, 5.9))
        self.assertFalse(ledger.valid({"idle_w_max": 6.0}, 6.1))
        self.assertTrue(ledger.valid({}, 99.0))
        self.assertEqual(ledger.baseline_for({}, {"cool_s": 30}), 30)
        self.assertEqual(ledger.baseline_for(CFG, {}), 6)


class QuietWindowTests(unittest.TestCase):
    def test_quiet_window_runs_set_and_clear_and_never_raises(self):
        log = []
        target = {"host": "lab", "quiet_set": "true", "quiet_clear": "false"}
        with ledger.quiet_window(target, log.append):
            inside = True
        self.assertTrue(inside)
        self.assertTrue(any("quiet_clear rc 1" in line for line in log))
        no_hooks = {"host": "lab"}
        with ledger.quiet_window(no_hooks, log.append):
            pass
        ledger.quiet_command(no_hooks, log.append, "quiet_set", 5)


class MacosReferenceTests(unittest.TestCase):
    """The merger keeps the row with more good reps, so a rep whose steps all failed must not count as one."""

    REF = {"base": "/Users/x/ref", "venv": "venv", "ssh": "mac-fixture-never-dialed", "chip": "M1 Max"}
    OK = '{"coreglass_result": {"decode_tok_s": 30.0, "prefill_tok_s": 900.0, "ttft_ms": 80.0}, "token_unix": []}'

    def measure(self, answer):
        import subprocess
        from unittest import mock

        def ssh(host, cmd, stdin="", timeout=120, text=True):
            rc, out = answer(stdin)
            return subprocess.CompletedProcess(cmd, rc, out, "ssh: connect to host: Connection refused" if rc else "")
        with mock.patch.object(ledger.remote, "ssh", ssh):
            return ledger.measure_macos({**CFG, "reps": 2}, self.REF, lambda msg: None)

    def test_an_unreachable_reference_yields_no_row(self):
        self.assertIsNone(self.measure(lambda stdin: (255, "")))

    def test_a_failed_step_is_recorded_and_its_rep_still_counts(self):
        row = self.measure(lambda stdin: (1, "") if "mx.random.normal" in stdin else (0, self.OK))
        self.assertEqual(row["reps"], 2)
        self.assertEqual(row["failed_steps"], ["GPU matmul"])
        self.assertEqual(row["metrics"]["Q8 · mlx · decode tok/s"]["median"], 30.0)


class BuildTests(unittest.TestCase):
    def test_a_file_that_is_no_bundle_and_no_capture_is_a_reason_and_no_traceback(self):
        with TemporaryDirectory() as d:
            for name, content in (("none.json", None), ("cut.json", b"{"), ("list.json", b"[]"), ("object.json", b"{}"),
                                  ("bytes.json", b"\xff\xfe\0"), ("none.jsonl", None), ("cut.jsonl", b"{"), ("meta.jsonl", b"{}")):
                path = Path(d) / name
                if content is not None:
                    path.write_bytes(content)
                for argv in (["build", str(path), "--out", f"{d}/out"], ["export", "--view", "run", "--name", str(path), "-o", f"{d}/x.svg"]):
                    with self.subTest(argv=argv[0], name=name), self.assertRaises(SystemExit) as end:
                        main(argv)
                    self.assertIn(name, str(end.exception.code))

    def test_resolve_and_a_full_build_of_the_reference(self):
        self.assertEqual(build.resolve("reference"), str(build.REFERENCE))
        self.assertTrue(build.resolve("reference").endswith(".json"))
        self.assertEqual(build.resolve("/tmp/x.bundle.json"),
                         "/tmp/x.bundle.json")
        with TemporaryDirectory() as d:
            out = build.build(["reference"], Path(d) / "out")
            self.assertTrue(Path(out["out"], "index.html").exists())
            self.assertTrue(Path(out["out"], "summary.json").exists())
            self.assertTrue(Path(out["out"], "summary.md").exists())
            self.assertGreater(len(out["frames"]), 0)
            for name in out["frames"]:
                self.assertTrue(
                    Path(out["out"], "frames", f"{name}.svg").exists())
            self.assertEqual(out["theme"], "synthwave")


if __name__ == "__main__":
    unittest.main()
