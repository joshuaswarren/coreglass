"""How each guard ends: 0 is clean, 1 is a finding, and 2 is a file that it cannot judge. The app ticks --json, so the text and
the JSON must say the same, and each finding must be on the page.

tests/test_gui_parity.py proves that each option of a form is parsed. Here each guard runs, with every option that it has.
"""
import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import test_guards
import test_gui_forms as forms
import test_gui_parity as gui
from test_app_xray_cost import KEY

from coreglass import __main__ as cli
from coreglass import app_tools, parity

PARSER = cli.build_parser()  # it takes a while to build, and nothing changes it
ONE, NEXT = [1.0, 2.0], [1.0, 2.0000002384185791]  # one step of f32 apart


def split(*arms):
    return {"block_size": 528, "outputs": [{"split": s, "tensor": {"dtype": "f32", "shape": [2], "data": d}} for s, d in arms]}


def widths(slow):
    return {"rows": [{"ne0": n, "ms": n * (slow if n % 256 else 1.0)} for n in (256, 300, 512)]}


CARD = {"name": "m", "decode_cold_tok_s": 10, "decode_reuse_tok_s": 20, "lookup_corpus": "none"}
READY = {"requests_served": 0, "spec_decode": False, "wired_bytes": 100, "expected_bytes": 100}
LOOP = "for (int i = 0; i < 3; i++) { }\n"
STORM = "".join(f"Recompiling function f in m.py:1\n    triggered by the following guard failure(s):\n    - 0/{i}: len(x) == {i}\n"
                for i in range(3))
# guard -> (what is clean, what has a finding, {other options: a value})
GUARDS = {
    "recompiles": (("a.log", "compiled once\n"), ("b.log", STORM), {"--limit": "2", "--emit": "out.json"}),
    "iso": ({"baseline": {"tokens": 10, "wall_s": 2}, "candidate": {"tokens": 10, "wall_s": 1}, "speedup": 2},
            {"baseline": {"tokens": 10}, "candidate": {"tokens": 10}, "speedup": 2}, {}),
    "quant-manifest": ({"tensors": [{"name": "conv.weight", "dtype": "F16"}]}, {"tensors": [{"name": "conv.weight", "dtype": "Q4_K"}]}, {}),
    "ptx": (("a.cu", test_guards.CLEAN_CU), ("b.cu", test_guards.BAD_CU), {"--emit": "out.json"}),
    "spec-cliff": ({"rows": [{"batch": b, "ms": 1.0} for b in range(1, 17)]}, {"rows": [{"batch": b, "ms": b} for b in range(1, 17)]}, {}),
    "ne00": (widths(1.0), widths(9.0), {}),
    "dflash-copy": ({"events": [{"kind": "kernel", "phase": "prefill"}]}, {"events": [{"kind": "h2d", "phase": "prefill"}]}, {}),
    "vulkan-ts": ({"query_pool_size": 64, "timestamps": [1, 2]}, {"query_pool_size": 4096, "timestamps": [0, 2]}, {}),
    "gdn-split": (split((1, ONE), (2, NEXT)), split((1, ONE), (2, [1.0, 3.0])), {"--ulp": "1", "--preset": "qwen-528"}),
    "spark-sync": ({"device": "DGX Spark GB10", "env": {"CU_CTX_SCHED_BLOCKING_SYNC": "1"}}, {"device": "DGX Spark GB10"}, {}),
    "fp16-promote": (("a.py", "x = 1\n"), ("b.metal", test_guards.Fp16ScalePromotion.BAD_METAL), {}),
    "vision-enc": ({"vision_config": {"use_ij_pos_encoding": True}}, {"vision_config": {"use_ij_pos_encoding": False}}, {}),
    "kv-bf16": ({"kv_dtype": "bf16"}, {"kv_dtype": "fp8"}, {}),
    "moe-war": ({"events": [{"op": "read", "buffer": "e", "t0": 0, "t1": 1}]},
                {"events": [{"op": "read", "buffer": "e", "t0": 0, "t1": 2}, {"op": "write", "buffer": "e", "t0": 1, "t1": 3}]}, {}),
    "affine-scale": ({"scale_dtype": "bf16", "bias_dtype": "bf16"}, {"scale_dtype": "bf16", "bias_dtype": "fp16"}, {}),
    "dequant-roofline": ({"kernels": [{"name": "dequant", "gpu_ms": 1.0}]},
                         {"kernels": [{"name": "dequant", "timer_ms": {"event": 2.0, "hw": 1.0}}]}, {}),
    "lora-fusion-break": ({"kernels": [{"name": "lora_fused"}]},
                          {"kernels": [{"name": "dequant_w"}, {"name": "recast_w"}, {"name": "lora_a_matmul"}]}, {}),
    "spde": ({"tensors": [{"name": "token_embd.weight", "bpw": 8}]}, {"tensors": [{"name": "token_embd.weight", "bpw": 2}]}, {}),
    "bench-card": (CARD, {"name": "m", "decode_tok_s": 10}, {}),
    "license-lint": ({"entries": [{"name": "a", "license": "MIT"}]}, {"entries": [{"name": "a", "license": "AGPL-3.0"}]}, {}),
    "sycl-prof": (("a.cpp", LOOP), ("b.cpp", "q{sycl::property::queue::enable_profiling()};\n"), {}),
    "cuda-barrier": (("a.cu", LOOP), ("b.cu", "__global__ void k() {\n  if (threadIdx.x == 0) {\n    __syncthreads();\n  }\n}\n"), {}),
    "nan": (("a.metal", LOOP), ("b.cu", "kernel void f(device float* x) { if (isnan(x[0])) x[0] = 0.0f; }\n"), {}),
    "weight-residency": (READY, {**READY, "requests_served": 1}, {}),
    "spec-ctx": ({"decode_plain_tok_s": 10, "context_configured": 4096, "context_filled": 100}, {"decode_tok_s": 10, "context": 4096}, {}),
    "staging-reset": ({"prompt_tokens": 10}, {"prompt_tokens": 100000}, {}),
    "anec-quant": ({"programs": [{"name": "p", "zeroPoint": 0}]}, {"programs": [{"name": "p", "zeroPoint": -128}]}, {}),
    "macos-thermal": ({"samples": [{"thermal_pressure": 0, "cpu_speed_limit": 100}]},
                      {"samples": [{"thermal_pressure": 0, "cpu_speed_limit": 0}]},
                      {"--abort-at": "2"}),
    "slc-rotation": ({"weight_buffer_rotation": {"buffers": 8, "weight_bytes": 12582912,
                                                 "slc_bytes": 33554432}},
                     {"decode_tok_s": 120.0},
                     {"--weight-bytes": "12582912", "--buffers": "8", "--slc-bytes": "33554432"}),
}


def run(*words):
    """(exit code, stdout, stderr) of a command. A traceback fails the test, as it is no answer."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            with mock.patch.object(cli, "build_parser", return_value=PARSER):
                cli.main(list(words))
            code = 0
        except SystemExit as end:
            code = end.code
    return code, out.getvalue(), err.getvalue()


def write(example, name):
    """The file of an example: text with its own name, or a receipt."""
    name, text = example if isinstance(example, tuple) else (name, json.dumps(example))
    Path(name).write_text(text)
    return name


def guard_parsers():
    return {name.split()[1]: sub for name, sub in gui.cli(PARSER) if name.startswith("guard ")}


class InAFolder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)


class Guards(InAFolder):
    def test_each_guard_and_each_of_its_options_has_a_run(self):
        for name, parser in guard_parsers().items():
            place, = [a.dest for a in parser._actions if not a.option_strings]
            self.assertIn(name, GUARDS, "Add a clean example and one with a finding to GUARDS")
            self.assertEqual(app_tools.options(parser).keys() - {place, "--json"}, GUARDS[name][2].keys(), name)

    def test_the_text_and_the_json_say_the_same(self):
        for name, (clean, broken, options) in GUARDS.items():
            typed = [f"{option}={value}" for option, value in options.items()]
            for example, code in ((clean, 0), (broken, 1)):
                with self.subTest(guard=name, code=code):
                    file = write(example, "receipt.json")
                    said, text, _ = run("guard", name, *typed, file)
                    ended, printed, _ = run("guard", name, *typed, "--json", file)
                    report = json.loads(printed)
                    self.assertEqual((said, ended), (code, code), text)
                    self.assertEqual((report["kind"], report["ok"]), (name, code == 0))
                    self.assertEqual(text, "".join(f"FAIL {f}\n" for f in report["findings"]) or f"{name}: clean\n")

    def test_an_slc_plan_without_the_slc_size_says_unknown(self):
        # plan mode fails closed like the gate: an unknown SLC size can never
        # be shown defeated (w71 #261)
        said, text, _ = run("guard", "slc-rotation", "--weight-bytes", "1024")
        self.assertEqual(said, 1)
        self.assertIn("defeats the SLC: unknown", text)
        ended, printed, _ = run("guard", "slc-rotation", "--weight-bytes", "1024", "--json")
        report = json.loads(printed)
        self.assertEqual(ended, 1)
        self.assertFalse(report["ok"])
        self.assertIn("unknown", report["findings"][0])

    def test_an_option_decides(self):
        file = write(GUARDS["recompiles"][1], "")
        self.assertEqual([run("guard", "recompiles", f"--limit={n}", file)[0] for n in (3, 4)], [1, 0])
        file = write(GUARDS["gdn-split"][0], "case.json")
        self.assertEqual([run("guard", "gdn-split", f"--ulp={n}", file)[0] for n in (0, 1)], [1, 0])

    def test_a_file_that_a_guard_cannot_read_is_exit_2(self):
        odd = {"rows.json": '{"rows": 7}', "events.json": '{"events": 7}', "event.json": '{"events": [1]}', "samples.json": '{"samples": 7}',
               "numbers.json": "[1]", "null.json": "[null]", "deep.json": "[" * 100_000, "pool.json": '{"query_pool_size": "many"}'}
        for name, text in odd.items():
            Path(name).write_text(text)
        for name in GUARDS:
            for file in odd:
                with self.subTest(guard=name, file=file):
                    text, shown = run("guard", name, file), run("guard", name, "--json", file)
                    self.assertEqual(text[0], shown[0])
                    if text[0] == 2:
                        self.assertEqual((text[1], shown[1]), ("", ""))
        for name, file in (("spec-cliff", "rows.json"), ("ne00", "rows.json"), ("dflash-copy", "events.json"), ("dflash-copy", "event.json"),
                           ("dflash-copy", "null.json"), ("moe-war", "events.json"), ("moe-war", "numbers.json"),
                           ("macos-thermal", "samples.json"), ("vulkan-ts", "pool.json"), ("iso", "deep.json")):
            with self.subTest(guard=name, file=file):
                code, _, why = run("guard", name, file)
                self.assertEqual(code, 2)
                self.assertIn("nested too deep" if file == "deep.json" else f"{file}: not what guard {name} reads", why)

    def test_a_bad_clock_still_prices_the_throttle(self):
        """A malformed clock value is unknown evidence, and the sample's real
        speed-limit drop is still a finding: the command exits 1 instead of
        crashing on the clock line or counting the sample as clean."""
        Path("probe.txt").write_text(
            "CGT_BEGIN\n"
            'clock:"gpu_clock_hz"=1.2.3\n'
            "cpu_speed_limit=60\n"
            "CGT_END\n")
        code, _, why = run("guard", "macos-thermal", "probe.txt")
        self.assertEqual(code, 1)
        self.assertIn("cpu_speed_limit=60", why)

    def test_nothing_to_check_is_not_clean(self):
        Path("docs").mkdir()
        Path("docs/readme.md").write_text("no source")
        Path("other.json").write_text('{"thermal_state": "nominal", "rows": []}')
        Path("probe.txt").write_text("the probe failed")
        for name, file in (("ptx", "docs"), ("sycl-prof", "docs"), ("cuda-barrier", "docs"), ("nan", "docs"), ("dflash-copy", "other.json"),
                           ("moe-war", "other.json"), ("vulkan-ts", "other.json"), ("macos-thermal", "other.json"),
                           ("macos-thermal", "probe.txt")):
            with self.subTest(guard=name, file=file):
                code, out, why = run("guard", name, file)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("nothing to check", why)

    def test_what_has_little_to_check_is_still_clean(self):
        """An empty list says that nothing happened, and a second folder without source is no mistake."""
        Path("docs").mkdir()
        Path("a.cu").write_text(LOOP)
        Path("none.json").write_text('{"events": []}')
        self.assertEqual(run("guard", "ptx", "docs", "a.cu")[:2], (0, "ptx: clean\n"))
        for name in ("dflash-copy", "moe-war"):
            self.assertEqual(run("guard", name, "none.json")[:2], (0, f"{name}: clean\n"))


class Files(InAFolder):
    def test_a_file_that_cannot_be_written_is_no_finding(self):
        Path("folder").mkdir()
        clean, storm = write(GUARDS["ptx"][0], ""), write(GUARDS["recompiles"][1], "")
        for words in (("guard", "ptx", clean, "--emit"), ("guard", "recompiles", storm, "--emit"), ("abba-stats", "--trials=8", "--out")):
            for target in ("nowhere/out.json", "folder"):
                with self.subTest(command=words, target=target):
                    code, _, why = run(*words, target)
                    self.assertEqual(code, 2)
                    self.assertIn(target, why)

    def test_a_fault_that_names_no_file_is_not_hidden(self):
        with self.assertRaises(ConnectionError), mock.patch.object(cli, "_guard_cmd", side_effect=ConnectionError("gone")):
            run("guard", "iso", "x.json")


class LogprobParity(InAFolder):
    def test_a_logprob_that_is_not_finite_is_named_in_json_that_every_reader_takes(self):
        Path("a.json").write_text("[-1.0, NaN, -Infinity]")
        Path("b.json").write_text("[-1.0, -1.1, -2.0]")
        code, text, _ = run("parity", "logprob", "a.json", "b.json")
        ended, printed, _ = run("parity", "logprob", "--json", "a.json", "b.json")
        report = json.loads(printed, parse_constant=lambda word: self.fail(f"{word} is no JSON"))
        self.assertEqual((code, ended, report["max_abs_delta_nats"], report["n_over"]), (1, 1, None, 2))
        self.assertEqual(report["findings"], ["2 of 3 steps have a logprob that is not finite, the first at step 1: generator nan, trainer -1.1"])
        self.assertIn(report["findings"][0], text)

    def test_the_tolerance_decides_and_a_record_without_a_logprob_is_exit_2(self):
        for name, text in (("a.json", "[-1.0, -2.0]"), ("b.json", "[-1.0, -2.5]"), ("null.json", "[null, null]")):
            Path(name).write_text(text)
        ends = [run("parity", "logprob", "a.json", "b.json", f"--tol-nats={tol}", *form)[0] for tol in ("0.4", "0.6") for form in ((), ("--json",))]
        self.assertEqual(ends, [1, 1, 0, 0])
        self.assertEqual(run("parity", "logprob", "null.json", "b.json")[:2], (2, ""))
        # No delta is above NaN, so the gate passed every pair of files: "logprob: parity" and exit 0 for steps 0.5 nats apart.
        for tol in ("nan", "inf", "-1"):
            with self.subTest(tol=tol):
                code, text, why = run("parity", "logprob", "a.json", "b.json", f"--tol-nats={tol}")
                self.assertEqual((code, text), (2, ""))
                self.assertIn("--tol-nats: must be a finite number >= 0", why)
        self.assertEqual(parity.strict({"a": [float("nan"), 1.5, "x", True]}), {"a": [None, 1.5, "x", True]})


class Hawkeye(unittest.TestCase):
    def test_the_commands_that_print_the_matrix(self):
        _, table, _ = run("hawkeye", "list")
        chips, strategies = cli.hawkeye.chip_ids(), cli.hawkeye.strategy_ids()
        self.assertEqual([chip for chip in chips if f"\n{chip} " not in table], [])
        cells = len(chips) * len(strategies)
        self.assertEqual(run("hawkeye", "validate")[:2], (0, f"{cells} cells checked, 0 with problems\n"))
        chip = chips[0]
        code, cell, _ = run("hawkeye", "show", chip, strategies[0])
        self.assertEqual(code, 0)
        self.assertIn(chip, cell)


@forms.needs_node
class InTheApp(unittest.TestCase):
    def test_a_guard_ends_in_the_app_as_in_a_shell_and_each_finding_is_on_the_page(self):
        parsers, done = guard_parsers(), {}
        self.addCleanup(os.chdir, os.getcwd())
        with gui.served() as (app, port):
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            os.chdir(app.tools.folder)
            for name, (_, broken, options) in GUARDS.items():
                place, = [a.dest for a in parsers[name]._actions if not a.option_strings]
                file = write(broken, f"{name}.json")
                values = {place: [file] if place == "paths" else file, **options, "--json": True}
                status, job = gui.call(port, "/api/tools/run", {"command": f"guard {name}", "values": values}, {KEY: app.key})
                self.assertEqual(status, 200, job)
                for _ in range(1200):
                    state = app.tools.status(job["id"])
                    if not state["running"]:
                        break
                    time.sleep(0.05)
                shell = run("guard", name, *[f"{option}={value}" for option, value in options.items()], "--json", file)
                with self.subTest(guard=name):
                    self.assertEqual((state["code"], state["json"]), (shell[0], json.loads(shell[1])), state["errors"])
                done[name] = state["json"]
        for (name, report), page in zip(done.items(), gui.rendered(list(done.values()))):
            with self.subTest(guard=name):
                self.assertGreater(len(report["findings"]), 0)
                self.assertEqual([f for f in report["findings"] if gui.html.escape(f, quote=False) not in page and gui.html.escape(f) not in page], [])


if __name__ == "__main__":
    unittest.main()
