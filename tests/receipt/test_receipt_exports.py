"""Every command that writes a receipt: the text, --json and the file say the same and end alike.

The app ticks --json and offers the option that writes the file. Each run here takes the arguments that the app makes from
its form. A receipt is JSON that any program reads, so without NaN or Infinity, and a traceback is never an answer: it ends
with exit 1, which means a finding. No test needs a GPU, a target or the network.
"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_app_cli_runs as app_runs
import test_moe_prune_audit as tmpa
import test_budget_cdf as tbc
import test_dead_scan as tds
import test_forge_profile as tfp
import test_fused_pass as tfu
import test_gate as tga
import test_kv_cert_probe as tkc
import test_kvqsa_probe as tkq
import test_metal_nax as tmn
import test_mtp_audit as tma
import test_optimizer_facts as tof
import test_prefix_cache_probe as tpc
import test_race_timing_tools as trt
import test_repeatability as tre
import test_tco_diff as ttd
import test_train_health as tth
from test_model_stats import make_gguf
from receipt.test_receipt_endings import ODD, RECEIPTS, changed, no_constant, places
from test_tensor_xray import mock_safetensors_range, safetensors

from coreglass import __main__ as cli
from coreglass import ane_binary_point, app_tools, fused_pass, mem_cliff as mc, physical_bounds, requant_audit

WRITERS = ("--emit", "--out", "--save")
RACE = tre.doc(*[tre.pairs(12, 0)] * 4, metric="tok_s")
PHYSICAL = json.loads((Path(__file__).parent.parent / "fixtures" / "receipts" / "physical-bounds.json").read_text(encoding="utf-8"))
VK_DECODE = json.loads((Path(__file__).parent.parent / "fixtures" / "receipts" / "vk-decode-xray.json").read_text(encoding="utf-8"))
KERNEL_ROOFLINE = json.loads((Path(__file__).parent.parent / "fixtures" / "receipts" / "kernel-roofline.json").read_text(encoding="utf-8"))
RANKS = json.loads((Path(__file__).parent.parent / "fixtures" / "receipts" / "rank-trace.json").read_text(encoding="utf-8"))
FILES = {
    "kernel-roofline.json": KERNEL_ROOFLINE,
    "clean.gguf": make_gguf({}, [("token_embd.weight", (64, 8), 8), ("output.weight", (64, 8), 8)]),
    "crushed.gguf": make_gguf({}, [("token_embd.weight", (64, 8), 2), ("output.weight", (64, 8), 10)]),
    "mtp.gguf": tma.gguf(tma.GgufTest.BLOCKS, {"glm4moe.nextn_predict_layers": 1}),
    "t.metallib": tmn._metallib([tmn._wrapped_module(b"plain llvm code")]),
    "k.ptx": b".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry k() {\n ret;\n}\n",
    "k.metal": b"kernel void k(device float *a [[buffer(0)]]) { a[0] = 1; }\n",
    "regs.log": (b"ptxas info    : Compiling entry function 'gemm' for 'sm_89'\n"
                 b"ptxas info    : Function properties for gemm\n"
                 b"ptxas info    : Used 168 registers, 0 bytes smem\n"
                 b"ptxas info    : 24 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads\n"),
    "spec.json": {"schema": "coreglass/spec-tau/v1", "prov": "measured", "plain_tokens": 1200, "plain_ms": 6000,
                  "rounds": [{"offered": 4, "accepted": 4, "draft_ms": 3, "verify_ms": 12, "samples": 40}]},
    "texts.txt": b"one\n",
    "case.json": tga.base_case(),
    "search.json": trt.PlacementTest.search(0.05, 0.004, **trt.PlacementTest.GEOMETRY),
    "alone.json": trt.DivergeTest.KERNEL,
    "decode.json": trt.series(45.0, 0.0, 0.05),
    "stages.json": trt.StageRepeatTest.doc(moe=([100.0, 101.0, 99.0], [140.0, 141.0, 139.0])),
    "physical-clean.json": {"schema": physical_bounds.SCHEMA,
                            "swizzles": [{"global_k": 1024, "tp": 4, "block_k": 256}]},
    "vk-decode-clean.json": VK_DECODE,
    "vk-decode-anomaly.json": {**VK_DECODE, "workload": {**VK_DECODE["workload"], "active_bytes_gb": 12.0}},
    "physical-gap.json": PHYSICAL,
    "physical-jitter.json": {key: PHYSICAL[key] for key in ("schema", "repeat_jitter")},
    "mem.json": {"schema": mc.SCHEMA, "peak_bytes_per_s": 800_000_000_000, "cache": "L2",
                 "rows": [{"name": "fit", "duration_us": 100.0, "demand_bytes": 1_000_000, "dram_bytes": 100_000,
                           "working_bytes": 1_000_000},
                          {"name": "spill", "duration_us": 100.0, "demand_bytes": 1_000_000, "dram_bytes": 950_000,
                           "working_bytes": 64_000_000}]},
    "rank-clean.json": {"schema": "coreglass/rank-trace/v1", "link_bytes_per_s": 15e9,
                        "ranks": [{"rank": 0, "spans": [{"kind": "compute", "start_us": 0, "end_us": 100},
                                                       {"kind": "collective", "name": "ar", "payload_bytes": 1000000,
                                                        "start_us": 100, "end_us": 205}]},
                                  {"rank": 1, "spans": [{"kind": "compute", "start_us": 0, "end_us": 102},
                                                        {"kind": "collective", "name": "ar", "payload_bytes": 1000000,
                                                         "start_us": 102, "end_us": 205}]}]},
    "rank-gap.json": RANKS,
    "prefix.json": tpc.telemetry(exactness=[{"check": "delta-vs-uncached", "scope": "layer-3", "max_abs_diff": 0.0004}]),
    "cert.json": tkc.telemetry(tkc.LAYER27),
    "kvqsa.json": tkq.telemetry(model=tkq.MODEL, swa_full=True),
    "train.json": {"run": tth.RUN},
    # a looped-moe receipt that passes every gate (regimes match, NLL non-increasing)
    "loops.json": {"baseline": {"name": "dense-base", "execution": "asd", "prefill_s": 0.4,
                                "decode_s_per_token": 0.01, "loop_count": 1},
                   "candidate": {"name": "looped", "execution": "asd", "prefill_s": 0.4,
                                 "decode_s_per_token": 0.006, "loop_count": 4,
                                 "nll_by_loop": {"1": 3.0, "2": 2.5, "3": 2.4, "4": 2.4}},
                   "prompt_tokens": 512},
    # the regime guard fires: the SRP baseline against an ASD candidate is
    # baseline inflation, so the receipt has findings and the exit is 1
    "loops-mismatch.json": {"baseline": {"name": "dense-base", "execution": "srp", "prefill_s": 0.4,
                                         "decode_s_per_token": 0.01, "loop_count": 1},
                            "candidate": {"name": "looped", "execution": "asd", "prefill_s": 0.4,
                                          "decode_s_per_token": 0.006, "loop_count": 2,
                                          "nll_by_loop": {"1": 3.0, "2": 2.5}},
                            "prompt_tokens": 512},
    "pruned-eval.json": tmpa.CALE,
    "pruned-clean.json": tmpa.CLEAN,
    "not-audit.json": {"scores": [1, 2, 3]},
    "race.json": RACE,
    "loads.json": {"better": "lower", "metric": "ms", "loads": [trt.series(100.0, 5.0, 0.5, load=str(i))["loads"][0] for i in range(4)]},
    "mas.json": RECEIPTS["mas-fault"],
    "facts.json": tof.CAPTURE,
    "before-facts.json": tof.EMPTY,
    "crossover.json": {"ane": {"schema": "coreglass/model-roofline/v1",
                               "profile": {"name": "Apple ANE (neural)", "F": 9e12, "BW": 60e9},
                               "prefill": {"flops": 1638400000000.0, "bytes": 1200000000.0},
                               "decode": {"flops": 200000000.0, "bytes": 8000000.0}},
                       "gpu": {"schema": "coreglass/model-roofline/v1",
                               "profile": {"name": "Apple M5 Max GPU", "F": 65e12, "BW": 560e9},
                               "prefill": {"flops": 1638400000000.0, "bytes": 1200000000.0},
                               "decode": {"flops": 200000000.0, "bytes": 1200000.0}},
                       "measured": {"prefill_ms": {"Apple M5 Max GPU": 120.0, "Apple ANE (neural)": 340.0},
                                    "decode_ms": {"Apple M5 Max GPU": 22.0, "Apple ANE (neural)": 9.0}}},
    "series.json": tre.STEADY * 2,
    "sweep.json": tfu.sweep([4.0, 4.1, 6.0], [2.0, 2.5, 2.6]),
    "forge.json": tfp.M2_MAX,
    "old.json": ttd.receipt(ttd.FLEET),
    "trace.json": [1.0, 2.0],
    "other.json": [1.0, 3.0],
    "attempts.json": tbc.doc(tbc.rows("s", "t1", [10, 20], [5, 6]), tbc.rows("s", "t2", [10, None], [5, 6])),
    "digests.json": {"reference": ["a", "a"], "jitter": ["a"] * 30, "control_reference": "a", "control": ["a"] * 29 + ["b"]},
    "vk-clean.log": (b"-- gemv_fast: CS shader: 440 instrs, 265 alu, 265 fscib, 84 ic, 3060 code size, "
                     b"91 gprs, 66 uniforms, 0 scratch, 1024 threads, 1 loops, 0:0 spills:fills, 34 preamble inst\n"),
    "vk-spill.log": (b"-- gemv_spill: CS shader: 1991 instrs, 1810 alu, 1810 fscib, 905 ic, 15216 code size, "
                     b"224 gprs, 96 uniforms, 1024 scratch, 448 threads, 3 loops, 8:10 spills:fills, 88 preamble inst\n"),
}
# (command, what is typed into its form, exit code). The options that no other test uses are here too.
RUNS = (
    ("tensor-xray", {"repo": "example/model", "file": "model.safetensors"}, 0),
    ("inspect-quant", {"path": "clean.gguf"}, 0),
    ("inspect-quant", {"path": "crushed.gguf"}, 1),
    ("dead-scan", {"path": "dead.safetensors", "--near-rms": "0.001", "--near-fail-pct": "10"}, 1),
    ("dead-scan", {"path": "dead.safetensors", "--fail-pct": "60"}, 0),
    ("gate", {"case": "case.json"}, 0),
    ("gate", {"case": "case.json", "--null-calibration": True}, 0),
    ("verify-ptx", {"path": "k.ptx"}, 0),
    ("locate-error", {"reference": "trace.json", "candidate": "other.json"}, 0),
    ("locate-error", {"reference": "trace.json", "candidate": "other.json", "--fail-on-regression": True}, 3),
    ("metal-nax", {"path": "t.metallib"}, 0),
    ("msl-lint", {"path": "k.metal", "-D": ["N=4"]}, 0),
    ("reg-pressure", {"path": "regs.log"}, 1),
    ("spec-tau", {"path": "spec.json"}, 0),
    ("cache-place", {"path": "search.json"}, 1),
    ("race-diverge", {"isolated": "alone.json", "decode": "decode.json", "--share": "0.1"}, 1),
    ("stage-repeat", {"path": "stages.json"}, 0),
    ("kernel-roofline", {"path": "kernel-roofline.json"}, 0),
    ("physical-bounds", {"path": "physical-clean.json"}, 0),
    ("physical-bounds", {"path": "physical-gap.json"}, 1),
    ("vk-decode-xray", {"inputs": ["vk-decode-clean.json"]}, 0),
    ("vk-decode-xray", {"inputs": ["vk-decode-anomaly.json"]}, 1),
    ("physical-bounds", {"path": "physical-jitter.json"}, 1),
    ("mem-cliff", {"path": "mem.json"}, 1),
    ("rank-timeline", {"path": "rank-clean.json"}, 0),
    ("rank-timeline", {"path": "rank-gap.json"}, 1),
    ("looped-moe", {"path": "loops.json"}, 0),
    ("looped-moe", {"path": "loops-mismatch.json"}, 1),
    ("moe-prune-audit", {"path": "pruned-clean.json"}, 0),
    ("moe-prune-audit", {"path": "pruned-eval.json"}, 1),
    ("moe-prune-audit", {"path": "not-audit.json"}, 2),
    ("optimizer-facts", {"--facts": "facts.json"}, 0),
    ("optimizer-facts", {"--facts": "facts.json", "--baseline": "before-facts.json"}, 0),
    ("split-crossover", {"path": "crossover.json"}, 0),
    ("prefix-cache-probe", {"path": "prefix.json"}, 0),
    # causal-verify needs a real git repository, so in the sandbox it
    # refuses at once with the standard usage exit.
    ("causal-verify", {"base": "HEAD", "--cmd": "true", "--red-contains": "r", "--green-contains": "g"}, 2),
    ("kv-cert-probe", {"path": "cert.json"}, 1),
    ("kvqsa-probe", {"path": "kvqsa.json"}, 1),
    ("vk-bottleneck", {"paths": ["vk-clean.log"]}, 0),
    ("vk-bottleneck", {"paths": ["vk-spill.log"]}, 1),
    ("train-health", {"path": "train.json"}, 0),
    ("spc", {"path": "series.json", "--baseline": "8"}, 0),
    ("abab", {"--samples": "race.json"}, 0),
    ("abab-stop", {"path": "loads.json", "--max-pairs": "8"}, 0),
    ("mas-fault", {"path": "mas.json"}, 0),
    ("race-audit", {"paths": ["race.json"], "--flip-budget": "0.5"}, 0),
    ("abba-stats", {"--trials": "9", "--sigma": "1", "--advantage": "9", "--alpha": "0.1"}, 0),
    ("budget-cdf", {"path": "attempts.json"}, 0),
    ("jitter-race", {"--samples": "digests.json"}, 0),
    ("fused-pass report", {"sweeps": ["sweep.json"], "--ridge-pct": "5", "--free-pct": "3"}, 0),
    ("fused-pass model", {"model": "clean.gguf", "--device": ["gb10"], "--drafts": "1-2", "--requests": "1", "--contexts": "1024",
                          "--proposal": "4", "--curves": True, "--ridge-pct": "5", "--free-pct": "3"}, 0),
    ("mtp-audit", {"path": "mtp.gguf"}, 1),
    ("tco-diff", {"baseline": "old.json", "candidate": "old.json"}, 0),
    ("sharpness", {"model": "none", "texts": "texts.txt"}, 2),  # it needs MLX and a model
    ("action-loop", {"screen": "no-screen.png", "--text": "Apply"}, 2),  # no image, and no display
)
ELSEWHERE = {"eval": "test_eval.py", "guard recompiles": "test_guard_endings.py", "guard ptx": "test_guard_endings.py",
             "fused-pass run": "test_fused_pass.py"}


class Forms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = cli.build_parser()
        cls.enterClassContext(mock.patch.object(cli, "build_parser", return_value=cls.parser))  # it is slow to build
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.enterClassContext(contextlib.chdir(folder.name))
        for name, content in FILES.items():
            Path(name).write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
        tds.write_safetensors(Path("dead.safetensors"), {"model.layers.0.mlp.weight": ("F32", [2, 2], [0.0, 0.0, 1.0, 2.0])})

    def run_form(self, command, values):
        """(exit code, standard output, standard error) of what the app runs for this form."""
        out, err, code = io.StringIO(), io.StringIO(), 0
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            if command == "tensor-xray":
                stack.enter_context(mock.patch("coreglass.airgap.open",
                                               side_effect=mock_safetensors_range(safetensors([1, 2, 3, 4])[0])))
            try:
                cli.main(app_tools.argv(self.parser, command, values))
            except SystemExit as stop:
                code = stop.code or 0
        return code, out.getvalue(), err.getvalue()


class Exports(Forms):
    def writer(self, command):
        return next(name for name in app_tools.options(dict(app_tools.leaves(self.parser))[command]) if name in WRITERS)

    def test_the_text_the_json_and_the_file_end_alike_and_say_the_same(self):
        for command, values, code in RUNS:
            with self.subTest(command=command, values=values):
                ticked, writer = {**values, "--json": True}, self.writer(command)
                (said, text, why), (ended, printed, _) = self.run_form(command, values), self.run_form(command, ticked)
                self.assertEqual((said, ended), (code, code), why)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink("out.json")
                wrote = self.run_form(command, {**ticked, writer: "out.json"})
                self.assertEqual(wrote[0], code, wrote[2])
                self.assertEqual(Path("out.json").exists(), code != 2)
                if code == 2:
                    continue
                self.assertTrue(text.strip())
                self.assertEqual(Path("out.json").read_text().strip(), printed.strip())
                json.loads(printed, parse_constant=no_constant)
                if writer == "--emit":  # it writes the receipt with the text too
                    os.unlink("out.json")
                    self.assertEqual(self.run_form(command, {**values, writer: "out.json"})[:2], (code, text))
                    self.assertEqual(Path("out.json").read_text().strip(), printed.strip())

    def test_looped_moe_refuses_to_export_nll_that_omits_the_timed_count(self):
        receipt = FILES["loops.json"]
        candidate = {**receipt["candidate"], "nll_by_loop": {"1": 3.0, "2": 2.5}}
        Path("loops-prefix.json").write_text(json.dumps({**receipt, "candidate": candidate}))
        code, out, why = self.run_form(
            "looped-moe", {"path": "loops-prefix.json", "--json": True,
                           "--emit": "uncertified-loops.json"})
        self.assertEqual(code, 2, why)
        self.assertEqual(out, "")
        self.assertIn("candidate nll_by_loop: expected loop counts 1..4 to match loop_count, got 1..2", why)
        self.assertFalse(Path("uncertified-loops.json").exists())

    def test_a_file_that_cannot_be_written_is_the_reason_and_exit_2(self):
        for command, values, code in RUNS:
            if code == 2:
                continue
            with self.subTest(command=command, values=values):
                ended, _, why = self.run_form(command, {**values, self.writer(command): "texts.txt/out.json"})
                self.assertEqual(ended, 2)
                self.assertRegex(why, r"coreglass.*: error: \S")

    def test_every_command_that_writes_a_receipt_is_here(self):
        writes = {command for command, sub in app_tools.leaves(self.parser)
                  if {"--json"} <= app_tools.options(sub).keys() and app_tools.options(sub).keys() & set(WRITERS)}
        here = {command for command, _, _ in (*RUNS, *app_runs.RUNS)}
        self.assertEqual(sorted(writes - here - ELSEWHERE.keys()), [], "Add a run of it to RUNS")
        self.assertEqual(sorted(ELSEWHERE.keys() & here), [])


class AppRuns(Forms):
    """The commands whose runs live only in tests/test_app_cli_runs.py (what the app runs is what the CLI runs): the
    text and the JSON still end alike, the JSON is still something any program reads, and the file a run writes is
    that JSON. Those runs are the ones that suite already makes, so no command is run twice to fill a second table.

    mtp-audit is not here: it writes a receipt file and has its run in RUNS above.
    """

    def setUp(self):
        for name, content in app_runs.FILES.items():
            Path(name).write_bytes(content)

    def runs(self):
        """(command, what is typed, exit code, the option that writes a file) of every run of a command that answers
        --json and has no run in RUNS. What is typed keeps the file the run writes, so that it ends as that suite says."""
        leaves = dict(app_tools.leaves(self.parser))
        in_runs = {command for command, _, _ in RUNS}
        rows = []
        for command, values, code in app_runs.RUNS:
            options = app_tools.options(leaves[command]) if command in leaves else {}
            if command in in_runs or "--json" not in options:
                continue
            typed = {k: v for k, v in values.items() if k != "--json"}
            rows.append((command, typed, code, next((k for k in typed if k in WRITERS), None)))
        return rows

    def test_the_text_the_json_and_the_file_end_alike(self):
        rows = self.runs()
        # ane-binary-point, requant-audit and roofline are the commands this audit was asked about
        self.assertLessEqual({"ane-binary-point", "requant-audit", "roofline"}, {command for command, _, _, _ in rows})
        with tempfile.TemporaryDirectory() as tools, app_runs.fake_ssh(Path(tools)):
            for command, typed, code, writer in rows:
                with self.subTest(command=command, values=typed):
                    said, text, why = self.run_form(command, typed)
                    Path("out.json").unlink(missing_ok=True)
                    ended, printed, also = self.run_form(command, {**typed, "--json": True})
                    self.assertEqual((said, ended), (code, code), why)
                    self.assertNotIn("Traceback", why + also)
                    self.assertEqual(Path("out.json").exists(), writer is not None and code != 2)
                    if code == 2:
                        continue
                    self.assertTrue(text.strip(), "the text says nothing")
                    json.loads(printed, parse_constant=no_constant)
                    if writer is None:
                        continue
                    written = Path("out.json").read_text().strip()
                    json.loads(written, parse_constant=no_constant)
                    if writer == "--emit":  # --save and --out write a receipt of their own, not the report
                        self.assertEqual(written, printed.strip())

    def test_the_report_of_a_command_without_a_receipt_file_names_its_schema(self):
        for command, module in (("ane-binary-point", ane_binary_point), ("requant-audit", requant_audit)):
            with self.subTest(command=command):
                typed = next(t for c, t, code, _ in self.runs() if c == command and code != 2)
                ended, printed, why = self.run_form(command, {**typed, "--json": True})
                self.assertNotEqual(ended, 2, why)
                self.assertEqual(json.loads(printed)["schema"], module.REPORT_SCHEMA)


class OddValues(Forms):
    """One field of a receipt holds something by mistake. The answer is a result or the reason, the same as text and as JSON."""
    FORMS = (("gate", {"case": "case.json"}), ("gate", {"case": "case.json", "--null-calibration": True}),
             ("forge-profile", {"profile": "forge.json"}), ("fused-pass report", {"sweeps": ["sweep.json"]}),
             ("spc", {"path": "series.json"}), ("abab", {"--samples": "race.json"}), ("race-audit", {"paths": ["race.json"]}),
             ("train-health", {"path": "train.json"}))

    def test_the_text_and_the_json_end_alike_whatever_a_field_holds(self):
        for command, values in self.FORMS:
            with self.subTest(command=command, values=values):
                place, name = next((k, v) for k, v in values.items() if v is not True)
                name = name[0] if isinstance(name, list) else name
                form = {**values, place: ["odd.json"] if isinstance(values[place], list) else "odd.json"}
                for at in places(FILES[name]):
                    for value in ODD:
                        if at[-1] == "m" and isinstance(value, int) and value > fused_pass.M_MAX:
                            continue  # tested below with a number that does no harm when the limit is gone
                        self.ends_alike(command, form, changed(FILES[name], at, value), f"{at} = {str(value)[:12]}")

    def ends_alike(self, command, form, doc, case):
        Path("odd.json").write_text(json.dumps(doc))
        try:
            (code, _, why), (ended, printed, _) = self.run_form(command, form), self.run_form(command, {**form, "--json": True})
        except Exception as exc:
            raise AssertionError(f"{case}: a traceback") from exc
        self.assertEqual(code, ended, f"{case}: {why}")
        if code != 2:
            json.loads(printed, parse_constant=no_constant)

    def test_null_calibration_fails_the_check_of_a_bad_tensor_as_the_gate_does(self):
        for at, value, reason in ((("accuracy", "reference"), {}, "accuracy.reference: dtype must be"),
                                  (("kl", "reference", "shape"), None, "kl.reference: shape must be"),
                                  (("batch", "batched", "shape"), [16, None], "batch.batched: shape must be"),
                                  (("batch", "row"), "1", "batch.row must be a non-negative int")):
            Path("odd.json").write_text(json.dumps(changed(FILES["case.json"], at, value)))
            for null in (False, True):
                with self.subTest(at=at, null=null):
                    code, text, why = self.run_form("gate", {"case": "odd.json", "--null-calibration": null})
                    self.assertEqual(code, 1, why)
                    self.assertIn(reason, text)

    def test_a_pass_with_more_drafts_than_there_can_be_is_refused(self):
        """The report lists each M without a cell, and one typing error made it list a billion until the memory was full."""
        for m, code in ((fused_pass.M_MAX, 1), (fused_pass.M_MAX + 1, 2)):
            Path("odd.json").write_text(json.dumps(changed(FILES["sweep.json"], ("cells", 2, "m"), m)))
            self.assertEqual(self.run_form("fused-pass report", {"sweeps": ["odd.json"]})[0], code)


if __name__ == "__main__":
    unittest.main()
