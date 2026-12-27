"""Per-kernel compiler counters in `coreglass xray --diff`: Vulkan (Mesa shader stats),
Metal (AIR profile) and CUDA (analyze, ptxas, Tile IR)."""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import kernel_counters, xray, xray_schema
from coreglass.__main__ import main

FIXTURES = Path(__file__).with_name("fixtures") / "xray"
AGX = FIXTURES / "shaderdb-agx.log"
GPUDEBUG = FIXTURES / "metal-counters-gpudebug.json"
PTXAS_ONLY = (
    "ptxas info    : Compiling entry function 'k' for 'sm_89'\n"
    "ptxas info    : Function properties for k\n"
    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    "ptxas info    : Used 40 registers\n"
)
SASS_ONLY = (
    "Fatbin elf code:\n"
    "arch = sm_89\n"
    "    Function : k\n"
    "    /*0000*/ MOV R1, R2;\n"
)


def analyze(*kernels, arch="sm_120"):
    return {"schema": "cuda-xray-analyze/1", "arch": arch, "kernels": list(kernels)}


def gemm(registers=140, stores=0, loads=0, local=0, occupancy=100.0, name="gemm"):
    return {"short_name": name, "registers": registers, "spill_stores": stores, "spill_loads": loads,
            "local_mem_bytes": local, "occupancy": {"theoretical_occupancy_pct": occupancy}}


def radv(vgprs, waves, spilled=0, blake3=None, instructions=500):
    head = f"source_blake3: {{{blake3}}}\n" if blake3 else ""
    return (f"Compute Shader:\n{head}*** SHADER STATS ***\nSGPRs: 40\nVGPRs: {vgprs}\nSpilled SGPRs: 0\n"
            f"Spilled VGPRs: {spilled}\nCode size: 2048\nScratch size: {spilled * 64}\n"
            f"Subgroups per SIMD: {waves}\nInstructions: {instructions}\nLatency: 900\n********************\n")


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def file(self, name, content):
        path = Path(self.tmp.name) / name
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        return str(path)

    def diff(self, before, after, **kw):
        return xray.diff(xray.load_report(self.file("before", before)), xray.load_report(self.file("after", after)), **kw)

    def moved(self, before, after):
        block = self.diff(before, after)["kernel_counters"]
        return {r["counter"]: (r["before"], r["after"], r["change"]) for r in block["rows"]}


class SparseCounters(unittest.TestCase):
    def test_compares_only_shared_known_counters_in_vocabulary_order(self):
        before = {"kernels": [{
            "kernel": "k", "counters": {
                "code_bytes": 64, "local_bytes": 32, "vendor_extra": 4,
                "instructions": 18, "registers": 16,
            },
        }]}
        after = {"kernels": [{
            "kernel": "k", "counters": {
                "vendor_extra": 6, "shared_bytes": 16, "registers": 24,
                "code_bytes": 128, "instructions": 24,
            },
        }]}
        block = kernel_counters.compare(before, after, top=3)
        self.assertEqual((block["compared"], block["moved"], block["worse"]), (1, 3, 1))
        self.assertEqual([r["counter"] for r in block["rows"]],
                         ["registers", "instructions", "code_bytes"])
        self.assertEqual(block["gate_worst"], block["rows"][0])

    def test_gate_ties_do_not_depend_on_receipt_key_order(self):
        for dense in (False, True):
            with self.subTest(dense=dense):
                extra = dict.fromkeys(reversed(kernel_counters.COUNTERS), 1) if dense else {}
                old = {**extra, "spill_bytes": 4, "registers": 16}
                new = {**extra, "spill_bytes": 6, "registers": 24}
                before = {"kernels": [{"kernel": "k", "counters": old}]}
                after = {"kernels": [{"kernel": "k", "counters": new}]}
                block = kernel_counters.compare(before, after, top=0)
                self.assertEqual(block["rows"], [])
                self.assertEqual((block["moved"], block["worse"]), (2, 2))
                self.assertEqual(block["gate_worst"]["counter"], "registers")


class Cuda(Case):
    def test_a_kernel_that_starts_to_spill_is_worse(self):
        d = self.diff(analyze(gemm()), analyze(gemm(200, 20, 30, 256, 50.0)))
        self.assertEqual(self.moved(analyze(gemm()), analyze(gemm(200, 20, 30, 256, 50.0))), {
            "registers": (140, 200, "worse"), "spill_ops": (0, 50, "worse"),
            "local_bytes": (0, 256, "worse"), "occupancy": (100.0, 50.0, "worse")})
        # the display row went from 140 registers to 50 spills: 50 - 140 is no delta
        self.assertEqual(d["deltas"], [])
        self.assertNotIn("-90", xray.diff_markdown(d))

    def test_counters_the_receipt_lacks_are_not_compared(self):
        before = analyze({"short_name": "gemm", "registers": 40, "spill_stores": None, "spill_loads": None})
        self.assertEqual(set(self.moved(before, analyze(gemm(48, 4, 4)))), {"registers"})

    def test_another_architecture_is_not_a_before(self):
        two = [gemm(), gemm(name="softmax")]
        block = self.diff(analyze(*two), analyze(*two, arch="sm_89"))["kernel_counters"]
        self.assertEqual((block["compared"], block["only_before"], block["only_after"]), (0, 2, 2))

    def test_ptxas_text(self):
        def ptxas(registers, spill):
            return (f"ptxas info    : Compiling entry function 'gemm' for 'sm_120'\n"
                    f"ptxas info    : Used {registers} registers, {spill} bytes spill stores, {spill} bytes spill loads\n")
        self.assertEqual(self.moved(ptxas(64, 0), ptxas(96, 32)),
                         {"registers": (64, 96, "worse"), "spill_bytes": (0, 64, "worse")})


    def test_same_cuda_kernel_with_disjoint_counters_is_not_compared(self):
        d = self.diff(PTXAS_ONLY, SASS_ONLY)
        block = d["kernel_counters"]
        self.assertEqual((block["compared"], block["unchanged"], block["only_before"], block["only_after"]),
                         (0, 0, 0, 0))
        self.assertEqual(block["no_shared_counters"], 1)
        self.assertIn("1 matched kernel with no shared numeric counters", xray.diff_markdown(d))

    def test_disjoint_pair_does_not_erase_comparable_unchanged_kernel(self):
        before = PTXAS_ONLY + PTXAS_ONLY.replace("'k'", "'h'").replace("for k", "for h")
        after = SASS_ONLY + PTXAS_ONLY.replace("'k'", "'h'").replace("for k", "for h")
        d = self.diff(before, after, top=1)
        block = d["kernel_counters"]
        self.assertEqual((block["compared"], block["unchanged"], block["no_shared_counters"]), (1, 1, 1))
        self.assertIsNone(xray.counter_gate_failure(d, 0))


class Vulkan(Case):
    def test_an_edited_shader_is_still_the_same_shader(self):
        text = AGX.read_text()
        edited = text.replace("CS shader: 2999 instrs", "CS shader: 3100 instrs").replace(" 71 gprs", " 96 gprs")
        self.assertNotEqual(text, edited)
        block = self.diff(text, edited)["kernel_counters"]
        self.assertEqual((block["only_before"], block["only_after"], block["worse"]), (0, 0, 1))
        self.assertEqual({r["counter"]: (r["before"], r["after"], r["change"]) for r in block["rows"]},
                         {"registers": (71, 96, "worse"), "instructions": (2999, 3100, "changed")})

    def test_radv_waves_and_spills(self):
        self.assertEqual(self.moved(radv(48, 16), radv(120, 6, spilled=4)), {
            "registers": (48, 120, "worse"), "max_waves": (16, 6, "worse"),
            "spilled_registers": (0, 4, "worse"), "scratch_bytes": (0, 256, "worse")})

    def test_a_source_hash_pairs_shaders_that_moved_in_the_log(self):
        a, b = radv(24, 16, blake3="0xaa"), radv(96, 8, blake3="0xbb")
        block = self.diff(a + b, radv(96, 7, blake3="0xbb") + a)["kernel_counters"]
        self.assertEqual([(r["counter"], r["before"], r["after"]) for r in block["rows"]], [("max_waves", 8, 7)])
        self.assertEqual((block["compared"], block["in_order"]), (2, 0))

    def test_an_added_shader_does_not_shift_the_others(self):
        a, b, c = radv(24, 16), radv(48, 16), radv(96, 8)
        block = self.diff(a + b, c + a + b)["kernel_counters"]
        self.assertEqual((block["compared"], block["moved"], block["only_after"]), (2, 0, 1))

    def test_ambiguous_shaders_are_not_paired_by_guess(self):
        d = self.diff(radv(24, 16) + radv(48, 16), radv(25, 16) + radv(49, 16) + radv(96, 8))
        block = d["kernel_counters"]
        self.assertEqual((block["compared"], block["only_before"], block["only_after"]), (0, 2, 3))
        self.assertIn("Not compared: 2 kernels only in before, 3 only in after", xray.diff_markdown(d))

    def test_every_shader_counts_not_only_the_sixteen_listed(self):
        shaders = [radv(8 * i, 16) for i in range(1, 25)]
        block = self.diff("".join(shaders), "".join(shaders[:-1]) + radv(999, 1))["kernel_counters"]
        self.assertEqual((block["compared"], block["worse"]), (24, 2))

    def test_intel_loses_threads_with_the_large_register_mode(self):
        def xe(grf):
            return (f"SIMD16 shader: 1234 instructions. 2 loops. 5678 cycles. 0:0 spills:fills, 17 sends. "
                    f"GRF registers: {grf}. Compacted 4096 to 3000 bytes (27%)\n")
        self.assertEqual(self.moved(xe(128), xe(256)),
                         {"registers": (128, 256, "worse"), "occupancy": (100.0, 50.0, "worse")})


class Metal(Case):
    def air(self, registers, threads, name="kernel_a"):
        return {**json.loads((FIXTURES / "metal-analyze.json").read_text()), "cost_estimate": {"function_name": name},
                "air_profile": {"function_name": name, "est_live_regs_32b": registers, "pso_max_threads_per_tg": threads}}

    def test_air_profile(self):
        self.assertEqual(self.moved(self.air(20, 1024), self.air(30, 896)),
                         {"registers": (20, 30, "worse"), "max_threads": (1024, 896, "worse")})

    def test_the_only_kernel_on_each_side_is_compared_under_a_new_name(self):
        row = self.diff(self.air(20, 1024), self.air(30, 1024, "kernel_b"))["kernel_counters"]["rows"][0]
        self.assertEqual((row["kernel"], row["paired_by"]), ("kernel_a -> kernel_b", "only kernel"))


class Report(Case):
    def test_a_saved_report_diffs_like_its_receipt(self):
        report = xray.load_report(self.file("r", analyze(gemm())))
        self.assertEqual(xray_schema.report_findings(report), [])
        after = analyze(gemm(150))
        self.assertEqual(self.diff(report, after)["kernel_counters"], self.diff(analyze(gemm()), after)["kernel_counters"])

    def test_the_schema_check_reads_the_counters(self):
        report = xray.load_report(self.file("r", analyze(gemm())))
        report["kernels"][0]["counters"].update(registers="many", surprise=1)
        self.assertEqual({f["path"].rsplit(".", 1)[1] for f in xray_schema.report_findings(report)}, {"registers", "surprise"})

    def test_receipts_without_compiler_counters_get_no_block(self):
        d = self.diff((FIXTURES / "vulkan-trace.json").read_text(), (FIXTURES / "vulkan-trace.json").read_text())
        self.assertNotIn("kernel_counters", d)

    def test_worst_first_and_top_bounds_the_rows_not_the_verdict(self):
        d = self.diff(analyze(gemm(100), gemm(100, name="b")), analyze(gemm(90), gemm(200, 1, 1, name="b")), top=1)
        block = d["kernel_counters"]
        self.assertEqual([(r["kernel"], r["counter"]) for r in block["rows"]], [("b [sm_120]", "spill_ops")])
        self.assertEqual((block["moved"], block["worse"], block["better"]), (3, 2, 1))
        self.assertIn("2 more counters moved", xray.diff_markdown(d))

    def test_every_counter_is_filed_by_some_parser_under_a_known_name(self):
        for path in FIXTURES.iterdir():
            for k in xray.ingest([path]).get("kernels", []):
                self.assertLessEqual(set(k["counters"]), set(kernel_counters.COUNTERS), path.name)


class Gate(Case):
    def run_gate(self, before, after, *flags):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                main(["xray", "--diff", self.file("before", before), self.file("after", after), *flags])
            except SystemExit as exc:
                code = exc.code
        return code, err.getvalue()

    def test_trips_above_the_threshold_only(self):
        before, after = analyze(gemm(100)), analyze(gemm(110))
        self.assertEqual(self.run_gate(before, after, "--counter-gate", "10")[0], 0)
        code, err = self.run_gate(before, after, "--counter-gate", "9")
        self.assertEqual(code, 3)
        self.assertIn("'gemm [sm_120]' registers 100 -> 110 registers, worse by 10.0% (threshold 9)", err)

    def test_a_first_spill_trips_any_threshold(self):
        code, err = self.run_gate(analyze(gemm()), analyze(gemm(140, 1)), "--counter-gate", "1000")
        self.assertEqual(code, 3)
        self.assertIn("spills and fills 0 -> 1 ops, up from zero", err)

    def test_occupancy_counts_in_points(self):
        before, after = analyze(gemm(occupancy=50.0)), analyze(gemm(occupancy=40.0))
        self.assertEqual(self.run_gate(before, after, "--counter-gate", "10")[0], 0)
        self.assertIn("10.0 points", self.run_gate(before, after, "--counter-gate", "9")[1])

    def test_improvements_and_size_never_trip(self):
        self.assertEqual(self.run_gate(analyze(gemm(200, 5, 5)), analyze(gemm(100)), "--counter-gate", "0")[0], 0)
        self.assertEqual(self.run_gate(radv(24, 16, instructions=100), radv(24, 16, instructions=900),
                                       "--counter-gate", "0")[0], 0)

    def test_measured_metal_counters_are_judged_too(self):
        before = json.loads(GPUDEBUG.read_text())
        after = json.loads(GPUDEBUG.read_text())
        key = next(k for k in after["counters"] if k.endswith("register_pressure_influence"))
        after["counters"][key] = {"average": 40}
        self.assertEqual(self.run_gate(before, before, "--counter-gate", "0")[0], 0)
        code, err = self.run_gate(before, after, "--counter-gate", "20")
        self.assertEqual(code, 3)
        self.assertIn("register pressure influence", err)

    def test_same_kernel_name_with_no_shared_counters_fails_the_cli_gate(self):
        code, err = self.run_gate(PTXAS_ONLY, SASS_ONLY, "--counter-gate", "0")
        self.assertEqual(code, 3)
        self.assertIn("no shared numeric counters", err)

    def test_measured_metal_can_supply_comparable_counters_when_cuda_does_not(self):
        before = xray.ingest([self.file("before", PTXAS_ONLY), GPUDEBUG])
        after = xray.ingest([self.file("after", SASS_ONLY), GPUDEBUG])
        diff = xray.diff(before, after)
        self.assertEqual(diff["kernel_counters"]["no_shared_counters"], 1)
        self.assertTrue(diff["metal_counters"])
        self.assertIsNone(xray.counter_gate_failure(diff, 0))

    def test_nothing_to_compare_is_not_a_pass(self):
        trace = (FIXTURES / "vulkan-trace.json").read_text()
        code, err = self.run_gate(trace, trace, "--counter-gate", "50")
        self.assertEqual(code, 3)
        self.assertIn("checked nothing", err)

    def test_the_time_gate_does_not_judge_counters(self):
        self.assertEqual(self.run_gate(analyze(gemm()), analyze(gemm(200, 9, 9)), "--ci-gate", "0")[0], 0)

    def test_needs_a_diff(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            main(["xray", str(AGX), "--counter-gate", "5"])
        self.assertEqual(cm.exception.code, 2)

    def test_worse_by(self):
        row = {"change": "worse", "unit": "registers", "before": 0, "delta": 4}
        self.assertEqual(kernel_counters.worse_by(row), math.inf)
        self.assertIsNone(kernel_counters.worse_by({**row, "change": "better"}))


if __name__ == "__main__":
    unittest.main()
