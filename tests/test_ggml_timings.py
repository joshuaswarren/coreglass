"""llama.cpp's Vulkan perf logger: the parser, the rates and the xray rows.

fixtures/ggml-vulkan/arc-b60-qwen4-35b-a3b.txt is a real report of an Intel Arc Pro B60, from joshuaswarren/neuralsplice,
receipts/2026-12-18-b60-vulkan-iq2x-dflash2/plain-decode-vulkan-timings.txt. Its README counts 27,150 dispatches.
"""

import tempfile
import unittest
from pathlib import Path

from coreglass import ggml_timings as gt
from coreglass import xray

CAPTURE = Path(__file__).parent / "fixtures" / "ggml-vulkan" / "arc-b60-qwen4-35b-a3b.txt"
DEVICE = "ggml_vulkan: 0 = Apple M1 Max (G13C C0) (Borealis) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 1 | matrix cores: none"
STATS = """ggml_vulkan: pipeline stats for matmul_q4_k_f32:
ggml_vulkan:   GPRs: 120
ggml_vulkan:   Uniforms: 40
ggml_vulkan:   Instructions: 337
ggml_vulkan:   Spills: 0
ggml_vulkan:   Fills: 0
"""


def number(value):
    return f"{value:.6g}"  # a C++ stream prints six digits


def line(name, calls, us, flop=None):
    """One line as vk_perf_logger::print_timings writes it; `us` is the time of one call, `flop` that of one call."""
    rate = f" ({number(flop / us / 1e3)} GFLOPS/s)" if flop else ""
    return f"{name}: {calls} x {number(us)} us = {number(calls * us)} us{rate}"


def report(*lines, total=None):
    """One report. The total is the sum of the lines, unless it is given; False leaves it out."""
    us = sum(float(text.split(" us = ")[1].split(" us")[0]) for text in lines) if total is None else total
    return "\n".join(["----------------", "Vulkan Timings:", *lines, *([f"Total time: {number(us)} us."] if us else [])]) + "\n"


def op(name):
    return gt.Op(name, 1, 1.0, None)


class Capture(unittest.TestCase):
    found = gt.parse(CAPTURE.read_text())

    def test_every_line_is_read(self):
        ((ops, total),) = self.found["reports"]
        self.assertEqual((len(ops), sum(o.calls for o in ops), total), (117, 27150, None))
        self.assertEqual(len(ops), len(CAPTURE.read_text().splitlines()) - 1)

    def test_the_shapes_give_the_rates_that_llama_cpp_printed(self):
        seen = 0
        for o in self.found["reports"][0][0]:
            if shape := gt.matmul(o):
                seen += 1
                self.assertAlmostEqual(gt.flop(shape) * o.calls / o.us / 1e3 / o.gflops, 1, places=4, msg=o.name)
        self.assertEqual(seen, sum("MUL_MAT" in o.name for o in self.found["reports"][0][0]))
        self.assertGreater(seen, 50)

    def test_the_report(self):
        rep = xray.ingest([CAPTURE])
        rows = {r["label"]: r for r in rep["attribution"]}
        self.assertEqual((rep["skipped"], rep["tools"]), ([], ["llama.cpp:vulkan-timings"]))
        self.assertAlmostEqual(sum(r.get("share") or 0 for r in rep["attribution"]), 1, places=3)
        # 248320 x 2048 weights in q5_K, 176 bytes for 256 of them, in 973.61 us
        head = 248320 * 2048 * 176 / 256 / 973.61 / 1e3
        whole = rows["one-row matmul, all shapes"]
        self.assertIn(f"fastest: 2048 in, 248320 out, q5_K at {head:.4g} GB/s", whole["note"])
        self.assertEqual((whole["unit"], whole["prov"]), ("GB/s", "modeled"))
        self.assertLess(whole["value"], head / 20)
        self.assertEqual(rows["matmul, all shapes"]["prov"], "measured")
        self.assertEqual(rows["fixed cost of a dispatch, at most"]["value"], 23.211)
        self.assertIn("cheapest op, FILL; for all 27150 dispatches", rows["fixed cost of a dispatch, at most"]["note"])
        self.assertEqual(rep["headroom"], [])  # the fastest shape is no ceiling for a small matrix
        self.assertEqual(len(rep["flags"]), 1)
        self.assertIn("release performance", rep["flags"][0])


class Names(unittest.TestCase):
    def test_matmul_shapes(self):
        for name, shape in (
                ("MUL_MAT q4_K m=9728 n=512 k=2560", ("q4_K", 2560, 9728, 512, 1, 1)),
                ("MUL_MAT_VEC f16 m=1 n=2 k=4 batch=8192", ("f16", 4, 1, 2, 1, 8192)),
                ("MUL_MAT_ADD MUL_MAT_VEC q6_K m=512 n=1 k=3584", ("q6_K", 3584, 512, 1, 1, 1)),
                ("MUL_MAT_ID_VEC iq1_s m=512 n=8 k=2048 n_expert=256", ("iq1_s", 2048, 512, 1, 8, 1)),
                ("MUL_MAT_ID_MUL MUL_MAT_ID iq1_s m=2048 n=8 k=512 n_expert=256 batch=4", ("iq1_s", 512, 2048, 4, 8, 1))):
            self.assertEqual(gt.matmul(op(name)), gt.Matmul(*shape), name)
        for name in ("MUL: ", "SOFT_MAX", "MUL_MAT_VEC q4_K m=1 n=1", "MUL_MAT_VEC q4_K m=8 n=1 k=8, ADD",
                     "ADD, MUL_MAT_VEC q4_K m=8 n=1 k=8"):
            self.assertIsNone(gt.matmul(op(name)), name)

    def test_bytes_of_the_matrix(self):
        def size(name):
            return gt.matrix_bytes(gt.matmul(op(name)))

        self.assertEqual(size("MUL_MAT_VEC q4_K m=512 n=1 k=2048"), 512 * 2048 * 144 / 256)
        self.assertEqual(size("MUL_MAT_VEC bf16 m=512 n=1 k=2048"), 512 * 2048 * 2)
        self.assertEqual(size("MUL_MAT_ID_VEC q8_0 m=512 n=8 k=2048 n_expert=256"), 8 * 512 * 2048 * 34 / 32)
        for name in ("MUL_MAT_VEC q4_K m=512 n=2 k=2048", "MUL_MAT_VEC f16 m=1 n=1 k=4 batch=8",
                     "MUL_MAT_ID q8_0 m=512 n=8 k=2048 n_expert=256 batch=2", "MUL_MAT_VEC new9 m=512 n=1 k=2048"):
            self.assertIsNone(size(name), name)

    def test_kinds_and_ops_that_ran_together(self):
        flash = "FLASH_ATTN_EXT dst(256,16,1,1), q(256,1,16,1), k(256,256,2,1), v(256,256,2,1), m(256,1,1,1)"
        for name, kind in ((flash, "FLASH_ATTN_EXT"), ("RMS_NORM_MUL RMS_NORM(128,16,1,1)", "RMS_NORM_MUL RMS_NORM"),
                           ("MUL_MAT_ADD MUL_MAT_VEC q4_K m=1 n=1 k=2", "MUL_MAT_ADD MUL_MAT_VEC"),
                           ("CONV_2D M=Cout=8, K=Cin*KW*KH=9, N=N*OW*OH=16", "CONV_2D"), ("TOP_K K=40 (99,1,1,1)", "TOP_K"),
                           (f"RMS_NORM(8,1,1,1), {flash}, ADD", "RMS_NORM and 2 more at once")):
            self.assertEqual(gt.kind(op(name)), kind)


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def read(self, *text, name="run.log"):
        path = self.tmp / name
        path.write_text("\n".join(text))
        return xray.ingest([path])

    @staticmethod
    def rows(rep):
        return {r["label"]: r for r in rep["attribution"]}


class Reports(Files):
    def test_two_reports_are_one_sum(self):
        rep = self.read("load_tensors: ok", DEVICE, DEVICE, report(line("ADD", 10, 50), line("MUL", 1, 1000)), "noise: 3 x 4 us",
                        report(line("ADD", 30, 70)))
        rows = self.rows(rep)
        self.assertEqual(rows["ADD"]["value"], 65)
        self.assertEqual((rows["ADD"]["share"], rows["MUL"]["share"]), (0.7222, 0.2778))
        self.assertEqual((rows["GPU time per report, median"]["value"], rows["GPU time per report, median"]["unit"]), (1.8, "ms/report"))
        self.assertIn("1.500 to 2.100 ms", rows["GPU time per report, median"]["note"])
        self.assertEqual((rep["devices"], len(rep["flags"])), (["Apple M1 Max (G13C C0)"], 1))
        self.assertNotIn("GPU time per report, median", self.rows(self.read(report(line("ADD", 10, 50)))))

    def test_two_gpus_leave_the_device_open(self):
        self.assertNotIn("devices", self.read(DEVICE, DEVICE.replace("0 = Apple M1 Max", "1 = Other"), report(line("ADD", 1, 5))))

    def test_large_numbers_print_with_an_exponent(self):
        text = line("ADD", 100_000, 23.5)
        self.assertIn("2.35e+06", text)
        self.assertEqual(self.rows(self.read(report(text)))["ADD"]["value"], 23.5)

    def test_a_missing_line_shows_in_the_total(self):
        self.assertTrue(any("1.000 ms more than its lines" in f for f in self.read(report(line("ADD", 10, 50), total=1500))["flags"]))
        self.assertTrue(any("0.005 ms more" in f for f in self.read(report(line("ADD", 10, 50), total=505))["flags"]))
        self.assertEqual(len(self.read(report(line("ADD", 10, 50), total=False))["flags"]), 1)
        self.assertEqual(len(self.read(report(*(line(f"OP{i}", 7, 33.33333 * i) for i in range(1, 200))))["flags"]), 1)

    def test_text_without_a_line_is_no_report(self):
        for text in ("Vulkan Timings:", "Vulkan Timings:\nTotal time: 5 us.", "ADD: 1 x 5 us = 5 us"):
            self.assertIsNone(gt.parse(text), text)

    def test_lines_after_the_total_do_not_count(self):
        self.assertEqual(list(self.rows(self.read(report(line("ADD", 1, 5)), line("MUL", 1, 5)))),
                         ["ADD", "fixed cost of a dispatch, at most"])

    def test_repeated_descriptor_keeps_each_reports_numbers(self):
        text = ("Vulkan Timings:\r\n"
                "    MUL: fused  ADD\t(shape): 2 x 1.1e+2 us = 2.2e+2 us (4.5e-1 GFLOPS/s)\r\n"
                "Total time: 2.2e+2 us.\r\n"
                "Vulkan Timings:\r\n"
                "MUL: fused  ADD\t(shape): 4 x 55 us = 221 us\r\n"
                "Total time: 222 us.\r\n")
        name = "MUL: fused ADD (shape)"
        self.assertEqual(gt.parse(text), {
            "reports": [([gt.Op(name, 2, 220.0, 0.45)], 220.0), ([gt.Op(name, 4, 221.0, None)], 222.0)],
            "devices": [],
        })

    def test_numeric_tail_must_match_the_whole_line(self):
        text = ("Vulkan Timings:\n"
                ": 1 x 2 us = 2 us\n"  # missing name
                "ADD: 0 x 1 us = 0 us\n"
                "ADD: 1 x bogus us = 2 us\n"
                "ADD: 1 x 2 us = 2 us (bogus GFLOPS/s)\n"
                "ADD: 1 x 2 us = 2 us trailing noise\n"
                "Total time: 2 us\n"  # not a terminator without the period
                "MUL: 1 x 2 us = 2 us\n")
        self.assertEqual(gt.parse(text)["reports"], [([gt.Op("MUL", 1, 2.0, None)], None)])

    def test_the_rest_of_the_ops_is_one_row(self):
        rep = self.read(report(*(line(f"OP{i:02}", 2, 100 - i) for i in range(20))))
        rest = self.rows(rep)["other ops"]
        self.assertEqual(rest["note"].split(",")[0], "16 dispatches")
        self.assertAlmostEqual(sum(r.get("share", 0) for r in rep["attribution"]), 1, places=3)

    def test_ops_that_ran_together_have_no_rate(self):
        rep = self.read(report(line("MUL_MAT_VEC q4_K m=512 n=1 k=2048, ADD", 4, 250, 2e6)))
        self.assertTrue(any("1.000 ms are of ops timed together" in f for f in rep["flags"]))
        self.assertFalse(any("one-row" in label for label in self.rows(rep)))

    def test_a_type_of_unknown_size_is_named(self):
        rep = self.read(report(line("MUL_MAT_VEC new9 m=512 n=1 k=2048", 4, 250, 2e6), line("MUL_MAT_VEC f32 m=8 n=1 k=8", 1, 9, 120)))
        self.assertTrue(any("no read rate for 1.000 ms, because the size of new9 is not known" in f for f in rep["flags"]))
        self.assertEqual(self.rows(rep)["one-row matmul, 8 in, 8 out, f32"]["value"], round(256 / 9 / 1e3, 5))

    def test_an_op_of_0_us_was_not_timed(self):
        rep = self.read(report(line("MUL", 2, 50), line("MUL_MAT_VEC f32 m=8 n=1 k=8", 3, 0), line("ADD", 1, 0)))
        rows = self.rows(rep)
        self.assertEqual(rep["skipped"], [])
        self.assertEqual({label: r["value"] for label, r in rows.items()}, {"MUL": 50, "fixed cost of a dispatch, at most": 50})
        self.assertTrue(any("4 dispatches took 0 us" in f for f in rep["flags"]))
        rep = self.read(report(line("ADD", 1, 0)))
        self.assertEqual((rep["attribution"], rep["skipped"]), ([], []))
        self.assertTrue(any("1 dispatches took 0 us" in f for f in rep["flags"]))

    def test_rows_in_one_batch_are_a_flop_rate(self):
        flop = 9728 * 512 * (2 * 2560 - 1)
        row = self.rows(self.read(report(line("MUL_MAT q4_K m=9728 n=512 k=2560", 3, 9000, flop))))["matmul, 512 rows, 2560 in, 9728 out, q4_K"]
        self.assertEqual((row["value"], row["unit"], row["prov"]), (float(f"{flop / 9e6:.4g}"), "GFLOP/s", "measured"))


class Compare(Files):
    def test_more_graphs_are_no_regression_and_slower_ops_are(self):
        def run(name, calls, us):
            return self.read(report(line("MUL_MAT_VEC q4_K m=512 n=1 k=2048", calls, us, 512 * 4095), line("ADD", calls, 20)), name=name)

        self.assertIsNone(xray.diff_gate(xray.diff(run("a", 10, 100), run("b", 40, 100))))
        d = xray.diff(run("a", 10, 100), run("b", 40, 130))
        self.assertAlmostEqual(xray.diff_gate(d)[0], 30, places=3)
        self.assertEqual({r["label"] for r in d["deltas"] if r["direction"] == "regression"},
                         {"MUL_MAT_VEC", "one-row matmul, 2048 in, 512 out, q4_K"})

    def test_pipeline_statistics_in_the_same_log_stay(self):
        both = self.read(STATS, report(line("ADD", 10, 50)), name="both.log")
        alone = self.read(STATS.replace("GPRs: 120", "GPRs: 100"), name="alone.log")
        self.assertIn("ADD", self.rows(both))
        self.assertTrue(both["kernels"])
        self.assertEqual({k["tool_kind"] for k in both["kernels"]}, {"vulkan:pipeline-stats"})
        moved = xray.diff(alone, both)["kernel_counters"]
        self.assertEqual((moved["compared"], moved["worse"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
