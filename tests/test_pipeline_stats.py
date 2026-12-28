"""VK_KHR_pipeline_executable_properties in `coreglass xray`: llama.cpp and Fossilize output."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import kernel_counters, pipeline_stats, xray, xray_schema
from coreglass.__main__ import main

# Statistics of three llama.cpp shaders (add, soft_max, norm) as Mesa 22.3.6's RADV compiler reported them for NAVI21,
# printed in both formats by a small program. No GPU was involved: RADV compiles for a chip it is told to assume.
FIXTURES = Path(__file__).with_name("fixtures") / "xray"
LLAMA, FOSSILIZE = FIXTURES / "pipeline-stats-llama.log", FIXTURES / "pipeline-stats-fossilize.csv"
HEADER = ("Database,Pipeline type,Pipeline hash,PSO wall duration (ns),PSO duration (ns),Stage duration (ns),"
          "Executable name,Subgroup size")
AMD = {"Driver pipeline hash": 12345678901234567890, "SGPRs": 32, "VGPRs": 48, "Spilled SGPRs": 0, "Spilled VGPRs": 0,
       "Code size": 2048, "LDS size": 0, "Scratch size": 0, "Subgroups per SIMD": 16, "Hash": 77, "Instructions": 400,
       "Latency": 900, "Inverse Throughput": 120}
INTEL = {"Instructions": 1054, "Code size": 12656, "SENDs": 33, "Loops": 1, "Cycles": 9000, "Spills": 0, "Fills": 0,
         "Scratch Memory Size": 0, "GRF registers": 128, "Workgroup Memory Size": 512}
AGX = {"Instructions": 2647, "ALU": 2400, "FSCIB": 2400, "IC": 900, "Code size": 18134, "GPRs": 57, "Uniforms": 120,
       "Scratch": 0, "Threads": 1024, "Loops": 2, "Spills": 0, "Fills": 0, "Preamble instructions": 319}
NVK = {"Instruction count": 800, "Static cycle count": 3000, "Max warps/SM": 32, "Spills to memory": 0,
       "Fills from memory": 0, "Spills to reg": 6, "Fills from reg": 4, "Code size": 12800, "Number of GPRs": 60,
       "SLM size": 0, "Shared size": 1024}
NVIDIA = {"Register Count": 72}


def head(name):
    return f"ggml_vulkan: pipeline stats for {name}:\n"


def stat(name, value):
    return f"ggml_vulkan:   {name}: {value}\n"


def block(name, stats, **changed):
    stats = {**stats, **{k.replace("_", " "): v for k, v in changed.items()}}
    return head(name) + "".join(stat(k, v) for k, v in stats.items())


def csv(*rows, stats=AMD):
    """Rows are (executable, pipeline hash, subgroup size, stats)."""
    names = list(stats)
    lines = [",".join([HEADER, *names])]
    for executable, pipeline, subgroup, values in rows:
        lines.append(",".join(map(str, ["/tmp/app.foz", "ComputePipeline", pipeline, 10, 9, 8, executable, subgroup,
                                        *(values.get(n, "") for n in names)])))
    return "\n".join(lines) + "\n"


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def file(self, text, name="stats.log"):
        path = Path(self.tmp.name) / name
        path.write_text(text)
        return str(path)

    def record(self, text):
        return xray.parse(self.file(text))

    def names(self, text):
        return [r["stage"] for r in pipeline_stats.parse(text)["rows"]]


class Drivers(Case):
    def counters(self, stats):
        record = self.record("ggml_vulkan: 0 = some GPU\n" + block("mul_mat", stats))
        self.assertEqual((record["tool"], record["kind"]), ("vulkan", "pipeline-stats"))
        self.assertNotIn("evidence", record)
        kernel, = record["kernels"]
        self.assertEqual(kernel["kernel"], "mul_mat")
        self.assertLessEqual(set(kernel["counters"]), set(kernel_counters.COUNTERS))
        return kernel["counters"]

    def test_radv(self):
        self.assertEqual(self.counters({**AMD, "Spilled VGPRs": 3, "Scratch size": 256}), {
            "registers": 48, "scalar_registers": 32, "spilled_registers": 3, "scratch_bytes": 256, "max_waves": 16,
            "instructions": 400, "code_bytes": 2048, "latency": 900, "inverse_throughput": 120, "shared_bytes": 0})

    def test_anv(self):
        self.assertEqual(self.counters({**INTEL, "Spills": 6, "Fills": 7, "GRF registers": 256}), {
            "registers": 256, "spill_ops": 13, "scratch_bytes": 0, "occupancy": 50.0, "instructions": 1054,
            "code_bytes": 12656, "cycles": 9000, "shared_bytes": 512})

    def test_honeykrisp(self):
        self.assertEqual(self.counters(AGX), {
            "registers": 57, "spill_ops": 0, "scratch_bytes": 0, "max_threads": 1024, "instructions": 2647,
            "code_bytes": 18134, "preamble_instructions": 319})

    def test_honeykrisp_invalid_counts_are_not_zeros(self):
        stats = {**AGX, "Native instructions": -1, "Native immediate loads": 1.5,
                 "Preamble instructions": 2**64, "Texture operations": 0}
        counters = self.counters(stats)
        self.assertEqual(counters["texture_operations"], 0)
        for key in ("native_instructions", "native_immediate_loads", "preamble_instructions"):
            self.assertNotIn(key, counters)

    def test_honeykrisp_shaderdb_and_fossilize_agree_on_instruction_mix(self):
        text = "-- tile: CS shader: 2,420 native, 22 native ldimm, 96 preamble inst, 0 texture operations\n"
        shader, = self.record(text)["kernels"]
        stats = {"GPRs": 64, "Uniforms": 12, "Native instructions": 2420, "Native immediate loads": 22,
                 "Preamble instructions": 96, "Texture operations": 0}
        pipeline, = self.record(csv(("Compute Shader", "ab", 32, stats), stats=stats))["kernels"]
        self.assertEqual(shader["counters"], {"native_instructions": 2420, "native_immediate_loads": 22,
                                              "preamble_instructions": 96, "texture_operations": 0})
        self.assertEqual(pipeline["counters"], {"registers": 64, **shader["counters"]})

    def test_shaderdb_does_not_read_the_suffix_of_an_invalid_count(self):
        text = ("-- tile: CS shader: -1,017 native, 1.5 native ldimm, 0 preamble inst, "
                "18446744073709551616 texture operations, 64 gprs\n")
        shader, = self.record(text)["kernels"]
        self.assertEqual(shader["counters"], {"registers": 64, "preamble_instructions": 0})

    def test_nvk_moves_between_register_files_are_not_spills(self):
        self.assertEqual(self.counters(NVK), {
            "registers": 60, "spill_ops": 0, "scratch_bytes": 0, "max_warps": 32, "instructions": 800,
            "code_bytes": 12800, "cycles": 3000, "shared_bytes": 1024})
        self.assertIn("6 spills to other registers", self.record(block("a", NVK))["attribution"][0]["note"])

    def test_the_same_counters_as_a_shaderstats_block(self):
        """RADV prints these names in both places; the two readers must agree."""
        rows = "".join(f"{k}: {v}\n" for k, v in AMD.items())
        text = f"Compute Shader:\n*** SHADER STATS ***\n{rows}********************\n"
        self.assertEqual(self.record(text)["kernels"][0]["counters"],
                         self.record(block("a", AMD))["kernels"][0]["counters"])

    def test_a_driver_that_reports_no_spills_is_not_called_spill_free(self):
        record = self.record(block("mul_mat", NVIDIA))
        self.assertEqual(record["kernels"][0]["counters"], {"registers": 72})
        labels = {c["label"] for c in record["compile"]}
        self.assertEqual(labels, {"unique shaders", "largest register count"})
        self.assertEqual(record["headroom"], [])
        self.assertEqual(record["evidence"]["unknowns"][0]["values"], ["mul_mat"])

    def test_the_spill_free_share_counts_only_shaders_with_a_spill_counter(self):
        record = self.record(block("a", NVIDIA) + block("b", {**NVK, "Spills to memory": 2}))
        share, = [h for h in record["headroom"] if h["label"] == "spill-free shader share"]
        self.assertEqual(share["value"], 0)

    def test_an_unknown_driver_is_refused_by_name(self):
        record = self.record(block("a", {"Instructions": 9, "Quadwords": 4, "Registers": 3}))
        self.assertEqual((record["kernels"], record["attribution"]), ([], []))
        self.assertIn("does not know this driver's statistics (Instructions, Quadwords, Registers)", record["flags"][0])

    def test_a_new_statistic_is_listed_and_not_guessed(self):
        record = self.record(block("a", {**AMD, "Ray queries": 4}))
        self.assertEqual(record["evidence"]["unknowns"], [
            {"what": "statistics coreglass has no counter for", "values": ["Ray queries"]}])

    def test_values_that_are_no_numbers_are_left_out(self):
        fields = pipeline_stats.parse(block("a", {**AMD, "VGPRs": "nan", "SGPRs": "true", "Latency": "1.5"}))
        fields = fields["rows"][0]["fields"]
        self.assertNotIn("vgprs", fields)
        self.assertNotIn("sgprs", fields)
        self.assertEqual(fields["latency"], 1.5)


class RealDriver(Case):
    def test_both_formats_carry_the_same_counters(self):
        llama, fossilize = (xray.parse(str(path)) for path in (LLAMA, FOSSILIZE))
        self.assertEqual([k["kernel"] for k in llama["kernels"]], ["add", "soft_max", "norm"])
        self.assertEqual([k["counters"] for k in llama["kernels"]], [k["counters"] for k in fossilize["kernels"]])
        self.assertEqual(llama["kernels"][1]["counters"], {
            "registers": 24, "scalar_registers": 128, "spilled_registers": 0, "scratch_bytes": 0, "max_waves": 32,
            "instructions": 6390, "code_bytes": 30232, "latency": 3863, "inverse_throughput": 16165,
            "shared_bytes": 512})

    def test_every_statistic_is_known(self):
        for path in (LLAMA, FOSSILIZE):
            found = pipeline_stats.parse(path.read_text())
            self.assertEqual((found["unmapped"], found["flags"]), ([], []))


class MixedThreads(Case):
    def test_other_lines_between_the_statistics_are_no_problem(self):
        text = block("a", AMD).replace("ggml_vulkan:   VGPRs", "llama_model_loader: loaded\nggml_vulkan:   VGPRs")
        self.assertEqual(self.names(text + block("b", AMD)), ["a", "b"])

    def check(self, text, clean, mixed):
        found = pipeline_stats.parse(text)
        self.assertEqual([r["stage"] for r in found["rows"]], clean)
        flag, = found["flags"]
        self.assertIn(f"{len(mixed)} pipeline", flag)
        self.assertIn(f"({', '.join(mixed)})", flag)

    def test_two_headers_then_both_sets(self):
        body = [stat(k, v) for k, v in AMD.items()]
        text = block("a", AMD) + head("b") + head("c") + "".join(body + body) + block("d", AMD)
        self.check(text, ["a", "d"], ["b", "c"])

    def test_statistics_that_arrive_under_the_next_header(self):
        """b holds one full, well-formed set, but it is a's."""
        body = "".join(stat(k, v) for k, v in AMD.items())
        text = head("a") + head("b") + body + head("c") + body + body + block("d", AMD)
        self.check(text, ["d"], ["a", "b", "c"])

    def test_a_set_that_is_cut_in_two(self):
        body = [stat(k, v) for k, v in AMD.items()]
        for cut in range(1, len(body)):
            with self.subTest(cut=cut):
                text = (block("a", AMD) + head("b") + "".join(body[:cut]) + head("c") + "".join(body)
                        + "".join(body[cut:]) + block("d", AMD))
                self.check(text, ["a", "d"], ["b", "c"])

    def test_a_log_that_ends_early(self):
        text = block("a", AMD) + "".join(block("b", AMD).splitlines(keepends=True)[:5])
        self.check(text, ["a"], ["b"])

    def test_a_garbled_line_costs_the_blocks_after_it(self):
        """Which of them the lost statistic belongs to cannot be known any more."""
        text = block("a", AMD) + block("b", AMD).replace("ggml_vulkan:   VGPRs: 48", "ggml_vulkan:   VGPRsggml") \
            + block("c", AMD)
        self.check(text, ["a"], ["b", "c"])

    def test_two_devices_in_one_log(self):
        self.assertEqual(self.names(block("a", AMD) + block("a", INTEL) + block("b", AMD)), ["a", "a", "b"])

    def test_equal_supersets_keep_the_first_set_iteration_tie(self):
        common = {"SGPRs": 8, "VGPRs": 16}
        extras = ("Counter X", "Counter Y")
        whole = {frozenset((*common, extra)) for extra in extras}
        winner, = next(iter(whole)) - common.keys()
        anchors = "".join(block(extra, {**common, extra: 1}) for extra in extras)
        for extra in extras:
            with self.subTest(extra=extra):
                partial = "".join(stat(n, v) * 2 for n, v in common.items())
                text = (anchors + head("b") + partial + head("c") + stat(extra, 1) * 2
                        + block("last", {**common, winner: 2}))
                clean, mixed = (["last"], []) if extra == winner else ([], ["last"])
                self.check(text, [*extras, *clean], ["b", "c", *mixed])
                self.assertEqual(pipeline_stats.parse(text)["unmapped"], list(extras))

    def test_exact_prefixes_and_splitlines(self):
        text = (head(" p: q ").rstrip("\n") + "\t\u2028"
                + " ggml_vulkan: pipeline stats for ignored:\r\n"
                + "ggml_vulkan:    VGPRs: 9\n"
                + "ggml_vulkan:   SGPRs: 8\u00a0\r"
                + "ggml_vulkan:   VGPRs: 16\t\n")
        report = pipeline_stats.parse(text)
        self.assertEqual(report, {
            "source": "llama.cpp", "rows": [{
                "stage": " p: q ", "isa": "amd", "fields": {"sgprs": 8, "vgprs": 16}, "raw": " p: q ",
            }], "flags": [], "unmapped": [],
        })
        self.assertIsNone(pipeline_stats.parse("unrelated\u2028" + text))


class Fossilize(Case):
    def test_rows_are_named_by_executable_and_pipeline(self):
        text = csv(("Compute Shader", "00000000000000ab", 32, AMD), ("compute", "00000000000000cd", 64, AMD))
        rows = pipeline_stats.parse(text)["rows"]
        self.assertEqual([r["stage"] for r in rows], ["Compute 00000000000000ab", "compute 00000000000000cd"])
        self.assertEqual([r["fields"]["wave"] for r in rows], [32, 64])

    def test_a_shifted_row_is_left_out(self):
        good = csv(("compute", "ab", 32, AMD), ("compute", "cd", 32, AMD))
        record = self.record(good.replace("/tmp/app.foz,ComputePipeline,ab", "/tmp/a,b.foz,ComputePipeline,ab"))
        self.assertEqual([k["kernel"] for k in record["kernels"]], ["compute cd"])
        self.assertIn("1 CSV row left out", record["flags"][0])

    def test_an_empty_cell_is_absent_and_not_zero(self):
        row, = pipeline_stats.parse(csv(("compute", "ab", 32, {"VGPRs": 8, "SGPRs": 8})))["rows"]
        self.assertEqual(row["fields"], {"vgprs": 8, "sgprs": 8, "wave": 32})

    def test_a_header_without_rows(self):
        self.assertEqual(self.record(csv())["kernels"], [])


class Report(Case):
    def gate(self, before, after):
        """The exit code of the command, and the rows it judged."""
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = main(["xray", "--diff", before, after, "--counter-gate", "0"])
            except SystemExit as exc:
                code = exc.code
        return code or 0, xray.diff(xray.load_report(before), xray.load_report(after))["kernel_counters"]

    def test_a_worse_pipeline_fails_the_gate(self):
        before = self.file(block("add", AMD) + block("mul_mat", AMD), "before.log")
        after = self.file(block("mul_mat", {**AMD, "VGPRs": 96, "Spilled VGPRs": 8, "Subgroups per SIMD": 8})
                          + block("add", AMD), "after.log")
        code, counters = self.gate(before, after)
        self.assertEqual(code, 3)
        self.assertEqual({(r["kernel"], r["counter"], r["before"], r["after"]) for r in counters["rows"]},
                         {("mul_mat", "registers", 48, 96), ("mul_mat", "spilled_registers", 0, 8),
                          ("mul_mat", "max_waves", 16, 8)})
        self.assertEqual(self.gate(before, before)[0], 0)

    def test_honeykrisp_instruction_mix_changes_without_a_regression(self):
        folder = FIXTURES.parent / "ggml-vulkan"
        before, after = (str(folder / f"agx-mix-{side}.log") for side in ("before", "after"))
        code, counters = self.gate(before, after)
        self.assertEqual(code, 0)
        self.assertEqual((counters["unchanged"], counters["gate_worst"]), (0, None))
        self.assertEqual({r["counter"]: (r["before"], r["after"], r["change"]) for r in counters["rows"]}, {
            "preamble_instructions": (96, 88, "changed"), "native_instructions": (2420, 2440, "changed"),
            "native_immediate_loads": (22, 0, "changed"), "texture_operations": (0, 3, "changed")})
        self.assertIn("| mul_mat | Texture operations | 0 | 3 | +3 ops | changed |",
                      "\n".join(kernel_counters.compare_markdown(counters)))

    def test_missing_instruction_mix_does_not_hide_a_stall_regression(self):
        before = block("tile", AGX, Wait_carriers=0)
        after = block("tile", AGX, Wait_carriers=1, Native_instructions=10, Preamble_instructions=123)
        code, counters = self.gate(self.file(before, "before.log"), self.file(after, "after.log"))
        self.assertEqual(code, 3)
        self.assertEqual([(r["counter"], r["change"]) for r in counters["rows"]],
                         [("wait_carriers", "worse"), ("preamble_instructions", "changed")])

    def test_fewer_warps_are_worse(self):
        code, counters = self.gate(self.file(block("a", NVK), "before.log"),
                                   self.file(block("a", {**NVK, "Max warps/SM": 16}), "after.log"))
        self.assertEqual((code, [(r["counter"], r["change"]) for r in counters["rows"]]), (3, [("max_warps", "worse")]))

    def test_a_pipeline_that_was_left_out_is_not_compared(self):
        before = self.file(block("add", AMD) + block("mul_mat", AMD), "before.log")
        after = self.file(block("add", AMD) + head("mul_mat"), "after.log")
        counters = self.gate(before, after)[1]
        self.assertEqual((counters["compared"], counters["only_before"], counters["only_after"]), (1, 1, 0))

    def test_reports_follow_the_schema(self):
        for name, text in {"ggml": block("a", AMD), "partial": block("a", NVIDIA), "csv": csv(("compute", "ab", 32, AMD)),
                           "refused": block("a", {"Quadwords": 4})}.items():
            with self.subTest(name):
                report = xray.load_report(self.file(text))
                self.assertEqual(xray_schema.report_findings(report), [])

    def test_other_text_is_not_claimed(self):
        for text in ("", "Database,Pipeline type\n", "ggml_vulkan: Found 1 Vulkan devices:\n", "VGPRs: 48\n"):
            self.assertIsNone(pipeline_stats.parse(text))


if __name__ == "__main__":
    unittest.main()
