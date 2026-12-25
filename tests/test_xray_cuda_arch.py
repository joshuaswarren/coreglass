"""Offline CUDA compiler/cubin logs must not share an architecture context."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import xray


def compile_entry(name, arch=None):
    target = f" for '{arch}'" if arch else ""
    return f"ptxas info    : Compiling entry function '{name}'{target}\n"


def properties(name, registers, spill=0):
    return (f"ptxas info    : Function properties for {name}\n"
            f"    0 bytes stack frame, {spill} bytes spill stores, 0 bytes spill loads\n"
            f"ptxas info    : Used {registers} registers\n")


def sass(name, arch=None):
    section = f"Fatbin elf code:\n================\narch = {arch}\n" if arch else ""
    return section + f"        Function : {name}\n        /*0000*/ LDL R1, [R2] ;\n"


class CudaArchitecture(unittest.TestCase):
    def test_ptxas_properties_follow_the_compiler_not_the_last_sass_arch(self):
        sm80 = compile_entry("kernel", "sm_80") + properties("kernel", 32, 4)
        sm90 = compile_entry("kernel", "sm_90") + properties("kernel", 160, 64)
        image = sass("kernel", "sm_80")
        for text in (image + sm80 + sm90, sm80 + image + sm90, sm80 + sm90 + image):
            with self.subTest(text=text):
                records = xray.cuda_resources(text)
                self.assertEqual(set(records), {("kernel", "sm_80"), ("kernel", "sm_90")})
                for arch, expected in (("sm_80", (32, 4, 1)), ("sm_90", (160, 64, 0))):
                    stats = records[("kernel", arch)]
                    self.assertEqual((stats.get("registers"), stats.get("spill_stores"),
                                      stats["sass_local_ops"]), expected)

    def test_device_function_properties_inherit_the_active_entry_target(self):
        text = (compile_entry("kernel", "sm_80") + properties("helper", 16, 32)
                + compile_entry("kernel", "sm_90") + properties("helper", 64, 8))
        records = xray.cuda_resources(text)
        self.assertNotIn(("helper", None), records)
        self.assertEqual(records[("helper", "sm_80")]["spill_stores"], 32)
        self.assertEqual(records[("helper", "sm_90")]["spill_stores"], 8)

    def test_headerless_sass_does_not_claim_a_compiled_target(self):
        text = (compile_entry("kernel", "sm_80") + properties("kernel", 32)
                + compile_entry("kernel", "sm_90") + properties("kernel", 64)
                + sass("kernel"))
        records = xray.cuda_resources(text)
        self.assertEqual(records[("kernel", None)]["sass_local_ops"], 1)
        for arch in ("sm_80", "sm_90"):
            self.assertEqual(records[("kernel", arch)]["sass_instrs"], 0)

    def test_unscoped_ptxas_entry_resets_the_previous_compiler_target(self):
        text = (compile_entry("kernel", "sm_80") + properties("kernel", 32)
                + sass("kernel", "sm_80") + compile_entry("kernel") + properties("kernel", 64))
        records = xray.cuda_resources(text)
        self.assertEqual(records[("kernel", "sm_80")]["registers"], 32)
        self.assertEqual(records[("kernel", None)]["registers"], 64)

    def test_new_sass_arch_cannot_reuse_the_previous_function(self):
        text = (sass("kernel", "sm_80") + "arch = sm_90\n        /*0010*/ LDL R1, [R2] ;\n"
                + "        Function : helper\n        /*0000*/ BAR.SYNC 0x0 ;\n")
        records = xray.cuda_resources(text)
        self.assertEqual(records[("kernel", "sm_80")]["sass_local_ops"], 1)
        self.assertEqual(records[("helper", "sm_90")]["sass_barriers"], 1)

    def test_counter_gate_names_only_the_target_that_regressed(self):
        sm80 = compile_entry("kernel", "sm_80") + properties("kernel", 32)
        sm90 = compile_entry("kernel", "sm_90")
        image = sass("kernel", "sm_80")

        def report(text):
            return xray.build_report([xray._cuda_ptxas_sass_text(text, "mem:<mixed-cuda>")], [])

        before = report(image + sm80 + sm90 + properties("kernel", 64))
        after = report(sm80 + sm90 + properties("kernel", 64, 32) + image)
        diff = xray.diff(before, after)
        self.assertEqual([(row["kernel"], row["counter"], row["before"], row["after"])
                          for row in diff["kernel_counters"]["rows"]],
                         [("kernel [sm_90]", "spill_bytes", 0, 32)])
        self.assertEqual(xray.counter_gate_failure(diff, 0),
                         "'kernel [sm_90]' spilled bytes 0 -> 32 B, up from zero (threshold 0)")
