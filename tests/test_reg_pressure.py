"""reg-pressure: arch-aware register-pressure lint over shader compile logs (Workbook #356)."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import reg_pressure

# INTEL_DEBUG=cs on an Arc B60: one shader in small-GRF mode, one over the 128-GRF line.
XE_LOG = """\
CS SIMD32 shader: 1054 instrs, 12656 code size, 33 sends, 0 spills, 0 fills, 0 scratch memory size, 96 GRF registers
CS SIMD32 shader: 2210 instrs, 24100 code size, 40 sends, 0 spills, 0 fills, 0 scratch memory size, 160 GRF registers
"""

RADV_LOG = """\
Shader: cs
VGPRS: 32
SGPRS: 24
Spilled VGPRs: 0
Scratch Size: 0
Wave64: 64

Shader: cs
VGPRS: 128
SGPRS: 24
Spilled VGPRs: 12
ScratchSize: 4096
Wave64: 64
"""

PTXAS_LOG = """\
ptxas info    : Compiling entry function 'dot_q4' for 'sm_120'
ptxas info    : Function properties for dot_q4
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 380 bytes cmem[0]
ptxas info    : Compiling entry function 'big_fused' for 'sm_120'
ptxas info    : Function properties for big_fused
    24 bytes stack frame, 128 bytes spill stores, 128 bytes spill loads
ptxas info    : Used 168 registers, 420 bytes cmem[0]
"""


def run_cli(text):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "compile.log"
        path.write_text(text)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                cli.main(["reg-pressure", str(path)])
            except SystemExit as exc:
                code = exc.code
        try:
            report = reg_pressure.inspect(path)
        except ValueError:
            report = None
        return code, out.getvalue(), report
    raise AssertionError("reg-pressure did not exit")


class XeTest(unittest.TestCase):
    def test_grf_over_128_is_an_occupancy_finding(self):
        _, _, report = run_cli(XE_LOG)
        self.assertEqual(len(report["shaders"]), 2)
        occ = [f for f in report["findings"] if f["kind"] == "occupancy"]
        self.assertEqual(len(occ), 1)
        self.assertIn("160", occ[0]["detail"])
        self.assertFalse(report["ok"])

    def test_small_grf_mode_is_clean(self):
        code, _, report = run_cli(XE_LOG.splitlines(True)[0])
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])


class RadvTest(unittest.TestCase):
    def test_spilled_vgprs_are_an_error(self):
        _, _, report = run_cli(RADV_LOG)
        spills = [f for f in report["findings"] if f["kind"] in ("spill", "scratch")]
        self.assertTrue(spills)
        self.assertFalse(report["ok"])

    def test_vgprs_over_budget_cost_resident_waves(self):
        # 128 VGPRs wave64: 768//128 = 6 of 16 waves.
        _, _, report = run_cli(RADV_LOG)
        occ = [f for f in report["findings"] if f["kind"] == "occupancy"]
        self.assertTrue(any("6 of 16" in f["detail"] for f in occ))


class NvidiaTest(unittest.TestCase):
    def test_ptxas_spill_bytes_are_an_error(self):
        code, out, report = run_cli(PTXAS_LOG)
        self.assertEqual(code, 1)
        kinds = {f["kind"] for f in report["findings"]}
        self.assertIn("spill", kinds)
        occ = [f for f in report["findings"] if f["kind"] == "occupancy"]
        self.assertTrue(any("168 registers" in f["detail"] for f in occ))

    def test_the_resident_warps_follow_the_register_file(self):
        _, _, report = run_cli(PTXAS_LOG)
        small = next(s for s in report["shaders"] if s["registers"] == 40)
        self.assertEqual(small["occupancy"]["warps"], 51)  # 65536 // (40*32)


class MixedTest(unittest.TestCase):
    def test_one_log_can_carry_several_archs(self):
        _, _, report = run_cli(XE_LOG + "\n" + PTXAS_LOG)
        self.assertEqual({s["arch"] for s in report["shaders"]}, {"intel", "nvidia"})

    def test_a_log_with_no_shader_stats_is_refused(self):
        code, _out, _ = run_cli("CC main.c\nLD main\n")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
