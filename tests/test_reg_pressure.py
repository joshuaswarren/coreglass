"""reg-pressure: arch-aware register-pressure lint over shader compile logs (Workbook #356)."""

import contextlib
import io
import tempfile
import unittest
import unittest.mock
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

    def occupancy(self, arch, registers):
        """One kernel: its row's (warps, cap, pct), its findings by kind, and the text."""
        code, out, report = run_cli(f"ptxas info    : Compiling entry function 'k' for '{arch}'\n"
                                    f"ptxas info    : Used {registers} registers, 380 bytes cmem[0]\n")
        row = report["shaders"][0]["occupancy"]
        self.assertEqual(code, 1 if report["findings"] else 0)
        return row and (row["warps"], row["cap"], row["pct"]), {f["kind"]: f["detail"] for f in report["findings"]}, out

    def test_the_warp_cap_is_the_archs_own(self):
        # CUDA Programming Guide, resident warps per SM by compute capability.
        caps = {"sm_61": 64, "sm_70": 64, "sm_75": 32, "sm_80": 64, "sm_86": 48, "sm_87": 48, "sm_89": 48, "sm_90": 64,
                "sm_100": 64, "sm_103": 64, "sm_107": 32, "sm_107f": 32, "sm_110": 48, "sm_120": 48, "sm_121": 48}
        for arch, cap in caps.items():
            with self.subTest(arch=arch):
                self.assertEqual(self.occupancy(arch, 8), ((cap, cap, 100.0), {}, unittest.mock.ANY))

    def test_a_kernel_is_flagged_from_the_first_warp_it_costs(self):
        # 65536 registers per SM, 32 threads per warp, 8 registers at a time.
        for arch, full, over, left in (("sm_90", 32, 33, (51, 64, 79.7)), ("sm_120", 40, 41, (42, 48, 87.5)),
                                       ("sm_75", 64, 65, (28, 32, 87.5))):
            with self.subTest(arch=arch):
                row, findings, _ = self.occupancy(arch, full)
                self.assertEqual((row[0], row[2], findings), (row[1], 100.0, {}))
                row, findings, _ = self.occupancy(arch, over)
                self.assertEqual(row, left)
                self.assertEqual(set(findings), {"occupancy"})

    def test_the_label_states_the_occupancy_that_is_left(self):
        # 128 registers leave 16 of 64 warps: a quarter, not the half that this lint used to claim. Half is 64.
        for arch, registers, label in (("sm_90", 128, "128 registers leaves 16 of 64 resident warps (25.0% occupancy)"),
                                       ("sm_90", 64, "64 registers leaves 32 of 64 resident warps (50.0% occupancy)"),
                                       ("sm_120", 96, "96 registers leaves 21 of 48 resident warps (43.8% occupancy)"),
                                       ("sm_120", 64, "64 registers leaves 32 of 48 resident warps (66.7% occupancy)")):
            with self.subTest(arch=arch, registers=registers):
                _, findings, out = self.occupancy(arch, registers)
                self.assertIn(label, findings["occupancy"])
                self.assertIn(label, out)

    def test_an_arch_without_a_known_cap_is_not_given_one(self):
        row, findings, _ = self.occupancy("sm_999", 200)
        self.assertIsNone(row)
        self.assertEqual(set(findings), {"incomplete"})
        self.assertIn("sm_999", findings["incomplete"])
        _, _, report = run_cli("ptxas info    : Function properties for k\nptxas info    : Used 200 registers\n")
        self.assertIsNone(report["shaders"][0]["occupancy"])
        self.assertEqual([f["kind"] for f in report["findings"]], ["incomplete"])

    def test_two_archs_in_one_log_keep_their_own_caps(self):
        _, _, report = run_cli("".join(f"ptxas info    : Compiling entry function 'k' for '{arch}'\n"
                                       f"ptxas info    : Used 40 registers, 0 bytes cmem[0]\n" for arch in ("sm_90", "sm_120")))
        self.assertEqual([(s["occupancy"]["warps"], s["occupancy"]["cap"]) for s in report["shaders"]], [(51, 64), (48, 48)])
        self.assertEqual([f["shader"] for f in report["findings"]], ["k [sm_90]"])


class MixedTest(unittest.TestCase):
    def test_one_log_can_carry_several_archs(self):
        _, _, report = run_cli(XE_LOG + "\n" + PTXAS_LOG)
        self.assertEqual({s["arch"] for s in report["shaders"]}, {"intel", "nvidia"})

    def test_a_log_with_no_shader_stats_is_refused(self):
        code, _out, _ = run_cli("CC main.c\nLD main\n")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
