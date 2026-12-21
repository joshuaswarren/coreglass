import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from coreglass import __main__ as cli
from coreglass import vulkan_stats as vs


SHADERSTATS_CLEAN = """
******************** Compiler Statistics ********************
Shader Stats for vs_main
Code Size: 1164 bytes
LDS: 0
Scratch: 0
SGPRS: 104
VGPRS: 24
Spilled SGPRs: 0
Spilled VGPRs: 0
WaveSize: 64
Max Waves: 20

Shader Stats for fs_main
Code Size: 2048 bytes
LDS: 4096
Scratch: 0
SGPRS: 96
VGPRS: 32
Spilled SGPRs: 0
Spilled VGPRs: 0
WaveSize: 64
"""

SHADERSTATS_SPILL = """
Shader Stats for cs_dispatch
Code Size: 9012 bytes
LDS: 8192
Scratch: 256
SGPRS: 128
VGPRS: 112
Spilled SGPRs: 4
Spilled VGPRs: 16
WaveSize: 32
"""

VALIDATION_LOG = """
layers/meta/output.json: VALIDATION WARNING: Validation Warning: [ UNASSIGNED-DEBUG-PRINTF ] Object: ...
layers/vk_echo.cpp: VALIDATION ERROR: [ VUID-vkCreateGraphicsPipelines-pStages-00700 ] | vkCreateGraphicsPipelines: stage mismatch
layers/vk_echo.cpp: VALIDATION PERFORMANCE: [ VUID-vkAllocateMemory-pAllocateInfo-01713 ] high allocation count
layers/vk_echo.cpp: VALIDATION INFO: info message
"""


class ParseShaderStats(unittest.TestCase):
    def test_clean_two_shaders(self):
        shaders = vs.parse_shaderstats(SHADERSTATS_CLEAN)
        self.assertEqual(len(shaders), 2)
        first, second = shaders
        self.assertEqual(first["stage"], "vs_main")
        self.assertEqual(first["vgprs"], 24)
        self.assertEqual(first["sgprs"], 104)
        self.assertEqual(first["lds"], 0)
        self.assertEqual(first["scratch"], 0)
        self.assertEqual(first["wave"], 64)
        self.assertEqual(second["stage"], "fs_main")
        self.assertEqual(second["lds"], 4096)

    def test_blocks_without_blank_separator_kept(self):
        # real RADV dumps don't always blank-line-separate blocks — a new
        # stage header must flush the finished block, not drop it
        text = ("Shader Stats for vs_main\nVGPRS: 24\nSpilled VGPRs: 0\n"
                "Shader Stats for fs_bad\nVGPRS: 32\nSpilled VGPRs: 8\n"
                "Shader Stats for cs_tail\nVGPRS: 16\nSpilled VGPRs: 0\n")
        shaders = vs.parse_shaderstats(text)
        self.assertEqual([s["stage"] for s in shaders],
                         ["vs_main", "fs_bad", "cs_tail"])
        self.assertEqual(shaders[1]["spilled_vgprs"], 8)

    def test_spill_scratch_detected(self):
        shaders = vs.parse_shaderstats(SHADERSTATS_SPILL)
        self.assertEqual(len(shaders), 1)
        s = shaders[0]
        self.assertEqual(s["spilled_sgprs"], 4)
        self.assertEqual(s["spilled_vgprs"], 16)
        self.assertEqual(s["scratch"], 256)
        self.assertEqual(s["wave"], 32)


    def test_waves_per_cu_not_stolen_by_wave_mode(self):
        # #98 review: "waves"/"waves per cu" start with "wave" — they must
        # reach waves_per_cu, not the Wave32/Wave64 mode field
        text = ("Shader Stats for cs_x\nVGPRS: 24\nWaves: 20\n"
                "Shader Stats for cs_y\nVGPRS: 16\nMax Waves: 12\nWaveSize: 32\n"
                "Shader Stats for cs_z\nVGPRS: 8\nWaves per CU: 6\n")
        a, b, c = vs.parse_shaderstats(text)
        self.assertEqual(a["waves_per_cu"], 20)
        self.assertNotIn("wave", a)
        self.assertEqual(b["waves_per_cu"], 12)
        self.assertEqual(b["wave"], 32)
        self.assertEqual(c["waves_per_cu"], 6)


class ParseValidation(unittest.TestCase):
    def test_counts_and_vuids(self):
        out = vs.parse_validation(VALIDATION_LOG)
        self.assertEqual(out["counts"].get("warning"), 1)
        self.assertEqual(out["counts"].get("error"), 1)
        self.assertEqual(out["counts"].get("performance"), 1)
        self.assertEqual(out["counts"].get("info"), 1)
        err = next(m for m in out["messages"] if m["severity"] == "error")
        self.assertEqual(err["vuid"], "VUID-vkCreateGraphicsPipelines-pStages-00700")

    def test_error_not_crowded_out_by_warnings(self):
        # #98 review: a flat 10-message cap let >=10 warnings hide a later
        # ERROR so audit() reported ok — the cap is per severity and audit()
        # cross-checks counts
        text = "".join(f"VALIDATION WARNING: w{i}\n" for i in range(12))
        text += "VALIDATION ERROR: [ VUID-bad-1 ] boom\n"
        out = vs.parse_validation(text)
        self.assertEqual(out["counts"]["warning"], 12)
        self.assertEqual(out["counts"]["error"], 1)
        self.assertTrue(any(m["severity"] == "error" for m in out["messages"]))
        self.assertEqual(sum(1 for m in out["messages"] if m["severity"] == "warning"), 10)


class Occupancy(unittest.TestCase):
    def test_gfx1201_wave32_max_waves(self):
        # RDNA4 (RX 9070): wave32, Max Waves 8 per CU = 2 subgroups/SIMD of 8
        text = ("Shader Stats for cs_gemm\nVGPRS: 44\nSGPRS: 80\n"
                "WaveSize: 32\nMax Waves: 8\n")
        (s,) = vs.parse_shaderstats(text)
        self.assertEqual(vs.occupancy_amd(s),
                         {"subgroups_per_simd": 2, "cap": 8, "pct": 25.0,
                          "wave_size": 32})

    def test_rdnawave64_register_estimate(self):
        # no Max Waves: 256 // 24 = 10 subgroups/SIMD of 16
        text = ("Shader Stats for vs_main\nVGPRS: 24\nSGPRS: 104\nWaveSize: 64\n")
        (s,) = vs.parse_shaderstats(text)
        self.assertEqual(vs.occupancy_amd(s)["pct"], 62.5)

    def test_xe_grf_occupancy(self):
        # Xe2 (Arc Pro B60): GRF 128 -> 2 warps of 8
        text = ("CS SIMD32 shader: 1054 instrs, 12656 code size, 33 sends, "
                "1 loops, 46607 cycles, 6:6 spills:fills, "
                "1024 scratch memory size, 128 grf registers")
        (s,) = vs.parse_shaderstats(text)
        self.assertEqual(s["isa"], "intel")
        self.assertEqual(vs.occupancy_xe(s),
                         {"warps": 2, "cap": 8, "pct": 25.0})

    def test_audit_reports_occupancy_summary(self):
        paths = self._files(a="CS SIMD32 shader: 1054 instrs, 12656 code size, "
                              "33 sends, 1 loops, 46607 cycles, 6:6 spills:fills, "
                              "1024 scratch memory size, 128 grf registers")
        r = vs.audit(paths)
        self.assertEqual(r["occupancy"]["total"], 1)
        self.assertEqual(r["occupancy"]["worst_pct"], 25.0)
        self.assertEqual(r["shaders"][0]["occupancy"]["pct"], 25.0)

    def _files(self, **kw):
        import tempfile
        from pathlib import Path
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        paths = []
        for name, text in kw.items():
            p = Path(d.name) / name
            p.write_text(text)
            paths.append(str(p))
        return paths


class HotSetCheck(unittest.TestCase):
    def test_flags_workset_inside_l3(self):
        out = vs.hot_set_check(32 << 20, 96 << 20)
        self.assertEqual(out["finding"]["kind"], "hot-set-aliasing")

    def test_clean_when_workset_exceeds_l3(self):
        out = vs.hot_set_check(256 << 20, 96 << 20)
        self.assertIsNone(out["finding"])

    def test_disabled_without_workset(self):
        self.assertFalse(vs.hot_set_check(None, 96 << 20)["enabled"])


class Audit(unittest.TestCase):
    def _files(self, **blobs):
        d = tempfile.mkdtemp()
        paths = []
        for name, text in blobs.items():
            p = Path(d) / name
            p.write_text(text)
            paths.append(str(p))
        return paths

    def test_clean_report(self):
        r = vs.audit(self._files(a=SHADERSTATS_CLEAN, b=VALIDATION_LOG.replace(
            "ERROR", "LOG")))
        self.assertTrue(r["ok"])
        self.assertEqual(r["findings"], [])
        self.assertEqual(len(r["shaders"]), 2)

    def test_error_after_many_warnings_still_fails_audit(self):
        text = "".join(f"VALIDATION WARNING: w{i}\n" for i in range(12))
        text += "VALIDATION ERROR: [ VUID-bad-1 ] boom\n"
        r = vs.audit(self._files(a=text))
        self.assertFalse(r["ok"])
        self.assertTrue(any(f["kind"] == "validation-error" and
                            f["vuid"] == "VUID-bad-1" for f in r["findings"]))

    def test_findings_roll_up(self):
        paths = self._files(a=SHADERSTATS_SPILL, b=VALIDATION_LOG)
        r = vs.audit(paths, workset_bytes=16 << 20)
        self.assertFalse(r["ok"])
        kinds = [f["kind"] for f in r["findings"]]
        self.assertIn("shader-spill", kinds)
        self.assertIn("shader-scratch", kinds)
        self.assertIn("validation-error", kinds)
        self.assertIn("hot-set-aliasing", kinds)

    def test_cli_json_exit_codes(self):
        d = tempfile.mkdtemp()
        p = Path(d) / "log.txt"
        p.write_text(SHADERSTATS_SPILL + VALIDATION_LOG)
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["xray", "--vulkan-stats", str(p), "--json"])
        self.assertEqual(ctx.exception.code, 1)

        p.write_text(SHADERSTATS_CLEAN)
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["xray", "--vulkan-stats", str(p)])
        self.assertEqual(ctx.exception.code, 0)

    def test_cli_hot_set_args(self):
        d = tempfile.mkdtemp()
        p = Path(d) / "log.txt"
        p.write_text(SHADERSTATS_CLEAN)
        out = []
        with patch("builtins.print", out.append):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["xray", "--vulkan-stats", str(p),
                          "--workset-bytes", str(32 << 20), "--json"])
        self.assertEqual(ctx.exception.code, 1)
        report = json.loads(out[0])
        self.assertEqual(report["hot_set"]["finding"]["kind"], "hot-set-aliasing")

    def test_cli_rejects_receipt_args(self):
        with self.assertRaises(SystemExit):
            cli.main(["xray", "receipt.jsonl", "--vulkan-stats", "x.txt"])


if __name__ == "__main__":
    unittest.main()
