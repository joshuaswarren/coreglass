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

    def test_mixed_log_preserves_header_priority_and_block_boundaries(self):
        text = (
            "Shader: pending\r\n"
            "Wave64 before a ſHaDeR Stage = Compute.Main\u2028"
            "  VGPRS = 0x40  \n"
            "  Wave64: 12\n"      # A recognized resource row, not a bare mode pin.
            "vendor: Wave32 enabled\n"
            "CS SIMD16 shader: 44 instrs, 1:2 spills:fills, 128 grf registers\n"
            "CS SIMD8 shader: entry_without_counters\n"  # Empty Xe row falls back to RADV header.
            "SGPRS: 96\n"
            "\t  \n"
            "Wave64 outside any block\n"
            "LDS: 1024\n"
        )
        radv, xe, fallback, anonymous = vs.parse_shaderstats(text)
        self.assertEqual(radv, {"stage": "Compute.Main", "vgprs": 64, "wave": 32})
        self.assertEqual((xe["stage"], xe["isa"], xe["spilled"]), ("CS SIMD16", "intel", 3))
        self.assertEqual(fallback, {"stage": "entry_without_counters", "sgprs": 96})
        self.assertEqual(anonymous, {"stage": None, "lds": 1024})

    def test_repeated_rows_keep_independent_output(self):
        radv = "Shader: cs\nVGPRS: 24\nWaveSize: 32\n\n"
        xe = "CS SIMD16 shader: 44 instrs, 128 grf registers\n"
        a, b, c, d = vs.parse_shaderstats((radv + xe) * 2)
        self.assertEqual(a, c)
        self.assertIsNot(a, c)
        self.assertEqual(b, d)
        self.assertIsNot(b["fields"], d["fields"])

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
        # "Max Waves" is RADV's per-SIMD max_simd_waves stat -> max_waves
        self.assertEqual(b["max_waves"], 12)
        self.assertNotIn("waves_per_cu", b)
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
        # RDNA4 (RX 9070): RADV "Max Waves" is max_simd_waves — already the
        # per-SIMD count (radv_shader.c), used unclamped against the
        # documented 16-wave ceiling.
        text = ("Shader Stats for cs_gemm\nVGPRS: 44\nSGPRS: 80\n"
                "WaveSize: 32\nMax Waves: 8\n")
        (s,) = vs.parse_shaderstats(text)
        self.assertEqual(s["max_waves"], 8)
        self.assertEqual(vs.occupancy_amd(s),
                         {"subgroups_per_simd": 8, "cap": 16, "pct": 50.0,
                          "wave_size": 32})

    def test_driver_max_waves_not_clamped(self):
        # "Subgroups per SIMD" is the driver's own per-SIMD count; a value
        # above the documented GFX10_3+ ceiling saturates pct at 100 rather
        # than being clamped down.
        self.assertEqual(vs.occupancy_amd({"max_waves": 32, "wave": 32}),
                         {"subgroups_per_simd": 32, "cap": 16, "pct": 100.0,
                          "wave_size": 32})

    def test_waves_per_cu_halves_for_two_simds(self):
        # A literal per-CU wave count halves on RDNA (2 SIMDs per CU).
        self.assertEqual(vs.occupancy_amd({"waves_per_cu": 12})["subgroups_per_simd"], 6)

    def test_rdnawave64_register_estimate(self):
        # no driver count: radv_get_max_waves — min(16, 768 // align(24,8))
        # = min(16, 32) = 16 subgroups/SIMD.
        text = ("Shader Stats for vs_main\nVGPRS: 24\nSGPRS: 104\nWaveSize: 64\n")
        (s,) = vs.parse_shaderstats(text)
        self.assertEqual(vs.occupancy_amd(s),
                         {"subgroups_per_simd": 16, "cap": 16, "pct": 100.0,
                          "wave_size": 64})

    def test_rdnawave64_register_pressure(self):
        # VGPRS 100, wave64: align(100,8)=104, 768//104=7 -> 43.8%.
        self.assertEqual(vs.occupancy_amd({"vgprs": 100, "wave": 64})["pct"], 43.8)

    def test_xe_grf_occupancy(self):
        # Xe2 (Arc Pro B60): 128 GRF/thread fits small-GRF mode -> all 8
        # thread slots resident.
        text = ("CS SIMD32 shader: 1054 instrs, 12656 code size, 33 sends, "
                "1 loops, 46607 cycles, 6:6 spills:fills, "
                "1024 scratch memory size, 128 grf registers")
        (s,) = vs.parse_shaderstats(text)
        self.assertEqual(s["isa"], "intel")
        self.assertEqual(vs.occupancy_xe(s),
                         {"warps": 8, "cap": 8, "pct": 100.0})

    def test_xe_large_grf_mode_halves_threads(self):
        # 256 GRF/thread needs large-GRF mode -> 4 of 8 thread slots.
        self.assertEqual(vs.occupancy_xe({"grf": 256}),
                         {"warps": 4, "cap": 8, "pct": 50.0})

    def test_audit_reports_occupancy_summary(self):
        paths = self._files(a="CS SIMD32 shader: 1054 instrs, 12656 code size, "
                              "33 sends, 1 loops, 46607 cycles, 6:6 spills:fills, "
                              "1024 scratch memory size, 128 grf registers")
        r = vs.audit(paths)
        self.assertEqual(r["occupancy"]["total"], 1)
        self.assertEqual(r["occupancy"]["worst_pct"], 100.0)
        self.assertEqual(r["shaders"][0]["occupancy"]["pct"], 100.0)

    def test_audit_xe_spill_and_scratch_reach_findings(self):
        # _parse_xe_line nests stats under "fields"; audit() must still see
        # the spill and scratch counts (fields are hoisted to the row).
        paths = self._files(a="CS SIMD32 shader: 1054 instrs, 12656 code size, "
                              "33 sends, 1 loops, 46607 cycles, 6:6 spills:fills, "
                              "1024 scratch memory size, 128 grf registers")
        r = vs.audit(paths)
        kinds = {f["kind"] for f in r["findings"]}
        self.assertIn("shader-spill", kinds)
        self.assertIn("shader-scratch", kinds)
        spill = next(f for f in r["findings"] if f["kind"] == "shader-spill")
        self.assertEqual(spill["spilled"], 12)
        self.assertEqual(r["shaders"][0]["spilled_total"], 12)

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
        with patch("builtins.print", out.append), self.assertRaises(SystemExit) as ctx:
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
