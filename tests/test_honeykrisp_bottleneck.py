"""Honeykrisp / Vulkan shader & pipeline-stat + Trace-vs-Physical-Bound bottleneck report tests."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import (
    __main__ as cli,
    honeykrisp_bottleneck as hb,
    kernel_counters,
    pipeline_stats,
    vulkan_stats,
    xray,
    xray_schema,
)
from test_model_stats import QWEN_MD, make_gguf

FIXTURES = Path(__file__).parent / "fixtures" / "xray"

AGX3_CLEAN_SHADERDB = (
    "-- gemv_fast: CS shader: 440 instrs, 265 alu, 265 fscib, 84 ic, 3060 code size, "
    "91 gprs, 66 uniforms, 0 scratch, 1024 threads, 1 loops, 0:0 spills:fills, 34 preamble inst, "
    "448 native, 1 native ldimm, 0 carriers, 0 cf drains, 0 loop cf drains, 0 staging copies, "
    "2 loop immediates, 8 loop uniform copies, 0 texture operations\n"
)

AGX3_STRESSED_SHADERDB = (
    "-- qmm_nax_m5: CS shader: 1991 instrs, 1810 alu, 1810 fscib, 905 ic, 15216 code size, "
    "199 gprs, 96 uniforms, 0 scratch, 512 threads, 3 loops, 0:0 spills:fills, 88 preamble inst, "
    "1987 native, 41 native ldimm, 140 carriers, 5 cf drains, 3 loop cf drains, 18 staging copies, "
    "12 loop immediates, 9 loop uniform copies, 3 texture operations\n"
)

AGX3_SPILL_PSTATS = """ggml_vulkan: 0 = Apple M5 Max (G17C) (Honeykrisp) | uma: 1 | fp16: 1 | bf16: 1
ggml_vulkan: pipeline stats for mul_mat_q4_k_nax:
ggml_vulkan:   Instructions: 2400
ggml_vulkan:   ALU: 2100
ggml_vulkan:   FSCIB: 2100
ggml_vulkan:   IC: 920
ggml_vulkan:   Code size: 19200
ggml_vulkan:   GPRs: 224
ggml_vulkan:   Uniforms: 112
ggml_vulkan:   Scratch: 2048
ggml_vulkan:   Threads: 448
ggml_vulkan:   Loops: 2
ggml_vulkan:   Spills: 8
ggml_vulkan:   Fills: 10
ggml_vulkan:   Preamble instructions: 96
ggml_vulkan:   Native instructions: 2420
ggml_vulkan:   Native immediate loads: 22
ggml_vulkan:   Wait carriers: 180
ggml_vulkan:   Control-flow drains: 6
ggml_vulkan:   Loop control-flow drains: 2
ggml_vulkan:   Staging copies: 14
ggml_vulkan:   Loop immediates: 8
ggml_vulkan:   Loop uniform copies: 12
ggml_vulkan:   Texture operations: 0
"""

GGML_M5_LOG = """ggml_vulkan: 0 = Apple M5 Max (G17C) (Honeykrisp) | uma: 1 | fp16: 1 | bf16: 1
Vulkan Timings:
MUL_MAT_VEC q4_K m=4096 n=1 k=4096: 100 x 100.000 us = 10000.0 us
MUL_MAT f16 m=4096 n=512 k=4096: 20 x 2500.000 us = 50000.0 us (6871.9 GFLOPS/s)
RMS_NORM(4096,1,1,1): 100 x 8.000 us = 800.0 us
Total time: 60800.0 us.
"""


def _write(folder, name, text):
    p = Path(folder) / name
    p.write_text(text, encoding="utf-8")
    return p


def _gpu_profile_ndjson(device="Apple M5 Max (G17C)", *, decode_ns=1_000_000, prefill_ns=2_000_000,
                        wg_decode=16, wg_prefill=64, idle_gap_ns=0):
    """Build a compact valid MLX_OMARCHY_GPU_PROFILE NDJSON with controlled decode/prefill/grid rates."""
    # Decode QmmVec: 4096x4096 4-bit weights (8 MiB), scales (512 KiB), biases (512 KiB) -> 9 MiB total.
    # At 1,000,000 ns (1 ms) -> ~9.4 GB/s; at 20,000 ns (20 us) -> ~471 GB/s (near 560 GB/s M5 Max roof).
    w_bytes = 8 << 20
    s_bytes = 512 << 10
    in_bytes = 4096 * 2
    out_bytes = 4096 * 2
    pf_in = 512 * 4096 * 2
    pf_out = 512 * 4096 * 2
    rows = [
        {"k": "meta", "period_ns": 1.0, "valid_bits": 64, "host_t0": 0, "device": device, "wheel": "test"},
        {"k": "kn", "names": ["QmmVecQ4ResNormBF16", "QmmPrefillQ4Coopmat16NaxV2M128K32BF16"]},
        {"k": "d", "s": 0, "t0": 1000, "t1": 1000 + decode_ns, "e": 0, "n": 4096,
         "gx": wg_decode, "gy": 1, "gz": 1,
         "b": [[0, 0, in_bytes], [1, 0, w_bytes], [2, 0, s_bytes], [3, 0, s_bytes], [4, 0, out_bytes]]},
        {"k": "d", "s": 0, "t0": 1000 + decode_ns, "t1": 1000 + 2 * decode_ns, "e": 0, "n": 4096,
         "gx": wg_decode, "gy": 1, "gz": 1,
         "b": [[0, 0, in_bytes], [1, 0, w_bytes], [2, 0, s_bytes], [3, 0, s_bytes], [4, 0, out_bytes]]},
        {"k": "d", "s": 1, "t0": 1000 + 2 * decode_ns + idle_gap_ns,
         "t1": 1000 + 2 * decode_ns + idle_gap_ns + prefill_ns, "e": 1, "n": 512 * 4096,
         "gx": wg_prefill, "gy": 8, "gz": 1,
         "b": [[0, 0, pf_in], [1, 0, w_bytes], [2, 0, s_bytes], [3, 0, s_bytes], [4, 0, pf_out]]},
        {"k": "s", "s": 0, "dur": 500_000, "t": 1_000_000},
        {"k": "end", "t": 1000 + 2 * decode_ns + idle_gap_ns + prefill_ns,
         "dispatches": 3, "submissions": 2, "barriers": 3, "barriers_skipped": 0},
    ]
    return "\n".join(json.dumps(r) for r in rows) + "\n"


class HoneykrispAgx3PipelineStats(unittest.TestCase):
    def test_all_agx3_pipeline_stats_map_with_zero_unmapped(self):
        parsed = pipeline_stats.parse(AGX3_SPILL_PSTATS)
        self.assertEqual(parsed["unmapped"], [])
        self.assertEqual(parsed["flags"], [])
        row, = parsed["rows"]
        self.assertEqual(row["isa"], "agx")
        f = row["fields"]
        self.assertEqual(f["native"], 2420)
        self.assertEqual(f["native_ldimm"], 22)
        self.assertEqual(f["carriers"], 180)
        self.assertEqual(f["cf_drains"], 6)
        self.assertEqual(f["loop_cf_drains"], 2)
        self.assertEqual(f["staging_copies"], 14)
        self.assertEqual(f["loop_immediates"], 8)
        self.assertEqual(f["loop_uniform_copies"], 12)
        self.assertEqual(f["texture_operations"], 0)

    def test_agx3_stall_counters_trip_counter_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = _write(tmp, "before.log", AGX3_CLEAN_SHADERDB)
            worse = _write(tmp, "after.log", AGX3_CLEAN_SHADERDB.replace("0 loop cf drains", "4 loop cf drains"))
            diff = xray.diff(xray.load_report(before), xray.load_report(worse))
            rows = diff["kernel_counters"]["rows"]
            self.assertTrue(any(r["counter"] == "loop_cf_drains" and r["change"] == "worse" for r in rows), rows)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    cli.main(["xray", "--diff", str(before), str(worse), "--counter-gate", "0"])
            self.assertEqual(exc.exception.code, 3)

    def test_hk_anatomy_emits_kernels_for_counter_diff(self):
        rec = xray.parse(str(FIXTURES / "hk-anatomy.log"))
        self.assertTrue(rec.get("kernels"))
        by_ident = {k["ident"]: k["counters"] for k in rec["kernels"]}
        self.assertEqual(by_ident["91e0d755"]["spill_ops"], 12)
        self.assertEqual(by_ident["91e0d755"]["max_threads"], 640)
        self.assertEqual(by_ident["4af20c91"]["registers"], 48)
        self.assertLessEqual(set(by_ident["91e0d755"]), set(kernel_counters.COUNTERS))


class AgxOccupancyAndVulkanStats(unittest.TestCase):
    def test_occupancy_agx_driver_and_table_with_cliffs(self):
        full = vulkan_stats.occupancy_agx({"gprs": 91, "threads": 1024})
        self.assertEqual(full, {"threads": 1024, "cap": 1024, "pct": 100.0, "source": "driver"})

        drop = vulkan_stats.occupancy_agx({"gprs": 199, "threads": 512})
        self.assertEqual(drop["pct"], 50.0)
        self.assertEqual(drop["next_threads"], 576)
        self.assertEqual(drop["next_step_max_gprs"], 184)
        self.assertEqual(drop["regs_to_cut_next"], 15)
        self.assertEqual(drop["regs_to_cut_full"], 95)

        table_only = vulkan_stats.occupancy_agx({"gprs": 111})
        self.assertEqual(table_only["threads"], 896)
        self.assertEqual(table_only["source"], "register-table")
        self.assertEqual(table_only["regs_to_cut_next"], 7)

    def test_agx_91_gprs_full_occupancy_does_not_false_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(str(_write(tmp, "clean.log", AGX3_CLEAN_SHADERDB)))
        self.assertEqual(rec["meta"]["worst_occupancy_pct"], 100.0)
        self.assertEqual(rec["flags"], [])

    def test_agx_199_gprs_reports_exact_cliff_and_loop_drain(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(str(_write(tmp, "stressed.log", AGX3_STRESSED_SHADERDB)))
        self.assertEqual(rec["meta"]["worst_occupancy_pct"], 50.0)
        joined = "\n".join(rec["flags"])
        self.assertIn("512/1024 threads (50.0%)", joined)
        self.assertIn("cut 15 gprs to <= 184 for 576 threads", joined)
        self.assertIn("3 AGX3 loop control-flow drain(s)", joined)

    def test_vulkan_stats_parses_honeykrisp_shaderdb_and_pipeline_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = _write(tmp, "agx.log", AGX3_STRESSED_SHADERDB)
            p2 = _write(tmp, "pstats.log", AGX3_SPILL_PSTATS)
            report = vulkan_stats.audit([p1, p2])
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["shaders"]), 2)
        self.assertEqual(report["occupancy"]["worst_pct"], 43.8)
        kinds = {f["kind"] for f in report["findings"]}
        self.assertIn("shader-spill", kinds)
        self.assertIn("shader-scratch", kinds)
        self.assertIn("agx3-loop-cf-drain", kinds)
        txt = vulkan_stats.audit_text(report)
        self.assertIn("GPRs=199", txt)
        self.assertIn("LoopCFDrains=3", txt)


class TraceVsPhysicalBoundReport(unittest.TestCase):
    def test_dispatch_stall_cycles_do_not_rank_as_gpu_milliseconds(self):
        trace = {"schema": "vulkan-trace/1", "device": "Apple M5 Max (G17C)", "spans": [
            {"name": "qmm", "track": "gpu", "ts_ns": 0, "dur_ns": 250_000,
             "counters": {"dispatch_stall_cycles": 700, "subgroup_occupancy_pct": 50}}]}
        with tempfile.TemporaryDirectory() as tmp:
            report = hb.analyze([_write(tmp, "trace.json", json.dumps(trace))])
        self.assertEqual([(k["kernel"], k["gpu_ms"]) for k in report["top_kernels"]], [("qmm", 0.25)])

    def test_m5_max_auto_detection_and_bottleneck_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            prof = _write(tmp, "m5.ndjson", _gpu_profile_ndjson(
                device="Apple M5 Max (G17C)", decode_ns=1_000_000, prefill_ns=20_000_000,
                wg_decode=16, wg_prefill=64, idle_gap_ns=50_000_000))
            sd = _write(tmp, "agx3.log", AGX3_STRESSED_SHADERDB)
            report = hb.analyze([prof, sd])

        self.assertEqual(report["schema"], hb.SCHEMA)
        self.assertFalse(report["ok"])
        pb = report["physical_bounds"]
        self.assertEqual(pb["name"], "Apple M5 Max")
        self.assertEqual(pb["peak_tflops"], 65.0)
        self.assertEqual(pb["peak_bw_gbs"], 560.0)
        self.assertEqual(pb["gpu_cores"], 40)

        axes = report["axes"]
        self.assertEqual(axes["dram_bandwidth"]["status"], "bandwidth-starved")
        self.assertLess(axes["dram_bandwidth"]["saturation_pct"], 5.0)
        self.assertEqual(axes["compute_throughput"]["status"], "compute-starved")
        self.assertEqual(axes["compute_throughput"]["coopmat_time_share_pct"], 100.0)
        self.assertEqual(axes["gpu_activity"]["status"], "host-or-gap-bound")
        self.assertEqual(axes["shader_compiler"]["status"], "agx3-stall-bound")
        self.assertEqual(axes["shader_compiler"]["occupancy_cliffs"][0]["regs_to_cut_next"], 15)

        kinds = {b["kind"] for b in report["bottlenecks"]}
        self.assertTrue({"agx3-loop-cf-drain", "agx3-wait-carriers", "sub-roof-bandwidth",
                         "sub-roof-compute", "host-or-gap-bound"} <= kinds, kinds)
        text = hb.describe(report)
        self.assertIn("Apple M5 Max", text)
        self.assertIn("cut 15 gprs for 576 threads", text)

    def test_dram_roof_saturated_and_clean_shader_passes_with_zero_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 9 MiB in 18,000 ns -> ~500 GB/s (~89% of 560 GB/s M5 Max roof),
            # 17.18 GFLOP prefill in 300,000 ns -> ~57 TFLOP/s (~88% of 65 TFLOP/s roof),
            # 64 workgroups >= 40 cores, 0 idle gap, 0 spills, 100% occupancy.
            prof = _write(tmp, "fast.ndjson", _gpu_profile_ndjson(
                device="Apple M5 Max (G17C)", decode_ns=18_000, prefill_ns=300_000,
                wg_decode=64, wg_prefill=64, idle_gap_ns=0))
            sd = _write(tmp, "clean.log", AGX3_CLEAN_SHADERDB)
            report = hb.analyze([prof, sd])
        self.assertTrue(report["ok"], report["findings"])
        self.assertEqual(report["axes"]["dram_bandwidth"]["status"], "bandwidth-bound")
        self.assertEqual(report["axes"]["compute_throughput"]["status"], "compute-bound")
        self.assertEqual(report["axes"]["gpu_activity"]["status"], "gpu-saturated")
        self.assertEqual(report["axes"]["grid_parallelism"]["status"], "well-filled")
        self.assertEqual(report["axes"]["shader_compiler"]["status"], "clean")

    def test_ggml_perf_logger_and_pipeline_stats_in_one_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = _write(tmp, "ggml.log", GGML_M5_LOG + "\n" + AGX3_SPILL_PSTATS)
            report = hb.analyze([log])
        self.assertFalse(report["ok"])
        self.assertEqual(report["physical_bounds"]["name"], "Apple M5 Max")
        self.assertEqual(report["primary_bottleneck"]["kind"], "shader-spill")
        self.assertEqual(report["axes"]["dram_bandwidth"]["status"], "bandwidth-starved")
        self.assertEqual(report["axes"]["compute_throughput"]["status"], "compute-starved")
        self.assertEqual(report["axes"]["shader_compiler"]["spilling_shaders"], 1)

    def test_no_roof_is_never_fabricated_and_cross_device_caveat_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            prof = _write(tmp, "m2.ndjson", _gpu_profile_ndjson(device="Apple M2 Max (G14C B1)"))
            no_roof = hb.analyze([prof])
            self.assertIsNone(no_roof["physical_bounds"])
            self.assertEqual(no_roof["axes"]["dram_bandwidth"]["status"], "measured-no-roof")
            self.assertEqual(no_roof["axes"]["grid_parallelism"]["status"], "not-captured")

            projected = hb.analyze([prof], gpu="m5-max")
            self.assertTrue(any("cross-device roof projection" in c for c in projected["caveats"]),
                            projected["caveats"])

    def test_mixed_devices_are_rejected_with_and_without_explicit_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            m5 = _write(tmp, "m5.ndjson", _gpu_profile_ndjson(device="Apple M5 Max (G17C)", decode_ns=20_000))
            m2 = _write(tmp, "m2.ndjson", _gpu_profile_ndjson(device="Apple M2 Max (G14C B1)", decode_ns=1_000_000))
            # Single-device M5 Max works cleanly
            solo = hb.analyze([m5])
            self.assertEqual(solo["axes"]["dram_bandwidth"]["status"], "bandwidth-bound")
            # Mixed M5 + M2 must be rejected rather than silently averaged under one roof
            with self.assertRaisesRegex(ValueError, "mixed GPU devices"):
                hb.analyze([m5, m2])
            with self.assertRaisesRegex(ValueError, "mixed GPU devices"):
                hb.analyze([m5, m2], gpu="m5-max")

    def test_same_device_aliases_still_pair_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            m5 = _write(tmp, "m5.ndjson", _gpu_profile_ndjson(device="Apple M5 Max (G17C)"))
            report = hb.analyze([m5, FIXTURES / "hk-anatomy.log"])
        self.assertEqual(report["physical_bounds"]["name"], "Apple M5 Max")
        self.assertEqual(len(report["sources"]), 2)

    def test_hk_anatomy_ts_all_caveat_and_model_roofline(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "tiny.gguf"
            gguf.write_bytes(make_gguf(QWEN_MD, [("tok_embd.weight", (32, 64), 0)]))
            report = hb.analyze([FIXTURES / "hk-anatomy.log"], gpu="m5-max", model=gguf, context=2048)
        self.assertTrue(any("ts=all" in c for c in report["caveats"]))
        self.assertIsNotNone(report["model_roofline"])
        self.assertEqual(report["model_roofline"]["context"], 2048)
        self.assertIn("Model roof", hb.describe(report))

    def test_emitted_receipt_roundtrips_through_xray_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            prof = _write(tmp, "m5.ndjson", _gpu_profile_ndjson(device="Apple M5 Max (G17C)"))
            sd = _write(tmp, "agx3.log", AGX3_STRESSED_SHADERDB)
            out = Path(tmp) / "bottleneck.json"
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exc:
                cli.main(["vk-bottleneck", str(prof), str(sd), "--emit", str(out), "--json"])
            self.assertEqual(exc.exception.code, 1)
            self.assertTrue(out.is_file())
            xray_report = xray.ingest([out])
            self.assertEqual(xray_report["tools"], ["coreglass:vk-bottleneck"])
            findings = xray_schema.report_findings(xray_report)
            self.assertEqual(findings, [], xray_schema.text(findings))
            self.assertTrue(any(h["label"] == "DRAM bandwidth vs physical roof" for h in xray_report["headroom"]))
            self.assertTrue(any(h["label"] == "compute throughput vs physical roof" for h in xray_report["headroom"]))

    def test_drainers_and_carriers_outside_top_n_do_not_crash_or_undercount(self):
        # 3 spilling shaders fill top=2, while 2 non-spilling shaders carry loop CF drains + high wait carriers.
        lines = [
            "-- spill_a: CS shader: 500 instrs, 400 alu, 100 fscib, 10 ic, 2048 code size, 200 gprs, 40 uniforms, 128 scratch, 512 threads, 1 loops, 4:4 spills:fills, 10 preamble inst",
            "-- spill_b: CS shader: 500 instrs, 400 alu, 100 fscib, 10 ic, 2048 code size, 200 gprs, 40 uniforms, 128 scratch, 512 threads, 1 loops, 3:3 spills:fills, 10 preamble inst",
            "-- spill_c: CS shader: 500 instrs, 400 alu, 100 fscib, 10 ic, 2048 code size, 200 gprs, 40 uniforms, 128 scratch, 512 threads, 1 loops, 2:2 spills:fills, 10 preamble inst",
            "-- drain_a: CS shader: 200 instrs, 180 alu, 100 fscib, 10 ic, 1024 code size, 104 gprs, 20 uniforms, 0 scratch, 1024 threads, 1 loops, 0:0 spills:fills, 5 preamble inst, 200 native, 0 native ldimm, 25 carriers, 5 cf drains, 3 loop cf drains, 0 staging copies, 0 loop immediates, 0 loop uniform copies, 0 texture operations",
            "-- drain_b: CS shader: 200 instrs, 180 alu, 100 fscib, 10 ic, 1024 code size, 104 gprs, 20 uniforms, 0 scratch, 1024 threads, 1 loops, 0:0 spills:fills, 5 preamble inst, 200 native, 0 native ldimm, 30 carriers, 4 cf drains, 2 loop cf drains, 0 staging copies, 0 loop immediates, 0 loop uniform copies, 0 texture operations",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sd = _write(tmp, "many.log", "\n".join(lines) + "\n")
            report = hb.analyze([sd], top=2)
        f_by_kind = {f["kind"]: f for f in report["findings"]}
        self.assertIn("shader-spill", f_by_kind)
        self.assertIn("3 of 5 shader(s)", f_by_kind["shader-spill"]["detail"])
        self.assertIn("agx3-loop-cf-drain", f_by_kind)
        self.assertIn("5 AGX3 loop control-flow drain(s) across 2 shader(s)", f_by_kind["agx3-loop-cf-drain"]["detail"])
        self.assertIn("agx3-wait-carriers", f_by_kind)
        self.assertIn("drain_b", f_by_kind["agx3-wait-carriers"]["detail"])

    def test_scratch_only_shader_is_separate_from_register_spills(self):
        scratch_log = (
            "-- priv_arr: CS shader: 300 instrs, 250 alu, 120 fscib, 20 ic, 1600 code size, "
            "80 gprs, 24 uniforms, 512 scratch, 1024 threads, 1 loops, 0:0 spills:fills, 8 preamble inst\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            sd = _write(tmp, "scratch.log", scratch_log)
            report = hb.analyze([sd])
        sh = report["axes"]["shader_compiler"]
        self.assertEqual(sh["status"], "scratch-bound")
        self.assertEqual(sh["spilling_shaders"], 0)
        self.assertEqual(sh["scratch_only_shaders"], 1)
        self.assertEqual(report["primary_bottleneck"]["kind"], "shader-scratch")
        self.assertNotIn("shader-spill", {f["kind"] for f in report["findings"]})
        self.assertIn("1 scratch-only", hb.describe(report))

    def test_amd_shader_uses_amd_not_agx_levers(self):
        amd_pstats = """\
ggml_vulkan: 0 = AMD Radeon RX 9070 XT (RADV GFX1201)
ggml_vulkan: pipeline stats for mul_mat_q4_k:
ggml_vulkan:   SGPRs: 96
ggml_vulkan:   VGPRs: 192
ggml_vulkan:   Spilled SGPRs: 0
ggml_vulkan:   Spilled VGPRs: 8
ggml_vulkan:   Scratch size: 256
ggml_vulkan:   LDS size: 32768
ggml_vulkan:   Code size: 4096
ggml_vulkan:   Subgroups per SIMD: 4
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "amd.log", amd_pstats)
            report = hb.analyze([p])
        by_kind = {b["kind"]: b for b in report["bottlenecks"]}
        self.assertIn("shader-spill", by_kind)
        self.assertIn("VGPR/SGPR", by_kind["shader-spill"]["lever"])
        self.assertNotIn("16-bit GPRs", by_kind["shader-spill"]["lever"])
        self.assertIn("shader-occupancy", by_kind)
        self.assertIn("VGPR/SGPR", by_kind["shader-occupancy"]["lever"])
        self.assertNotIn("104/112", by_kind["shader-occupancy"]["lever"])


if __name__ == "__main__":
    unittest.main()
