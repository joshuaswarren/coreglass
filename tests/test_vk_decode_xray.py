"""Lightweight unittest suite for coreglass.vk_decode_xray: automated
omarchy-mlx vs SandRunes / TensorFold Vulkan decode bottleneck breakdown
and Trace-vs-Physical-Bound reporting (zero-compile, stdlib-only)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import vk_decode_xray, xray, xray_schema
from test_model_stats import make_gguf


FIXTURE = Path(__file__).parent / "fixtures" / "receipts" / "vk-decode-xray.json"


def _mlx_profile_ndjson(*, device="Apple M2 Max (G14C)", wall_ms=400.0, gpu_dispatch_us=100.0,
                        n_gemv=120, n_attn=24, n_norm=48, n_copy=24, dt1_mode=False,
                        dropped=0, untimed=0, host_join_ms=80.0):
    """Build a realistic MLX_OMARCHY_GPU_PROFILE NDJSON stream."""
    names = [
        "QmmVecQ4ResNormVec4BF16",
        "SdpaDecodeGqaBF16",
        "RmsNormVec4BF16",
        "CopyContiguousBF16",
        "MysteryCustomKernelX",
    ]
    rows = [
        {"k": "meta", "device": device, "period_ns": 1000.0, "valid_bits": 64, "host_t0": 1_000_000},
        {"k": "kn", "names": names},
        {"k": "cal", "floor_ns": 8500},
    ]
    t = 10_000  # in ticks (= us at period_ns=1000)
    sub_id = 0
    # Spread dispatches across 4 submissions with small inter-sub gaps
    schedule = ([0] * n_gemv) + ([1] * n_attn) + ([2] * n_norm) + ([3] * n_copy)
    per_sub = max(1, len(schedule) // 4)
    for idx, ki in enumerate(schedule):
        if idx % per_sub == 0:
            sub_id += 1
            rows.append({"k": "s", "s": sub_id, "d": 250_000})
            t += 150  # 150 us inter-submission gap
        dur = int(gpu_dispatch_us * (2.0 if ki == 0 else 1.0))
        rec = {"k": "d", "s": sub_id, "ki": ki, "h": 4_000, "g": [64, 1, 1], "n": 4096}
        if ki == 0:
            # 1-row QmmVec Q4 buffer signature: x(8KiB), w(8MiB), scales(1MiB), biases(1MiB), out(8KiB)
            rec["b"] = [[0, 0, 8192], [1, 0, 8 * 1024 * 1024], [2, 0, 1024 * 1024],
                        [3, 0, 1024 * 1024], [4, 0, 8192]]
        if idx < untimed:
            pass
        elif dt1_mode:
            t += dur
            rec["t0"] = t
            rec["t1"] = t
        else:
            rec["t0"] = t
            rec["t1"] = t + dur
            t += dur
        rows.append(rec)
    rows.append({"k": "j", "d": int(host_join_ms * 1e6)})
    rows.append({
        "k": "end",
        "t": 1_000_000 + int(wall_ms * 1e6),
        "dispatches": len(schedule),
        "submissions": sub_id,
        "barriers": len(schedule) - 4,
        "barriers_skipped": 12,
        "dropped": dropped,
    })
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def _sandrune_prof_log(*, device="Apple M1 Pro (G13S C0)", tg_tps=15.53, tokens=64,
                       q1_us=2_200_000.0, attn_us=420_000.0, norm_us=260_000.0,
                       rope_us=120_000.0, cpy_us=100_000.0, spills=0, lost_us=0.0):
    """Build a combined SANDRUNE_PROF=1 log (llama-bench + GGML_VK_PERF_LOGGER + pipeline stats)."""
    total_us = q1_us + attn_us + norm_us + rope_us + cpy_us + lost_us
    lines = [
        f"ggml_vulkan: 0 = {device} (Honeykrisp) | uma: 1 | fp16: 1 | warp size: 32",
        "ggml_vulkan: pipeline stats for mul_mat_vec_q1_0_pc:",
        "ggml_vulkan:   Instructions: 412",
        "ggml_vulkan:   ALU: 300",
        "ggml_vulkan:   GPRs: 72",
        "ggml_vulkan:   Uniforms: 24",
        "ggml_vulkan:   Scratch: 0",
        "ggml_vulkan:   Threads: 1024",
        "ggml_vulkan:   Loops: 2",
        f"ggml_vulkan:   Spills: {spills}",
        f"ggml_vulkan:   Fills: {spills}",
        f"--- SANDRUNE ON (wall=4.20s | peak_sys=24.1W peak_hp=18.2W | file=3.53 GiB | tg_bw~58.9 GB/s (35% roofline)) ---",
        "| model | size | params | backend | ngl | fa | test | t/s |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- | ---: |",
        f"| bonsai 27B Q1_0 | 3.53 GiB | 27.00 B | Vulkan | 99 | 1 | tg{tokens} | {tg_tps:.2f} ± 0.03 |",
        "Vulkan Timings:",
        f"MUL_MAT_VEC q1_0 m=4096 n=1 k=14336: 12800 x {q1_us / 12800:.2f} us = {q1_us:.2f} us (920.0 GFLOPS/s)",
        f"FLASH_ATTN_EXT f16(128,512,32): 2560 x {attn_us / 2560:.2f} us = {attn_us:.2f} us",
        f"ADD_RMS_NORM f32(4096): 5120 x {norm_us / 5120:.2f} us = {norm_us:.2f} us",
        f"ROPE f32(128,32): 2560 x {rope_us / 2560:.2f} us = {rope_us:.2f} us",
        f"CPY f32->f16(4096): 2560 x {cpy_us / 2560:.2f} us = {cpy_us:.2f} us",
        f"Total time: {total_us:.2f} us.",
    ]
    return "\n".join(lines) + "\n"


def _tensorfold_log(*, device="Apple M1 Pro (G13S C0)", tokens=64, tps=16.8):
    dt = tokens / tps
    return (
        f"Vulkan Device [0]: {device}\n"
        f"[3b] QK4 Packed GEMV     (4096x14336): 0.210 ms | 140.2 GB/s raw (560.8 GB/s FP16-eq) | max_err=1.2e-05 [PASS]\n"
        f"[8f] GQA Decode Wave32   (32h/8kv,hd=128,T=512): 0.045 ms | 112.0 GB/s KV (28.0 GB/s head) | max_err=2.1e-05 [PASS]\n"
        f"[vulkan_tf | TensorFold] {tokens} tokens in {dt:.2f}s ({tps:.1f} tok/s) on {device}\n"
    )


def _tensorfold_trace_json(*, device="Apple M1 Pro (G13S C0)", tokens=10,
                           gemv_us_tok=18_000, attn_us_tok=3_000, norm_us_tok=2_000,
                           host_gap_us_tok=4_000):
    spans = []
    t = 0
    for _ in range(tokens):
        spans.append({"track": "gpu", "name": "tf_exl3_matmul_hoisted", "ts_ns": t, "dur_ns": gemv_us_tok * 1000})
        t += gemv_us_tok * 1000
        spans.append({"track": "gpu", "name": "tf_paged_attn_chunk_segs_64", "ts_ns": t, "dur_ns": attn_us_tok * 1000})
        t += attn_us_tok * 1000
        spans.append({"track": "gpu", "name": "tf_rms_norm_tail", "ts_ns": t, "dur_ns": norm_us_tok * 1000})
        t += norm_us_tok * 1000
        spans.append({"track": "host", "name": "vkQueueSubmit", "ts_ns": t, "dur_ns": host_gap_us_tok * 1000})
        t += host_gap_us_tok * 1000
    return {
        "schema": "vulkan-trace/1",
        "engine": "tensorfold",
        "device": device,
        "tokens": tokens,
        "dropped_spans": 0,
        "window_start_ns": 0,
        "window_end_ns": t,
        "spans": spans,
    }


class StageClassificationTest(unittest.TestCase):
    def test_canonical_stage_mapping_across_all_three_engines(self):
        cases = {
            "QmmVecQ4ResNormVec4BF16": "weight_gemv",
            "MUL_MAT_VEC q1_0 m=4096 n=1 k=14336": "weight_gemv",
            "QK4 Packed GEMV": "weight_gemv",
            "SdpaDecodeGqaBF16": "attention_sdpa",
            "FLASH_ATTN_EXT f16": "attention_sdpa",
            "GQA Decode Wave32": "attention_sdpa",
            "tf_paged_attn_chunk_segs_64": "attention_sdpa",
            "GatedDeltaDecodeConvNormBF16": "recurrent_state",
            "SSM_SCAN f32": "recurrent_state",
            "ADD_RMS_NORM f32": "norm_activation",
            "RmsNormVec4BF16": "norm_activation",
            "ROPE f32": "kv_cache_rope",
            "SET_ROWS f16": "kv_cache_rope",
            "MUL_MAT_ID q4_K m=2048 n=8 k=4096": "moe_routing",
            "tf_dsv41_route_gate_plan": "moe_routing",
            "ArgMaxF32": "sampling_head",
            "CPY f32->f16": "copy_layout",
            "quantize_q1_0_planes": "copy_layout",
            "TotallyUnknownShaderXYZ": "other",
        }
        for name, expected in cases.items():
            with self.subTest(kernel=name):
                self.assertEqual(vk_decode_xray.classify_stage(name), expected)


class EngineParsersTest(unittest.TestCase):
    def test_omarchy_mlx_gpu_profile_normal_and_dt1_mode(self):
        text = _mlx_profile_ndjson(wall_ms=100.0, gpu_dispatch_us=100.0, n_gemv=100, n_attn=20, n_norm=20, n_copy=10)
        arm = vk_decode_xray.parse_arm_text(text, src="mlx.ndjson", tokens=2, gpu_cores=38)
        self.assertEqual(arm["engine"], "omarchy-mlx")
        self.assertEqual(arm["format"], "mlx-gpu-profile")
        self.assertEqual(arm["tokens"], 2)
        self.assertAlmostEqual(arm["wall_ms_per_tok"], 50.0, places=2)
        self.assertAlmostEqual(arm["decode_tok_s"], 20.0, places=2)
        self.assertGreater(arm["gpu_active_ms_per_tok"], 10.0)
        self.assertGreater(arm["measured_bw_gbs"], 0.0)
        self.assertIn("weight_gemv", arm["stages"])
        self.assertIn("attention_sdpa", arm["stages"])
        self.assertEqual(arm["small_grid_gpu_share_pct"], 0.0)

        # Honeykrisp single-timestamp dt1 mode (t0 == t1)
        dt1_text = _mlx_profile_ndjson(dt1_mode=True, wall_ms=80.0, n_gemv=20, n_attn=4, n_norm=4, n_copy=4)
        dt1_arm = vk_decode_xray.parse_arm_text(dt1_text, src="hk.ndjson", tokens=2)
        self.assertGreater(dt1_arm["gpu_active_ms_per_tok"], 0.0)

    def test_omarchy_mlx_census_and_decode_steady(self):
        census = {
            "device": "Apple M2 Max",
            "model": "Qwen3-8B-Q4",
            "steady": {"wall_ms_per_tok": 25.0, "gpu_ms_per_tok": 20.0, "dispatches_per_tok": 300, "submissions_per_tok": 5},
            "top_kernels_by_gpu_ms": [
                {"kernel": "QmmVecQ4", "gpu_ms_per_tok": 14.0, "calls": 180},
                {"kernel": "SdpaDecode", "gpu_ms_per_tok": 3.5, "calls": 40},
                {"kernel": "RmsNorm", "gpu_ms_per_tok": 2.5, "calls": 80},
            ],
        }
        arm = vk_decode_xray.parse_arm_text(json.dumps(census), src="analysis.json")
        self.assertEqual(arm["engine"], "omarchy-mlx")
        self.assertEqual(arm["format"], "omarchy-census")
        self.assertAlmostEqual(arm["decode_tok_s"], 40.0, places=2)
        self.assertAlmostEqual(arm["gpu_busy_pct"], 80.0, places=1)
        self.assertAlmostEqual(arm["host_overhead_ms_per_tok"], 5.0, places=3)

        steady_log = (
            "prompt | arm | median ms/token | toks/s | match\n"
            "short | A | 22.5 | 44.44 | True\n"
            "trace arm A: 260 dispatches, 4 submissions per decode token\n"
        )
        ab_arm = vk_decode_xray.parse_arm_text(steady_log, src="decode_steady.log")
        self.assertEqual(ab_arm["engine"], "omarchy-mlx")
        self.assertAlmostEqual(ab_arm["wall_ms_per_tok"], 22.5, places=2)
        self.assertAlmostEqual(ab_arm["dispatches_per_tok"], 260.0, places=1)

    def test_llama_bench_variable_columns_and_short_rows(self):
        prefix = "| bonsai 27B | 3.53 GiB | 27.00 B | Vulkan |" + " |" * 1000
        log = "\n".join([prefix + " malformed |", prefix + " pp512 | 100.0 |",
                         prefix + " tg64 | 12.0 ± 0.1 |", "| tg64 | 14.0 |"])
        arm = vk_decode_xray.parse_arm_text(log)
        self.assertEqual(arm["workload"]["model"], "bonsai 27B")
        self.assertEqual(arm["tokens"], 64)
        self.assertEqual(arm["decode_tok_s"], 13.0)

    def test_sandrunes_combined_prof_and_llama_bench_json(self):
        log = _sandrune_prof_log(tg_tps=15.53, tokens=64, spills=0)
        arm = vk_decode_xray.parse_arm_text(log, src="sandrune-prof.log")
        self.assertEqual(arm["engine"], "sandrunes")
        self.assertEqual(arm["format"], "sandrune-prof")
        self.assertAlmostEqual(arm["decode_tok_s"], 15.53, places=2)
        self.assertEqual(arm["tokens"], 64)
        self.assertIsNotNone(arm["gpu_active_ms_per_tok"])
        self.assertIsNotNone(arm["measured_bw_gbs"])
        self.assertEqual(arm["measured_bw_basis"], "ggml-vk-matvec-exact-bytes")
        self.assertIn("weight_gemv", arm["stages"])
        self.assertIn("attention_sdpa", arm["stages"])
        self.assertEqual(arm["compiler_stats"]["spilling_pipelines"], 0)
        self.assertEqual(arm["compiler_stats"]["max_gprs"], 72)

        lb_json = json.dumps([{
            "model_type": "bonsai-27b-q1_0",
            "model_size": 3_790_000_000,
            "gpu_info": "Apple M1 Pro (G13S C0)",
            "n_prompt": 0,
            "n_gen": 64,
            "avg_ts": 15.53,
        }])
        j_arm = vk_decode_xray.parse_arm_text(lb_json, src="llama-bench.json")
        self.assertEqual(j_arm["engine"], "sandrunes")
        self.assertEqual(j_arm["format"], "llama-bench-json")
        self.assertAlmostEqual(j_arm["decode_tok_s"], 15.53, places=2)

    def test_tensorfold_cli_microbench_usage_json_and_vulkan_trace(self):
        arm = vk_decode_xray.parse_arm_text(_tensorfold_log(), src="tf.log")
        self.assertEqual(arm["engine"], "tensorfold")
        self.assertAlmostEqual(arm["decode_tok_s"], 16.8, places=2)
        self.assertEqual(arm["tokens"], 64)
        self.assertAlmostEqual(arm["measured_bw_gbs"], 140.2, places=1)
        self.assertIn("weight_gemv", arm["stages"])
        self.assertIn("attention_sdpa", arm["stages"])

        day0 = "Day0 Prefill: 512 tok (180.50 ms) | Decode: 64 tok (21.4 tok/s)\n"
        d0_arm = vk_decode_xray.parse_arm_text(day0, src="day0.log")
        self.assertEqual(d0_arm["engine"], "tensorfold")
        self.assertAlmostEqual(d0_arm["decode_tok_s"], 21.4, places=2)

        usage = json.dumps({
            "device": "AMD Radeon RX 9070",
            "model": "Qwen4-35B",
            "usage": {"total_generated": 128, "decode_ms": 2560.0, "tok_per_sec": 50.0},
        })
        u_arm = vk_decode_xray.parse_arm_text(usage, src="usage.json")
        self.assertEqual(u_arm["engine"], "tensorfold")
        self.assertAlmostEqual(u_arm["decode_tok_s"], 50.0, places=2)

        trace_arm = vk_decode_xray.parse_arm_text(json.dumps(_tensorfold_trace_json()), src="tf-trace.json")
        self.assertEqual(trace_arm["engine"], "tensorfold")
        self.assertEqual(trace_arm["format"], "vulkan-trace")
        self.assertAlmostEqual(trace_arm["wall_ms_per_tok"], 27.0, places=2)
        self.assertAlmostEqual(trace_arm["gpu_active_ms_per_tok"], 23.0, places=2)
        self.assertAlmostEqual(trace_arm["host_overhead_ms_per_tok"], 4.0, places=2)


class ComparisonAndPhysicalBoundsTest(unittest.TestCase):
    def test_three_way_comparison_omarchy_mlx_vs_sandrunes_and_tensorfold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mlx_p = root / "mlx.ndjson"
            sr_p = root / "sandrune.log"
            tf_p = root / "tf-trace.json"

            # omarchy-mlx: 10 tokens in 800 ms (80 ms/tok, heavy host bubble!)
            mlx_p.write_text(_mlx_profile_ndjson(
                device="Apple M1 Pro (G13S C0)", wall_ms=800.0, gpu_dispatch_us=120.0,
                n_gemv=120, n_attn=24, n_norm=48, n_copy=24, host_join_ms=300.0,
            ), encoding="utf-8")
            # SandRunes: 15.53 tok/s (64.4 ms/tok), ~48.4 ms/tok GPU active
            sr_p.write_text(_sandrune_prof_log(tg_tps=15.53, tokens=64), encoding="utf-8")
            # TensorFold: 37.0 tok/s (27.0 ms/tok), 23.0 ms/tok GPU active
            tf_p.write_text(json.dumps(_tensorfold_trace_json(tokens=10)), encoding="utf-8")

            report = vk_decode_xray.inspect_inputs(
                baseline=f"omarchy-mlx={mlx_p}",
                references=[f"sandrunes={sr_p}", f"tensorfold={tf_p}"],
                gpu="m1-pro",
                tau_us=12.0,
                active_bytes_gb=3.79,
                tokens=10,
            )

        self.assertEqual(report["schema"], vk_decode_xray.REPORT_SCHEMA)
        self.assertEqual(report["summary"]["arms"], 3)
        self.assertEqual(len(report["comparisons"]), 2)
        self.assertEqual(report["hardware"]["bw_gbs"], 168.6)
        # DRAM floor = 3.79 GB / 168.6 GB/s = 22.479 ms/tok
        mlx_pb = report["arms"][0]["physical_bounds"]
        self.assertAlmostEqual(mlx_pb["dram_floor_ms"], 3.79 / 168.6 * 1e3, places=2)
        self.assertEqual(mlx_pb["dominant_physical_limit"], "memory")
        self.assertGreater(mlx_pb["trace_over_physical_floor"], 3.0)

        # omarchy-mlx has severe host bubble (< 70% GPU busy)
        codes = {(f["engine"], f["code"]) for f in report["findings"]}
        self.assertIn(("omarchy-mlx", "host-bubble-dominated"), codes)
        # Both comparisons attribute primary gap cleanly
        cmp_tf = next(c for c in report["comparisons"] if c["reference_engine"] == "tensorfold")
        self.assertGreater(cmp_tf["wall_delta_ms_per_tok"], 40.0)
        self.assertEqual(cmp_tf["primary_gap_driver"], "host-or-sync-bubble")
        self.assertTrue(report["levers"])

        md = vk_decode_xray.render_markdown(report)
        self.assertIn("Trace vs Physical Bound", md)
        self.assertIn("omarchy-mlx", md)
        self.assertIn("sandrunes", md)
        self.assertIn("tensorfold", md)

    def test_physics_anomalies_below_bound_spill_and_timing_loss(self):
        # 1. Planted impossible trace faster than DRAM physical floor -> below-physical-bound error
        doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
        doc["workload"]["active_bytes_gb"] = 12.0  # 12 GB / 168.6 GB/s = 71.17 ms floor vs ~30 ms trace!
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "impossible.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            rep = vk_decode_xray.inspect_manifest(p)
        self.assertFalse(rep["ok"])
        self.assertIn("below-physical-bound", {f["code"] for f in rep["findings"]})
        self.assertGreater(rep["summary"]["errors"], 0)

        # 2. Spilling SandRunes pipeline + lost timing gap
        bad_sr = _sandrune_prof_log(spills=6, lost_us=45_000.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "spill.log"
            p.write_text(bad_sr, encoding="utf-8")
            rep2 = vk_decode_xray.inspect_inputs([p], gpu="m1-pro", active_bytes_gb=3.53)
        codes2 = {f["code"] for f in rep2["findings"]}
        self.assertIn("shader-spill", codes2)
        self.assertIn("timing-integrity-gap", codes2)
        self.assertFalse(rep2["ok"])

        # 3. Launch-tax dominated + non-GEMV tax
        launch_doc = {
            "schema": vk_decode_xray.SCHEMA,
            "hardware": {"gpu": "m5-max", "tau_us": 25.0},
            "workload": {"model": "Small-1B", "quantization": "Q4", "context": 512, "tokens": 64, "active_bytes_gb": 0.5},
            "arms": [{
                "engine": "omarchy-mlx",
                "device": "Apple M5 Max",
                "metrics": {
                    "wall_ms_per_tok": 12.0,
                    "gpu_active_ms_per_tok": 10.5,
                    "dispatches_per_tok": 400,  # 400 * 25 us = 10.0 ms launch floor > 0.89 ms DRAM floor!
                    "stages_ms_per_tok": {"weight_gemv": 3.0, "norm_activation": 4.5, "copy_layout": 3.0},
                },
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "launch.json"
            p.write_text(json.dumps(launch_doc), encoding="utf-8")
            rep3 = vk_decode_xray.inspect_manifest(p)
        codes3 = {f["code"] for f in rep3["findings"]}
        self.assertIn("launch-tax-dominated", codes3)
        self.assertIn("non-gemv-tax", codes3)
        self.assertEqual(rep3["arms"][0]["physical_bounds"]["dominant_physical_limit"], "launch")

    def test_zero_gpu_gguf_model_header_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf_path = root / "tiny.gguf"
            gguf_path.write_bytes(make_gguf(
                {
                    "general.architecture": (8, "llama"),
                    "general.name": (8, "TinyTest"),
                    "llama.block_count": (4, 2),
                    "llama.embedding_length": (4, 256),
                    "llama.attention.head_count": (4, 4),
                    "llama.attention.head_count_kv": (4, 4),
                },
                [("blk.0.attn_q.weight", (256, 256), 1), ("output.weight", (256, 256), 1)],
            ))
            tf_path = root / "tf.log"
            tf_path.write_text(_tensorfold_log(tps=200.0), encoding="utf-8")
            rep = vk_decode_xray.inspect_inputs([f"tensorfold={tf_path}"], gpu="m1-pro", model_path=gguf_path, context=1024)
        self.assertIsNotNone(rep["model_traffic"]["active_bytes"])
        self.assertIsNotNone(rep["model_traffic"]["decode_flops"])
        self.assertTrue(rep["model_traffic"]["bytes_source"].startswith("model-header:tiny.gguf@ctx1024"))
        self.assertIsNotNone(rep["arms"][0]["physical_bounds"]["dram_floor_ms"])

    def test_anti_fabrication_and_bad_inputs(self):
        # Missing roof & missing token count -> never fabricate floors or per-token rates
        text = _mlx_profile_ndjson(device="Unknown Custom GPU", wall_ms=50.0, n_gemv=10, n_attn=2, n_norm=2, n_copy=2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "unknown.ndjson"
            p.write_text(text, encoding="utf-8")
            rep = vk_decode_xray.inspect_inputs([p])
        self.assertIsNone(rep["hardware"]["bw_gbs"])
        self.assertIsNone(rep["arms"][0]["wall_ms_per_tok"])
        self.assertIsNone(rep["arms"][0]["physical_bounds"]["dram_floor_ms"])
        self.assertTrue(rep["evidence"]["unknowns"])

        # Reject invalid numeric values (NaN, negative, bool, overflow int)
        for bad_val in (-1.0, True, "fast", 10**400):
            doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
            doc["arms"][0]["metrics"]["decode_tok_s"] = bad_val
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "bad.json"
                p.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ValueError):
                    vk_decode_xray.inspect_manifest(p)

        # Reject NaN in JSON
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nan.json"
            p.write_text(FIXTURE.read_text(encoding="utf-8").replace("31.5", "NaN"), encoding="utf-8")
            with self.assertRaises(ValueError):
                vk_decode_xray.inspect_manifest(p)

    def test_cli_emit_xray_ingest_and_schema_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            emitted = Path(tmp) / "vk-decode-report.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    cli.main(["vk-decode-xray", str(FIXTURE), "--json", "--emit", str(emitted)])
            self.assertEqual(cm.exception.code, 0)
            out_doc = json.loads(buf.getvalue())
            self.assertEqual(out_doc["schema"], vk_decode_xray.REPORT_SCHEMA)
            self.assertTrue(out_doc["ok"])
            self.assertEqual(json.loads(emitted.read_text(encoding="utf-8")), out_doc)

            # Ingest BOTH the manifest fixture and the emitted report through `coreglass xray`
            for candidate in (FIXTURE, emitted):
                parsed = xray.parse(str(candidate))
                self.assertIsNotNone(parsed)
                self.assertEqual(parsed["kind"], "vk-decode-xray")
                rec_findings = xray_schema.receipt_findings(parsed)
                self.assertEqual([f for f in rec_findings if f["severity"] == xray_schema.ERROR], [])
                report = xray.ingest([str(candidate)])
                rep_findings = xray_schema.report_findings(report)
                self.assertEqual([f for f in rep_findings if f["severity"] == xray_schema.ERROR], [])


if __name__ == "__main__":
    unittest.main()
