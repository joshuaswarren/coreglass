import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import model, xray


def write(tmp, name, obj):
    path = Path(tmp) / name
    if isinstance(obj, str):
        path.write_text(obj)
    else:
        path.write_text(json.dumps(obj))
    return path


CUDA_ANALYZE = {
    "schema": "cuda-xray-analyze/1",
    "arch": "sm_89",
    "chip": "RTX 4090",
    "kernel_count": 2,
    "kernels": [
        {"name": "flash_attn_fwd", "short_name": "fa", "registers": 168,
         "spill_stores": 12, "spill_loads": 40, "local_mem_bytes": 2048,
         "occupancy": {"occupancy_pct": 25.0},
         "heuristics": {"roofline": "memory-bound"}},
        {"name": "rmsnorm", "registers": 40, "spill_stores": 0, "spill_loads": 0,
         "local_mem_bytes": 0, "occupancy": {"occupancy_pct": 100.0},
         "heuristics": {}},
    ],
}

CUDA_DOSSIER = {
    "schema": "cuda-xray-dossier/1",
    "kernel": "fa",
    "arch": "sm_89",
    "authorized": True,
    "gate": {"status": "PASS", "passed": True,
             "sol_bw_pct": 40.0, "sol_memory_pct": 55.0, "sol_compute_pct": 30.0,
             "max_sol_pct": 55.0, "sol_headroom_pct": 45.0,
             "e2e_share_pct": 61.0, "eligibility_policy": "measured_sol_headroom >= 15%",
             "warnings": []},
}

METAL_ANALYZE = {
    "backend": "metal",
    "chip": {"chip_id": "applegpu_g14s"},
    "air_profile": {"function_name": "qkv_gemm", "est_live_regs_32b": 72,
                    "static_tg_bytes": 8192, "barriers_in_loop": 2},
    "cost_estimate": {
        "function_name": "qkv_gemm", "family": "gemm", "primary_bottleneck": "mem",
        "geomean_est_us": 41.0, "worst_workload_est_us": 90.0,
        "bottleneck_flags": ["HIGH_LIVE_REGISTERS"],
        "eligible_for_ranking": True, "limitations": [],
        "workload_costs": [
            {"est_mem_us": 80.0, "est_compute_us": 10.0, "est_launch_us": 10.0,
             "est_total_us": 100.0},
        ],
    },
}

CPU_XRAY = {
    "host": {"brand": "test-cpu"},
    "memory_probe": {"stream_read_gbs": 120.5,
                     "mlp_probe": {"mlp8_speedup": 2.4}},
    "static_discovery": {
        "hotspots": [
            {"bare_name": "gemm_tile", "exclusive_pct": 35.0,
             "amdahl_max_ceiling": 1.54, "source_location": "kern.c:12"},
            {"bare_name": "softmax", "exclusive_pct": 10.0,
             "amdahl_max_ceiling": 1.11, "source_location": "kern.c:88"},
        ],
        "static_weight": 1.0,
    },
}

SHADERDB_TEXT = """some driver line
CS shader: 2823 instrs, 2610 alu, 1308 fscib, 21050 code size, 67 gprs, 432 uniforms, 8192 scratch, 1024 threads, 3 loops, 4:9 spills:fills, 12 preamble inst
VS shader: 900 instrs, 800 alu, 100 code size, 32 gprs, 0 uniforms, 0 scratch, 256 threads, 0 loops, 0:0 spills:fills, 5 preamble inst
not a shader line
"""

CENSUS = {
    "tokens": 500,
    "steady": {"tok_s_from_wall": 52.0, "wall_ms_median": 19.2,
               "gpu_ms_median": 17.5, "gpu_ms_total": 17.5,
               "gpu_busy_fraction": 0.91, "dispatches_per_token_median": 30},
    "top_kernels_by_gpu_ms": [
        ["matmul_bf16", 9.0, 3000],
        ["rms_norm", 4.0, 1500],
        ["rope", 1.5, 1500],
    ],
}

# Intel/brw (Xe) shaderdb format — period-separated sentences, per Mesa
# src/util/shader_stats.xml brw path. Written from the Mesa format string.
BRW_SHADERDB = """SIMD16 shader: 1234 instructions. 2 loops. 5678 cycles. 0:0 spills:fills, 17 sends, scheduled with mode top-down. Promoted 3 constants. Compacted 19744 to 16896 bytes (14%)
SIMD8 shader: 640 instructions. 1 loops. 2100 cycles. 3:5 spills:fills, 9 sends, scheduled with mode top-down.
"""


class Parse(unittest.TestCase):
    def test_cuda_analyze_flags_spills_and_regs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "analyze.json", CUDA_ANALYZE)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "cuda-xray")
        self.assertEqual(rec["kind"], "analyze")
        self.assertTrue(any("52 spill ops" in f for f in rec["flags"]))
        self.assertTrue(any("168 registers" in f for f in rec["flags"]))
        names = [a["label"] for a in rec["attribution"]]
        self.assertIn("fa", names)
        self.assertNotIn("rmsnorm", names)

    def test_cuda_dossier_headroom(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "dossier.json", CUDA_DOSSIER)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "dossier")
        h = rec["headroom"][0]
        self.assertEqual(h["value"], 55.0)   # max_sol_pct achieved
        self.assertEqual(h["ceiling"], 100.0)
        self.assertAlmostEqual(h["headroom_pct"], 45.0)
        sol_rows = {a["label"]: a["value"] for a in rec["attribution"]}
        self.assertEqual(sol_rows["SM SOL"], 30.0)

    def test_cuda_verify_sync_lachesis_receipt(self):
        receipt = {
            "schema": "cuda-xray-verify-sync/1",
            "ok": True,
            "verification_status": "DECODED_NO_LITMUS_MATCH",
            "code": "OK",
            "elapsed_ms": 12.0,
            "warning_counts": {"guarded_bra_uni": 2},
            "numerical_equivalence_verified": False,
            "runtime_verified": False,
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "sync.json", receipt)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "verify-sync")
        self.assertTrue(any("abstract_model_only" in f for f in rec["flags"]))
        self.assertTrue(any("guarded_bra_uni=2" in f for f in rec["flags"]))

    def test_cuda_dev_check_nested_verify_sync(self):
        receipt = {
            "schema": "cuda-xray-dev-check/1",
            "ok": False,
            "verdict": "FIX_BEFORE_GPU",
            "resources": {"registers": 80, "spill_stores": 0, "spill_loads": 0,
                          "theoretical_occupancy_pct": 75.0},
            "verify_sync": {
                "ok": False,
                "code": "EVTCHK_NOT_FOUND",
                "verification_status": "BLOCKED_UNSUPPORTED_OP",
                "numerical_equivalence_verified": False,
                "runtime_verified": False,
            },
            "blockers": [{"code": "EVTCHK", "message": "install evtchk"}],
            "elapsed_ms": 90.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "dev.json", receipt)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "dev-check")
        self.assertTrue(any("FIX_BEFORE_GPU" in f for f in rec["flags"]))
        self.assertTrue(any("evtchk binary not found" in f for f in rec["flags"]))
        self.assertTrue(any(a["label"] == "registers" for a in rec["attribution"]))

    def test_cuda_analyze_verify_sync_gate_summary(self):
        analyze = dict(CUDA_ANALYZE)
        analyze["verify_sync_gate"] = {
            "applicable": True,
            "kernels_with_sync": 1,
            "union_primitives": ["mbarrier.init", "cp.async.bulk"],
            "union_templates": ["mbarrier-tma-ring"],
        }
        analyze["kernels"] = list(analyze["kernels"])
        analyze["kernels"][0] = dict(analyze["kernels"][0])
        analyze["kernels"][0]["verify_sync_gate"] = {
            "applicable": True,
            "detected_primitives": ["mbarrier.init"],
            "matched_templates": ["mbarrier-tma-ring"],
            "recommended_commands": [
                'CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --from-ptx k.ptx --entry fa'],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "analyze.json", analyze)
            rec = xray.parse(p)
        self.assertTrue(any("verify-sync applicable" in f for f in rec["flags"]))
        self.assertTrue(any("mbarrier-tma-ring" in f for f in rec["flags"]))

    def test_cuda_tile_ir_missing_target_arch_flagged(self):
        receipt = {
            "schema": "cuda-xray-tile-ir/1",
            "cubin": "k.cubin",
            "target_archs": ["sm_120", "sm_121"],
            "kernels": [
                {"name": "gemm", "arch": "sm_120", "tile_ir": True,
                 "registers": 64, "spill_stores": 0, "spill_loads": 0,
                 "sass_instrs": 100},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "tileir.json", receipt)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "tile-ir")
        self.assertTrue(any("sm_121" in f and "no cubin entry" in f
                            for f in rec["flags"]))
        h = rec["headroom"][0]
        self.assertEqual((h["value"], h["ceiling"]), (1, 1))
        self.assertEqual(h["headroom_pct"], 0.0)

    def test_cuda_tile_ir_empty_kernels_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "tileir.json",
                      {"schema": "cuda-xray-tile-ir/1", "cubin": "empty.cubin"})
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "tile-ir")
        self.assertTrue(any("no kernels" in f for f in rec["flags"]))
        self.assertEqual(rec["headroom"], [])

    def test_cuda_safe_kernel_fail_flags_and_verdict_order(self):
        receipt = {
            "schema": "cuda-xray-safe-kernel/1",
            "kernel": "safe_gemm", "arch": "sm_120",
            "verdict": "FAIL",
            "gates": {
                "zero_spill": {"ok": False, "spill_stores": 24,
                               "spill_loads": 8, "local_mem_bytes": 128},
                "cublaslt_parity": {"ok": False, "max_abs_err": 0.4,
                                    "abs_tol": 0.01, "mismatches": 512},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "safe.json", receipt)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "safe-kernel")
        self.assertEqual(rec["meta"]["verdict"], "FAIL")
        # the verdict flag leads; per-gate failures follow
        self.assertTrue(rec["flags"][0].startswith("safe-kernel verdict FAIL"))
        self.assertTrue(any("zero_spill FAIL" in f and "32 B" in f
                            for f in rec["flags"]))
        self.assertTrue(any("cublaslt_parity FAIL" in f and "512" in f
                            for f in rec["flags"]))
        att = {a["label"]: a["value"] for a in rec["attribution"]}
        self.assertEqual(att["spill bytes"], 32)
        self.assertEqual(att["cuBLASLt parity max_abs_err"], 0.4)

    def test_cuda_safe_kernel_verdict_derived_fail_closed(self):
        # no explicit verdict: derived from gate evidence only
        base = {
            "schema": "cuda-xray-safe-kernel/1",
            "kernel": "safe_gemm", "arch": "sm_120",
            "gates": {
                "zero_spill": {"spill_stores": 0, "spill_loads": 0,
                               "local_mem_bytes": 0},
                "cublaslt_parity": {"max_abs_err": 0.002, "abs_tol": 0.01,
                                    "mismatches": 0},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "a.json", base))
        self.assertEqual(rec["meta"]["verdict"], "PASS")
        self.assertTrue(rec["meta"]["zero_spill_ok"])
        self.assertTrue(rec["meta"]["cublaslt_parity_ok"])
        # a spill makes the same receipt a FAIL with no declared verdict
        failing = json.loads(json.dumps(base))
        failing["gates"]["zero_spill"]["spill_stores"] = 4
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "b.json", failing))
        self.assertEqual(rec["meta"]["verdict"], "FAIL")
        # parity evidence present but inconclusive: never upgrades to PASS
        inconclusive = json.loads(json.dumps(base))
        inconclusive["gates"]["cublaslt_parity"] = {"reference": "cublasLt"}
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "c.json", inconclusive))
        self.assertIsNone(rec["meta"]["cublaslt_parity_ok"])
        self.assertNotEqual(rec["meta"]["verdict"], "PASS")

    def test_cuda_safe_kernel_no_gates_unverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "safe.json",
                      {"schema": "cuda-xray-safe-kernel/1", "kernel": "k",
                       "verdict": "PASS"})
            rec = xray.parse(p)
        self.assertTrue(any("no gates" in f and "unverified" in f
                            for f in rec["flags"]))
        # even a declared PASS keeps the unverified flag visible
        self.assertEqual(rec["meta"]["verdict"], "PASS")

    def test_cuda_safe_kernel_tolerated_mismatches_noted(self):
        receipt = {
            "schema": "cuda-xray-safe-kernel/1",
            "kernel": "safe_gemm", "arch": "sm_120", "verdict": "PASS",
            "gates": {
                "zero_spill": {"ok": True, "spill_stores": 0,
                               "spill_loads": 0, "local_mem_bytes": 0},
                "cublaslt_parity": {"ok": True, "max_abs_err": 0.008,
                                    "abs_tol": 0.01, "mismatches": 3},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "safe.json", receipt))
        self.assertTrue(any("3 tolerated mismatch" in f for f in rec["flags"]))
        self.assertFalse(any("verdict FAIL" in f for f in rec["flags"]))

    def test_metal_analyze_regime_split_and_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "metal.json", METAL_ANALYZE)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "metal-xray")
        shares = {a["label"]: a["share"] for a in rec["attribution"]
                  if a.get("prov") == "modeled" and a.get("share") is not None}
        self.assertAlmostEqual(shares["mem regime"], 0.8)
        self.assertAlmostEqual(shares["compute regime"], 0.1)
        self.assertTrue(any("HIGH_LIVE_REGISTERS" in f for f in rec["flags"]))
        self.assertEqual(rec["meta"]["primary_bottleneck"], "mem")

    def test_cpu_xray_attribution_and_amdahl(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cpu.json", CPU_XRAY)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "cpu-xray")
        cpu_rows = {a["label"]: a for a in rec["attribution"] if a["component"] == "cpu"}
        self.assertAlmostEqual(cpu_rows["gemm_tile"]["share"], 0.35)
        amdahl = [h for h in rec["headroom"] if "Amdahl" in h["label"]]
        self.assertEqual(len(amdahl), 2)
        self.assertEqual(amdahl[0]["prov"], "modeled")

    def test_cpu_xray_memory_probe_that_is_no_object_is_flagged(self):
        # a probe that crashed into a text, a number or a list used to crash the whole parse
        # with AttributeError; now it is flagged and its rows are simply absent.
        for bad in (["not", "a", "dict"], "62.4 GB/s", 62.4):
            doc = dict(CPU_XRAY, memory_probe=bad)
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                rec = xray.parse(write(tmp, "cpu.json", doc))
                self.assertNotIn("stream read bandwidth", [h["label"] for h in rec["headroom"]])
                self.assertTrue(any("memory probe" in f for f in rec["flags"]))

    def test_cpu_xray_memory_probe_absent_stays_silent(self):
        # a receipt without a memory_probe at all says nothing about one
        probe = dict(CPU_XRAY["memory_probe"])
        del probe["stream_read_gbs"]
        doc = dict(CPU_XRAY, memory_probe=probe)
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "cpu.json", doc))
        self.assertNotIn("memory probe", " ".join(rec["flags"]))

    def test_shaderdb_lines_with_a_name_in_front(self):
        """Scripts of omarchy-mlx receipts write these. The name is the shader's, so --diff can match it."""
        agx = "CS shader: {} instrs, {} alu, 4292 code size, {} gprs, 78 uniforms, 0 scratch, 1024 threads, 9 loops, 0:0 spills:fills"
        xe = "CS SIMD16 shader: 1234 instructions. 2 loops. 5678 cycles. 0:0 spills:fills, 17 sends. GRF registers: 96."
        rows = xray.parse_shaderdb_text("\n".join([
            "-- lse_base: " + agx.format(630, 410, 49), "-- arg2_chunk " + agx.format(479, 363, 77), "shaderdb nt k4s8 " + agx.format(594, 410, 155),
            "-- xe one: " + xe, agx.format(100, 90, 20), "MESA: info: " + agx.format(1, 1, 1), "-- a note about the CS shader"]), "x.log")
        self.assertEqual([(r["stage"], r["isa"], r["fields"].get("gprs")) for r in rows],
                         [("lse_base", "agx", 49), ("arg2_chunk", "agx", 77), ("nt k4s8", "agx", 155), ("xe one", "intel", None), ("CS", "agx", 20)])
        with tempfile.TemporaryDirectory() as tmp:
            before, after = (xray.ingest([write(tmp, f"{n}.log", f"-- lse_base: {agx.format(i, 410, g)}\n-- lse_comb: {agx.format(174, 72, 17)}\n")])
                             for n, i, g in (("a", 630, 49), ("b", 600, 71)))
            text = json.dumps(xray.diff(before, after))
        self.assertIn("lse_base", text)

    def test_shaderdb_spills_and_gprs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "shaderdb.log", SHADERDB_TEXT)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "shaderdb")
        self.assertEqual(rec["meta"]["shaders"], 2)
        self.assertEqual(rec["meta"]["max_gprs"], 67)
        self.assertEqual(rec["meta"]["total_spill_ops"], 13)
        self.assertTrue(any("4 spills / 9 fills" in f for f in rec["flags"]))

    def test_census_top_kernels_and_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "analysis-1.json", CENSUS)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "omarchy-mlx")
        top = [a for a in rec["attribution"] if a["component"] == "gpu"]
        self.assertEqual(top[0]["label"], "matmul_bf16")
        self.assertAlmostEqual(top[0]["share"], 9.0 / 17.5, places=3)
        self.assertTrue(any(a["component"] == "host" for a in rec["attribution"]))
        self.assertTrue(any("GPU busy" in h["label"] for h in rec["headroom"]))

    def test_xe_mesa_cs_simd_stats(self):
        # Intel Arc Pro B60, INTEL_DEBUG=cs. The empty disassembly banner is not a shader.
        rec = parsed("Jay SIMD32 shader:\nCS SIMD32 shader: 1054 instrs, 12656 code size, "
                     "33 sends, 1 loops, 46607 cycles, 6:6 spills:fills, "
                     "1024 scratch memory size, 128 grf registers\n", "xe.log")
        self.assertEqual(rec["meta"]["isas"], ["intel"])
        self.assertEqual(rec["meta"]["shaders"], 1)
        self.assertEqual(rec["meta"]["max_gprs"], 128)
        self.assertEqual(rec["meta"]["max_scratch_bytes"], 1024)
        self.assertEqual(rec["meta"]["total_spill_ops"], 12)

    def test_shaderdb_brw_xe_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "brw.log", BRW_SHADERDB)
            rec = xray.parse(p)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["tool"], "shaderdb")
        self.assertEqual(rec["meta"]["shaders"], 2)
        self.assertTrue(any("3 spills / 5 fills" in f for f in rec["flags"]))

    def test_census_name_with_pipe_escapes_markdown(self):
        census = dict(CENSUS)
        census["top_kernels_by_gpu_ms"] = [["QmmVecQ4ResNormBF16R2S8W2VecFast|n=128|op=4",
                                            56.8, 1344]]
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "c.json", census)
            rep = xray.ingest([p])
        md = xray.markdown(rep)
        self.assertIn("QmmVecQ4ResNormBF16R2S8W2VecFast\\|n=128\\|op=4", md)
        # the escaped label must not add phantom columns: attribution rows have 6 cells = 7 pipes
        for line in md.splitlines():
            if "gpu-ms" in line:
                self.assertEqual(line.count("|") - line.count("\\|"), 7)

    def test_a_huge_whole_number_in_one_receipt_does_not_sink_the_good_one(self):
        # a whole number past the float range is refused at parse entry, so the
        # bad file degrades to "not captured" and the good file still reports
        huge = 10 ** 400
        bad = json.loads(json.dumps(METAL_STREAM_XRAY))
        for key in ("gpu_busy_pct", "window_ms", "gpu_busy_ms"):
            bad["critical_path"][key] = huge
        with tempfile.TemporaryDirectory() as tmp:
            good = write(tmp, "good.json", METAL_STREAM_XRAY)
            badp = write(tmp, "bad.json", bad)
            rep = xray.ingest([good, badp])
            md = xray.markdown(rep)
        self.assertEqual(len(rep["tools"]), 2)
        self.assertFalse(rep["skipped"])
        good_rows = {a["label"]: a for a in rep["attribution"] if "good" in a["src"]}
        self.assertAlmostEqual(good_rows["GPU busy"]["value"], 1400.0)
        self.assertIn("GPU busy", md)

    def test_parser_exception_lands_in_skipped_not_fatal(self):
        # a recognized shape that breaks a parser: a dict-shaped top_kernels
        # reaches the row slice once gpu_ms_total is present
        bad = {"steady": {"gpu_busy_fraction": 0.5, "gpu_ms_total": 1.0},
               "top_kernels_by_gpu_ms": {"not": "a list"}}
        with tempfile.TemporaryDirectory() as tmp:
            good = write(tmp, "good.json", CUDA_DOSSIER)
            badp = write(tmp, "bad.json", bad)
            rep = xray.ingest([good, badp])
        self.assertEqual(len(rep["tools"]), 1)
        self.assertEqual(len(rep["skipped"]), 1)
        self.assertIn("parser failed", rep["skipped"][0]["error"])

    def test_zero_value_headroom_shows_ceiling(self):
        d = {"schema": "cuda-xray-dossier/1", "kernel": "k", "arch": "sm_89",
             "gate": {"status": "PASS", "max_sol_pct": 0.0, "sol_headroom_pct": 100.0}}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "z.json", d)
            rep = xray.ingest([p])
        md = xray.markdown(rep)
        self.assertIn("100.0 % SOL", md)
        self.assertNotIn("no ceiling | – | SOL headroom", md)

    def test_local_memory_only_kernel_reports_bytes(self):
        d = {"schema": "cuda-xray-analyze/1", "arch": "sm_89",
             "kernels": [{"name": "k", "registers": 40, "spill_stores": 0,
                          "spill_loads": 0, "local_mem_bytes": 4096,
                          "occupancy": {}, "heuristics": []}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "a.json", d)
            rec = xray.parse(p)
        row = [a for a in rec["attribution"] if a["label"] == "k"][0]
        self.assertEqual(row["value"], 4096)
        self.assertEqual(row["unit"], "bytes")

    def test_unrecognized_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "random.txt", "hello world\n")
            rep = xray.ingest([p])
        self.assertEqual(rep["tools"], [])
        self.assertEqual(len(rep["skipped"]), 1)
        self.assertIn("unrecognized", rep["skipped"][0]["error"])

    def test_missing_file_is_skipped_not_fatal(self):
        rep = xray.ingest([Path("/nonexistent/x.json")])
        self.assertEqual(len(rep["skipped"]), 1)


class Report(unittest.TestCase):
    def test_mixed_ingest_one_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [write(tmp, n, o) for n, o in
                     [("a.json", CUDA_ANALYZE), ("b.json", METAL_ANALYZE),
                      ("c.json", CPU_XRAY), ("d.log", SHADERDB_TEXT),
                      ("e.json", CENSUS), ("bad.txt", "junk")]]
            rep = xray.ingest(files)
        self.assertEqual(len(rep["tools"]), 5)
        comps = {a["component"] for a in rep["attribution"]}
        self.assertEqual(comps, {"gpu", "cpu", "host"})
        self.assertTrue(all(a["prov"] in ("measured", "modeled", "replay", "demo")
                            for a in rep["attribution"]))
        self.assertEqual(len(rep["skipped"]), 1)

    def test_markdown_renders_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "a.json", CUDA_DOSSIER)
            rep = xray.ingest([p])
        md = xray.markdown(rep)
        self.assertIn("Roofline headroom", md)
        self.assertIn("55.0 % SOL", md)
        self.assertIn("prov:", md)

    def test_to_bundle_is_valid_coreglass_v1(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "a.json", CUDA_DOSSIER)
            rep = xray.ingest([p])
        bundle = xray.to_bundle(rep)
        self.assertEqual(bundle["schema"], "coreglass/v1")
        self.assertTrue(bundle["metrics"])
        m = bundle["metrics"][0]
        self.assertEqual(m["prov"], "measured")
        self.assertEqual(m["ceiling"], 100.0)
        model.load([bundle])  # schema-valid

    def test_headroom_without_ceiling_keeps_no_ceiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cpu.json", CPU_XRAY)
            rep = xray.ingest([p])
        md = xray.markdown(rep)
        self.assertIn("no ceiling", md)


def ndjson(*records):
    return "\n".join(json.dumps(r) for r in records) + "\n"


def mlx_profile(device="Apple M1 (G13G B1)", tail=()):
    """The record shapes of omarchy-mlx overlay/mlx/backend/omarchy/gpu_profiler.h, 2 ns per tick."""
    return ndjson(
        {"k": "meta", "device": device, "period_ns": 2.0, "valid_bits": 64, "pool": 65536, "label": "",
         "host_t0": 1_000_000_000, "wheel": "0.32.4", "tag": "t"},
        {"k": "kn", "names": ["MatmulBF16", "SoftmaxBF16"]},
        {"k": "cal", "floor_ns": 1500, "samples": 32, "warmup": 2},
        {"k": "b", "o": 1, "dur": 5_000_000, "t": 1_000_500_000},
        {"k": "s", "s": 1, "dur": 1_000_000, "t": 1_002_000_000},
        {"k": "j", "s": 1, "wait": 2_000_000, "inval": 125, "t": 1_003_000_000, "reason": "eval"},
        {"k": "d", "s": 1, "e": 0, "op": 3, "n": 4, "gx": 1, "gy": 1, "gz": 1, "h": 4000, "tp": 0, "bar": 0,
         "p": "", "t0": 100, "t1": 200, "b": []},
        {"k": "d", "s": 1, "e": 1, "op": 3, "n": 4, "gx": 1, "gy": 1, "gz": 1, "h": 6000, "tp": 0, "bar": 1,
         "p": "", "t0": 150, "t1": 260, "b": []},
        {"k": "d", "s": 2, "e": 0, "op": 3, "n": 4, "gx": 1, "gy": 1, "gz": 1, "h": 8000, "tp": 0, "bar": 0,
         "p": "", "t0": 1000, "t1": 1100, "b": []},
        *tail)


MLX_END = {"k": "end", "t": 1_100_000_000, "dispatches": 3, "dropped": 0, "submissions": 2, "joins": 1,
           "barriers": 1, "barriers_skipped": 2}

SUSHI_TIMELINE = "# sushi.timeline.v1\n" + ndjson(
    {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch", "tid": "gpu0",
     "meta": {"kernel": "qkv_gemm", "phase": 1}},
    {"v": 1, "ts_ns": 6000, "dur_ns": 2000, "lane": "gpu", "event": "gpu.dispatch", "tid": "gpu0",
     "meta": {"kernel": "rms_norm"}},
    {"v": 1, "ts_ns": 1000, "dur_ns": 3000, "lane": "ssd", "event": "ssd.read", "bytes": 4096},
    {"v": 1, "ts_ns": 9000, "dur_ns": 0, "lane": "cpu", "event": "token"})

CHROME_TRACE = {"traceEvents": [
    {"ph": "M", "pid": 1, "tid": 0, "name": "process_name", "args": {"name": "GPU"}},
    {"ph": "X", "pid": 1, "tid": 1, "cat": "gpu", "name": "qkv_gemm", "ts": 0.0, "dur": 4.0, "args": {}},
    {"ph": "X", "pid": 1, "tid": 1, "cat": "gpu", "name": "qkv_gemm", "ts": 2.0, "dur": 4.0, "args": {}},
    {"ph": "B", "pid": 7, "tid": 1, "cat": "decode", "name": "sample", "ts": 10.0},
    {"ph": "E", "pid": 7, "tid": 1, "ts": 13.0},
    {"ph": "B", "pid": 7, "tid": 1, "cat": "decode", "name": "never closed", "ts": 20.0},
]}

CUDA_PROFILE = {
    "schema": "cuda-xray-profile/1", "ok": True, "chip": {"chip_id": "rtx_5090"},
    "warnings": ["ncu needs CAP_SYS_ADMIN"],
    "timeline": {
        "ok": True, "mode": "timeline", "multi_device": False,
        "top_kernels": [
            {"kernel": "void flash_attn<float>(...)", "short_name": "flash_attn", "total_us": 6000.0,
             "exclusive_us": 6000.0, "calls": 30, "avg_us": 200.0, "raw_share_pct": 60.0,
             "exclusive_share_pct": 60.0},
            {"kernel": "rmsnorm", "short_name": "rmsnorm", "total_us": 1000.0, "exclusive_us": 1000.0,
             "calls": 30, "avg_us": 33.3, "raw_share_pct": 10.0, "exclusive_share_pct": None}],
        "memory_ops": [{"name": "memcpy HtoD", "total_us": 500.0, "calls": 4, "share_pct": 5.0}],
        "gpu_busy_us": 7500.0, "wall_span_us": 10000.0, "gpu_busy_pct": 75.0, "gap_count": 9,
        "largest_gap_us": 800.0},
    "kernel_metrics": {"ok": True, "kernels": [
        {"kernel": "void flash_attn<float>(...)", "short_name": "flash_attn", "sol_bw_pct": 40.0,
         "sol_memory_pct": 55.0, "sol_compute_pct": None, "achieved_occupancy_pct": 25.0}]},
}

CUDA_TRACE = {
    "schema": "cuda-xray-trace-analysis/1", "ok": True, "arch": "sm_120a", "chip": "rtx_5090",
    "share_scope": "gpu_trace_span", "host_gap_pct": 25.0,
    "hotspots": [
        {"short_name": "flash_attn", "base_name": "flash_attn", "calls": 30, "total_us": 6000.0,
         "gpu_span_share_pct": 60.0, "app_e2e_share_pct": None, "source_matches": {"matched": True}},
        {"short_name": "rmsnorm", "calls": 30, "total_us": 1000.0, "gpu_span_share_pct": 10.0,
         "app_e2e_share_pct": 8.0, "source_matches": {"matched": False}}],
}

# tools/ane-run.c prints these two shapes; the label-prefixed one comes from a multi-program runner's log.
ANE_TIME = ("ane-run rc=0 total_s=51.04\n"
            "exec ms over 40 calls (40 samples): min 10.000 p10 10.100 p25 10.200 median 10.500 p75 11.000 "
            "p90 12.000 p99 20.000 max 21.000 mean 11.0000 (pipeline 2)\n"
            "pipeline wall 440.000 ms for 40 calls = 11.0000 ms/call throughput (90.9 calls/s)\n")
ANE_PROGRAMS = ("prog_000 exec ms over 1 calls: min 6.000 p10 6.000 p25 6.000 median 6.000 p75 6.000 p90 6.000 "
                "p99 6.000 max 6.000 t15 golden max_abs=0.0007 exact=0.17\n"
                "prog_001 exec ms over 1 calls: min 2.000 p10 2.000 p25 2.000 median 2.000 p75 2.000 p90 2.000 "
                "p99 2.000 max 2.000 t15 golden\n")

HWXC_BENCH = {
    "schema": "mil-hwxc.h13-linux-benchmark.v1", "package": "/pkg/add", "warmup": 1, "iterations": 4,
    "clock": "time.perf_counter", "host": {"kernel": "7.2.11", "machine": "aarch64"},
    "programs": [{
        "index": 0, "file": "program-0.anec", "operation": "add", "encoder": "h13-oracle-parity",
        "setupSeconds": 0.02, "warmup": 1, "iterations": 4,
        "transferSeconds": {"minSeconds": 0.0001, "medianSeconds": 0.0002, "meanSeconds": 0.0002,
                            "maxSeconds": 0.0003, "samples": [0.0001, 0.0002, 0.0002, 0.0003]},
        "submitSeconds": {"minSeconds": 0.001, "medianSeconds": 0.0015, "meanSeconds": 0.0015,
                          "maxSeconds": 0.002, "samples": [0.001, 0.001, 0.002, 0.002]},
        "readbackSeconds": {"minSeconds": 0.0001, "medianSeconds": 0.0001, "meanSeconds": 0.0001,
                            "maxSeconds": 0.0001, "samples": [0.0001] * 4},
        "totalSeconds": {"minSeconds": 0.0012, "medianSeconds": 0.0018, "meanSeconds": 0.0018,
                         "maxSeconds": 0.0024, "samples": [0.0012, 0.0013, 0.0023, 0.0024]}}],
    "endToEnd": {"minSeconds": 0.0012, "medianSeconds": 0.002, "meanSeconds": 0.002, "maxSeconds": 0.0024,
                 "samples": [0.0012, 0.0016, 0.0024, 0.0024], "note": "..."},
}

HWXC_PLAN = {
    "schema": "mil-hwxc.h13-linux-plan.v1", "deviceCalls": False,
    "programs": [
        {"index": 0, "file": "program-0.anec", "operation": "add", "encoder": "h13-oracle-parity",
         "taskDescriptors": 1,
         "inputs": [{"allocationBytes": 16384, "tensor": "a"}, {"allocationBytes": 16384, "tensor": "b"}],
         "outputs": [{"allocationBytes": 16384, "tensor": "sum"}], "libaneCalls": []},
        {"index": 1, "file": "program-1.anec", "operation": "conv", "encoder": "h13-conv", "taskDescriptors": 7,
         "inputs": [{"allocationBytes": 32768, "tensor": "x"}], "outputs": [{"allocationBytes": 32768}],
         "libaneCalls": []}],
    "referenceOutputs": {"sum": 128}, "referenceCriteria": {"sum": "byte-for-byte"},
}


def parsed(obj, name="r.json"):
    with tempfile.TemporaryDirectory() as tmp:
        return xray.parse(write(tmp, name, obj))


def row(rows, label):
    return next(r for r in rows if r["label"] == label)


class MlxGpuProfile(unittest.TestCase):
    def test_honeykrisp_spans_run_from_the_previous_end(self):
        rec = parsed(mlx_profile(tail=(MLX_END,)), "profile.jsonl")
        self.assertEqual((rec["tool"], rec["kind"]), ("omarchy-mlx", "gpu-profile"))
        (gpu,) = rec["timeline"]
        # ticks: [100,200], then [200,260] (chained to the end before it), then [1000,1100]; 2 ns per tick
        self.assertEqual((gpu["track"], gpu["spans"], gpu["busy_ms"], gpu["wall_ms"], gpu["busy_pct"]),
                         ("gpu", 3, 0.00052, 0.002, 26.0))
        self.assertEqual((gpu["median_us"], gpu["p99_us"]), (0.2, 0.2))
        matmul, softmax = row(rec["attribution"], "MatmulBF16"), row(rec["attribution"], "SoftmaxBF16")
        self.assertEqual((matmul["value"], matmul["share"], matmul["component"]), (0.0004, 0.7692, "gpu"))
        self.assertEqual((softmax["value"], softmax["share"]), (0.00012, 0.2308))
        self.assertIn("2 spans", matmul["note"])
        (busy,) = rec["headroom"]
        self.assertEqual((busy["value"], busy["ceiling"], busy["prov"]), (26.0, 100.0, "modeled"))

    def test_other_drivers_keep_start_to_end_and_overlap_counts_once(self):
        rec = parsed(mlx_profile(device="NVIDIA GeForce RTX 5060 Ti", tail=(MLX_END,)), "profile.jsonl")
        self.assertEqual(row(rec["attribution"], "SoftmaxBF16")["value"], 0.00022)  # [150,260], not [200,260]
        self.assertEqual(rec["timeline"][0]["busy_ms"], 0.00052)  # [100,260] once, plus [1000,1100]

    def test_host_costs_and_meta(self):
        rec = parsed(mlx_profile(tail=(MLX_END,)), "profile.jsonl")
        host = {a["label"]: a for a in rec["attribution"] if a["component"] == "host"}
        self.assertEqual({k: (v["value"], v.get("share")) for k, v in host.items()}, {
            "command-buffer begin": (5.0, 0.05), "submit": (1.0, 0.01), "join wait": (2.0, 0.02),
            "dispatch record, median": (6.0, None)})  # of 100 ms between host_t0 and the end record
        self.assertIn("waiting for the GPU", host["join wait"]["note"])
        self.assertEqual(rec["meta"]["device"], "Apple M1 (G13G B1)")
        self.assertEqual((rec["meta"]["dispatches"], rec["meta"]["submit_floor_ns"]), (3, 1500))
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("not release performance", rec["flags"][0])

    def test_dropped_records_a_torn_line_and_a_missing_end_are_flagged(self):
        text = mlx_profile(tail=({**MLX_END, "dropped": 12},)) + '{"k":"d","s":3,"e":0,"t0":5\n'
        flags = " | ".join(parsed(text, "p.jsonl")["flags"])
        self.assertIn("12 dispatch records dropped", flags)
        self.assertIn("1 unreadable lines skipped", flags)
        self.assertIn("no end record", " | ".join(parsed(mlx_profile(), "p.jsonl")["flags"]))

    def test_tick_counter_wrap(self):
        self.assertEqual(xray._unwrap([250, 4, 10], 8), [250, 260, 266])
        self.assertEqual(xray._unwrap([250, 4], 64), [250, 4])
        text = ndjson({"k": "meta", "device": "x", "period_ns": 1.0, "valid_bits": 8, "host_t0": 0},
                      {"k": "kn", "names": ["K"]},
                      {"k": "d", "s": 1, "e": 0, "h": 1, "t0": 250, "t1": 4}, MLX_END)
        self.assertEqual(parsed(text, "p.jsonl")["timeline"][0]["busy_ms"], 0.00001)  # 10 ticks, not -246

    def test_unknown_kernel_index_and_buffer_mode(self):
        text = ndjson({"k": "meta", "device": "x", "period_ns": 1.0, "valid_bits": 64, "host_t0": 0},
                      {"k": "d", "s": 1, "e": 9, "h": 1, "t0": 0, "t1": 1000}, MLX_END)
        self.assertEqual(parsed(text, "p.jsonl")["attribution"][0]["label"], "kernel 9")
        buffers = ndjson({"k": "meta", "device": "Apple M2", "period_ns": 1.0, "valid_bits": 64, "host_t0": 0},
                         {"k": "b", "o": 1, "dur": 10, "t": 5, "bt0": 0, "bt1": 1, "t0": 0, "t1": 3000},
                         {"k": "b", "o": 1, "dur": 10, "t": 9, "bt0": 2, "bt1": 3}, MLX_END)
        rec = parsed(buffers, "p.jsonl")
        self.assertEqual((rec["timeline"][0]["spans"], rec["attribution"][0]["label"]), (1, "command buffer"))
        self.assertFalse(any("per-dispatch" in f for f in rec["flags"]))

    def test_a_profile_without_timestamps_says_so(self):
        text = ndjson({"k": "meta", "device": "x", "period_ns": 1.0, "valid_bits": 64, "host_t0": 0},
                      {"k": "d", "s": 1, "e": 0, "h": 7000}, MLX_END)
        rec = parsed(text, "p.jsonl")
        self.assertEqual(rec["timeline"], [])
        self.assertIn("the trace holds no timed spans", rec["flags"])


class Timelines(unittest.TestCase):
    def test_sushi_timeline_tracks_and_kernels(self):
        rec = parsed(SUSHI_TIMELINE, "timeline.jsonl")
        self.assertEqual((rec["tool"], rec["kind"]), ("metal-xray", "timeline"))
        tracks = {t["track"]: t for t in rec["timeline"]}
        self.assertEqual(sorted(tracks), ["cpu", "gpu", "ssd"])
        self.assertEqual((tracks["gpu"]["spans"], tracks["gpu"]["busy_ms"], tracks["gpu"]["wall_ms"],
                          tracks["gpu"]["busy_pct"]), (2, 0.006, 0.008, 75.0))
        self.assertEqual((tracks["cpu"]["spans"], tracks["cpu"]["busy_ms"], tracks["cpu"]["wall_ms"]),
                         (1, 0.0, None))  # a zero-length marker is a span that covers no time
        gemm = row(rec["attribution"], "qkv_gemm")
        self.assertEqual((gemm["component"], gemm["value"], gemm["share"]), ("gpu", 0.004, 0.6667))
        self.assertEqual(row(rec["attribution"], "ssd.read")["component"], "ssd")
        self.assertEqual([h["label"] for h in rec["headroom"]], ["gpu busy in the trace window"])

    def test_sushi_timeline_mtl4_counter_meta_clean(self):
        # Metal 4 MTL4CounterHeap dispatches carry tg/grid dims + pso caps + live FCs.
        text = "# sushi.timeline.v1\n" + ndjson(
            {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "q8_proj", "grid": [8192, 1, 1], "tg": [256, 1, 1],
                      "pso_max_threads": 1024, "pso_tg_bytes": 16384, "fc_ints": {"0": 7}}},
            {"v": 1, "ts_ns": 4000, "dur_ns": 3000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "q8_proj", "grid": [8192, 1, 1], "tg": [256, 1, 1],
                      "pso_max_threads": 1024, "pso_tg_bytes": 16384, "fc_ints": {"0": 7}}})
        rec = parsed(text, "timeline.jsonl")
        self.assertEqual((rec["meta"]["dispatches"], rec["meta"]["counter_meta_dispatches"]), (2, 2))
        self.assertEqual(rec["flags"], [])

    def test_sushi_timeline_threadgroup_over_pso_cap_flags(self):
        text = "# sushi.timeline.v1\n" + ndjson(
            {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "big_tg", "tg": [512, 2, 1], "pso_max_threads": 512}})
        rec = parsed(text, "timeline.jsonl")
        self.assertTrue(any("pipeline caps the threadgroup" in f and "big_tg" in f
                            for f in rec["flags"]), rec["flags"])

    def test_sushi_timeline_dropped_counter_records_flag(self):
        text = "# sushi.timeline.v1\n" + ndjson(
            {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.pass",
             "meta": {"dropped_dispatches": 3}},
            {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "q8_proj", "tg": [256, 1, 1], "pso_max_threads": 1024}})
        rec = parsed(text, "timeline.jsonl")
        self.assertTrue(any("3 dispatch counter records dropped" in f for f in rec["flags"]),
                        rec["flags"])

    def test_sushi_timeline_pass_does_not_double_count_its_dispatches(self):
        # A Metal 4 gpu.pass encloses its dispatches on the same lane.
        text = "# sushi.timeline.v1\n" + ndjson(
            {"v": 1, "ts_ns": 1000, "dur_ns": 2000, "lane": "gpu", "event": "gpu.pass", "meta": {"phase": 1}},
            {"v": 1, "ts_ns": 1100, "dur_ns": 1200, "lane": "gpu", "event": "gpu.dispatch", "meta": {"kernel": "gemm"}},
            {"v": 1, "ts_ns": 2300, "dur_ns": 600, "lane": "gpu", "event": "gpu.dispatch", "meta": {"kernel": "norm"}},
            {"v": 1, "ts_ns": 4000, "dur_ns": 1000, "lane": "gpu", "event": "gpu.pass", "meta": {"phase": 2}})
        rec = parsed(text, "timeline.jsonl")
        self.assertEqual({a["label"]: (a["value"], a["share"]) for a in rec["attribution"]},
                         {"gemm": (0.0012, 0.4), "norm": (0.0006, 0.2),
                          # 100 ns before and 100 ns after the dispatches, then a whole pass without one
                          "gpu.pass outside dispatches": (0.0002, 0.0667), "gpu.pass": (0.001, 0.3333)})
        (gpu,) = rec["timeline"]
        self.assertEqual((gpu["busy_ms"], gpu["wall_ms"]), (0.003, 0.004))

    def test_perfetto_export_pass_does_not_double_count_either(self):
        # metal-xray exports passes and dispatches as two threads of one GPU process, in microseconds.
        rec = parsed({"traceEvents": [
            {"ph": "M", "pid": 1, "tid": 0, "name": "process_name", "args": {"name": "GPU"}},
            {"ph": "X", "pid": 1, "tid": 1, "name": "gpu.pass", "cat": "gpu", "ts": 0.0, "dur": 2000.0},
            {"ph": "X", "pid": 1, "tid": 2, "name": "gemm", "cat": "gpu", "ts": 50.0, "dur": 1200.0},
            {"ph": "X", "pid": 1, "tid": 2, "name": "gemm", "cat": "gpu", "ts": 1300.0, "dur": 600.0}]},
            "m4.pftrace.json")
        self.assertEqual({a["label"]: a["share"] for a in rec["attribution"]},
                         {"gemm": 0.9, "gpu.pass outside dispatches": 0.1})
        self.assertEqual(rec["timeline"][0]["busy_ms"], 2.0)

    def test_stream_report_tells_kernel_variants_apart(self):
        kernels = [{"name": "tiered", "seconds": 0.0012, "samples": 1, "share": 0.6, "fc_values": {"2": True, "0": 2}},
                   {"name": "tiered", "seconds": 0.0006, "samples": 1, "share": 0.3, "fc_values": {"2": False, "0": 4}},
                   {"name": "norm", "seconds": 0.0002, "samples": 1, "share": 0.1, "fc_values": {"0": 1}}]
        rec = parsed({"kind": "stream_xray", "metal4_kernels": kernels}, "report.json")
        self.assertEqual([a["label"] for a in rec["attribution"] if a["label"].startswith("metal4")],
                         ["metal4 kernel tiered [0=2, 2=True]", "metal4 kernel tiered [0=4, 2=False]",
                          "metal4 kernel norm"])

    def test_sushi_timeline_passes_alone_are_unchanged(self):
        text = "# sushi.timeline.v1\n" + ndjson(
            {"v": 1, "ts_ns": 0, "dur_ns": 2000, "lane": "gpu", "event": "gpu.pass"},
            {"v": 1, "ts_ns": 500, "dur_ns": 100, "lane": "cpu", "event": "gpu.dispatch", "meta": {"kernel": "other lane"}})
        rec = parsed(text, "timeline.jsonl")
        self.assertEqual(row(rec["attribution"], "gpu.pass")["value"], 0.002)

    def test_split_passes_without_a_pass_returns_the_rows(self):
        # The gate's off side: every vulkan-trace, sushi and plain Chrome receipt
        # has no gpu.pass, so the rows flow through exactly as collected.
        spans = [("gpu", "gemm", 0.0, 100.0), ("gpu", "gemm", 200.0, 50.0),
                 ("cpu", "read", 5.0, 40.0)]
        self.assertEqual(xray._split_passes(list(spans)), spans)

    def test_split_passes_dead_pass_never_splits(self):
        # A zero-duration or non-finite pass holds no dispatch time to subtract.
        for dead in (("gpu", "gpu.pass", 0.0, 0.0), ("gpu", "gpu.pass", float("nan"), 100.0)):
            spans = [dead, ("gpu", "gemm", 10.0, 100.0)]
            self.assertEqual(xray._split_passes(list(spans)), spans)

    def test_split_passes_only_cuts_the_pass_track(self):
        spans = [("gpu", "gpu.pass", 0.0, 2000.0), ("gpu", "gemm", 100.0, 300.0),
                 ("cpu", "read", 0.0, 50.0)]
        out = xray._split_passes(spans)
        self.assertIn(("cpu", "read", 0.0, 50.0), out)
        self.assertIn(("gpu", "gemm", 100.0, 300.0), out)
        self.assertIn(("gpu", "gpu.pass outside dispatches", 400.0, 1600.0), out)
        self.assertNotIn(("gpu", "gpu.pass", 0.0, 2000.0), out)

    def test_sushi_timeline_gpu_waits_are_shown_but_not_busy(self):
        text = "# sushi.timeline.v1\n" + ndjson(
            {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch", "meta": {"kernel": "gemm"}},
            {"v": 1, "ts_ns": 4000, "dur_ns": 5000, "lane": "gpu", "event": "gpu.wait_slab"},
            {"v": 1, "ts_ns": 9000, "dur_ns": 1000, "lane": "gpu", "event": "gpu.idle"})
        rec = parsed(text, "timeline.jsonl")
        (gpu,) = rec["timeline"]
        self.assertEqual((gpu["busy_ms"], gpu["wall_ms"], gpu["busy_pct"]), (0.004, 0.01, 40.0))
        self.assertEqual(rec["headroom"][0]["value"], 40.0)
        self.assertEqual(row(rec["attribution"], "gpu.wait_slab")["share"], 0.5)

    def test_sushi_timeline_partial_counter_meta_flags(self):
        text = "# sushi.timeline.v1\n" + ndjson(
            {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "q8_proj", "tg": [256, 1, 1], "pso_max_threads": 1024}},
            {"v": 1, "ts_ns": 4000, "dur_ns": 2000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "rms_norm"}})
        rec = parsed(text, "timeline.jsonl")
        self.assertEqual((rec["meta"]["dispatches"], rec["meta"]["counter_meta_dispatches"]), (2, 1))
        self.assertTrue(any("evidence is partial" in f for f in rec["flags"]), rec["flags"])

    def test_chrome_trace_spans_pairs_and_track_names(self):
        rec = parsed(CHROME_TRACE, "stream.pftrace.json")
        self.assertEqual((rec["tool"], rec["kind"]), ("chrome-trace", "trace-events"))
        tracks = {t["track"]: t for t in rec["timeline"]}
        self.assertEqual(sorted(tracks), ["GPU", "decode"])  # process name, else the category
        self.assertEqual((tracks["GPU"]["spans"], tracks["GPU"]["busy_ms"], tracks["GPU"]["wall_ms"]),
                         (2, 0.006, 0.006))  # [0,4] and [2,6] us overlap: 6 us covered, 8 us of span time
        self.assertEqual(row(rec["attribution"], "qkv_gemm")["value"], 0.008)
        self.assertEqual((tracks["decode"]["spans"], tracks["decode"]["busy_ms"]), (1, 0.003))
        self.assertEqual(row(rec["attribution"], "sample")["component"], "host")
        self.assertEqual(rec["flags"], ["1 begin events without an end: those spans are not counted"])

    def test_chrome_trace_as_a_bare_event_list(self):
        rec = parsed(CHROME_TRACE["traceEvents"], "trace.json")
        self.assertEqual(rec["kind"], "trace-events")
        self.assertIsNone(parsed([{"not": "a trace"}], "list.json"))
        self.assertIsNone(parsed([1, 2, 3], "numbers.json"))

    def test_cuda_profile_timeline_summary(self):
        rec = parsed(CUDA_PROFILE)
        self.assertEqual((rec["tool"], rec["kind"]), ("cuda-xray", "profile"))
        fa = row(rec["attribution"], "flash_attn")
        self.assertEqual((fa["value"], fa["share"]), (6.0, 0.6))
        self.assertEqual(row(rec["attribution"], "rmsnorm")["share"], 0.1)  # falls back to the raw share
        self.assertEqual(row(rec["attribution"], "memcpy HtoD")["share"], 0.05)
        no_share = {**CUDA_PROFILE, "timeline": {"memory_ops": [{"name": "memset", "total_us": 9.0, "calls": 1}]}}
        self.assertNotIn("share", row(parsed(no_share)["attribution"], "memset"))  # unknown, not a measured 0%
        (gpu,) = rec["timeline"]
        self.assertEqual((gpu["spans"], gpu["busy_ms"], gpu["wall_ms"], gpu["busy_pct"]), (60, 7.5, 10.0, 75.0))
        heads = {h["label"]: h for h in rec["headroom"]}
        self.assertEqual(heads["GPU busy in the trace span"]["value"], 75.0)
        self.assertEqual(heads["SOL headroom flash_attn"]["value"], 55.0)  # the most saturated axis
        self.assertEqual(rec["flags"], ["ncu needs CAP_SYS_ADMIN"])

    def test_cuda_profile_warp_stalls(self):
        stalls = [{"stall": "long_scoreboard", "unit": "%", "value": 41.2},
                  {"stall": "barrier", "unit": "%", "value": 12.0},
                  {"stall": "imc_miss", "unit": "sample", "value": 9000.0}]
        rec = parsed({**CUDA_PROFILE, "kernel_metrics": {"ok": True, "kernels": [
            {"kernel": "void flash_attn<float>(...)", "short_name": "flash_attn", "sol_bw_pct": 40.0,
             "sol_memory_pct": 55.0, "achieved_occupancy_pct": 25.0, "l1_hit_pct": 12.5, "l2_hit_pct": 80.0,
             "dram_bytes": 2.5e9, "top_stalls": stalls}]}})
        stall = row(rec["attribution"], "flash_attn warp stall")
        self.assertEqual((stall["value"], stall["unit"]), (41.2, "%"))  # % units win over raw sample counts
        self.assertIn("long_scoreboard 41.2%", stall["note"])
        self.assertIn("barrier 12%", stall["note"])
        self.assertNotIn("sample", stall["note"])
        self.assertIn("DRAM/L2 latency", stall["note"])
        self.assertEqual([f for f in rec["flags"] if "dominant warp stall" in f],
                         ["flash_attn warp stall: dominant warp stall long_scoreboard 41.2% — "
                          "DRAM/L2 latency exposed — coalesce, prefetch or double-buffer loads"])
        note = {h["label"]: h for h in rec["headroom"]}["SOL headroom flash_attn"]["note"]
        self.assertIn("occupancy 25.0%", note)
        self.assertIn("L1 hit 12.5%", note)
        self.assertIn("L2 hit 80.0%", note)
        self.assertIn("2.5 GB moved", note)

    def test_cuda_profile_warp_stall_edges(self):
        # healthy mix: no flag at 20% (below threshold), none for selected/drain even at 40%
        calm = parsed({**CUDA_PROFILE, "kernel_metrics": {"ok": True, "kernels": [
            {"kernel": "rmsnorm", "short_name": "rmsnorm",
             "top_stalls": [{"stall": "selected", "value": 40.0, "unit": "%"},
                            {"stall": "wait", "value": 20.0, "unit": "%"}]}]}})
        self.assertEqual(row(calm["attribution"], "rmsnorm warp stall")["value"], 40.0)
        self.assertEqual(calm["flags"], CUDA_PROFILE["warnings"])
        # boundary: 25.0% flags, 24.9% does not
        for value, flagged in ((25.0, True), (24.9, False)):
            rec = parsed({**CUDA_PROFILE, "kernel_metrics": {"ok": True, "kernels": [
                {"kernel": "k", "short_name": "k",
                 "top_stalls": [{"stall": "barrier", "value": value, "unit": "%"}]}]}})
            self.assertEqual(bool([f for f in rec["flags"] if "dominant warp stall" in f]), flagged)
        # summary-only receipt: no per-kernel rows, top-level top_stalls still surface
        only_summary = parsed({**CUDA_PROFILE, "kernel_metrics": {"ok": True, "kernels": [],
                               "top_stalls": [{"stall": "lg_throttle", "value": 30.0, "unit": "%"}]}})
        self.assertEqual(row(only_summary["attribution"], "primary kernel warp stall")["value"], 30.0)
        self.assertTrue(any("coalesce to 128-bit" in f for f in only_summary["flags"]))
        # no stall counters: no new rows, existing assertions in test_cuda_profile_timeline_summary still hold
        bare = parsed(CUDA_PROFILE)
        self.assertNotIn("warp stall", [r["label"] for r in bare["attribution"]])
        # malformed bodies never raise: kernel_metrics not a dict, stall entries without a
        # stall name, boolean values, duplicate kernel names that --diff would otherwise sum
        for bad_ncu in ("bad", True, [1, 2]):
            broken = parsed({**CUDA_PROFILE, "kernel_metrics": bad_ncu})
            self.assertNotIn("warp stall", [r["label"] for r in broken["attribution"]])
        no_name = parsed({**CUDA_PROFILE, "kernel_metrics": {"ok": True, "kernels": [
            {"kernel": "k", "short_name": "k",
             "top_stalls": [{"value": 1.0, "unit": "%"}, {"stall": "wait", "value": True, "unit": "%"}]}]}})
        self.assertIn("? 1%", row(no_name["attribution"], "k warp stall")["note"])
        dup = parsed({**CUDA_PROFILE, "kernel_metrics": {"ok": True, "kernels": [
            {"id": "0", "kernel": "void t<float>(...)", "short_name": "t",
             "top_stalls": [{"stall": "wait", "value": 10.0, "unit": "%"}]},
            {"id": "1", "kernel": "void t<int>(...)", "short_name": "t",
             "top_stalls": [{"stall": "barrier", "value": 15.0, "unit": "%"}]}]}})
        stall_labels = [r["label"] for r in dup["attribution"] if "warp stall" in r["label"]]
        self.assertEqual(sorted(stall_labels), ["t warp stall", "t warp stall [1]"])  # distinct diff keys
        # string and boolean SOL fields never reach max(): a receipt with "55" parses without a raise
        # and the numeric axis still produces the headroom row
        str_sol = parsed({**CUDA_PROFILE, "kernel_metrics": {"ok": True, "kernels": [
            {"kernel": "k", "short_name": "k", "sol_bw_pct": "55", "sol_memory_pct": 55.0,
             "sol_compute_pct": True, "top_stalls": []}]}})
        self.assertEqual({h["label"] for h in str_sol["headroom"] if h["label"].startswith("SOL")},
                         {"SOL headroom k"})

    def test_metal_dispatch_profile_receipt(self):
        receipt = {"schema_version": "metal_xray.dispatch_profile.v1", "profiler": "dyld_dispatch_swizzle",
                   "attribution_mode": "exact_per_op", "exact_dispatch_ratio": 1.0,
                   "device_name": "Apple M2 Max",
                   "chip": {"chip_id": "m2_max", "gpu_cores": 38, "max_tg_mem_kb": 32.0},
                   "total_gpu_ms": 41.5, "total_dispatches": 64,
                   "kernels": [{"name": "matmul", "gpu_ms": 30.4, "share_pct": 73.25, "calls": 64,
                                "avg_us": 475.0, "avg_tgs_per_call": 2.38, "static_tg_bytes": 4096,
                                "max_threads_per_tg": 1024, "tg_occupancy_tier": "4,096 B (4 TG/c)"}]}
        rec = parsed(receipt)
        self.assertEqual((rec["tool"], rec["kind"]), ("metal-xray", "dispatch-profile"))
        row_ = row(rec["attribution"], "matmul")
        self.assertEqual((row_["value"], row_["unit"], row_["share"]), (30.4, "ms", 0.7325))
        self.assertIn("4096 B static TG", row_["note"])
        self.assertEqual(rec["headroom"], [])  # no under-filled kernel: no grid-fill row
        (tl,) = rec["timeline"]
        self.assertEqual((tl["spans"], tl["busy_ms"]), (64, 41.5))
        self.assertEqual(rec["flags"], [])
        # the producer's own finding: under-filled grid, and a threadgroup that blocks a core
        flagged = parsed({**receipt, "kernels": [
            {"name": "matmul", "gpu_ms": 30.4, "share_pct": 73.25, "calls": 64, "avg_tgs_per_call": 2.38,
             "static_tg_bytes": 20480, "tg_occupancy_tier": "20,480 B (1 TG/c)", "low_grid_warning": True}]})
        self.assertEqual(flagged["headroom"][0]["ceiling"], 38)
        self.assertTrue(any("under-filled grid" in f for f in flagged["flags"]))
        self.assertTrue(any("occupancy ceiling" in f for f in flagged["flags"]))

    def test_metal_dispatch_profile_malformed(self):
        # a receipt with no kernels, a string chip and string counters parses without a raise
        rec = parsed({"schema_version": "metal_xray.dispatch_profile.v1", "chip": "m2_max",
                      "total_gpu_ms": "41.5", "attribution_mode": "cb_weighted",
                      "kernels": [{"name": "k", "gpu_ms": "30.4", "avg_tgs_per_call": "2.38",
                                   "static_tg_bytes": "4096", "low_grid_warning": True}]})
        self.assertEqual(rec["attribution"], [])
        self.assertEqual(rec["headroom"], [])
        self.assertEqual(rec["timeline"], [])
        self.assertIn("no kernel rows in the receipt", rec["flags"])
        self.assertTrue(any("cb_weighted" in f for f in rec["flags"]))
        self.assertFalse(any("under-filled grid" in f for f in rec["flags"]))
        # a string "true"/"false" is not the producer's boolean: it invents no finding
        for text in ("true", "false", 1, ""):
            rec = parsed({"schema_version": "metal_xray.dispatch_profile.v1",
                          "chip": {"gpu_cores": 38}, "total_gpu_ms": 10.0,
                          "kernels": [{"name": "k", "gpu_ms": 10.0, "avg_tgs_per_call": 1.0,
                                       "low_grid_warning": text}]})
            self.assertEqual(rec["headroom"], [])
            self.assertFalse(any("under-filled grid" in f for f in rec["flags"]))
        # a dispatch count that is not a number leaves the span count empty, not a string
        rec = parsed({"schema_version": "metal_xray.dispatch_profile.v1", "chip": {"gpu_cores": 38},
                      "total_gpu_ms": 10.0, "total_dispatches": "64",
                      "kernels": [{"name": "k", "gpu_ms": 10.0, "avg_tgs_per_call": 1.0}]})
        self.assertIsNone(rec["timeline"][0]["spans"])

    def test_cuda_trace_analysis_hotspots(self):
        rec = parsed(CUDA_TRACE)
        self.assertEqual(rec["kind"], "trace-analysis")
        self.assertEqual(row(rec["attribution"], "flash_attn")["share"], 0.6)
        self.assertEqual(row(rec["attribution"], "rmsnorm")["share"], 0.08)  # app share wins when measured
        self.assertIn("source matched", row(rec["attribution"], "flash_attn")["note"])
        self.assertIn("not matched", row(rec["attribution"], "rmsnorm")["note"])
        self.assertEqual(rec["flags"], ["GPU idle 25.0% of the trace span (gaps between kernels)"])


class Ane(unittest.TestCase):
    def test_time_summary_tail_and_throughput(self):
        rec = parsed(ANE_TIME, "run.log")
        self.assertEqual((rec["tool"], rec["kind"]), ("ane-run", "exec-time"))
        (t,) = rec["timeline"]
        self.assertEqual((t["track"], t["label"], t["spans"], t["busy_ms"], t["median_us"], t["p99_us"]),
                         ("ane", "exec", 40, 440.0, 10500.0, 20000.0))
        execs = row(rec["attribution"], "exec")
        self.assertEqual((execs["component"], execs["value"], execs["unit"]), ("ane", 10.5, "ms/call"))
        self.assertNotIn("share", execs)
        self.assertEqual(row(rec["attribution"], "pipeline throughput")["value"], 90.9)
        (head,) = rec["headroom"]  # 1000/11.0 against 1000/10.0
        self.assertEqual((head["value"], head["ceiling"], head["unit"], head["prov"]),
                         (90.91, 100.0, "calls/s", "modeled"))
        self.assertEqual(rec["flags"], ["exec: p99 20 ms is 1.9x the median 10.5 ms — tail latency"])

    def test_one_line_per_program_gets_shares(self):
        rec = parsed(ANE_PROGRAMS, "encoder.log")
        self.assertEqual([(a["label"], a["value"], a["share"]) for a in rec["attribution"]],
                         [("prog_000", 6.0, 0.75), ("prog_001", 2.0, 0.25)])
        self.assertEqual(rec["headroom"], [])  # one sample each: no mean, no ceiling
        self.assertEqual(rec["timeline"][0]["busy_ms"], None)

    def test_many_summaries_show_the_slowest_sixteen(self):
        line = ("prog_{i:03d} exec ms over 1 calls: min {v}.000 p10 {v}.000 p25 {v}.000 median {v}.000 "
                "p75 {v}.000 p90 {v}.000 p99 {v}.000 max {v}.000\n")
        rec = parsed("".join(line.format(i=i, v=i + 1) for i in range(20)), "encoder.log")
        self.assertEqual(len(rec["timeline"]), 16)
        self.assertEqual(rec["attribution"][0]["label"], "prog_019")
        self.assertIn("20 exec summaries in the log; the 16 slowest are shown", rec["flags"])

    def test_raw_series_uses_ane_run_quantile_indices(self):
        ns = [1_000_000 * v for v in (5, 1, 4, 2, 3, 9, 8, 7, 6, 10)]
        rec = parsed("\n".join(map(str, ns)) + "\n", "raw.txt")
        self.assertEqual((rec["tool"], rec["kind"]), ("ane-run", "exec-time-raw"))
        (t,) = rec["timeline"]  # lat[n/2] = 6 ms, lat[n*99/100] = 10 ms, as tools/ane-run.c indexes them
        self.assertEqual((t["spans"], t["busy_ms"], t["median_us"], t["p99_us"]), (10, 55.0, 6000.0, 10000.0))
        self.assertEqual(rec["headroom"][0]["ceiling"], 1000.0)
        self.assertIn("exec time drifts +166.7% from the first half of the calls to the second", rec["flags"][0])

    def test_a_steady_raw_series_has_no_drift_flag_and_one_number_is_not_a_series(self):
        self.assertEqual(parsed("1000000\n1000001\n1000000\n1000001\n", "raw.txt")["flags"], [])
        self.assertIsNone(parsed("1000000\n", "raw.txt"))

    def test_a_zero_first_half_is_flagged_not_passed_as_steady(self):
        # A wedged sampler reporting 0 ns in the first half used to skip the
        # drift check silently (`if first and ...`), reading as steady.
        rec = parsed("0\n0\n5000000\n5000000\n", "raw.txt")
        self.assertTrue(any("0 ms mean" in f and "drift is not measurable" in f for f in rec["flags"]))

    def test_an_all_zero_series_is_flagged_too(self):
        rec = parsed("0\n0\n0\n0\n", "raw.txt")
        self.assertTrue(any("0 ms mean" in f for f in rec["flags"]))

    def test_a_zero_second_half_still_reports_drift(self):
        # second mean 0 against a nonzero first mean drifts -100%; the elif
        # must keep that visible rather than swallow it.
        rec = parsed("5000000\n5000000\n0\n0\n", "raw.txt")
        self.assertTrue(any("drifts -100.0%" in f for f in rec["flags"]))

    def test_benchmark_splits_the_ane_from_the_host(self):
        rec = parsed(HWXC_BENCH)
        self.assertEqual((rec["tool"], rec["kind"]), ("mil-hwxc", "benchmark"))
        submit = row(rec["attribution"], "add (program-0.anec) submit")
        self.assertEqual((submit["component"], submit["value"], submit["share"]), ("ane", 1.5, 0.75))  # 1.5 of 2.0 ms
        transfer = row(rec["attribution"], "add (program-0.anec) transfer")
        self.assertEqual((transfer["component"], transfer["value"], transfer["share"]), ("host", 0.2, 0.1))
        self.assertEqual(row(rec["attribution"], "add (program-0.anec) readback")["share"], 0.05)
        self.assertEqual(row(rec["attribution"], "end to end")["value"], 2.0)
        self.assertEqual(rec["timeline"][0]["spans"], 4)
        self.assertEqual(rec["meta"]["kernel"], "7.2.11")


class Compile(unittest.TestCase):
    def test_plan_lists_programs_and_task_descriptors(self):
        rec = parsed(HWXC_PLAN)
        self.assertEqual((rec["tool"], rec["kind"]), ("mil-hwxc", "plan"))
        conv = row(rec["compile"], "conv (program-1.anec)")
        self.assertEqual((conv["target"], conv["value"], conv["unit"]), ("ane", 7, "TDs"))
        self.assertEqual(conv["note"], "encoder h13-conv, 1 in / 1 out, 65536 B surfaces")
        self.assertEqual(rec["meta"], {"programs": 2, "schedule": "per-op", "task_descriptors": 8})
        self.assertEqual(rec["flags"], ["dry-run plan: no device calls were made"])

    def test_compile_line(self):
        rec = parsed("compiled target=H13 artifacts=3 format=anec output=build/add\n", "compile.log")
        self.assertEqual((rec["tool"], rec["kind"]), ("mil-hwxc", "compile"))
        (c,) = rec["compile"]
        self.assertEqual((c["label"], c["value"], c["unit"], c["note"]),
                         ("mil-hwxc H13", 3, "artifacts", "format anec, output build/add"))
        self.assertEqual(parsed("compiled target=H16G artifacts=1 output=o\n", "c.log")["compile"][0]["note"],
                         "output o")

    def test_shaderdb_summary(self):
        rec = parsed(SHADERDB_TEXT, "shaderdb.log")
        self.assertEqual({c["label"]: c["value"] for c in rec["compile"]}, {
            "unique shaders": 2, "spill-free shaders": 1, "spill and fill ops, all shaders": 13,
            "largest register count": 67, "largest scratch": 8192,
            "ALU instructions, all shaders": 3410, "worst occupancy": 25.0})


# mil-hwx-compiler emits `mil-hwxc.h<T>-anec-package.v<N>` manifests for real
# `--format anec` compiles. The shape below mirrors the committed v1 research
# manifest (add -> mul chain sharing the `sum` intermediate); the committed
# tests/fixtures/xray/ane-package-v2.json is a real v2 compiler manifest.
ANEC_PACKAGE_V1 = {
    "schema": "mil-hwxc.h13-anec-package.v1", "target": "H13", "artifactFormat": "anec",
    "dispatchPlan": [0, 1], "intermediates": ["sum"],
    "programs": [
        {"file": "program-0.anec", "operation": "add", "encoder": "h13-oracle-parity",
         "taskDescriptors": 1, "bytes": 20992, "constantBytes": 16384, "scratchBytes": 0,
         "inputs": [{"allocationBytes": 16384, "logicalBytes": 128, "name": "a"},
                    {"allocationBytes": 16384, "logicalBytes": 128, "name": "b"}],
         "outputs": [{"allocationBytes": 16384, "logicalBytes": 128, "name": "sum",
                      "role": "intermediate"}]},
        {"file": "program-1.anec", "operation": "mul", "encoder": "h13-oracle-parity",
         "taskDescriptors": 1, "bytes": 20992, "constantBytes": 16384, "scratchBytes": 0,
         "inputs": [{"allocationBytes": 16384, "logicalBytes": 128, "name": "sum",
                     "role": "intermediate"},
                    {"allocationBytes": 16384, "logicalBytes": 128, "name": "b"}],
         "outputs": [{"allocationBytes": 16384, "logicalBytes": 128, "name": "y"}]}],
    "tensors": {"a": {"role": "input", "logicalBytes": 128},
                "b": {"role": "input", "logicalBytes": 128},
                "sum": {"role": "intermediate", "logicalBytes": 128},
                "y": {"role": "output", "logicalBytes": 128}},
}


class AnecPackage(unittest.TestCase):
    def test_v1_package_lists_programs_op_counters(self):
        rec = parsed(ANEC_PACKAGE_V1)
        self.assertEqual((rec["tool"], rec["kind"]), ("mil-hwxc", "anec-package"))
        self.assertEqual([c["label"] for c in rec["compile"]],
                         ["add (program-0.anec)", "mul (program-1.anec)"])
        self.assertEqual([(c["target"], c["value"], c["unit"]) for c in rec["compile"]],
                         [("ane", 1, "TDs"), ("ane", 1, "TDs")])
        self.assertEqual(rec["meta"]["dispatch_plan"], [0, 1])
        self.assertEqual(rec["meta"]["intermediates"], 1)
        self.assertEqual((rec["meta"]["programs"], rec["meta"]["task_descriptors"]), (2, 2))

    def test_v2_real_manifest_parses(self):
        path = Path(__file__).parent / "fixtures" / "xray" / "ane-package-v2.json"
        rec = xray.parse(str(path))
        self.assertEqual((rec["tool"], rec["kind"]), ("mil-hwxc", "anec-package"))
        (c,) = rec["compile"]
        self.assertEqual((c["label"], c["value"], c["unit"]), ("matmul (program-0.anec)", 1, "TDs"))
        self.assertIn("h13-source-qualified", c["note"])
        self.assertEqual(rec["meta"]["encoder"], "h13-source-qualified")
        # the real matvec manifest bakes 512 KiB of constants into a 516 KiB
        # program and pads 2 KiB of logical tensors to 64 KiB of surfaces
        self.assertEqual([h["label"] for h in rec["headroom"]],
                         ["constant share of package", "surface allocation expansion"])
        self.assertEqual(rec["headroom"][0]["value"], 99.1)
        self.assertEqual(rec["headroom"][1]["value"], 32.0)

    def test_scratch_workspace_is_flagged(self):
        pkg = {**ANEC_PACKAGE_V1,
               "programs": [{**ANEC_PACKAGE_V1["programs"][0], "scratchBytes": 65536}]}
        rec = parsed(pkg)
        self.assertEqual(rec["flags"],
                         ["1 of 1 programs carry scratch workspace (65536 B SRAM-resident spill space)"])

    def test_missing_fields_are_unknowns_not_zeros(self):
        pkg = {**ANEC_PACKAGE_V1,
               "programs": [{"file": "program-0.anec", "operation": "nop",
                             "inputs": [], "outputs": []}]}
        rec = parsed(pkg)
        (u,) = rec["evidence"]["unknowns"]
        self.assertEqual(u["values"], ["encoder", "taskDescriptors"])

    def test_top_level_v2_shape_without_a_programs_list(self):
        rec = parsed({"schema": "mil-hwxc.h13-anec-package.v2", "operation": "ln",
                      "file": "program-0.anec", "encoder": "h14-oracle",
                      "taskDescriptors": 3, "bytes": 1000, "constantBytes": 500,
                      "inputs": [], "outputs": []})
        self.assertEqual((rec["kind"], rec["compile"][0]["label"]), ("anec-package", "ln (program-0.anec)"))


# HK_FRAME_ANATOMY grammar per mesa src/asahi/vulkan/hk_frame_anatomy.c:
# "# hk frame anatomy" header, S/R/C stream records, flush-time
# bar=/ts=/ts_ns=/<dur|vtx|gap|frg|total>_us tails, "# end" summary. The
# committed tests/fixtures/xray/hk-anatomy.log mirrors it verbatim.
class HkAnatomy(unittest.TestCase):
    FIXTURE = Path(__file__).parent / "fixtures" / "xray" / "hk-anatomy.log"

    def test_real_fixture_parses(self):
        rec = xray.parse(str(self.FIXTURE))
        self.assertEqual((rec["tool"], rec["kind"]), ("honeykrisp", "frame-anatomy"))
        self.assertEqual((rec["meta"]["chip"], rec["meta"]["chip_id"]), ("G17C", "0x6763"))
        self.assertEqual((rec["meta"]["submits"], rec["meta"]["streams"]), (2, 3))
        self.assertEqual((rec["meta"]["compute_streams"], rec["meta"]["render_streams"]), (2, 1))
        self.assertEqual(rec["meta"]["matrix_streams"], 1)
        self.assertEqual((rec["meta"]["dispatches"], rec["meta"]["programs"]), (8, 5))
        self.assertEqual(rec["meta"]["stream_time_us"], 453.4)  # 91.3 + 32.1 + 330.0

    def test_nax_streams_flagged_and_program_counters(self):
        rec = xray.parse(str(self.FIXTURE))
        self.assertTrue(any("NAX" in a["label"] or "NAX" in (a.get("note") or "")
                            for a in rec["attribution"]))
        nax = next(h for h in rec["headroom"] if h["label"] == "NAX matrix stream share")
        self.assertEqual(nax["value"], 50.0)  # 1 of 2 compute streams
        prog = row(rec["attribution"], "cs program 4af20c91")
        self.assertEqual((prog["value"], prog["unit"]), (4120, "instrs"))
        self.assertIn("48 gprs", prog["note"])
        self.assertIn("NAX", prog["note"])
        spill = row(rec["attribution"], "cs program 91e0d755")
        self.assertIn("12 spill-ops, 1024 B scratch", spill["note"])
        self.assertTrue(any("register pressure" in f for f in rec["flags"]))
        self.assertTrue(any("NAX matrix engine" in f for f in rec["flags"]))
        # vertex programs carry no :sc tail — parsed anyway, scratch is an
        # explicit unknown, never a silent zero
        vs = row(rec["attribution"], "vs program e5f6a7b8")
        self.assertIn("scratch not reported", vs["note"])

    def test_stream_timings_become_spans(self):
        rec = xray.parse(str(self.FIXTURE))
        self.assertEqual({t["track"] for t in rec["timeline"]}, {"gpu"})
        names = [a["label"] for a in rec["attribution"] if "stream" in a["label"]]
        self.assertTrue(any("compute stream s2.0.9 [NAX]" == n for n in names))

    def test_sliced_log_needs_two_records(self):
        lines = self.FIXTURE.read_text().splitlines()
        body = "\n".join(ln for ln in lines if not ln.startswith("#"))
        rec = parsed(body, "anatomy-part.log")
        self.assertEqual(rec["kind"], "frame-anatomy")
        self.assertIsNone(rec["meta"].get("chip"))  # header sliced away
        one = next(ln for ln in lines if ln.startswith("C "))
        self.assertIsNone(parsed(one + "\n", "one.log"))

    def test_submit_failures_and_ring_loss_flag(self):
        bad = ("\n".join(self.FIXTURE.read_text().splitlines()[:9]) + "\n"
               "S s=4 q=9 pt=90 cmds=3 recs=1 dropped=2 cpu_ns=100 result=-4\n"
               "C s=4 cb=0 i=1 dispatches=1 api=1 flushes=0 merged=0 imm=0 rq=0 matrix=0 "
               "scratch=- bar=v-,c- ts=p- ts_ns=1,2 dur_us=1.0\n"
               "# end submits=43 sampled=12 unretired=1 notes=3 dropped=2\n")
        rec = parsed(bad, "anatomy-bad.log")
        self.assertTrue(any("result=-4" in f for f in rec["flags"]))
        self.assertTrue(any("dropped 2 anatomy record" in f for f in rec["flags"]))
        self.assertTrue(any("ring lost records" in f for f in rec["flags"]))

    def test_zero_timestamps_never_make_bogus_spans(self):
        # ts_ns=0 is "not written" per the emitter — a missing stamp must drop
        # its stage, not read as epoch 0 and emit a multi-second span.
        log = (
            "C s=1 cb=0 i=0 dispatches=1 api=1 flushes=0 merged=0 imm=0 rq=0 "
            "matrix=0 scratch=- ts=p- ts_ns=0,40211480121 dur_us=1.0\n"
            "C s=1 cb=0 i=1 dispatches=1 api=1 flushes=0 merged=0 imm=0 rq=0 "
            "matrix=0 scratch=- ts=-p ts_ns=40211480121,0 dur_us=1.0\n"
            "R s=1 cb=1 i=0 fb=64x64x1 ms=1 tile=32x32 tib=64B draws=1 api=1 "
            "pass=.. flags=0x0 ts=--pp ts_ns=0,0,40213100000,40213330000 "
            "total_us=10.0\n"
            "R s=1 cb=1 i=1 fb=64x64x1 ms=1 tile=32x32 tib=64B draws=1 api=1 "
            "pass=.. flags=0x0 ts=pp-- ts_ns=40214000000,40214050000,0,0 "
            "total_us=5.0\n")
        rec = parsed(log, "anatomy-zero-ts.log")
        labels = [a["label"] for a in rec["attribution"]]
        # both compute streams have a zeroed stamp — neither emits a span
        self.assertNotIn("compute stream s1.0.0", labels)
        self.assertNotIn("compute stream s1.0.1", labels)
        # vertex-only and frag-only renders still emit their valid stage span
        frag = row(rec["attribution"], "render stream s1.1.0")
        self.assertAlmostEqual(frag["value"], 0.23, places=4)  # 230 us, not ~40 s from epoch 0
        vtx = row(rec["attribution"], "render stream s1.1.1")
        self.assertAlmostEqual(vtx["value"], 0.05, places=4)  # vtx stage kept, frag 0s dropped

    def test_unmodeled_fields_land_in_evidence(self):
        rec = xray.parse(str(self.FIXTURE))
        ev = rec["evidence"]
        unk = {u["what"]: u["values"] for u in ev["unknowns"]}
        self.assertIn("unmodeled anatomy record fields", unk)
        for field in ("pass", "flags", "rt0", "z", "area", "bar"):
            self.assertIn(field, unk["unmodeled anatomy record fields"])
        # pre= precompute dispatches record verbatim as observations
        obs = [o for o in ev["observations"] if o["what"] == "precompute dispatch"]
        self.assertTrue(obs)
        self.assertIn("program 1: 2 dispatch(es), 256 threads", obs[0]["values"])
        # vs= tails emit no :sc — the absent scratch counter is an unknown
        self.assertIn("e5f6a7b8", unk["program scratch bytes not emitted"])

    def test_dedup_aggregates_launch_counters(self):
        log = (
            "C s=1 cb=0 i=0 dispatches=1 api=1 flushes=0 merged=0 imm=0 rq=0 "
            "matrix=0 scratch=- cs=aa112233:d1:i100:g10:t64:sp0:sc0:n128:w4:x0\n"
            "C s=1 cb=0 i=1 dispatches=1 api=1 flushes=0 merged=0 imm=0 rq=0 "
            "matrix=0 scratch=- cs=aa112233:d2:i100:g10:t64:sp0:sc0:n64:w2:x1\n"
            "R s=1 cb=1 i=0 fb=64x64x1 ms=1 tile=32x32 tib=64B draws=1 api=1 "
            "pass=.. flags=0x0 fs=bb445566:d1:i50:g8:t32:sp0:sc0:ss0\n"
            "R s=1 cb=1 i=1 fb=64x64x1 ms=1 tile=32x32 tib=64B draws=1 api=1 "
            "pass=.. flags=0x0 fs=bb445566:d2:i50:g8:t32:sp0:sc0:ss1\n")
        rec = parsed(log, "anatomy-dedup.log")
        cs = row(rec["attribution"], "cs program aa112233")
        self.assertIn("3 draws", cs["note"])
        self.assertIn("192 thr x 6 grp, indirect x1", cs["note"])  # 128+64, 4+2, 0+1
        fs = row(rec["attribution"], "fs program bb445566")
        self.assertIn("sample-shading x1", fs["note"])  # any ss=1 occurrence


class Malformed(unittest.TestCase):
    """A recognized receipt with a stray field still reports; it does not fall into `skipped`."""

    def test_cuda_profile_with_a_string_chip_and_no_timeline(self):
        rec = parsed({"schema": "cuda-xray-profile/1", "chip": "rtx_5090", "timeline": None,
                      "kernel_metrics": {"kernels": [None]}})
        self.assertEqual((rec["kind"], rec["meta"]["chip"], rec["attribution"], rec["timeline"]),
                         ("profile", "rtx_5090", [], []))
        rec = parsed({**CUDA_PROFILE, "timeline": {"top_kernels": [None, {"short_name": "k", "total_us": None}]}})
        self.assertEqual((rec["attribution"], rec["evidence"]["unknowns"][0]["values"]), ([], ["k"]))

    def test_a_null_program_entry_is_ignored(self):
        plan = parsed({**HWXC_PLAN, "programs": [None, HWXC_PLAN["programs"][1]]})
        self.assertEqual([c["label"] for c in plan["compile"]], ["conv (program-1.anec)"])
        bench = parsed({**HWXC_BENCH, "programs": [None], "endToEnd": None})
        self.assertEqual((bench["kind"], bench["attribution"]), ("benchmark", []))
        self.assertEqual(parsed({**CUDA_TRACE, "hotspots": None})["attribution"], [])

    def test_zero_exec_times_do_not_divide(self):
        rec = parsed("\n".join(["0"] * 30 + ["5000000"]) + "\n", "raw.txt")
        self.assertEqual((rec["timeline"][0]["median_us"], rec["timeline"][0]["p99_us"]), (0.0, 5000.0))
        self.assertEqual(rec["headroom"], [])  # the fastest call took no time: no calls/s ceiling
        self.assertEqual(rec["flags"], [])  # no tail ratio against a zero median, no drift from a zero first half

    def test_a_negative_span_covers_no_time(self):
        rec = parsed({"traceEvents": [{"ph": "X", "pid": 1, "cat": "gpu", "name": "k", "ts": 10.0, "dur": -4.0}]})
        self.assertEqual((rec["timeline"][0]["spans"], rec["timeline"][0]["busy_ms"]), (1, 0.0))

    def test_a_raw_exec_time_past_the_float_range_is_dropped_not_a_crash(self):
        # int(line) keeps every digit: v / 1e6 raised OverflowError on a whole
        # number past the float range and killed the whole parse.
        rec = parsed(str(10 ** 400) + "\n" + "\n".join(["100"] * 30) + "\n", "raw.txt")
        (t,) = rec["timeline"]
        self.assertEqual((t["spans"], t["median_us"]), (30, 0.1))
        self.assertEqual(parsed(str(10 ** 400) + "\n" + str(10 ** 400) + "\n", "raw.txt")["timeline"], [])

    def test_stall_and_dram_numbers_past_the_float_range_render_their_digits(self):
        huge = 10 ** 400
        k = {**CUDA_PROFILE["kernel_metrics"]["kernels"][0], "dram_bytes": huge,
             "top_stalls": [{"stall": "long_scoreboard", "value": huge, "unit": "%"}]}
        rec = parsed({**CUDA_PROFILE, "kernel_metrics": {"ok": True, "kernels": [k]}})
        sol = [h for h in rec["headroom"] if "SOL headroom" in h["label"]][0]
        self.assertIn(str(huge), sol["note"])  # _bytes_note: digits, not an OverflowError
        stall = [a for a in rec["attribution"] if "warp stall" in a["label"]][0]
        self.assertIn(str(huge), stall["note"])
        self.assertTrue(any(str(huge) in f for f in rec["flags"]))  # dominant-stall flag

    def test_profile_timeline_counters_past_the_float_range_are_not_fatal(self):
        huge = 10 ** 400
        tl = {**CUDA_PROFILE["timeline"], "gpu_busy_pct": huge, "wall_span_us": huge}
        with tempfile.TemporaryDirectory() as tmp:
            rep = xray.ingest([write(tmp, "p.json", {**CUDA_PROFILE, "timeline": tl})])
        self.assertEqual(rep["skipped"], [])
        (t,) = [t for t in rep["timeline"] if t["track"] == "gpu"]
        self.assertIsNone(t["wall_ms"])  # unmeasurable: not captured
        self.assertEqual(t["busy_pct"], huge)  # stored as reported
        self.assertIn(str(huge), xray.markdown(rep))  # the busy-share cell renders the digits

    def test_a_hwxc_median_seconds_past_the_float_range_is_unmeasured(self):
        rec = parsed({**HWXC_BENCH, "endToEnd": {"medianSeconds": 10 ** 400}})
        self.assertNotIn("end to end", [a["label"] for a in rec["attribution"]])
        prog = dict(HWXC_BENCH["programs"][0], transferSeconds={"medianSeconds": 10 ** 400},
                    readbackSeconds={"medianSeconds": 10 ** 400})
        rec = parsed({**HWXC_BENCH, "programs": [prog]})
        self.assertEqual([a["label"] for a in rec["attribution"]
                          if "transfer" in a["label"] or "readback" in a["label"]], [])

    def test_a_kslab_shape_past_the_float_range_is_unpriced_not_a_crash(self):
        doc = {"slab_mb": "auto", "rows": [{"shape": str(10 ** 400) + "x1x4", "bit_diffs": 0,
                                            "samples_us": {"A": [1.0, 2.0], "B": [1.0, 2.0]}}]}
        self.assertEqual(parsed(doc)["attribution"], [])

    def test_a_kslab_sample_past_the_float_range_is_refused_by_name(self):
        # the arms validator called math.isfinite on the value itself: OverflowError
        # escaped as a bare traceback instead of the intended "times above 0" ValueError.
        doc = {"slab_mb": "auto", "rows": [{"shape": "8x8x4",
                                            "samples_us": {"A": [10 ** 400], "B": [1.0, 2.0]}}]}
        with self.assertRaises(ValueError):
            parsed(doc)

    def test_ingest_reports_these_instead_of_skipping_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep = xray.ingest([write(tmp, "a.json", {"schema": "cuda-xray-profile/1", "chip": "x"}),
                               write(tmp, "b.json", {**HWXC_PLAN, "programs": [None]})])
        self.assertEqual((rep["tools"], rep["skipped"]), (["cuda-xray:profile", "mil-hwxc:plan"], []))

    def test_sushi_timeline_a_non_numeric_timestamp_or_duration_skips_the_record(self):
        # Before the fix one such record raised int() and the whole trace landed in
        # `skipped` as "parser failed"; now only the malformed record drops.
        text = "# sushi.timeline.v1\n" + ndjson(
            {"v": 1, "ts_ns": "soon", "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "lost"}},
            {"v": 1, "ts_ns": 0, "dur_ns": {"ns": 4000}, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "also lost"}},
            {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "gemm"}})
        rec = parsed(text, "timeline.jsonl")
        self.assertEqual(rec["timeline"][0]["spans"], 1)
        self.assertEqual(row(rec["attribution"], "gemm")["value"], 0.004)
        self.assertEqual(rec["meta"]["dispatches"], 1)

    def test_chrome_trace_a_non_numeric_ts_or_dur_is_skipped_or_zero(self):
        rec = parsed({"traceEvents": [
            {"ph": "X", "pid": 1, "tid": 1, "cat": "gpu", "name": "ok", "ts": 0.0, "dur": 4.0},
            {"ph": "X", "pid": 1, "tid": 1, "cat": "gpu", "name": "bad ts", "ts": "later", "dur": 4.0},
            {"ph": "X", "pid": 1, "tid": 1, "cat": "gpu", "name": "bad dur", "ts": 8.0, "dur": {"us": 1}},
            {"ph": "B", "pid": 7, "tid": 1, "cat": "decode", "name": "pair", "ts": 1.0},
            {"ph": "E", "pid": 7, "tid": 1, "ts": "not a time"}]}, "trace.json")
        tracks = {t["track"]: t for t in rec["timeline"]}
        self.assertEqual((tracks["gpu"]["spans"], tracks["gpu"]["busy_ms"]), (2, 0.004))
        # the malformed E consumed its begin but added no span; the good spans
        # still landed, and the two dropped records are named
        self.assertEqual(rec["flags"], ["2 record(s) skipped: a declared time was not a number"])

    def test_chrome_trace_a_bad_outer_begin_keeps_the_inner_end(self):
        # w71 round 2: an outer B with a bad ts used to drop the FIRST E that
        # came (the counter had no position), so the inner span closed on the
        # outer's end and read 8 ms instead of 3. The bad B now holds its
        # level on the stack and its own E drops the pair.
        rec = parsed({"traceEvents": [
            {"ph": "B", "pid": 7, "tid": 1, "cat": "gpu", "name": "outer", "ts": "bad"},
            {"ph": "B", "pid": 7, "tid": 1, "cat": "gpu", "name": "inner", "ts": 2.0},
            {"ph": "E", "pid": 7, "tid": 1, "ts": 5.0},
            {"ph": "E", "pid": 7, "tid": 1, "ts": 10.0}]}, "trace.json")
        track = rec["timeline"][0]
        self.assertEqual((track["spans"], track["busy_ms"]), (1, 0.003))
        self.assertEqual(row(rec["attribution"], "inner")["value"], 0.003)
        self.assertEqual(rec["flags"], ["1 record(s) skipped: a declared time was not a number"])

    def test_chrome_trace_a_bad_begin_does_not_steal_the_outer_end(self):
        # w71: an outer span 0-10 with an inner 2-5 whose B has a bad ts used to
        # report 5 ms for the outer span, because the inner E closed it
        rec = parsed({"traceEvents": [
            {"ph": "B", "pid": 7, "tid": 1, "cat": "gpu", "name": "outer", "ts": 0.0},
            {"ph": "B", "pid": 7, "tid": 1, "cat": "gpu", "name": "inner", "ts": "bad"},
            {"ph": "E", "pid": 7, "tid": 1, "ts": 5.0},
            {"ph": "E", "pid": 7, "tid": 1, "ts": 10.0}]}, "trace.json")
        track = rec["timeline"][0]
        self.assertEqual((track["spans"], track["busy_ms"]), (1, 0.010))  # the full 10 ms
        self.assertEqual(row(rec["attribution"], "outer")["value"], 0.010)
        self.assertEqual(rec["flags"], ["1 record(s) skipped: a declared time was not a number"])

    def test_chrome_trace_a_huge_whole_number_ts_is_skipped_not_fatal(self):
        big = 10 ** 400
        rec = parsed({"traceEvents": [
            {"ph": "B", "pid": 7, "tid": 1, "cat": "gpu", "name": "gone", "ts": big},
            {"ph": "X", "pid": 1, "tid": 1, "cat": "gpu", "name": "ok", "ts": 0.0, "dur": 4.0}]},
            "trace.json")
        tracks = {t["track"]: t for t in rec["timeline"]}
        self.assertEqual((tracks["gpu"]["spans"], tracks["gpu"]["busy_ms"]), (1, 0.004))
        # the bad begin holds its stack level, and with no E it is an unclosed
        # begin: both flags are the honest report, not just the malformed one
        self.assertEqual(rec["flags"], ["1 begin events without an end: those spans are not counted",
                                        "1 record(s) skipped: a declared time was not a number"])

    def test_sushi_timeline_a_bad_ts_ns_skips_one_record_with_a_flag(self):
        rec = parsed(ndjson(
            {"v": 1, "ts_ns": 0, "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "gemm"}},
            {"v": 1, "ts_ns": "not a time", "dur_ns": 4000, "lane": "gpu", "event": "gpu.dispatch",
             "meta": {"kernel": "other"}}), "timeline.jsonl")
        self.assertEqual(rec["timeline"][0]["spans"], 1)
        self.assertTrue(any("1 record(s) skipped" in f for f in rec["flags"]))

    def test_chrome_trace_an_unhashable_pid_still_pairs_b_with_e(self):
        rec = parsed({"traceEvents": [
            {"ph": "B", "pid": [1], "tid": 0, "cat": "gpu", "name": "kernel", "ts": 0.0},
            {"ph": "E", "pid": [1], "tid": 0, "ts": 5.0}]}, "trace.json")
        self.assertEqual((rec["timeline"][0]["spans"], rec["timeline"][0]["busy_ms"]), (1, 0.005))
        self.assertEqual(rec["flags"], [])

    def test_mlx_profile_non_finite_record_fields_do_not_sink_the_receipt(self):
        text = ndjson(
            {"k": "meta", "device": "apple", "period_ns": 2.0, "valid_bits": "wide", "host_t0": 1_000_000_000},
            {"k": "kn", "names": ["gemm"]},
            {"k": "d", "s": 1, "e": 0, "n": 4, "h": "slow", "t0": "now", "t1": 200, "b": []},
            {"k": "d", "s": 1, "e": 0, "n": 4, "h": 4000, "t0": 100, "t1": 200, "b": []},
            {"k": "b", "dur": "long", "t": "later"},
            {"k": "s", "s": {"id": 1}, "t": 1_002_000_000},
            {"k": "end", "t": "gone", "dispatches": 2, "submissions": 1})
        rec = parsed(text, "p.jsonl")
        self.assertEqual((rec["tool"], rec["kind"]), ("omarchy-mlx", "gpu-profile"))
        self.assertEqual(rec["timeline"][0]["spans"], 1)  # only the well-formed dispatch timed
        # the untimed dispatch still counts as a dispatch (its kernel, not its ticks)
        self.assertEqual(rec["meta"]["dispatches"], 2)
        self.assertEqual(rec["meta"]["period_ns"], 2.0)


class ReportV2(unittest.TestCase):
    def report(self, *files):
        with tempfile.TemporaryDirectory() as tmp:
            return xray.ingest([write(tmp, name, obj) for name, obj in files])

    def test_timeline_and_compile_sections_reach_the_report(self):
        rep = self.report(("p.jsonl", mlx_profile(tail=(MLX_END,))), ("run.log", ANE_TIME),
                          ("plan.json", HWXC_PLAN), ("dossier.json", CUDA_DOSSIER))
        self.assertEqual(rep["schema"], "coreglass/xray-report/v2")
        self.assertEqual(rep["tools"], ["omarchy-mlx:gpu-profile", "ane-run:exec-time", "mil-hwxc:plan",
                                        "cuda-xray:dossier"])
        self.assertEqual([(t["tool"], t["track"]) for t in rep["timeline"]], [("omarchy-mlx", "gpu"),
                                                                              ("ane-run", "ane")])
        self.assertEqual([c["tool"] for c in rep["compile"]], ["mil-hwxc", "mil-hwxc"])
        self.assertEqual(len(rep["sources"]), 4)  # a compile-only receipt is a source too
        self.assertTrue(all(r["prov"] in ("measured", "modeled") and r["src"]
                            for key in ("attribution", "headroom", "timeline", "compile") for r in rep[key]))

    def test_markdown_tables(self):
        md = xray.markdown(self.report(("p.jsonl", mlx_profile(tail=(MLX_END,))), ("run.log", ANE_TIME),
                                       ("plan.json", HWXC_PLAN)))
        self.assertIn("## Timeline", md)
        self.assertIn("| gpu | 3 | 0.00052 ms | 0.002 ms | 26% | 0.2 us | 0.2 us | omarchy-mlx |", md)
        self.assertIn("| ane · exec | 40 | 440 ms | – | – | 10500 us | 20000 us | ane-run |", md)
        self.assertIn("## Compile statistics", md)
        self.assertIn("| ane | 7 TDs | conv (program-1.anec) | encoder h13-conv, 1 in / 1 out, 65536 B surfaces | "
                      "mil-hwxc |", md)

    def test_a_report_without_traces_has_empty_sections_and_no_tables(self):
        rep = self.report(("d.json", CUDA_DOSSIER))
        self.assertEqual((rep["timeline"], rep["compile"]), ([], []))
        md = xray.markdown(rep)
        self.assertNotIn("## Timeline", md)
        self.assertNotIn("## Compile statistics", md)

    def test_busy_headroom_reaches_the_bundle(self):
        bundle = xray.to_bundle(self.report(("p.jsonl", mlx_profile(tail=(MLX_END,)))))
        (m,) = bundle["metrics"]
        self.assertEqual((m["label"], m["value"], m["ceiling"], m["prov"]),
                         ("gpu busy in the trace window", 26.0, 100.0, "modeled"))
        model.load([bundle])

    def test_json_lines_that_are_no_known_trace_are_skipped(self):
        rep = self.report(("x.jsonl", ndjson({"a": 1}, {"b": 2})))
        self.assertEqual((rep["tools"], len(rep["skipped"])), ([], 1))


class Summarize(unittest.TestCase):
    def report(self, *files):
        with tempfile.TemporaryDirectory() as tmp:
            return xray.ingest([write(tmp, name, obj) for name, obj in files])

    def test_schema_and_ranked_bottlenecks(self):
        s = xray.summarize(self.report(("p.jsonl", mlx_profile(tail=(MLX_END,))), ("run.log", ANE_TIME)))
        self.assertEqual(s["schema"], "coreglass/xray-summary/v1")
        shares = [b["share"] for b in s["bottlenecks"] if b["share"] is not None]
        self.assertEqual(shares, sorted(shares, reverse=True))
        scored = len(shares)
        self.assertTrue(all(b["share"] is None for b in s["bottlenecks"][scored:]))  # unscored sort last
        self.assertEqual([b["rank"] for b in s["bottlenecks"]],
                         list(range(1, len(s["bottlenecks"]) + 1)))

    def test_top_bounds_every_ranked_list(self):
        s = xray.summarize(self.report(("p.jsonl", mlx_profile(tail=(MLX_END,))), ("run.log", ANE_TIME)),
                           top=1)
        for key in ("bottlenecks", "headroom", "tracks"):
            self.assertLessEqual(len(s[key]), 1)

    def test_counts_report_the_full_report_not_the_window(self):
        rep = self.report(("p.jsonl", mlx_profile(tail=(MLX_END,))), ("run.log", ANE_TIME))
        s = xray.summarize(rep, 1)
        self.assertEqual(s["counts"]["attribution"], len(rep["attribution"]))
        self.assertEqual(s["counts"]["headroom"], len(rep["headroom"]))
        self.assertEqual(s["counts"]["timeline"], len(rep["timeline"]))
        self.assertEqual(s["counts"]["skipped"], len(rep["skipped"]))

    def test_rows_without_a_share_sort_last(self):
        rep = self.report(("p.jsonl", mlx_profile(tail=(MLX_END,))))
        rep["attribution"].append({"component": "host", "label": "unscored"})
        s = xray.summarize(rep)
        self.assertEqual(s["bottlenecks"][-1]["label"], "unscored")
        self.assertEqual([b["rank"] for b in s["bottlenecks"]],
                         list(range(1, len(s["bottlenecks"]) + 1)))

    def test_tracks_rank_by_busiest_first(self):
        rep = self.report(("p.jsonl", mlx_profile(tail=(MLX_END,))), ("run.log", ANE_TIME))
        s = xray.summarize(rep)
        busy = [t["busy_pct"] for t in s["tracks"]]
        self.assertEqual(busy, sorted(busy, reverse=True))
        self.assertLess(len(s["tracks"]), len(rep["timeline"]))  # the ane track has no busy_pct: unranked
        self.assertEqual({t["tool"] for t in s["tracks"]}, {"omarchy-mlx"})

    def test_skipped_receipts_surface_in_the_summary(self):
        rep = self.report(("p.jsonl", mlx_profile(tail=(MLX_END,))), ("x.jsonl", ndjson({"a": 1})))
        s = xray.summarize(rep)
        self.assertEqual(len(s["skipped"]), 1)
        self.assertEqual(s["counts"]["skipped"], 1)


CENSUS_BEFORE = {
    "steady": {"gpu_ms_total": 15.0},
    "top_kernels_by_gpu_ms": [["matmul_bf16", 9.0, 3000],
                              ["rms_norm", 4.0, 1500],
                              ["rope", 1.5, 1500],
                              ["legacy_scan", 0.5, 100]],
}

CENSUS_AFTER = {
    "steady": {"gpu_ms_total": 13.8},
    "top_kernels_by_gpu_ms": [["matmul_bf16", 7.0, 3000],
                              ["rms_norm", 5.0, 1500],
                              ["rope", 1.5, 1500],
                              ["chain_int", 0.8, 200]],
}


class Diff(unittest.TestCase):
    def _reports(self, tmp):
        b = xray.ingest([write(tmp, "before.json", CENSUS_BEFORE)])
        a = xray.ingest([write(tmp, "after.json", CENSUS_AFTER)])
        return b, a

    def test_diff_schema_and_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = xray.diff(*self._reports(tmp))
        self.assertEqual(d["schema"], "coreglass/xray-diff/v1")
        self.assertEqual(d["counts"], {"matched": 3, "changed": 2, "unchanged": 1,
                                     "new": 1, "removed": 1})
        self.assertEqual([x["label"] for x in d["deltas"]],
                         ["matmul_bf16", "rms_norm"])
        self.assertEqual(d["deltas"][0]["direction"], "improvement")
        self.assertEqual(d["deltas"][0]["delta"], -2.0)
        self.assertEqual(d["deltas"][1]["direction"], "regression")
        self.assertEqual(d["deltas"][1]["delta"], 1.0)

    def test_diff_share_shift_and_new_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = xray.diff(*self._reports(tmp))
        norm = d["deltas"][1]
        self.assertAlmostEqual(norm["share_before"], 4.0 / 15.0, places=4)
        self.assertAlmostEqual(norm["share_after"], 5.0 / 13.8, places=4)
        self.assertGreater(norm["share_delta"], 0)
        self.assertEqual([r["label"] for r in d["new"]], ["chain_int"])
        self.assertEqual([r["label"] for r in d["removed"]], ["legacy_scan"])

    def test_diff_value_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = xray.diff(*self._reports(tmp))
        t = d["value_totals"]["gpu-ms"]
        self.assertEqual(t, {"before": 15.0, "after": 14.3, "delta": -0.7})

    def test_diff_top_bounds_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = xray.diff(*self._reports(tmp), top=1)
        self.assertEqual(len(d["deltas"]), 1)
        self.assertEqual(d["counts"]["changed"], 2)

    def test_diff_direction_rate_units(self):
        # calls/s going up is an improvement; ms/call going up is a regression.
        def rep(value, unit):
            r = {k: [] for k in ("attribution", "headroom", "timeline", "compile", "tools",
                                 "sources", "flags", "skipped")}
            r["attribution"] = [{"component": "ane", "label": "call", "value": value,
                                 "unit": unit, "tool": "ane-run", "src": "s"}]
            return r
        d = xray.diff(rep(10.0, "calls/s"), rep(12.0, "calls/s"))
        self.assertEqual(d["deltas"][0]["direction"], "improvement")
        d = xray.diff(rep(10.0, "calls/s"), rep(8.0, "calls/s"))
        self.assertEqual(d["deltas"][0]["direction"], "regression")
        d = xray.diff(rep(2.0, "ms/call"), rep(3.0, "ms/call"))
        self.assertEqual(d["deltas"][0]["direction"], "regression")
        d = xray.diff(rep(90.0, "%"), rep(80.0, "%"))
        self.assertEqual(d["deltas"][0]["direction"], "changed")

    def test_diff_repeated_keys_sum_before_matching(self):
        # Two rows sharing (component, label, tool) fold into one summed value,
        # so the ranked delta agrees with the per-unit totals.
        def rep(rows):
            r = {k: [] for k in ("attribution", "headroom", "timeline", "compile", "tools",
                                 "sources", "flags", "skipped")}
            r["attribution"] = rows
            return r
        b = rep([{"component": "gpu", "label": "k", "value": 4.0, "unit": "gpu-ms",
                  "tool": "omarchy-mlx", "src": "s"},
                 {"component": "gpu", "label": "k", "value": 3.0, "unit": "gpu-ms",
                  "tool": "omarchy-mlx", "src": "s"}])
        a = rep([{"component": "gpu", "label": "k", "value": 6.0, "unit": "gpu-ms",
                  "tool": "omarchy-mlx", "src": "s"}])
        d = xray.diff(b, a)
        self.assertEqual(d["deltas"][0]["before"], 7.0)
        self.assertEqual(d["deltas"][0]["after"], 6.0)
        self.assertEqual(d["deltas"][0]["delta"], -1.0)
        self.assertIn("summed", d["deltas"][0]["note"])
        self.assertEqual(d["value_totals"]["gpu-ms"],
                         {"before": 7.0, "after": 6.0, "delta": -1.0})


# Format-faithful synthetic RADV_DEBUG=shaderstats text: the real Mesa
# src/amd/vulkan/radv_pipeline.c block (name line, "*** SHADER STATS ***",
# "Name: value" rows, asterisk closer), not a real device capture.
RADV_SHADERS = """radv: fullscreen triangle
vs_main:
*** SHADER STATS ***
Driver pipeline hash: 0x9f31be72
SGPRs: 36
VGPRs: 20
Spilled SGPRs: 0
Spilled VGPRs: 0
Code size: 6400
LDS size: 0
Scratch size: 0
Subgroups per SIMD: 16
********************
cs_main:
*** SHADER STATS ***
Driver pipeline hash: 0x11a4c0de
SGPRs: 80
VGPRs: 44
Spilled SGPRs: 2
Spilled VGPRs: 12
Code size: 16840
LDS size: 0
Scratch size: 128
Subgroups per SIMD: 4
********************
"""

# Schema-faithful fixture shaped on the real emitter,
# omarchy-ane/tools/parakeet_encoder_islands.py (report dict at the
# "omarchy-ane.parakeet-encoder-islands.v1" schema: variants carry
# elapsed_s / island_counts / ane_calls[{layer,island,exec_ms}] /
# hidden_vs_golden{rel_l2,max_abs,bit_exact} / token+transcript fields).
# receipts/ in that repo carries no committed report.json of this schema;
# the emitter is the spec. Synthetic values, not a real ANE capture.
ANE_ISLANDS = {
    "schema": "omarchy-ane.parakeet-encoder-islands.v1",
    "host": "m2-linux",
    "model": {"repo": "mweinbach1/parakeet-tdt-0.6b-v3-coreml",
              "revision": "b650695c", "mil_sha256": "deadbeef"},
    "fixture": {"name": "LibriSpeech test-clean 1089-134686-0000",
                "frames": 1660, "encoder_hidden_sha256": "cafe"},
    "golden": {"tokens": 42, "transcript": "hello"},
    "golden_replay": {"tokens": [1, 2], "token_count": 2,
                      "tokens_equal_golden": True, "transcript": "hello"},
    "variants": {
        "baseline": {"elapsed_s": 4.0, "island_counts": {"attn": 3},
                     "ane_calls": [{"layer": 0, "island": "attn", "exec_ms": 5.0},
                                   {"layer": 1, "island": "attn", "exec_ms": 5.0},
                                   {"layer": 2, "island": "attn", "exec_ms": 5.0}],
                     "hidden_vs_baseline": None,
                     "hidden_vs_golden": {"rel_l2": 0.0, "max_abs": 0.0, "bit_exact": True},
                     "token_count": 42, "tokens_equal_golden": True,
                     "transcript": "hello", "transcript_equal_golden": True,
                     "wer_vs_golden_transcript": 0.0},
        "h13-ane": {"elapsed_s": 2.0, "island_counts": {"attn": 3},
                    "ane_calls": [{"layer": 0, "island": "attn", "exec_ms": 1.0},
                                  {"layer": 1, "island": "attn", "exec_ms": 1.5},
                                  {"layer": 2, "island": "attn", "exec_ms": 1.5}],
                    "hidden_vs_baseline": {"rel_l2": 1e-5, "max_abs": 1e-4},
                    "hidden_vs_golden": {"rel_l2": 1e-5, "max_abs": 1e-4, "bit_exact": False},
                    "token_count": 41, "tokens_equal_golden": False,
                    "transcript": "helo", "transcript_equal_golden": False,
                    "wer_vs_golden_transcript": 0.1},
        "broken": {"elapsed_s": "oops"},
    },
}


# Format-faithful synthetic producer-contract dumps (docs/DESIGN.md "Producer
# contract": `key value` integer lines) — not real device captures.
AGX_STATS = """busy_ns 1234567890123
jobs 48210
pstate 3
power_mw 4200
util1 62
util2 45
util3 12
util4 0
"""

ANE_STATS = """busy_ns 92345678901
jobs 18022
task_count 4
"""

HAWKEYE_AGX_STATS = """gpu_busy_ns 400000
gpu_total_ns 2000000
submit_count 12
kick_count 12
"""

ANE_OVERLAP_STATS = """busy_ns 92345678901
jobs 18022
gpu_ane_overlap_pct 62
host_fence_stall_ms 34100
transient_ane_bank_mib 96
prefix_block_granularity 128
"""


class EngineStatsDumps(unittest.TestCase):
    def test_agx_stats_counters_and_gauges(self):
        rec = parsed(AGX_STATS, "agx_stats")
        self.assertEqual((rec["tool"], rec["kind"]), ("driver-stats", "agx-counters"))
        self.assertEqual(rec["meta"]["engine"], "gpu")
        busy = row(rec["attribution"], "cumulative engine busy")
        self.assertAlmostEqual(busy["value"], 1234567.89)
        self.assertEqual(busy["component"], "gpu")
        self.assertEqual(row(rec["attribution"], "completed jobs")["value"], 48210)
        self.assertEqual(row(rec["attribution"], "performance state")["value"], 3)
        self.assertEqual(row(rec["attribution"], "firmware average power")["value"], 4200)
        self.assertEqual(row(rec["attribution"], "firmware util2")["value"], 45)
        self.assertTrue(any("second dump" in f for f in rec["flags"]))

    def test_ane_stats_by_filename(self):
        rec = parsed(ANE_STATS, "ane_stats")
        self.assertEqual((rec["tool"], rec["kind"]), ("driver-stats", "ane-counters"))
        self.assertEqual(rec["meta"]["engine"], "ane")
        self.assertEqual(row(rec["attribution"], "cumulative engine busy")["component"], "ane")
        self.assertEqual(rec["meta"]["counters"]["task_count"], 4)  # unknown keys pass through

    def test_unnamed_engine_flags_and_lands_on_host(self):
        rec = parsed("busy_ns 1000\njobs 7\ntask_count 2\n", "counters.txt")
        self.assertEqual(rec["kind"], "engine-counters")
        self.assertEqual(row(rec["attribution"], "cumulative engine busy")["component"], "host")
        self.assertTrue(any("name no engine" in f for f in rec["flags"]))

    def test_cumulative_counters_are_monotonic(self):
        rec = parsed(AGX_STATS, "agx_stats")
        self.assertTrue(row(rec["attribution"], "cumulative engine busy")["monotonic"])
        self.assertTrue(row(rec["attribution"], "completed jobs")["monotonic"])
        self.assertNotIn("monotonic", row(rec["attribution"], "performance state"))
        rec = parsed(HAWKEYE_AGX_STATS, "cell-stats.txt")
        self.assertTrue(row(rec["attribution"], "submissions")["monotonic"])
        self.assertTrue(row(rec["attribution"], "kicks")["monotonic"])
        self.assertNotIn("monotonic", row(rec["attribution"], "GPU busy in the sampled window"))
        agx = parsed(AGX_STATS, "agx_stats")
        self.assertIn("wall time between captures", " ".join(agx["flags"]))

    def test_diff_gate_ignores_growing_counters(self):
        # w7J finding: two since-boot dumps that only grew must not report a
        # regression nor trip --ci-gate.
        a = parsed("busy_ns 1000000000\njobs 100\npstate 2\npower_mw 900\n", "agx_stats")
        b = parsed("busy_ns 3000000000\njobs 160\npstate 2\npower_mw 900\n", "agx_stats")
        d = xray.diff(a, b)
        busy = next(r for r in d["deltas"] if r["label"] == "cumulative engine busy")
        self.assertEqual(busy["direction"], "changed")
        self.assertEqual(busy["delta"], 2000.0)
        self.assertIsNone(xray.diff_gate(d))
        jobs = next(r for r in d["deltas"] if r["label"] == "completed jobs")
        self.assertEqual(jobs["direction"], "changed")

    def test_diff_gate_still_trips_on_real_regression(self):
        # A time-unit row that got worse still trips the gate: a longer sampled
        # window is a genuine regression the CI gate must catch.
        a = parsed("busy_ns 1000000000\npstate 2\npower_mw 900\ngpu_total_ns 2000000\n", "agx_stats")
        b2 = parsed("busy_ns 1000000000\npstate 2\npower_mw 900\ngpu_total_ns 4000000\n", "agx_stats")
        d = xray.diff(a, b2)
        worst = xray.diff_gate(d)
        self.assertIsNotNone(worst)
        self.assertEqual(worst[1]["label"], "sampled window")
        self.assertEqual(worst[0], 100.0)

    def test_gpu_busy_fraction_headroom(self):
        rec = parsed(HAWKEYE_AGX_STATS, "cell-stats.txt")
        head = row(rec["headroom"], "GPU busy fraction of the sampled window")
        self.assertEqual(head["value"], 20.0)
        self.assertEqual(head["ceiling"], 100.0)
        self.assertEqual(head["prov"], "modeled")
        self.assertEqual(row(rec["attribution"], "kicks")["value"], 12)

    def test_gpu_ane_overlap_counters(self):
        rec = parsed(ANE_OVERLAP_STATS, "ane_stats")
        self.assertEqual((rec["kind"], rec["meta"]["engine"]), ("ane-counters", "ane"))
        overlap = row(rec["attribution"], "GPU/ANE busy overlap in the sampled window")
        self.assertEqual((overlap["value"], overlap["unit"]), (62, "%"))
        head = row(rec["headroom"], "GPU/ANE overlap of the sampled window")
        self.assertEqual((head["value"], head["ceiling"], head["headroom_pct"]), (62, 100.0, 38.0))
        stall = row(rec["attribution"], "host blocked on engine fences")
        self.assertEqual((stall["value"], stall["unit"]), (34100, "ms"))
        self.assertTrue(stall["monotonic"])
        self.assertEqual(row(rec["attribution"], "transient ANE bank workspace")["value"], 96)
        self.assertEqual(row(rec["attribution"], "KV prefix block granularity")["value"], 128)

    def test_ane_only_keys_hint_the_engine(self):
        # A dump with no filename cue and no GPU keys still lands on the ANE
        # row when it carries an ANE-only counter.
        rec = parsed("busy_ns 5\njobs 9\ntransient_ane_bank_mib 96\n", "counters.txt")
        self.assertEqual(rec["meta"]["engine"], "ane")
        self.assertEqual(row(rec["attribution"], "transient ANE bank workspace")["component"], "ane")

    def test_overlap_pct_out_of_range_flags_and_skips_headroom(self):
        rec = parsed("busy_ns 5\njobs 9\ngpu_ane_overlap_pct 140\n", "ane_stats")
        self.assertTrue(any("outside 0-100" in f for f in rec["flags"]))
        self.assertFalse(any(r["label"] == "GPU/ANE overlap of the sampled window"
                             for r in rec["headroom"]))

    def test_fence_stall_growth_never_trips_the_diff_gate(self):
        a = parsed("busy_ns 5\njobs 9\nhost_fence_stall_ms 100\n", "ane_stats")
        b = parsed("busy_ns 5\njobs 9\nhost_fence_stall_ms 420\n", "ane_stats")
        d = xray.diff(a, b)
        stall = next(r for r in d["deltas"] if r["label"] == "host blocked on engine fences")
        self.assertEqual((stall["direction"], stall["delta"]), ("changed", 320))
        self.assertIsNone(xray.diff_gate(d))

    def test_random_kv_text_not_a_stats_dump(self):
        # no contract key: stays unrecognized
        rec = parsed("foo 1\nbar 2\nbaz 3\nquux 4\n", "notes.txt")
        self.assertIsNone(rec)
        # too few kv lines
        rec = parsed("busy_ns 1\njobs 2\n", "tiny.txt")
        self.assertIsNone(rec)


class ShaderDbRadv(unittest.TestCase):
    def test_parse_radv_shader_stats(self):
        # Format-faithful synthetic `RADV_DEBUG=shaderstats` text in the real Mesa
        # radv_pipeline.c block format, not a real device capture.
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "radv.log", RADV_SHADERS)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "shaderdb")
        labels = [a["label"] for a in rec["attribution"]]
        self.assertTrue(any("cs_main" in lbl and "16840" in lbl for lbl in labels), labels)
        self.assertTrue(any("vs_main" in lbl for lbl in labels), labels)
        notes = " ".join(a["note"] or "" for a in rec["attribution"])
        self.assertIn("4 max waves", notes)  # Subgroups per SIMD -> max_waves
        flags = " ".join(rec["flags"])
        self.assertIn("12 spilled VGPRs / 2 spilled SGPRs", flags)  # register files stay apart
        compile_labels = [c["label"] for c in rec["compile"]]
        self.assertIn("spill-free shaders", compile_labels)


# Format-faithful synthetic RADV_DEBUG=shaders,shaderstats text: the dump header
# (shader:/source_blake3:/workgroup_size:/num_ssbos:, radv_shader.c) between the
# optional name line and the stats block. Synthetic values, not a capture.
RADV_HEADER_SHADERS = """shader: MESA_SHADER_COMPUTE
source_blake3: {0x8df1c910, 0x1c383d24, 0xf5ae0e79, 0xb49dab3f, 0xf833d80d, 0xf79dd7db, 0x4518f3fd, 0x7f0e9411}
workgroup_size: 128, 1, 1
num_ssbos: 9
*** SHADER STATS ***
Driver pipeline hash: 1099652667948954836
SGPRs: 108
VGPRs: 72
Spilled SGPRs: 0
Spilled VGPRs: 4
Code size: 1860
LDS size: 13312
Scratch size: 64
Subgroups per SIMD: 8
Combined inputs: 3
Combined outputs: 2
Hash: 1245096535
Instructions: 325
Copies: 23
Branches: 9
Latency: 27142
Inverse Throughput: 8742
VMEM Clause: 9
SMEM Clause: 7
Pre-Sched SGPRs: 24
Pre-Sched VGPRs: 46
VALU: 156
SALU: 41
VMEM: 15
SMEM: 8
VOPD: 41
********************
cs_main:
*** SHADER STATS ***
Driver pipeline hash: 0x11a4c0de
SGPRs: 80
VGPRs: 44
Code size: 16840
LDS size: 0
Scratch size: 0
Subgroups per SIMD: 4
********************
"""

# Format-faithful synthetic AGX3 shaderdb line (src/util/shader_stats.xml AGX2
# fields incl. the AGX3-only counters Mesa emits for newer silicon):
# carriers/cf drains/loop cf drains/staging copies/in-loop copies/native code.
AGX3_SHADERDB = """CS shader: 1991 instrs, 1810 alu, 1810 fscib, 905 ic, 15216 code size, 199 gprs, 96 uniforms, 0 scratch, 512 threads, 3 loops, 0:0 spills:fills, 88 preamble inst, 1987 native, 41 native ldimm, 17 carriers, 5 cf drains, 2 loop cf drains, 12 staging copies, 6 loop immediates, 9 loop uniform copies, 3 texture operations
"""

# Format-faithful synthetic GenISA (B60 "Jay" backend) line, per
# shader_stats.xml GenISA — the occupancy fields INTEL_DEBUG=cs emits.
JAY_SHADERDB = """CS SIMD32 shader: 1674 instrs, 27088 code size, 287 sends, 4 loops, 39903336 cycles, 9:9 spills:fills, 2048 scratch memory size, 128 grf registers, 128 vrt size, 4294967295 vrt threads, 2 push constant ranges, 64 push constant registers, 32 max dispatch width, 96 max live registers, 49152 workgroup memory size
"""


class ShaderDbRadvHeader(unittest.TestCase):
    def test_dump_header_does_not_swallow_stats_block(self):
        # RADV_DEBUG=shaders,shaderstats puts shader:/source_blake3:/
        # workgroup_size:/num_ssbos: lines between the optional name and the
        # stats block; the block must still parse and the header must surface.
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "radv.log", RADV_HEADER_SHADERS)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "shaderdb")
        self.assertEqual(rec["meta"]["shaders"], 2)
        labels = [a["label"] for a in rec["attribution"]]
        self.assertTrue(any("compute shader" in lbl and "325" in lbl for lbl in labels), labels)
        self.assertTrue(any("cs_main" in lbl for lbl in labels), labels)
        notes = " ".join(a["note"] or "" for a in rec["attribution"])
        self.assertIn("workgroup 128, 1, 1", notes)
        self.assertIn("blake3 0x8df1c910", notes)
        self.assertIn("9 SSBOs", notes)
        self.assertIn("3 inputs", notes)
        self.assertIn("2 outputs", notes)
        self.assertIn("23 copies", notes)
        self.assertIn("9 branches", notes)
        self.assertIn("24 pre-sched SGPRs", notes)
        self.assertIn("41 VOPD", notes)
        flags = " ".join(rec["flags"])
        self.assertIn("4 spilled VGPRs", flags)

    def test_named_only_block_still_parses(self):
        # The plain shaderstats shape (name line immediately before the open)
        # must keep working alongside the header form in the same file.
        rec = None
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "radv.log", RADV_SHADERS)
            rec = xray.parse(p)
        self.assertEqual(rec["meta"]["shaders"], 2)


class Agx3CounterNotes(unittest.TestCase):
    def test_agx3_fields_reach_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "agx3.log", AGX3_SHADERDB)
            rec = xray.parse(p)
        notes = " ".join(a["note"] or "" for a in rec["attribution"])
        self.assertIn("1991 instrs", rec["attribution"][0]["label"])
        for want in ("1810 alu", "1810 fscib", "905 ic", "1987 native instrs",
                     "41 native ldimm", "17 wait carriers", "5 CF drains",
                     "2 loop CF drains", "12 staging copies", "6 loop immediates",
                     "9 loop uniform copies", "3 texture ops", "3 loops",
                     "15216 B code"):
            self.assertIn(want, notes)


class JayGenisaCounterNotes(unittest.TestCase):
    def test_jay_occupancy_fields_reach_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "jay.log", JAY_SHADERDB)
            rec = xray.parse(p)
        notes = " ".join(a["note"] or "" for a in rec["attribution"])
        for want in ("49152 B workgroup mem", "96 max live regs", "128 B VRT",
                     "4294967295 vrt threads", "2 push const ranges",
                     "64 push const regs", "32 max dispatch width",
                     "27088 B code", "287 sends", "39903336 cycles", "4 loops"):
            self.assertIn(want, notes)
class ShaderDbOccupancy(unittest.TestCase):
    def test_gfx1201_wave32_occupancy(self):
        # GFX1201 (RDNA4) block: Subgroups per SIMD is the driver's own
        # per-SIMD wave count — used unclamped against the documented
        # 16-wave ceiling (ac_gpu_info max_waves_per_simd, GFX10_3+).
        text = (
            "cs_gemm:\n*** SHADER STATS ***\n"
            "SGPRs: 80\nVGPRs: 44\nSpilled SGPRs: 0\nSpilled VGPRs: 0\n"
            "Code size: 16840\nLDS size: 0\nScratch size: 0\n"
            "Subgroups per SIMD: 4\n********************\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "radv.log", text))
        self.assertEqual(rec["meta"]["worst_occupancy_pct"], 25.0)
        self.assertIn("worst occupancy", [c["label"] for c in rec["compile"]])
        self.assertEqual(xray.occupancy_amd(
            {"fields": {"max_waves": 4, "wave": 32}})["pct"], 25.0)
        self.assertEqual(xray.occupancy_amd(
            {"fields": {"max_waves": 4}})["pct"], 25.0)
        # a driver count above the documented ceiling saturates at 100
        self.assertEqual(xray.occupancy_amd(
            {"fields": {"max_waves": 32}})["pct"], 100.0)

    def test_rdnawave64_occupancy_register_estimate(self):
        # no Subgroups per SIMD: radv_get_max_waves register estimate —
        # min(16, 768 // align(24,8)) = 16 subgroups/SIMD.
        text = (
            "vs_main:\n*** SHADER STATS ***\n"
            "SGPRs: 36\nVGPRs: 24\nSpilled SGPRs: 0\nSpilled VGPRs: 0\n"
            "Code size: 6400\nLDS size: 0\nScratch size: 0\n"
            "********************\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "radv.log", text))
        self.assertEqual(rec["meta"]["worst_occupancy_pct"], 100.0)

    def test_xe_grf_occupancy_in_meta(self):
        # 128 GRF/thread fits Xe2 small-GRF mode -> all 8 thread slots.
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "xe.log",
                      "CS SIMD32 shader: 1054 instrs, 12656 code size, "
                      "33 sends, 1 loops, 46607 cycles, 6:6 spills:fills, "
                      "1024 scratch memory size, 128 grf registers\n")
            rec = xray.parse(p)
        self.assertEqual(rec["meta"]["worst_occupancy_pct"], 100.0)
        self.assertEqual(rec["meta"]["best_occupancy_pct"], 100.0)
        # 256 GRF/thread -> large-GRF mode -> 4 of 8 threads
        self.assertEqual(xray.occupancy_xe({"fields": {"grf": 256}}),
                         {"warps": 4, "cap": 8, "pct": 50.0})


class AgxAluStats(unittest.TestCase):
    def test_agx_fields_reach_notes_and_compile(self):
        # Format-faithful synthetic Honeykrisp AGX stderr (src/util/shader_stats.xml
        # AGX2 field order), not a real device capture.
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "agx.log", SHADERDB_TEXT)
            rec = xray.parse(p)
        notes = " ".join(a["note"] or "" for a in rec["attribution"])
        self.assertIn("2610 alu", notes)
        self.assertIn("432 uniforms", notes)
        self.assertIn("1024 threads", notes)
        self.assertIn("12 preamble inst", notes)
        compile_labels = [c["label"] for c in rec["compile"]]
        self.assertIn("ALU instructions, all shaders", compile_labels)
        headroom_labels = [h["label"] for h in rec["headroom"]]
        self.assertIn("ALU instruction share", headroom_labels)


class AneIslands(unittest.TestCase):
    def test_parse_ane_islands_receipt(self):
        # Synthetic omarchy-ane encoder-islands receipt (schema-faithful shape,
        # not a real ANE capture).
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "islands.json", ANE_ISLANDS)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "omarchy-ane")
        self.assertEqual(rec["kind"], "encoder-islands")
        labels = [a["label"] for a in rec["attribution"]]
        self.assertEqual(labels[0], "baseline encoder wall")
        self.assertIn("h13-ane encoder wall", labels)
        self.assertIn("h13-ane ANE exec", labels)
        # malformed variant (non-numeric elapsed_s) skips cleanly
        self.assertFalse(any("broken" in lbl for lbl in labels), labels)
        # no share is emitted - alternative variants are not partitions of a run
        self.assertTrue(all(a.get("share") is None for a in rec["attribution"]))
        flags = " ".join(rec["flags"])
        self.assertIn("diverged", flags)
        self.assertIn("bit-exact", flags)
        self.assertTrue(any(c["unit"] == "calls" for c in rec["compile"]))


ONEDISP_LOG = """mlx: some earlier log line
SDPA-ONEDISP refuse=heads inputs=3 dtypes=1/1/1/1 batch=1 q_len=1 heads=32 kv=8 hd=128/128 k_len=512 sinks=0 lse=0 nonneg=1 s3=1 kv4=1
SDPA-ONEDISP refuse=heads inputs=3 dtypes=1/1/1/1 batch=1 q_len=1 heads=32 kv=8 hd=128/128 k_len=513 sinks=0 lse=0 nonneg=1 s3=1 kv4=1
SDPA-ONEDISP refuse=kv_offsets4 inputs=3 dtypes=1/1/1/1 batch=1 q_len=1 heads=8 kv=2 hd=128/128 k_len=4096 sinks=0 lse=0 nonneg=1 s3=1 kv4=1
"""


class OnedispTrace(unittest.TestCase):
    def test_refusal_census_by_clause(self):
        rec = parsed(ONEDISP_LOG, "decode-stderr.log")
        self.assertEqual((rec["tool"], rec["kind"]), ("omarchy-mlx", "onedisp-trace"))
        self.assertEqual(rec["meta"]["refused_calls"], 3)
        self.assertEqual(rec["meta"]["reasons"], ["heads", "kv_offsets4"])
        heads = row(rec["attribution"], "onedisp refusals on clause `heads`")
        self.assertEqual(heads["value"], 2)
        self.assertAlmostEqual(heads["share"], 2 / 3, places=3)
        self.assertIn("k_len=512", heads["note"])
        total = row(rec["attribution"], "onedisp refused opt-in calls")
        self.assertEqual(total["value"], 3)
        self.assertTrue(any("accepted call" in f for f in rec["flags"]))

    def test_no_marker_lines_is_not_this_receipt(self):
        self.assertIsNone(parsed("plain stderr noise\nno markers here\n", "x.log"))

    def test_malformed_marker_line_is_counted_and_flagged(self):
        rec = parsed("SDPA-ONEDISP refused to say why\n"
                     "SDPA-ONEDISP refuse=env inputs=3\n", "x.log")
        self.assertEqual(rec["meta"]["malformed_lines"], 1)
        self.assertEqual(rec["meta"]["refused_calls"], 1)
        self.assertTrue(any("did not parse" in f for f in rec["flags"]))


class Cli(unittest.TestCase):
    def test_xray_reads_a_trace_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace, out = write(tmp, "timeline.jsonl", SUSHI_TIMELINE), Path(tmp) / "report.md"
            buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", str(trace), "-o", str(out)])
            md = out.read_text()
        self.assertIn("3 timeline rows", buf.getvalue())
        self.assertIn("| gpu | 2 | 0.006 ms | 0.008 ms | 75% | 4 us | 4 us | metal-xray |", md)

    def test_xray_subcommand_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "d.json", CUDA_DOSSIER)
            buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", str(p), "--json"])
            out = json.loads(buf.getvalue())
        self.assertEqual(out["schema"], xray.REPORT_SCHEMA)
        self.assertEqual(out["tools"], ["cuda-xray:dossier"])

    def test_xray_subcommand_bundle_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "d.json", CUDA_DOSSIER)
            bundle = Path(tmp) / "b.json"
            buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", str(p), "--bundle", str(bundle)])
            data = json.loads(bundle.read_text())
        self.assertEqual(data["schema"], "coreglass/v1")

    def test_xray_subcommand_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "t.jsonl", SUSHI_TIMELINE)
            buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", str(p), "--summary", "--top", "1"])
            out = json.loads(buf.getvalue())
        self.assertEqual(out["schema"], xray.SUMMARY_SCHEMA)
        self.assertEqual(len(out["tracks"]), 1)
        self.assertIn("bottlenecks", out)

    def test_xray_subcommand_summary_flag_before_path(self):
        # `--summary RECEIPT` must work too: the flag takes no argument.
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "t.jsonl", SUSHI_TIMELINE)
            buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", "--summary", str(p)])
            out = json.loads(buf.getvalue())
        self.assertEqual(out["schema"], xray.SUMMARY_SCHEMA)

    def test_xray_subcommand_top_rejects_non_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "t.jsonl", SUSHI_TIMELINE)
            import contextlib
            with contextlib.redirect_stderr(__import__("io").StringIO()):
                with self.assertRaises(SystemExit):
                    cli.main(["xray", str(p), "--summary", "--top", "0"])
                with self.assertRaises(SystemExit):
                    cli.main(["xray", str(p), "--summary", "--top", "-3"])

    def test_summary_keeps_zero_factor_headroom(self):
        # A numeric factor of 0 is a measurement, not a missing score.
        report = {k: [] for k in ("attribution", "headroom", "timeline", "compile", "tools",
                                  "sources", "flags", "skipped")}
        report["headroom"] = [{"label": "at ceiling", "factor": 0, "headroom_pct": 0.0,
                               "value": 1.0, "ceiling": 1.0, "unit": "x", "tool": "t", "src": "s"},
                              {"label": "unscored", "factor": None, "tool": "t", "src": "s"}]
        s = xray.summarize(report)
        self.assertEqual([h["label"] for h in s["headroom"]], ["at ceiling"])

    def test_xray_subcommand_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "before.json", CENSUS_BEFORE)
            a = write(tmp, "after.json", CENSUS_AFTER)
            buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", "--diff", str(b), str(a)])
            out = json.loads(buf.getvalue())
        self.assertEqual(out["schema"], xray.DIFF_SCHEMA)
        self.assertEqual([x["label"] for x in out["deltas"]],
                         ["matmul_bf16", "rms_norm"])

    def test_xray_subcommand_diff_saved_reports(self):
        # --diff also accepts the JSON report written by a previous run.
        with tempfile.TemporaryDirectory() as tmp:
            for name, census in (("b.json", CENSUS_BEFORE), ("a.json", CENSUS_AFTER)):
                write(tmp, name.replace(".json", "-src.json"), census)
            import contextlib
            for src, rep in (("b-src.json", "b.json"), ("a-src.json", "a.json")):
                buf = __import__("io").StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["xray", str(Path(tmp) / src), "--json"])
                (Path(tmp) / rep).write_text(buf.getvalue())
            buf = __import__("io").StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", "--diff", str(Path(tmp) / "b.json"),
                          str(Path(tmp) / "a.json")])
            out = json.loads(buf.getvalue())
        self.assertEqual(out["schema"], xray.DIFF_SCHEMA)
        self.assertEqual(out["counts"]["changed"], 2)

    def test_xray_subcommand_diff_rejects_mixed_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "before.json", CENSUS_BEFORE)
            a = write(tmp, "after.json", CENSUS_AFTER)
            import contextlib
            with contextlib.redirect_stderr(__import__("io").StringIO()):
                with self.assertRaises(SystemExit):
                    cli.main(["xray", str(b), "--diff", str(b), str(a)])
                with self.assertRaises(SystemExit):
                    cli.main(["xray"])
                with self.assertRaises(SystemExit):
                    cli.main(["xray", str(b), "--compare"])

    def test_xray_subcommand_diff_rejects_incompatible_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "before.json", CENSUS_BEFORE)
            a = write(tmp, "after.json", CENSUS_AFTER)
            import contextlib
            with contextlib.redirect_stderr(__import__("io").StringIO()):
                for extra in ("--json", "--summary", "--bundle"):
                    args = ["xray", "--diff", str(b), str(a), extra]
                    if extra == "--bundle":
                        args.append(str(Path(tmp) / "out.json"))
                    with self.assertRaises(SystemExit, msg=extra):
                        cli.main(args)

    def test_xray_subcommand_diff_missing_or_unreadable_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write(tmp, "after.json", CENSUS_AFTER)
            garbage = write(tmp, "notes.txt", "not a receipt at all")
            import contextlib
            with contextlib.redirect_stderr(__import__("io").StringIO()):
                with self.assertRaises(SystemExit):
                    cli.main(["xray", "--diff", str(Path(tmp) / "gone.json"), str(a)])
                # An unreadable receipt side is an error, not a silent all-removed diff.
                with self.assertRaises(SystemExit):
                    cli.main(["xray", "--diff", str(garbage), str(a)])

    def test_xray_subcommand_diff_compare_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "before.json", CENSUS_BEFORE)
            a = write(tmp, "after.json", CENSUS_AFTER)
            buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", "--diff", str(b), str(a), "--compare"])
            md = buf.getvalue()
        self.assertIn("| delta | direction |", md)
        self.assertIn("matmul_bf16", md)
        self.assertIn("regression", md)
        self.assertIn("## Value totals", md)
        self.assertIn("counts:", md)
        self.assertNotIn("\"schema\"", md)

    def test_xray_subcommand_diff_ci_gate(self):
        # CENSUS: rms_norm gpu-ms goes 4.0 -> 5.0 = +25%; matmul_bf16 drops
        # (improvement) and must never trip the gate.
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "before.json", CENSUS_BEFORE)
            a = write(tmp, "after.json", CENSUS_AFTER)
            out_buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(out_buf):
                cli.main(["xray", "--diff", str(b), str(a), "--ci-gate", "50"])
            err_buf = __import__("io").StringIO()
            with contextlib.redirect_stdout(__import__("io").StringIO()), \
                    contextlib.redirect_stderr(err_buf):
                with self.assertRaises(SystemExit) as cm:
                    cli.main(["xray", "--diff", str(b), str(a), "--ci-gate", "10"])
            self.assertEqual(cm.exception.code, 3)
            self.assertIn("rms_norm", err_buf.getvalue())
            self.assertIn("25.0%", err_buf.getvalue())
            # Gate only applies to --diff
            with contextlib.redirect_stderr(__import__("io").StringIO()):
                with self.assertRaises(SystemExit):
                    cli.main(["xray", str(b), "--ci-gate", "10"])

    def test_diff_gate_ignores_improvements_and_non_numeric(self):
        def rep(rows):
            r = {k: [] for k in ("attribution", "headroom", "timeline", "compile", "tools",
                                 "sources", "flags", "skipped")}
            r["attribution"] = rows
            return r
        b = rep([{"component": "gpu", "label": "down", "value": 10.0, "unit": "ms",
                  "tool": "t", "src": "s"},
                 {"component": "gpu", "label": "new", "value": 0.0, "unit": "ms",
                  "tool": "t", "src": "s"}])
        a = rep([{"component": "gpu", "label": "down", "value": 5.0, "unit": "ms",
                  "tool": "t", "src": "s"},
                 {"component": "gpu", "label": "new", "value": 2.0, "unit": "ms",
                  "tool": "t", "src": "s"}])
        worst = xray.diff_gate(xray.diff(b, a))
        # 0 -> 2 is an infinite regression and wins over any finite pct.
        self.assertEqual(worst[0], float("inf"))
        self.assertEqual(worst[1]["label"], "new")

    def test_ci_gate_sees_regressions_beyond_top(self):
        import contextlib
        # 10 small +10% rows have bigger absolute deltas than one +900% row;
        # --top truncates it out of the printed list, but the gate must still
        # trip on it.
        def rep(rows):
            r = {k: [] for k in ("attribution", "headroom", "timeline", "compile", "tools",
                                 "sources", "flags", "skipped")}
            r["attribution"] = rows
            return r
        small = [{"component": "gpu", "label": f"k{i}", "value": 100.0 + i,
                  "unit": "ms", "tool": "t", "src": "s"} for i in range(10)]
        small_a = [{**r, "value": r["value"] * 1.10} for r in small]
        big_b = [{"component": "gpu", "label": "huge", "value": 1.0,
                  "unit": "ms", "tool": "t", "src": "s"}]
        big_a = [{"component": "gpu", "label": "huge", "value": 10.0,
                  "unit": "ms", "tool": "t", "src": "s"}]
        d = xray.diff(rep(small + big_b), rep(small_a + big_a), top=10)
        self.assertEqual(len(d["deltas"]), 10)  # truncated
        self.assertFalse(any(r["label"] == "huge" for r in d["deltas"]))
        worst = xray.diff_gate(d)
        self.assertEqual(worst[1]["label"], "huge")
        self.assertAlmostEqual(worst[0], 900.0)
        with tempfile.TemporaryDirectory() as tmp:
            schema = {"schema": xray.REPORT_SCHEMA}
            b = write(tmp, "before.json", {**rep(small + big_b), **schema})
            a = write(tmp, "after.json", {**rep(small_a + big_a), **schema})
            err_buf = __import__("io").StringIO()
            with contextlib.redirect_stdout(__import__("io").StringIO()), \
                    contextlib.redirect_stderr(err_buf):
                with self.assertRaises(SystemExit) as cm:
                    cli.main(["xray", "--diff", str(b), str(a), "--top", "10",
                              "--ci-gate", "500"])
            self.assertEqual(cm.exception.code, 3)
            self.assertIn("huge", err_buf.getvalue())

    def test_ci_gate_rejects_non_finite_or_negative(self):
        import contextlib
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "b.json", CENSUS_BEFORE)
            a = write(tmp, "a.json", CENSUS_AFTER)
            for bad in ("nan", "inf", "-5"):
                with contextlib.redirect_stderr(__import__("io").StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        cli.main(["xray", "--diff", str(b), str(a), "--ci-gate", bad])
                self.assertEqual(cm.exception.code, 2)

    def test_gate_scope_new_and_removed_rows(self):
        # New and removed rows have no matched baseline: they are listed in the
        # diff for review but never trip the gate (a kernel rename would
        # otherwise read as an infinite regression).
        def rep(rows):
            r = {k: [] for k in ("attribution", "headroom", "timeline", "compile", "tools",
                                 "sources", "flags", "skipped")}
            r["attribution"] = rows
            return r
        b = rep([{"component": "gpu", "label": "old", "value": 1.0, "unit": "ms",
                  "tool": "t", "src": "s"}])
        a = rep([{"component": "gpu", "label": "old", "value": 1.0, "unit": "ms",
                  "tool": "t", "src": "s"},
                 {"component": "gpu", "label": "fresh", "value": 9.0, "unit": "ms",
                  "tool": "t", "src": "s"},
                 {"component": "gpu", "label": "n", "value": 5, "unit": "count",
                  "tool": "t", "src": "s"}])
        self.assertIsNone(xray.diff_gate(xray.diff(b, a)))
        b2 = rep([{"component": "gpu", "label": "rate", "value": 9.0, "unit": "tok/s",
                   "tool": "t", "src": "s"},
                  {"component": "gpu", "label": "gone", "value": 3.0, "unit": "ms",
                   "tool": "t", "src": "s"}])
        self.assertIsNone(xray.diff_gate(xray.diff(b2, rep([]))))
        # But a matched row that loses throughput still trips (direction-aware).
        c = rep([{"component": "gpu", "label": "rate", "value": 9.0, "unit": "tok/s",
                  "tool": "t", "src": "s"}])
        c2 = rep([{"component": "gpu", "label": "rate", "value": 4.5, "unit": "tok/s",
                   "tool": "t", "src": "s"}])
        worst = xray.diff_gate(xray.diff(c, c2))
        self.assertEqual(worst[0], 50.0)
        self.assertEqual(worst[1]["label"], "rate")

    def test_xray_subcommand_diff_carries_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "before.json", CENSUS_BEFORE)
            a = write(tmp, "after.json", CENSUS_AFTER)
            buf = __import__("io").StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", "--diff", str(b), str(a)])
            out = json.loads(buf.getvalue())
        self.assertIn("skipped", out["before"])
        self.assertIn("skipped", out["after"])


CUDA_LLMPROBE = {
    "schema": "cuda-xray-llmprobe/1",
    "ok": True,
    "status": "CANDIDATE_FASTER",
    "mode": "same-model",
    "primary_metric": "decode_tok_s",
    "blocks": 4,
    "per_block_metrics": {
        "wall_ms": {"baseline": [5000.0, 5010.0, 4990.0, 5005.0],
                    "candidate": [4500.0, 4510.0, 4490.0, 4500.0]},
        "ttft_ms": {"baseline": [200.0, 210.0, 195.0, 205.0],
                    "candidate": [180.0, 175.0, 185.0, 180.0]},
        "decode_tok_s": {"baseline": [100.0, 101.0, 99.0, 100.5],
                         "candidate": [110.0, 111.0, 109.0, 110.5]},
    },
    "primary_stats": {"geom_speedup_pct": 10.04, "geom_speedup_pct_exact": 10.0432,
                      "p_value": 0.001, "holm_significant": True},
    "drift": {"ok": True, "violations": []},
    "output_parity": {"all_match": True, "mismatched_prompts": []},
    "generation_samples": {
        "baseline": ["The kernel launches on the default stream and the copy overlaps compute."],
        "candidate": ["The kernel launches on the default stream while the copy overlaps compute."],
    },
}

CUDA_PICK = {
    "schema": "cuda-xray-pick/3",
    "ok": True,
    "status": "PICKED",
    "winner_selected": True,
    "spec_id": "qmm-q4",
    "sm_arch": "sm_89",
    "rounds": 8,
    "comparisons": {
        "v2": {"ok": True, "statistically_significant": True,
               "geom_speedup_pct": 6.2, "geom_speedup_pct_exact": 6.234,
               "p_value": 0.004, "holm": {"holm_significant": True},
               "multiplicity_adjusted_significant": True},
        "v3": {"ok": True, "statistically_significant": False,
               "geom_speedup_pct": 0.4, "p_value": 0.31,
               "holm": {"holm_significant": False},
               "multiplicity_adjusted_significant": False},
    },
    "drift": {"ok": True, "violations": []},
    "winner_label": "v2",
    "winner_stats": {"geom_speedup_pct": 6.2, "geom_speedup_pct_exact": 6.234,
                     "p_value": 0.004,
                     "holm": {"holm_significant": True},
                     "multiplicity_adjusted_significant": True},
}

CUDA_PICK_NO_WINNER = {
    "schema": "cuda-xray-pick/3",
    "ok": True,
    "status": "NO_WINNER",
    "winner_selected": False,
    "spec_id": "qmm-q4",
    "sm_arch": "sm_89",
    "rounds": 8,
    "reason": "no candidate beat baseline within tolerance",
    "comparisons": {
        "v2": {"ok": True, "statistically_significant": False,
               "geom_speedup_pct": 0.1, "p_value": 0.9,
               "holm": {"holm_significant": False},
               "multiplicity_adjusted_significant": False},
    },
    "drift": {"ok": True, "violations": []},
    "winner_label": None,
    "winner_stats": None,
}

CUDA_DIFF_RECEIPT = {
    "schema": "cuda-xray-diff-receipt/3",
    "ok": True,
    "parity_passed": True,
    "eligible_for_pick": True,
    "all_bitwise_equal": False,
    "parity_mode": "numeric-tolerance",
    "bug_category": None,
    "spec_id": "qmm-q4",
    "cases_tested": [{"shape": [128, 64]}, {"shape": [256, 64]}],
    "variants": ["baseline", "v2", "v3"],
}

CUDA_PICK_CACHE = {
    "schema": "cuda-xray-pick-cache/3",
    "by_sm": {
        "sm_89": {
            "qmm-q4::abcd1234::efgh5678": {
                "schema": "cuda-xray-pick/3", "spec_id": "qmm-q4",
                "winner_label": "v2", "sm_arch": "sm_89"},
        },
        "sm_90": {},
    },
}

METAL_SHADER_PROFILE = {
    "version": 1,
    "kind": "shader_profile",
    "ok": True,
    "executable_sha256": "a1b2c3d4e5f6a1b2c3d4",
    "metal3_counters_forced": True,
    "process": {"pid": 1234, "name": "sushi"},
    "total_seconds": 0.040,
    "matched_rows": 40,
    "excluded_rows": 3,
    "window_excluded_rows": 0,
    "kernels": [
        {"name": "qmm_q4_k32", "samples": 30, "seconds": 0.030,
         "avg_us": 1000.0, "share": 0.75},
        {"name": "rmsnorm", "samples": 10, "seconds": 0.010,
         "avg_us": 1000.0, "share": 0.25},
    ],
    "limitations": ["External sampling can perturb latency."],
}

METAL_STREAM_XRAY = {
    "ok": True,
    "kind": "stream_xray",
    "event_count": 312,
    "critical_path": {
        "attribution_mode": "window", "window_scope": "trace",
        "window_ms": 2000.0,
        "gpu_busy_ms": 1400.0, "gpu_busy_pct": 70.0,
        "gpu_idle_ms": 600.0,
        "stalled_on_ssd_ms": 400.0, "stalled_on_ssd_pct": 20.0,
        "stalled_on_cpu_ms": 150.0, "stalled_on_cpu_pct": 7.5,
        "unattributed_idle_ms": 50.0, "unattributed_idle_pct": 2.5,
    },
    "gpu": {
        "qmm_q4": {"count": 96, "total_ms": 900.0, "share_of_gpu_busy_pct": 64.3,
                   "p50_us": 8000.0, "p95_us": 14000.0},
        "softmax": {"count": 48, "total_ms": 200.0, "share_of_gpu_busy_pct": 14.3,
                    "p50_us": 3000.0, "p95_us": 5000.0},
    },
    "ssd": {"read_p99_ms": 12.0, "write_p99_ms": 30.0},
    "cpu": {"tokenize": {"count": 12, "total_ms": 80.0, "p50_us": 5000.0, "p95_us": 9000.0}},
    "layer_hotspots": [{"layer": "layer.7", "wait_ms": 300.0, "ssd_ms": 200.0}],
    "findings": [{"severity": "high", "category": "ssd_stall",
                  "message": "GPU stalls on SSD reads"}],
    "metal4_kernels": [{"name": "m4_gemm", "seconds": 0.5, "samples": 240,
                        "avg_us": 2083.3, "share": 0.36,
                        "pso_max_threads_per_tg": 384,
                        "device_family": "apple4"}],
    "metal4_dispatch_count": 240,
}


class ParseVariantReceipts(unittest.TestCase):
    """The cuda-xray pick/llmprobe/diff-receipt and metal-xray shader/stream report schemas."""

    def test_llmprobe_arms_and_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "llmprobe.json", CUDA_LLMPROBE)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "cuda-xray")
        self.assertEqual(rec["kind"], "llmprobe")
        self.assertEqual(rec["meta"]["status"], "CANDIDATE_FASTER")
        rows = {a["label"]: a["value"] for a in rec["attribution"]}
        self.assertAlmostEqual(rows["baseline decode_tok_s"], 100.25)
        self.assertAlmostEqual(rows["candidate decode_tok_s"], 110.25)
        self.assertIn("candidate ttft_ms", rows)
        h = rec["headroom"][0]
        self.assertAlmostEqual(h["value"], 10.04)
        self.assertIn("CANDIDATE_FASTER", h["note"])

    def test_llmprobe_refusal_and_parity_flags(self):
        d = dict(CUDA_LLMPROBE, ok=False, status="REFUSED_GPU_BUSY",
                 errors=["gpu busy"],
                 output_parity={"all_match": False, "mismatched_prompts": [{"prompt_index": 0}]})
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "llmprobe.json", d)
            rec = xray.parse(p)
        self.assertTrue(any("REFUSED_GPU_BUSY" in f for f in rec["flags"]))
        self.assertTrue(any("parity failed" in f for f in rec["flags"]))

    def test_llmprobe_degeneration_gate_flags_spam(self):
        spam = " " * 60 + "x"
        d = dict(
            CUDA_LLMPROBE,
            generation_samples={"baseline": [spam], "candidate": [spam]},
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "llmprobe.json", d)
            rec = xray.parse(p)
        self.assertFalse(rec["meta"]["degeneration_ok"])
        self.assertTrue(any("degeneration gate" in f for f in rec["flags"]))

    def test_llmprobe_degeneration_gate_fails_closed_on_short_output(self):
        d = dict(
            CUDA_LLMPROBE,
            generation_samples={"baseline": ["ok"], "candidate": ["   "]},
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "llmprobe.json", d)
            rec = xray.parse(p)
        self.assertFalse(rec["meta"]["degeneration_ok"])
        self.assertTrue(any("no output long enough" in f for f in rec["flags"]))
        self.assertTrue(any("not trustworthy" in f for f in rec["flags"]))

    def test_llmprobe_degeneration_gate_fails_closed_without_samples(self):
        d = {k: v for k, v in CUDA_LLMPROBE.items() if k != "generation_samples"}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "llmprobe.json", d)
            rec = xray.parse(p)
        self.assertFalse(rec["meta"]["degeneration_ok"])
        self.assertTrue(any("no output long enough" in f for f in rec["flags"]))

    def test_llmprobe_degeneration_gate_passes_clean_completions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "llmprobe.json", CUDA_LLMPROBE)
            rec = xray.parse(p)
        self.assertTrue(rec["meta"]["degeneration_ok"])
        self.assertFalse(any("degeneration gate" in f for f in rec["flags"]))

    def test_llmprobe_dally_tax_attribution(self):
        d = dict(
            CUDA_LLMPROBE,
            dally={"n_layers": 32, "hidden_size": 4096, "batch": 1, "seq_len": 1, "bytes_per_activation": 2},
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "llmprobe.json", d)
            rec = xray.parse(p)
        rows = {a["label"]: a["value"] for a in rec["attribution"]}
        self.assertEqual(rows["Dally tax per layer"], 2 * 4096 * 2)
        self.assertEqual(rec["compile"][0]["value"], 32 * 2 * 4096 * 2)

    def test_cuobjdump_resource_local_zero_gate(self):
        text = (
            "Resource usage:\n"
            "  LOCAL:0\n"
            "  LOCAL:4\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "resource.txt"
            p.write_text(text)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "cuobjdump-resource")
        self.assertTrue(any("LOCAL" in f for f in rec["flags"]))

    def test_pick_winner_and_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "pick.json", CUDA_PICK)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "pick")
        self.assertEqual(rec["meta"]["winner"], "v2")
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertAlmostEqual(rows["v2 vs baseline"]["value"], 6.23)
        self.assertIn("significant=True", rows["v2 vs baseline"]["note"])
        self.assertIn("significant=False", rows["v3 vs baseline"]["note"])
        self.assertEqual(len(rec["headroom"]), 1)
        self.assertAlmostEqual(rec["headroom"][0]["value"], 6.23)

    def test_pick_no_winner_flags_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "pick.json", CUDA_PICK_NO_WINNER)
            rec = xray.parse(p)
        self.assertTrue(any("NO_WINNER" in f for f in rec["flags"]))
        self.assertEqual(rec["headroom"], [])

    def test_pick_cache_lists_winners(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "pick-cache.json", CUDA_PICK_CACHE)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "pick-cache")
        self.assertEqual(rec["meta"]["sm_arches"], ["sm_89", "sm_90"])
        row = rec["attribution"][0]
        self.assertEqual(row["value"], 1)
        self.assertIn("sm_89:qmm-q4=v2", row["note"])

    def test_diff_receipt_parity_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "diff.json", CUDA_DIFF_RECEIPT)
            rec = xray.parse(p)
        self.assertEqual(rec["kind"], "diff-receipt")
        self.assertTrue(rec["meta"]["eligible_for_pick"])
        self.assertTrue(any("not bitwise equal" in f for f in rec["flags"]))
        row = rec["attribution"][0]
        self.assertEqual(row["label"], "variants verified")
        self.assertEqual(row["value"], 3)
        failed = dict(CUDA_DIFF_RECEIPT, ok=False, parity_passed=False,
                      eligible_for_pick=False, bug_category="edge-nan")
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "diff.json", failed)
            rec = xray.parse(p)
        self.assertTrue(any("edge-nan" in f for f in rec["flags"]))

    def test_metal_shader_profile_kernels(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "shader-profile.json", METAL_SHADER_PROFILE)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "metal-xray")
        self.assertEqual(rec["kind"], "shader-profile")
        self.assertEqual(rec["meta"]["process"], "sushi")
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertAlmostEqual(rows["qmm_q4_k32"]["value"], 30.0)
        self.assertAlmostEqual(rows["qmm_q4_k32"]["share"], 0.75)
        self.assertIn("30 samples", rows["qmm_q4_k32"]["note"])
        self.assertTrue(any("3 shader samples outside" in f for f in rec["flags"]))

    def test_metal_shader_profile_failure_reason(self):
        d = dict(METAL_SHADER_PROFILE, ok=False, kernels=[],
                 matched_rows=0, total_seconds=0.0,
                 reason="no shader samples matched the launched process")
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "shader-profile.json", d)
            rec = xray.parse(p)
        self.assertTrue(any("no shader samples matched" in f for f in rec["flags"]))

    def test_metal_stream_xray_critical_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "stream.json", METAL_STREAM_XRAY)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "metal-xray")
        self.assertEqual(rec["kind"], "stream-xray")
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertAlmostEqual(rows["GPU busy"]["value"], 1400.0)
        self.assertAlmostEqual(rows["GPU idle"]["value"], 600.0)
        self.assertEqual(rows["stalled on SSD"]["component"], "ssd")
        self.assertAlmostEqual(rows["stalled on SSD"]["share"], 0.2)
        self.assertAlmostEqual(rows["kernel qmm_q4"]["value"], 900.0)
        self.assertAlmostEqual(rows["kernel qmm_q4"]["share"], 0.643)
        self.assertAlmostEqual(rows["host tokenize"]["value"], 80.0)
        self.assertAlmostEqual(rows["metal4 kernel m4_gemm"]["value"], 500.0)
        self.assertAlmostEqual(rows["metal4 kernel m4_gemm"]["share"], 0.36)
        self.assertEqual(rec["meta"]["pso_max_threads_per_tg"], 384)
        self.assertEqual(rec["meta"]["dispatch_count"], 240)
        tl = rec["timeline"][0]
        self.assertEqual(tl["track"], "gpu")
        self.assertAlmostEqual(tl["busy_pct"], 70.0)
        busy = next(h for h in rec["headroom"] if h["label"] == "GPU busy in the window")
        self.assertEqual(busy["value"], 70.0)
        self.assertTrue(any("[high] ssd_stall: GPU stalls on SSD reads" in f
                            for f in rec["flags"]))

    def test_unified_summary_filters_by_bare_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep = xray.ingest([write(tmp, "s.json", METAL_STREAM_XRAY),
                               write(tmp, "p.json", METAL_SHADER_PROFILE),
                               write(tmp, "c.json", CPU_XRAY)])
        s = xray.summarize(rep)
        tools = {b.get("tool_name") for b in s["bottlenecks"]}
        self.assertTrue({"metal-xray", "cpu-xray"} <= tools)
        for t in ("metal-xray:stream-xray", "metal-xray:shader-profile", "cpu-xray:live-receipt"):
            self.assertIn(t, s["tools"])
        rows = [a for a in rep["attribution"] if a.get("tool_kind") == "metal-xray:stream-xray"]
        self.assertTrue(all(a.get("tool_name") == "metal-xray" for a in rows))
        # v2 compat: `tool` still carries the tool:kind flavor string
        self.assertTrue(all(a.get("tool") == "metal-xray:stream-xray" for a in rows))
        self.assertTrue(rows)

    def test_diff_against_v2_saved_report_matches(self):
        # A report saved before tool_name/tool_kind existed diffs cleanly
        # against today's shape: same rows, zero spurious new/removed.
        with tempfile.TemporaryDirectory() as tmp:
            rep = xray.ingest([write(tmp, "s.json", METAL_STREAM_XRAY)])
        old_shape = {"attribution": [
            {k: v for k, v in a.items() if k not in ("tool_name", "tool_kind")}
            for a in rep["attribution"]]}
        d = xray.diff(old_shape, rep)
        self.assertEqual(d["counts"]["new"], 0)
        self.assertEqual(d["counts"]["removed"], 0)
        d = xray.diff(rep, old_shape)
        self.assertEqual(d["counts"]["new"], 0)
        self.assertEqual(d["counts"]["removed"], 0)

    def test_shader_profile_without_kind_detected(self):
        d = {"total_seconds": 3.25, "matched_rows": 1624, "excluded_rows": 6,
             "kernels": [{"name": "qmv_tile_bf16", "samples": 812, "seconds": 1.9,
                          "avg_us": 2340.0, "share": 0.585}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "shader-profile.json", d)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "metal-xray")
        self.assertEqual(rec["kind"], "shader-profile")
        top = next(a for a in rec["attribution"] if a["label"] == "qmv_tile_bf16")
        self.assertAlmostEqual(top["value"], 1900.0)

    def test_out_of_range_share_is_dropped(self):
        d = dict(METAL_SHADER_PROFILE,
                 kernels=[{"name": "k", "samples": 4, "seconds": 0.01, "share": 1.7}])
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "shader-profile.json", d)
            rec = xray.parse(p)
        row = next(a for a in rec["attribution"] if a["label"] == "k")
        self.assertIsNone(row.get("share"))
        # a forensic share_of_gpu_busy_pct outside 0..100 is dropped the same way
        d = dict(METAL_STREAM_XRAY,
                 gpu={"qmm_q4": {"count": 3, "total_ms": 12.0,
                                 "share_of_gpu_busy_pct": 130.0}})
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "stream.json", d)
            rec = xray.parse(p)
        row = next(a for a in rec["attribution"] if a["label"] == "kernel qmm_q4")
        self.assertIsNone(row.get("share"))
        # and a critical-path percent out of range
        d = dict(METAL_STREAM_XRAY,
                 critical_path={**METAL_STREAM_XRAY["critical_path"],
                                "stalled_on_ssd_pct": 250.0})
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "stream.json", d)
            rec = xray.parse(p)
        row = next(a for a in rec["attribution"] if a["label"] == "stalled on SSD")
        self.assertIsNone(row.get("share"))

    def test_new_schemas_reach_report_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [write(tmp, n, o) for n, o in (
                ("p.json", CUDA_PICK), ("l.json", CUDA_LLMPROBE),
                ("s.json", METAL_SHADER_PROFILE), ("x.json", METAL_STREAM_XRAY))]
            rep = xray.ingest(paths)
        tools = set(rep["tools"])
        for t in ("cuda-xray:pick", "cuda-xray:llmprobe",
                  "metal-xray:shader-profile", "metal-xray:stream-xray"):
            self.assertIn(t, tools)
        md = xray.markdown(rep)
        self.assertIn("pick winner v2", md)



# ---------------------------------------------------------------------------
# v0.3 diagnostics: ODR duplicate symbols, spill cliffs, CP-KV, bw profiler
# ---------------------------------------------------------------------------

ODR_ELFMAP = {
    "schema": "coreglass/odr-elfmap/1",
    "objects": [
        {"path": "libmlx.so", "format": "so", "symbols": [
            {"name": "QuantizedBlockLoader<void, 4>", "type": "W", "size": 8192,
             "demangled": "QuantizedBlockLoader<void, 4>::load()"},
            {"name": "helper_init", "type": "T", "demangled": "helper_init"},
            {"name": "static_table", "type": "D", "demangled": "static_table"},
        ]},
        {"path": "shaders.metallib", "format": "metallib", "symbols": [
            {"name": "QuantizedBlockLoader<void, 4>", "type": "W", "size": 12288,
             "demangled": "QuantizedBlockLoader<void, 4>::load()"},
            {"name": "qmm_main", "type": "T", "demangled": "qmm_main"},
        ]},
    ],
}

SPILL_CLIFF = {
    "schema": "coreglass/spill-cliff/1",
    "platform": "rdna4",
    "kernels": [
        {"name": "qkv_gemm", "isa": "rdna4", "spilled_regs": 0, "regs": 128},
        {"name": "attn_bwd", "isa": "rdna4", "spilled_regs": 268, "regs": 256,
         "scratch_bytes": 2048},
        {"name": "rmsnorm", "isa": "agx", "spills": 12, "fills": 18,
         "gprs": 66},
    ],
}

CPKV = {
    "schema": "coreglass/cp-kv/1",
    "gpu_uuid": "GPU-4f2c1a90-1111-2222-3333-444455556666",
    "windows": [
        {"window_s": 5.0, "queued_tokens": 4200, "evicted_tokens": 0,
         "cache_hit_tokens": 3800},
        {"window_s": 5.0, "queued_tokens": 4200, "evicted_tokens": 2600,
         "cache_hit_tokens": 400},
    ],
}

BW_PROFILE = {
    "schema": "coreglass/bw/1",
    "gpu_uuid": "GPU-4f2c1a90-1111-2222-3333-444455556666",
    "gpu_name": "RTX 5060 Ti",
    "dma_probe": {"bytes": 2147483648, "seconds": 2.0},
    "gemv_probe": {"bytes": 9223372036, "seconds": 2.0,
                   "cache_bytes": 4096},
    "overlap": {"seconds": 5.0},
}


class V03Diagnostics(unittest.TestCase):
    def test_odr_duplicates_flagged_per_symbol(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "odr.json", ODR_ELFMAP)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "coreglass")
        flags = "; ".join(rec["flags"])
        self.assertIn("QuantizedBlockLoader", flags)
        self.assertIn("libmlx.so", flags)
        self.assertIn("shaders.metallib", flags)
        self.assertNotIn("helper_init", flags)
        self.assertNotIn("qmm_main", flags)
        dup = next(a for a in rec["attribution"] if "QuantizedBlockLoader" in a["label"])
        self.assertEqual(dup["value"], 2)
        self.assertEqual(dup["unit"], "objects")

    def test_odr_unique_only_has_no_flags(self):
        d = {"schema": "coreglass/odr-elfmap/1", "objects": [
            {"path": "a.so", "format": "so", "symbols": [
                {"name": "f", "type": "T", "demangled": "f"}]},
            {"path": "b.so", "format": "so", "symbols": [
                {"name": "g", "type": "T", "demangled": "g"}]},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "odr.json", d)
            rec = xray.parse(p)
        self.assertEqual(rec["flags"], [])
        self.assertEqual(len(rec["attribution"]), 2)

    def test_spill_cliff_flags_252plus_on_reg_isas(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cliff.json", SPILL_CLIFF)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("attn_bwd", flags)
        self.assertIn("268", flags)
        self.assertNotIn("qkv_gemm:", flags)
        # AGX spill-op kernels belong to the shaderdb path, not the cliff gate
        self.assertTrue(any("rmsnorm" in a["label"] for a in rec["attribution"]))

    def test_spill_cliff_rows_and_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cliff.json", SPILL_CLIFF)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["attn_bwd spilled regs"]["value"], 268)
        self.assertEqual(rows["qkv_gemm registers"]["value"], 128)
        self.assertEqual(rec["meta"]["kernels"], 3)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["kernels at or past the spill cliff"], 1)

    def test_spill_cliff_ops_never_trip_cliff(self):
        # w71: AGX spill-op counts are operations, not register-file
        # occupancy — {spills:300,fills:10,regs:10} must not read as
        # "300 spilled regs past the 252 cliff".
        d = {"schema": "coreglass/spill-cliff/1", "platform": "agx",
             "kernels": [{"name": "gemm_agx", "isa": "agx",
                          "spills": 300, "fills": 10, "regs": 10}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cliff.json", d)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertNotIn("cliff", flags)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["gemm_agx spill+fill ops"]["value"], 310)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["kernels at or past the spill cliff"], 0)

    def test_spill_cliff_null_regs_does_not_raise(self):
        # w71: {"regs": null} raised TypeError out of xray.parse; after the
        # fix the registers row is skipped for a null value instead of
        # emitting None.
        d = {"schema": "coreglass/spill-cliff/1", "platform": "rdna4",
             "kernels": [{"name": "k", "regs": None, "spilled_regs": 4},
                         {"name": "k2", "spills": 5, "fills": 2, "regs": None}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cliff.json", d)
            rec = xray.parse(p)
        self.assertEqual(rec["meta"]["kernels"], 2)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["k spilled regs"]["value"], 4)
        self.assertNotIn("k registers", rows)
        self.assertNotIn("k2 registers", rows)

    def test_spill_cliff_regs_only_kernel_kept(self):
        # w71 regression: a kernel with only regs/gprs (no spill columns) is
        # a valid below-cliff capture — registers row, kernel count and the
        # headroom share all stay.
        d = {"schema": "coreglass/spill-cliff/1", "platform": "cuda",
             "kernels": [{"name": "plain", "isa": "sm90", "regs": 255}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cliff.json", d)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["plain registers"]["value"], 255)
        self.assertEqual(rec["meta"]["kernels"], 1)
        self.assertEqual(rec["flags"], [])
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["kernels at or past the spill cliff"], 0)
        self.assertEqual(comp["captured kernels"], 1)
        head = next(h for h in rec["headroom"] if "below the spill cliff" in h["label"])
        self.assertEqual(head["value"], 100.0)

    def test_odr_local_and_weak_ignored_unless_definitions_differ(self):
        # w71: local symbols (lowercase nm types) and weak/COMDAT folds are
        # not ODR hazards; weak symbols across objects are flagged only when
        # their definitions differ (size).
        d = {"schema": "coreglass/odr-elfmap/1", "objects": [
            {"path": "a.so", "symbols": [
                {"name": "local_fn", "type": "t", "size": 10},
                {"name": "folded_w", "type": "W", "size": 100},
                {"name": "folded_v", "type": "V", "size": 100}]},
            {"path": "b.so", "symbols": [
                {"name": "local_fn", "type": "t", "size": 10},
                {"name": "folded_w", "type": "W", "size": 100},
                {"name": "folded_v", "type": "V", "size": 100}]},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "odr.json", d)
            rec = xray.parse(p)
        self.assertEqual(rec["flags"], [])
        # A weak symbol whose two definitions differ IS flagged — both the
        # W and the V tier (w71 caught V sitting in the local-skip set).
        d["objects"][1]["symbols"][1]["size"] = 200
        d["objects"][1]["symbols"][2]["size"] = 300
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "odr.json", d)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("folded_w", flags)
        self.assertIn("folded_v", flags)

    def test_odr_same_object_duplicate_counts_distinct_paths(self):
        # w71: a symbol listed twice in one object reported "2 objects
        # (a.so, a.so)". Count distinct paths.
        d = {"schema": "coreglass/odr-elfmap/1", "objects": [
            {"path": "a.so", "symbols": [
                {"name": "dup_strong", "type": "T", "size": 16},
                {"name": "dup_strong", "type": "T", "size": 16}]},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "odr.json", d)
            rec = xray.parse(p)
        # Same object, same size: not a cross-object ODR risk.
        self.assertEqual(rec["flags"], [])
        # Differing sizes within one object: duplicate definition risk.
        d["objects"][0]["symbols"][1]["size"] = 32
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "odr.json", d)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("1 objects (a.so)", flags)
        self.assertNotIn("a.so, a.so", flags)

    def test_cpkv_eviction_rate_and_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cpkv.json", CPKV)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertAlmostEqual(rows["window evicted tokens"]["value"], 2600)
        flags = "; ".join(rec["flags"])
        self.assertIn("evicting", flags)
        self.assertIn("62%", flags)
        self.assertNotIn("window 1", flags)

    def test_cpkv_requires_uuid(self):
        d = {"schema": "coreglass/cp-kv/1", "windows": CPKV["windows"]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cpkv.json", d)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["gpu uuid"]["value"], "unknown")

    def test_coda_dma_pages_per_transfer(self):
        d = {"schema": "coreglass/coda-dma/1",
             "gpu_uuid": "GPU-1234",
             "transfers": [{"pages": 8, "bytes": 32768}, {"pages": 4, "bytes": 16384},
                           {"pages": 2, "bytes": 8192}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-dma.json", d)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["gpu uuid"]["value"], "GPU-1234")
        self.assertEqual(rows["DMA transfers"]["value"], 3)
        self.assertEqual(rows["pages transferred"]["value"], 14)
        self.assertAlmostEqual(rows["pages per transfer"]["value"], 14 / 3, places=5)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["bytes moved by DMA"], 57344)
        # well coalesced (>= 2 pages/transfer on every leg) -> no flag
        self.assertEqual(rec["flags"], [])

    def test_coda_dma_undercoalesced_flags(self):
        d = {"schema": "coreglass/coda-dma/1",
             "transfers": [{"pages": 1, "bytes": 4096}] * 6}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-dma.json", d)
            rec = xray.parse(p)
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("1.0 pages/transfer", rec["flags"][0])

    def test_coda_smcopy_interference(self):
        d = {"schema": "coreglass/coda-smcopy/1",
             "gpu_uuid": "GPU-1234",
             "copies": 120, "copy_bytes": 503316480,
             "kernel_busy_s": 2.0, "overlapped_s": 1.4}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-smcopy.json", d)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["SM copies"]["value"], 120)
        self.assertEqual(rows["SM copy bytes"]["value"], 503316480)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertAlmostEqual(comp["copy/kernel interference share"], 0.7)
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("70%", rec["flags"][0])

    def test_coda_smcopy_low_interference_clean(self):
        d = {"schema": "coreglass/coda-smcopy/1",
             "copies": 40, "copy_bytes": 16777216,
             "kernel_busy_s": 2.0, "overlapped_s": 0.3}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-smcopy.json", d)
            rec = xray.parse(p)
        self.assertEqual(rec["flags"], [])

    def test_coda_dma_aggregate_shape(self):
        # w70's aggregate: transfers/pages/bytes as plain numbers.
        d = {"schema": "coreglass/coda-dma/1",
             "transfers": 6, "pages": 9, "bytes": 36864}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-dma.json", d)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["DMA transfers"]["value"], 6)
        self.assertEqual(rows["pages transferred"]["value"], 9)
        self.assertAlmostEqual(rows["pages per transfer"]["value"], 1.5, places=6)
        self.assertIn("under-coalesced", "; ".join(rec["flags"]))

    def test_coda_dma_malformed_legs_flagged_not_crash(self):
        d = {"schema": "coreglass/coda-dma/1",
             "transfers": [1, 2, "x"]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-dma.json", d)
            rec = xray.parse(p)
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("malformed", rec["flags"][0])
        # no numeric rows computed from garbage
        rows = {a["label"] for a in rec["attribution"]}
        self.assertNotIn("pages per transfer", rows)

    def test_coda_dma_negative_aggregate_flagged(self):
        d = {"schema": "coreglass/coda-dma/1",
             "transfers": -5, "pages": -9}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-dma.json", d)
            rec = xray.parse(p)
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("malformed", rec["flags"][0])

    def test_coda_smcopy_negative_busy_flagged(self):
        d = {"schema": "coreglass/coda-smcopy/1",
             "kernel_busy_s": -0.7, "overlapped_s": 0.3}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-smcopy.json", d)
            rec = xray.parse(p)
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("malformed", rec["flags"][0])
        self.assertEqual(rec["compile"], [])

    def test_coda_dma_mixed_legs_message_matches_behavior(self):
        d = {"schema": "coreglass/coda-dma/1",
             "transfers": [{"pages": 2, "bytes": 8192}, "junk"]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-dma.json", d)
            rec = xray.parse(p)
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("rate computed from 1 valid leg(s) only", rec["flags"][0])
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["pages per transfer"]["value"], 2.0)

    def test_coda_dma_bool_counts_refused(self):
        d = {"schema": "coreglass/coda-dma/1",
             "transfers": True, "pages": True}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-dma.json", d)
            rec = xray.parse(p)
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("malformed", rec["flags"][0])
        self.assertEqual(rec["attribution"], rec["attribution"][:1])

    def test_coda_smcopy_non_numeric_busy_flagged(self):
        d = {"schema": "coreglass/coda-smcopy/1",
             "kernel_busy_s": "oops", "overlapped_s": 0.5}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "coda-smcopy.json", d)
            rec = xray.parse(p)
        self.assertEqual(len(rec["flags"]), 1)
        self.assertIn("malformed", rec["flags"][0])
        self.assertEqual(rec["compile"], [])

    def test_bw_profile_rates_crossover_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "bw.json", BW_PROFILE)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertAlmostEqual(rows["PCIe DMA rate"]["value"], 1.073742, places=5)
        self.assertAlmostEqual(rows["host GEMV rate"]["value"], 4.611686018, places=6)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertAlmostEqual(comp["optimal miss split q*"], 0.232831, places=5)
        # crossover = (B_P / B_H) * m, with m = cache_bytes (4096 B = 4.096e-6 GB)
        self.assertAlmostEqual(comp["crossover cache size"], 9.53674e-07, places=9)
        self.assertEqual(rec["meta"]["gpu_uuid"], BW_PROFILE["gpu_uuid"])

    def test_bw_contended_overlap_flagged(self):
        # BW_PROFILE overlaps 5.0 s against 2.0 + 2.0 s probes: 2.5x the
        # longer probe, way past the 1.25x contention bar.
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "bw.json", BW_PROFILE)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("contend", flags)
        self.assertIn("2.50x", flags)

    def test_bw_partial_overlap_still_flagged(self):
        # w71: 0.9 s overlapped against 0.5 + 0.5 s parts beats the serial
        # sum but is 1.8x the longer probe — contention, not overlap.
        d = dict(BW_PROFILE, dma_probe={"bytes": 1000, "seconds": 0.5},
                 gemv_probe={"bytes": 2000, "seconds": 0.5},
                 overlap={"seconds": 0.9}, miss_ratio_m=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "bw.json", d)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("contend", flags)
        self.assertIn("1.80x", flags)

    def test_bw_clean_overlap_not_flagged(self):
        # 2.1 s against a 2.0 s longer probe is within 5% of perfect
        # overlap — no contention flag.
        d = dict(BW_PROFILE, dma_probe={"bytes": 1000, "seconds": 2.0},
                 gemv_probe={"bytes": 2000, "seconds": 1.0},
                 overlap={"seconds": 2.1})
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "bw.json", d)
            rec = xray.parse(p)
        self.assertEqual(rec["flags"], [])

    def test_bw_miss_ratio_zero_gives_zero_split(self):
        # w71: `or 1.0` turned an explicit miss_ratio_m=0 into q*=2.0.
        d = dict(BW_PROFILE, miss_ratio_m=0)
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "bw.json", d)
            rec = xray.parse(p)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["optimal miss split q*"], 0.0)
    def test_bw_gives_no_rate_for_a_probe_without_usable_numbers(self):
        # text bytes printed a measured 0 GB/s, and negative ones a negative rate, crossover and split
        for label, probe in (("bytes as text", {"bytes": "2147483648", "seconds": 2.0}),
                             ("negative bytes", {"bytes": -2147483648, "seconds": 2.0}),
                             ("negative seconds", {"bytes": 2147483648, "seconds": -2.0}),
                             ("no bytes", {"seconds": 2.0}), ("probe as text", "2.0 s")):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                rec = xray.parse(write(tmp, "bw.json", dict(BW_PROFILE, dma_probe=probe)))
                self.assertEqual([a["label"] for a in rec["attribution"]], ["host GEMV rate", "overlap wall"])
                self.assertEqual(rec["compile"], [])
                self.assertIn("dma_probe", " ".join(rec["flags"]))

    def test_bw_other_malformed_fields_do_not_sink_the_receipt(self):
        for label, change, overlap in (("overlap seconds as text", {"overlap": {"seconds": "5.0"}}, False),
                                       ("overlap as a list", {"overlap": [5.0]}, False),
                                       ("overlap seconds as a flag", {"overlap": {"seconds": True}}, False),
                                       ("negative overlap", {"overlap": {"seconds": -5.0}}, False),
                                       ("miss bytes as text", {"miss_bytes": "4096"}, True),
                                       ("negative miss bytes", {"miss_bytes": -4096}, True)):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                rec = xray.parse(write(tmp, "bw.json", dict(BW_PROFILE, **change)))
                rows = {a["label"]: a["value"] for a in rec["attribution"]}
                self.assertAlmostEqual(rows["PCIe DMA rate"], 1.073742, places=5)
                self.assertEqual("overlap wall" in rows, overlap)
                comp = {c["label"]: c["value"] for c in rec["compile"]}
                # without a usable miss_bytes the pool size comes from the GEMV probe's cache_bytes, as before
                self.assertAlmostEqual(comp["crossover cache size"], 9.53674e-07, places=9)

    def test_bw_miss_ratio_outside_a_share_gives_no_split(self):
        for m in (-1, 5, "0.5", True):
            with self.subTest(m=m), tempfile.TemporaryDirectory() as tmp:
                rec = xray.parse(write(tmp, "bw.json", dict(BW_PROFILE, miss_ratio_m=m)))
                self.assertNotIn("optimal miss split q*", [c["label"] for c in rec["compile"]])
                self.assertIn("miss_ratio_m", " ".join(rec["flags"]))

    def test_cpu_xray_stream_bandwidth_must_be_a_number_above_zero(self):
        # most of these printed as a measured bandwidth ("True GB/s", "-3 GB/s", "nan GB/s"), and 0 was dropped silently
        for bad in ("120.5", -3, True, [120.5], 0, 0.0, False, "", []):
            doc = dict(CPU_XRAY, memory_probe=dict(CPU_XRAY["memory_probe"], stream_read_gbs=bad))
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                rec = xray.parse(write(tmp, "cpu.json", doc))
                self.assertNotIn("stream read bandwidth", [h["label"] for h in rec["headroom"]])
                self.assertIn("stream_read_gbs", " ".join(rec["flags"]))

    def test_cpu_xray_without_a_stream_bandwidth_has_no_flag_for_it(self):
        for probe in ({}, {"stream_read_gbs": None}, None):
            with self.subTest(probe=probe), tempfile.TemporaryDirectory() as tmp:
                rec = xray.parse(write(tmp, "cpu.json", dict(CPU_XRAY, memory_probe=probe)))
                self.assertNotIn("stream read bandwidth", [h["label"] for h in rec["headroom"]])
                self.assertNotIn("stream_read_gbs", " ".join(rec["flags"]))

    def test_v03_schemas_reach_report_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [write(tmp, n, o) for n, o in (
                ("o.json", ODR_ELFMAP), ("c.json", SPILL_CLIFF),
                ("k.json", CPKV), ("b.json", BW_PROFILE))]
            rep = xray.ingest(paths)
        tools = set(rep["tools"])
        for t in ("coreglass:odr-elfmap", "coreglass:spill-cliff",
                  "coreglass:cp-kv", "coreglass:bw"):
            self.assertIn(t, tools)
        md = xray.markdown(rep)
        self.assertIn("QuantizedBlockLoader", md)
        self.assertIn("attn_bwd", md)

    def test_rdna4_shaderdb_spilled_vgprs_surface_in_cliff_terms(self):
        text = """qmm_q4: SHADER STATS
*** SHADER STATS ***
SGPRs: 64
VGPRs: 256
Spilled VGPRs: 260
Spilled SGPRs: 0
***
"""



TWINCORE = {
    "schema": "coreglass/twincore-parity/1",
    "kernel": "rmsnorm_fused",
    "pairs": [
        {"tile": "t0", "ref_digest": "aabbccdd", "cand_digest": "aabbccdd",
         "ref_sum": 1.5, "cand_sum": 1.5, "elements": 4096},
        {"tile": "t1", "ref_digest": "11223344", "cand_digest": "ffee0011",
         "ref_sum": 2.5, "cand_sum": 2.5000001, "elements": 4096},
    ],
}

CUVERFLO = {
    "schema": "coreglass/cuverflo-scan/1",
    "kernel": "qmm_q4",
    "targets": [
        {"ir": "ptx", "instructions": ["mad.lo.u32", "ld.global.v4", "dp4a.s32.s32"],
         "unsupported": ["dp4a.s32.s32"]},
        {"ir": "spirv", "instructions": ["OpFAdd", "OpUDot"], "unsupported": []},
        {"ir": "air", "instructions": ["simd_dot"], "unsupported": ["simd_dot"]},
    ],
}


class V03ParityAndIR(unittest.TestCase):
    def test_twincore_flags_mismatched_pairs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "tc.json", TWINCORE)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("t1", flags)
        self.assertIn("rmsnorm_fused", flags)
        self.assertNotIn("tile t0 ", flags)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["bit-exact pairs"], 1)
        self.assertEqual(comp["mismatched pairs"], 1)
        head = next(h for h in rec["headroom"] if "bit-exact" in h["label"])
        self.assertEqual(head["value"], 50.0)

    def test_twincore_all_exact_is_clean(self):
        d = {"schema": "coreglass/twincore-parity/1", "kernel": "k",
             "pairs": [{"tile": "t0", "ref_digest": "x", "cand_digest": "x",
                        "elements": 8}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "tc.json", d)
            rec = xray.parse(p)
        self.assertEqual(rec["flags"], [])
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["bit-exact pairs"], 1)
        self.assertEqual(comp["mismatched pairs"], 0)

    def test_twincore_missing_digests_never_bit_exact(self):
        # w71: None == None counted an empty receipt as 100% parity. A pair
        # is bit-exact only when BOTH digests are present non-empty strings;
        # missing/empty digests are flagged unverified, never exact.
        d = {"schema": "coreglass/twincore-parity/1", "kernel": "k",
             "pairs": [{"tile": "t0", "ref_digest": None, "cand_digest": None},
                       {"tile": "t1", "ref_digest": "", "cand_digest": ""},
                       {"tile": "t2", "ref_digest": "aa", "cand_digest": None},
                       {"tile": "t3", "ref_digest": "bb", "cand_digest": "bb"}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "tc.json", d)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("t0", flags)
        self.assertIn("t1", flags)
        self.assertIn("t2", flags)
        self.assertIn("unverified", flags)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["bit-exact pairs"], 1)
        self.assertEqual(comp["mismatched pairs"], 0)
        self.assertEqual(comp["unverified pairs"], 3)
        self.assertEqual(comp["tiles compared"], 4)
        head = next(h for h in rec["headroom"] if "bit-exact" in h["label"])
        self.assertEqual(head["value"], 100.0)

    def test_twincore_empty_receipt_has_no_parity_share(self):
        # All-digests-missing receipt: zero verified pairs, so no
        # bit-exact share row is emitted at all.
        d = {"schema": "coreglass/twincore-parity/1", "kernel": "k",
             "pairs": [{"tile": "t0", "ref_digest": None, "cand_digest": None}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "tc.json", d)
            rec = xray.parse(p)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["bit-exact pairs"], 0)
        self.assertEqual(comp["unverified pairs"], 1)
        self.assertFalse(any("bit-exact tile share" in h["label"]
                             for h in rec["headroom"]))

    def test_cuverflo_flags_unsupported_per_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cv.json", CUVERFLO)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("dp4a.s32.s32", flags)
        self.assertIn("ptx", flags)
        self.assertIn("simd_dot", flags)
        self.assertIn("air", flags)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["ptx instructions"]["value"], 3)
        self.assertEqual(rows["spirv unsupported"]["value"], 0)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["targets scanned"], 3)
        self.assertEqual(comp["incompatible instructions"], 2)

    def test_cuverflo_string_unsupported_is_malformed_not_charwise(self):
        # w71: a string-valued "unsupported" iterated per character
        # ("bar.sync" -> flags for b, a, r, ...). Require a list.
        d = {"schema": "coreglass/cuverflo-scan/1", "kernel": "k",
             "targets": [{"ir": "ptx", "instructions": ["a"],
                          "unsupported": "bar.sync"}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cv.json", d)
            rec = xray.parse(p)
        flags = "; ".join(rec["flags"])
        self.assertIn("malformed", flags)
        self.assertIn("not a list", flags)
        # No per-character flags.
        self.assertNotIn(": b ", flags)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["incompatible instructions"], 0)

    def test_cpkv_hit_tokens_emitted(self):
        # w71: the parser reads cache_hit_tokens but never emits it, while
        # the PR body claims hit-token accounting.
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cpkv.json", CPKV)
            rec = xray.parse(p)
        rows = {a["label"]: a for a in rec["attribution"]}
        self.assertEqual(rows["window cache-hit tokens"]["value"], 400)
        comp = {c["label"]: c["value"] for c in rec["compile"]}
        self.assertEqual(comp["cache-hit tokens, all windows"], 4200)

    def test_cuverflo_clean_targets_pass(self):
        d = {"schema": "coreglass/cuverflo-scan/1", "kernel": "k",
             "targets": [{"ir": "ptx", "instructions": ["mad.lo.u32"],
                          "unsupported": []}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "cv.json", d)
            rec = xray.parse(p)
        self.assertEqual(rec["flags"], [])

    def test_new_schemas_reach_report_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [write(tmp, n, o) for n, o in (("t.json", TWINCORE),
                                                   ("v.json", CUVERFLO))]
            rep = xray.ingest(paths)
        tools = set(rep["tools"])
        self.assertIn("coreglass:twincore-parity", tools)
        self.assertIn("coreglass:cuverflo-scan", tools)
        md = xray.markdown(rep)
        self.assertIn("rmsnorm_fused", md)
        self.assertIn("dp4a.s32.s32", md)

class FloatRangeGate(unittest.TestCase):
    """A JSON whole number past the float range is refused, never a crash:
    math.isfinite raises OverflowError on it, and float() of its
    plain-decimal text form yields inf, refused by the isfinite check
    (the same family as #267/#338)."""

    def test_finite_and_positive_refuse_huge_whole_numbers(self):
        huge = 10 ** 400
        self.assertFalse(xray._finite(huge))
        self.assertIsNone(xray._positive(huge))
        self.assertIsNone(xray._tok_s_rate({"unit": "tok/s", "value": huge}))
        # finite controls still judge
        self.assertTrue(xray._finite(1.5))
        self.assertEqual(xray._positive(2.0), 2.0)
        self.assertEqual(xray._tok_s_rate({"unit": "tok/s", "value": 3.0}), 3.0)

    def test_an_ane_call_row_with_a_huge_plain_decimal_exec_is_missing(self):
        calls, missing, lines = xray._ane_call_rows(
            "gemm\t1\t2\t10\t" + "9" * 400 + "\ngemm\t2\t3\t10\t5.0\n")
        self.assertEqual((len(calls), missing, lines), (1, 1, 2))
        self.assertEqual(calls[0][3], 5.0)  # the good row stands


class CudaXrayNonFiniteFailClosed(unittest.TestCase):
    """NaN in a cuda receipt must not fail open. _parse neutralizes NaN/Infinity
    literals in files (parse_constant), but the numeric filters in
    _cuda_profile/_cuda_trace must fail closed on a non-finite float however it
    arrives — a programmatic caller can hand the parser a pre-parsed dict whose
    values are genuine NaN/inf floats — so these tests bypass _parse and pass
    pre-parsed dicts straight to the cuda parsers."""

    def _profile(self, tmp, kernel):
        # _cuda_profile reads kernel_metrics.kernels (tests/fixtures/xray/cuda-profile.json);
        # the dict is passed pre-parsed because _parse would neutralize the NaN literals
        d = {"schema": "cuda-xray-profile/1", "kind": "profile",
             "ok": True, "kernel_metrics": {"kernels": [kernel]}}
        p = write(tmp, "profile.json", d)
        return xray._cuda_profile(d, p)

    def test_nan_stall_row_cannot_suppress_the_dominant_stall_flag(self):
        # Old behavior: the NaN row passed the isinstance filter, sorted to the head
        # (-nan compares False), and `dom["value"] >= 25.0` was silently False -
        # the real 30% wait-stall flag vanished and the receipt said "nan%".
        kernel = {"short_name": "fa", "top_stalls": [
            {"stall": "long_scoreboard", "value": float("nan"), "unit": "%"},
            {"stall": "wait", "value": 30.0, "unit": "%"},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._profile(tmp, kernel)
        self.assertTrue(any("dominant warp stall wait 30%" in f for f in rec["flags"]))
        rows = [a for a in rec["attribution"] if "stall" in a["label"]]
        self.assertTrue(rows and all(a["value"] == a["value"] for a in rows))  # no NaN values

    def test_nan_sol_and_note_fields_stay_out_of_headroom(self):
        kernel = {"short_name": "fa", "sol_bw_pct": float("nan"), "sol_memory_pct": 55.0,
                  "sol_compute_pct": float("inf"), "achieved_occupancy_pct": float("nan"),
                  "l1_hit_pct": float("nan"), "l2_hit_pct": 41.0, "dram_bytes": float("nan")}
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._profile(tmp, kernel)
        head = [h for h in rec["headroom"] if "SOL" in h["label"]]
        self.assertEqual(len(head), 1)
        self.assertEqual(head[0]["value"], 55.0)  # only the finite SOL pct ranks
        self.assertAlmostEqual(head[0]["headroom_pct"], 45.0)
        self.assertNotIn("occupancy nan%", head[0].get("note") or "")
        self.assertNotIn("L1 hit nan%", head[0].get("note") or "")
        self.assertIn("L2 hit 41.0%", head[0].get("note") or "")
        self.assertNotIn("nan B moved", head[0].get("note") or "")

    def test_nan_share_and_host_gap_refused_in_trace_analysis(self):
        doc = {"schema": "cuda-xray-trace-analysis/1",
               "hotspots": [{"short_name": "fa", "total_us": 1000.0, "calls": 3,
                             "app_e2e_share_pct": float("nan"), "source_matches": {"matched": True}}],
               "host_gap_pct": float("nan")}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "trace.json", doc)
            rec = xray._cuda_trace(doc, p)  # pre-parsed: _parse would neutralize the NaN literals
        # a refused share is omitted from the row entirely (_att keeps only finite shares)
        self.assertIsNone(rec["attribution"][0].get("share"))
        self.assertFalse(any("GPU idle" in f for f in rec["flags"]))

    def test_finite_share_and_host_gap_still_report(self):
        doc = {"schema": "cuda-xray-trace-analysis/1",
               "hotspots": [{"short_name": "fa", "total_us": 1000.0, "calls": 3,
                             "app_e2e_share_pct": 61.0, "source_matches": {"matched": True}}],
               "host_gap_pct": 12.0}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "trace.json", doc)
            rec = xray.parse(p)
        self.assertAlmostEqual(rec["attribution"][0]["share"], 0.61)
        self.assertTrue(any("GPU idle 12.0%" in f for f in rec["flags"]))

    def test_1e999_share_refused_end_to_end(self):
        # 1e999 parses to float infinity. On main the row kept the value and its
        # share computed inf%; through this PR the share is refused (the row itself
        # stays, value 1.0 ms measured), and parse lists the row under unknowns.
        raw = ('{"schema": "cuda-xray-trace-analysis/1", "hotspots": ['
               '{"short_name": "fa", "total_us": 1000.0, "calls": 3, '
               '"app_e2e_share_pct": 1e999, "source_matches": {"matched": true}}], '
               '"host_gap_pct": 9.0}')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.json"
            p.write_text(raw)
            rec = xray.parse(p)
        row = rec["attribution"][0]
        self.assertNotIn("share", row)  # refused share, not inf%
        self.assertEqual(row["value"], 1.0)  # the measured ms stands
        self.assertTrue(any("GPU idle 9.0%" in f for f in rec["flags"]))

    def test_401_digit_whole_number_refused_end_to_end(self):
        # A JSON whole number too large for a float raised OverflowError in math.isfinite
        # (and would have raised again at the first division). _finite refuses it at the
        # gate: parse drops the row and names it under evidence.unknowns, no traceback.
        big = "1" + "0" * 400
        raw = ('{"schema": "cuda-xray-profile/1", "kind": "profile", "ok": true, '
               '"timeline": {"top_kernels": [{"name": "fa", "total_us": ' + big + ', '
               '"calls": 2, "avg_us": 600.0}]}}')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "profile.json"
            p.write_text(raw)
            rec = xray.parse(p)
        self.assertEqual(rec.get("attribution"), [])
        unknowns = json.dumps(rec.get("evidence", {}).get("unknowns", []))
        self.assertIn("no value in the receipt", unknowns)


class ReceiptOverflowFailClosed(unittest.TestCase):
    """A JSON whole number too large for a float is not a measurement. A receipt
    carrying a 400-digit count or timestamp must not fail open: divisions and
    float multiplications on it raise OverflowError, so every gate that admits a
    number to arithmetic routes through _finite/_fnum first. These receipts are
    raw files through xray.parse (a 400-digit literal parses to a Python int;
    json.loads does not overflow), exercising the gates end to end."""

    def _raw(self, tmp, name, text):
        p = Path(tmp) / name
        p.write_text(text)
        return xray.parse(p)

    def test_mlx_gpu_profile_huge_dispatch_ticks_refused(self):
        # t0/t1 are GPU ticks times meta.period_ns. A 400-digit t1 made
        # t1 * period overflow before the timed filter refused the record.
        big = "1" + "0" * 400
        raw = ("\n".join([json.dumps({"k": "meta", "period_ns": 1.0, "valid_bits": 64,
                                            "device": "Apple", "host_t0": 0}),
                                 json.dumps({"k": "kn", "names": ["fa"]}),
                                 '{"k": "d", "s": 0, "e": 0, "t0": ' + big + ', "t1": ' + big + '}',
                                 json.dumps({"k": "d", "s": 0, "e": 0, "t0": 10, "t1": 60}),
                                 json.dumps({"k": "end", "t": 1000})]) + "\n")
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._raw(tmp, "profile.jsonl", raw)
        rows = [t for t in rec["timeline"] if t["track"] == "gpu"]
        self.assertTrue(rows)
        self.assertEqual(rows[0]["spans"], 1)  # only the finite dispatch became a span

    def test_sushi_timeline_huge_ts_ns_refused(self):
        # int(r["ts_ns"]) of a 400-digit stamp kept it; the span arithmetic later
        # overflowed. The finite gate refuses the record at the filter.
        big = "1" + "0" * 400
        raw = ('{"lane": "gpu", "event": "gpu.dispatch", "ts_ns": ' + big + ', "dur_ns": 5, '
               '"meta": {"kernel": "bad"}}\n'
               '{"lane": "gpu", "event": "gpu.dispatch", "ts_ns": 100, "dur_ns": 50, '
               '"meta": {"kernel": "fa"}}\n')
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._raw(tmp, "timeline.jsonl", raw)
        names = [a["label"] for a in rec["attribution"]]
        self.assertTrue(any("fa" in n for n in names))
        self.assertFalse(any("bad" in n for n in names))

    def test_vulkan_trace_huge_span_stamps_refused(self):
        big = "1" + "0" * 400
        doc = {"schema": "vulkan-trace/1",
               "spans": [{"track": "gpu", "name": "bad", "ts_ns": int(big), "dur_ns": 10},
                         {"track": "gpu", "name": "fa", "ts_ns": 100, "dur_ns": 40}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "trace.json", doc)
            rec = xray.parse(p)
        self.assertEqual([a["label"] for a in rec["attribution"]], ["fa"])

    def test_census_huge_totals_refused(self):
        # gpu_ms_total / gpu_busy_fraction / wall_ms_median feed shares and
        # percentages: each division overflowed on a 400-digit int.
        big = int("1" + "0" * 400)
        doc = {"steady": {"gpu_ms_total": big, "gpu_busy_fraction": big,
                          "wall_ms_median": big, "gpu_ms_median": 5},
               "top_kernels_by_gpu_ms": [["fa", big, 3]]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "census.json", doc)
            rec = xray.parse(p)
        self.assertEqual(rec["attribution"], [])
        self.assertEqual(rec["headroom"], [])

    def test_engine_counters_huge_busy_ns_refused(self):
        # A sysfs counter dump writes raw integers; a 400-digit busy_ns is an
        # int, so it passed isinstance(int) and then crashed at busy_ns / 1e6.
        big = "1" + "0" * 400
        raw = "busy_ns " + big + "\njobs 4\nsubmit_count 2\n"
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._raw(tmp, "agx_stats", raw)
        labels = [a["label"] for a in rec["attribution"]]
        self.assertFalse(any("engine busy" in l for l in labels))
        self.assertTrue(any("jobs" in l for l in labels))

    def test_dispatch_profile_huge_share_pct_keeps_row_drops_share(self):
        big = int("1" + "0" * 400)
        doc = {"schema_version": "metal_xray.dispatch_profile.v1",
               "kernels": [{"name": "fa", "gpu_ms": 1.5, "share_pct": big}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "dispatch.json", doc)
            rec = xray.parse(p)
        row = rec["attribution"][0]
        self.assertEqual(row["value"], 1.5)
        self.assertNotIn("share", row)

    def test_iso_claim_huge_wall_ms_refused(self):
        # wall_ms / 1000.0 overflowed on a 400-digit int before the arm could be
        # priced; the finite gate leaves the arm out, the good arm still reports.
        big = int("1" + "0" * 400)
        doc = {"schema": "coreglass/iso-claim/v1",
               "baseline": {"wall_ms": big, "tokens": 50},
               "candidate": {"wall_ms": 200.0, "tokens": 50}}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "claim.json", doc)
            rec = xray.parse(p)
        labels = [a["label"] for a in rec["attribution"]]
        self.assertTrue(any("candidate" in l for l in labels))
        self.assertFalse(any("baseline" in l for l in labels))

    def test_diff_gate_huge_delta_is_not_a_regression(self):
        # abs(a - b) on 400-digit ints overflowed in float multiplication; an
        # unmeasurable delta is skipped like a non-numeric one, never "infinite".
        big = int("1" + "0" * 400)
        worst = xray._gate_worst([
            {"direction": "regression", "before": big, "after": big * 3, "label": "x"},
            {"direction": "regression", "before": 10.0, "after": 20.0, "label": "y"}])
        self.assertEqual(worst[1]["label"], "y")
        self.assertAlmostEqual(worst[0], 100.0)

    def test_exl3_kslab_huge_samples_refused_with_value_error(self):
        # samples_us is the arm's raw evidence; a 400-digit sample is refused by
        # the bench contract (ValueError), not by an OverflowError traceback.
        big = int("1" + "0" * 400)
        doc = {"slab_mb": 64,
               "rows": [{"shape": "4096x4096x4", "bit_diffs": 0,
                         "samples_us": {"A": [big], "B": [5.0]}}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "bench.json", doc)
            with self.assertRaises(ValueError):
                xray.parse(p)

    def test_perf_json_huge_counter_refused(self):
        # perf -j counter-values are strings; "9"*400 floats to inf and then
        # round(inf) raised OverflowError. The counter is refused, not measured.
        raw = ('{"counter-value": "' + "9" * 400 + '", "event": "cycles", "metric-unit": "cycles"}\n'
               '{"counter-value": "1234567", "event": "instructions", "metric-unit": "instructions"}\n')
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._raw(tmp, "perf.jsonl", raw)
        values = [a["value"] for a in rec["attribution"]]
        self.assertTrue(all(v is not None and v == v for v in values))


if __name__ == "__main__":
    unittest.main()
