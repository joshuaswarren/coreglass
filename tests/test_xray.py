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

    def test_metal_analyze_regime_split_and_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "metal.json", METAL_ANALYZE)
            rec = xray.parse(p)
        self.assertEqual(rec["tool"], "metal-xray")
        shares = {a["label"]: a["share"] for a in rec["attribution"]
                  if a["prov"] == "modeled"}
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

    def test_parser_exception_lands_in_skipped_not_fatal(self):
        # a recognized shape that breaks a parser (dict-shaped top_kernels)
        bad = {"steady": {"gpu_busy_fraction": 0.5},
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


class Cli(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
