"""End-to-end ingest of the committed fixture receipts plus the ranked
`coreglass xray --summary` bottleneck view (coreglass/xray-summary/v1)."""
import contextlib
import io
import json
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import xray

FIXTURES = Path(__file__).parent / "fixtures" / "xray"


def fixture_paths():
    return sorted(FIXTURES.iterdir())


def ingest_all():
    return xray.ingest([str(p) for p in fixture_paths()])


class FixtureIngest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = ingest_all()

    def test_every_fixture_family_is_recognized(self):
        tools = set(self.report["tools"])
        self.assertEqual(tools, {
            "ane-run:exec-time", "ane-run:exec-time-raw", "chrome-trace:trace-events",
            "cpu-xray:live-receipt", "cpu-xray:pprof-text",
            "cuda-xray:analyze", "cuda-xray:dev-check", "cuda-xray:dossier", "cuda-xray:ptxas-sass",
            "cuda-xray:profile", "cuda-xray:trace-analysis", "cuda-xray:app-wall-receipt",
            "cuda-xray:safe-kernel", "cuda-xray:tile-ir", "cuda-xray:verify-sync",
            "cuda-xray:world-model", "omarchy-mlx:gpu-profile", "omarchy-mlx:op-census",
            "mil-hwxc:benchmark", "mil-hwxc:plan", "mil-hwxc:anec-package", "honeykrisp:frame-anatomy",
            "omarchy-ane:ring-timeline", "driver-stats:ane-counters",
            "metal-xray:analyze",
            "metal-xray:timeline", "metal-xray:dispatch-profile", "optbench:eval-receipt", "perf:stat",
            "shaderdb:agx/xe-stats", "vulkan:compile-stats",
            "vulkan:timeline", "vulkan:pipeline-stats",
            "gpudebug:gpu-counters", "xcode:gpu-counters", "xctrace:gpu-counters"})
        # only the deliberately unrecognized prose file is skipped
        self.assertEqual(len(self.report["skipped"]), 1)
        self.assertTrue(self.report["skipped"][0]["src"].endswith("unrecognized.txt"))

    def test_cuda_analyze_spill_pressure(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "cuda-xray:analyze"]
        self.assertEqual(len(rows), 2)  # fa_fwd (52 spill ops) and moe_router (512 B local)
        fa = next(r for r in rows if r["label"] == "fa_fwd")
        self.assertEqual(fa["value"], 52)
        self.assertEqual(fa["unit"], "spill-ops")
        self.assertIn("168 regs", fa["note"])

    def test_cuda_profile_gpu_busy_headroom(self):
        heads = [h for h in self.report["headroom"] if h.get("tool_kind") == "cuda-xray:profile"]
        self.assertTrue(any(h["label"] == "GPU busy in the trace span" and h["value"] == 85.0
                            for h in heads))
        sol = [h for h in self.report["headroom"] if h.get("tool_kind") == "cuda-xray:profile"
               and h["label"].startswith("SOL headroom")]
        self.assertEqual(sol[0]["ceiling"], 100.0)

    def test_optbench_eval_receipt(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "optbench:eval-receipt"]
        solved = next(r for r in rows if r["label"] == "solved")
        self.assertEqual((solved["value"], solved["unit"]), (2, "tasks"))
        self.assertAlmostEqual(solved["share"], 0.5, places=3)
        moe = next(r for r in rows if r["label"] == "tokens · moe")
        self.assertEqual(moe["value"], 14014)
        self.assertIn("1/2 solved", moe["note"])
        decode = next(r for r in rows if r["label"] == "tokens · decode-bw")
        self.assertEqual(decode["value"], 4988)
        heads = [h for h in self.report["headroom"] if h.get("tool_kind") == "optbench:eval-receipt"]
        (fail,) = [h for h in heads if h["label"] == "failed-task token spend"]
        self.assertEqual((fail["value"], fail["ceiling"]), (16852, 19002))
        flags = [f for f in self.report["flags"] if "speed floor" in f]
        self.assertEqual(len(flags), 1)
        self.assertIn("oa-pub-002", flags[0])

    def test_metal_analyze_regime_split(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "metal-xray:analyze"]
        mem = next(r for r in rows if r["label"] == "mem regime")
        self.assertAlmostEqual(mem["share"], 700.0 / 920.0, places=3)
        self.assertEqual(mem["prov"], "modeled")
        regs = next(r for r in rows if r["label"] == "live registers (AIR proxy)")
        self.assertEqual(regs["value"], 96)

    def test_lfm3_metal_golden_receipt_parses(self):
        """Workbook #256: the Liquid4All/lfm3-metal golden fixture parses as a
        dispatch-profile receipt with every lfm.metal kernel attributed."""
        rec = xray.parse(FIXTURES / "lfm3-metal-dispatch.json")
        self.assertEqual((rec["tool"], rec["kind"]), ("metal-xray", "dispatch-profile"))
        labels = [row["label"] for row in rec["attribution"]]
        self.assertEqual(labels, ["lfm.metal::shortconv_depthwise<f32>",
                                  "lfm.metal::gated_mlp_proj<f32>",
                                  "lfm.metal::mixer_bmm<f16>"])
        self.assertAlmostEqual(sum(row["share"] for row in rec["attribution"]), 1.0)
        self.assertEqual(rec["flags"], [])
        self.assertEqual(rec["meta"]["dispatches"], 84)
        self.assertEqual([(s["spans"], s["busy_ms"]) for s in rec["timeline"]], [(84, 21.7)])
        # the exact-attributed rows must account for the reported timeline
        body = json.loads((FIXTURES / "lfm3-metal-dispatch.json").read_text())
        exact = sum(k["exact_cb_calls"] for k in body["kernels"])
        self.assertEqual(exact, rec["timeline"][0]["spans"])
        self.assertEqual(exact, rec["meta"]["dispatches"])

    def test_metal_dispatch_profile_occupancy(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "metal-xray:dispatch-profile"]
        matmul = next(r for r in rows if r["label"] == "mlx::core::matmul_kernel<float>")
        self.assertEqual((matmul["value"], matmul["unit"]), (30.4, "ms"))
        self.assertAlmostEqual(matmul["share"], 0.7221, places=4)
        self.assertIn("4096 B static TG", matmul["note"])
        self.assertIn("4 TG/c", matmul["note"])
        heads = {h["label"]: h for h in self.report["headroom"]
                 if h.get("tool_kind") == "metal-xray:dispatch-profile"}
        # one grid-fill row, for the kernel that costs the most GPU time among the under-filled ones
        self.assertEqual(list(heads), ["grid fill mlx::core::rms_norm_kernel<float>"])
        fill = heads["grid fill mlx::core::rms_norm_kernel<float>"]
        self.assertEqual((fill["value"], fill["ceiling"]), (1.0, 38))
        self.assertEqual(fill["prov"], "modeled")
        flags = [f for f in self.report["flags"] if "under-filled grid" in f]
        self.assertEqual(len(flags), 2)  # rms_norm and copy; the copy kernel fills 0.13 of a core
        occ = [f for f in self.report["flags"] if "occupancy ceiling" in f]
        self.assertEqual(len(occ), 1)  # only the 1 TG/c kernel
        self.assertIn("flash_attn", occ[0])
        tl = next(t for t in self.report["timeline"] if t.get("tool_kind") == "metal-xray:dispatch-profile"
                  and t.get("busy_ms") == 42.1)  # the committed m2-max dispatch receipt
        self.assertEqual((tl["spans"], tl["busy_ms"]), (72, 42.1))

    def test_cpu_xray_hotspots_and_amdahl(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "cpu-xray:live-receipt"]
        hot = next(r for r in rows if "fixture_hot_loop" in r["label"])
        self.assertAlmostEqual(hot["share"], 0.412, places=3)
        amdahl = [h for h in self.report["headroom"] if h.get("tool_kind") == "cpu-xray:live-receipt"]
        self.assertTrue(any(h["ceiling"] == 1.7 and h["unit"] == "x program" for h in amdahl))

    def test_cuda_ptxas_resource_rows(self):
        rows = [a for a in self.report["attribution"]
                if a.get("tool_kind") == "cuda-xray:ptxas-sass" and a["unit"] != "instrs"]
        # One stable unit per metric: a registers row and a spill-bytes row
        # per kernel (arch-suffixed labels keep multi-SM dumps distinct).
        gemm = next(r for r in rows if r["label"] == "gemm_tiled_kernel [sm_89]")
        self.assertEqual(gemm["value"], 168)
        self.assertEqual(gemm["unit"], "registers")
        self.assertIn("168 regs", gemm["note"])
        self.assertIn("12288 B smem", gemm["note"])
        spill = next(r for r in rows if r["label"] == "gemm_tiled_kernel [sm_89] spill bytes")
        self.assertEqual(spill["value"], 20)  # 8 spill stores + 12 spill loads
        self.assertEqual(spill["unit"], "spill-B")
        rms = next(r for r in rows if r["label"] == "rmsnorm_kernel [sm_89]")
        self.assertEqual(rms["value"], 40)
        self.assertEqual(rms["unit"], "registers")
        self.assertEqual(
            next(r for r in rows
                 if r["label"] == "rmsnorm_kernel [sm_89] spill bytes")["value"], 0)
        comp = [c for c in self.report["compile"]
                if c["label"] == "ptxas compile time"]
        self.assertAlmostEqual(comp[0]["value"], 14.55)
        flags = " ".join(self.report["flags"])
        self.assertIn("register spilling", flags)
        self.assertIn("occupancy cliff", flags)

    def test_cuda_sass_instruction_rows(self):
        rows = [a for a in self.report["attribution"]
                if a.get("tool_kind") == "cuda-xray:ptxas-sass" and a["unit"] == "instrs"]
        self.assertEqual(len(rows), 2)
        gemm = next(r for r in rows if r["label"] == "gemm_tiled_kernel [sm_89] SASS instrs")
        self.assertEqual(gemm["value"], 6)
        notes = " ".join(str(a.get("note")) for a in self.report["attribution"]
                         if a.get("tool_kind") == "cuda-xray:ptxas-sass")
        self.assertIn("2 local mem ops", notes)
        self.assertIn("1 BAR ops", notes)
        flags = " ".join(self.report["flags"])
        self.assertIn("LDL/STL", flags)

    def test_cuda_tile_ir_cubin_rows(self):
        rows = [a for a in self.report["attribution"]
                if a.get("tool_kind") == "cuda-xray:tile-ir"]
        labels = {r["label"]: r for r in rows}
        # per-(kernel, arch) register + spill rows; SASS rows only where dumped
        self.assertEqual(labels["gemm_sol [sm_120]"]["value"], 168)
        self.assertIn("tile 128x128x64", labels["gemm_sol [sm_120]"]["note"])
        self.assertEqual(labels["gemm_sol [sm_121]"]["value"], 172)
        self.assertEqual(labels["gemm_tail [sm_120] spill bytes"]["value"], 20)
        self.assertIn("gemm_sol [sm_121] SASS instrs", labels)
        self.assertNotIn("gemm_tail [sm_120] SASS instrs", labels)
        heads = [h for h in self.report["headroom"]
                 if h.get("tool_kind") == "cuda-xray:tile-ir"]
        self.assertEqual(heads[0]["label"], "Tile IR provenance share")
        self.assertEqual((heads[0]["value"], heads[0]["ceiling"]), (2, 3))
        flags = " ".join(self.report["flags"])
        self.assertIn("no Tile IR provenance", flags)
        self.assertIn("gemm_tail [sm_120]: 20 B spill", flags)
        unk = [u["kernel"] for u in self.report["evidence"]["unknowns"]
               if u["what"] == "SASS instruction mix"]
        self.assertIn("gemm_tail [sm_120]", unk)

    def test_cuda_safe_kernel_gate_rows(self):
        rows = [a for a in self.report["attribution"]
                if a.get("tool_kind") == "cuda-xray:safe-kernel"]
        labels = {r["label"]: r for r in rows}
        self.assertEqual(labels["spill bytes"]["value"], 0)
        self.assertEqual(labels["cuBLASLt parity max_abs_err"]["value"], 0.00042)
        self.assertEqual(labels["parity elements checked"]["value"], 1048576)
        self.assertEqual(labels["registers"]["value"], 168)
        self.assertEqual(labels["safe kernel throughput"]["unit"], "GFLOP/s")
        heads = {h["label"]: h for h in self.report["headroom"]
                 if h.get("tool_kind") == "cuda-xray:safe-kernel"}
        self.assertEqual(heads["safe kernel vs cuBLASLt"]["value"], 96.4)
        margin = heads["cuBLASLt parity margin"]
        self.assertEqual((margin["value"], margin["ceiling"]), (0.00042, 0.01))
        self.assertAlmostEqual(margin["headroom_pct"], 95.8)
        # a clean PASS emits no gate flags from this receipt
        self.assertFalse(any(f.startswith("[safe-kernel]")
                             for f in self.report["flags"]))

    def test_evidence_envelope_present_and_partitioned(self):
        ev = self.report["evidence"]
        self.assertEqual(set(ev), {"observations", "inferences",
                                   "unknowns", "limitations"})
        # every inference is a row the report marked prov=modeled
        modeled = {(r.get("tool"), r.get("label"))
                   for key in ("attribution", "headroom", "compile")
                   for r in self.report[key]
                   if r.get("prov") == "modeled"}
        listed = {(i.get("tool"), i.get("label")) for i in ev["inferences"]}
        self.assertTrue(listed <= modeled)

    def test_unmodeled_sass_ops_print_verbatim(self):
        unknowns = self.report["evidence"]["unknowns"]
        sass = {u["kernel"]: u["values"] for u in unknowns
                if u["what"] == "unmodeled SASS opcodes"}
        self.assertEqual(sass["gemm_tiled_kernel [sm_89]"],
                         ["IMAD.MOV.U32", "RET", "S2R"])
        self.assertEqual(sass["rmsnorm_kernel [sm_89]"],
                         ["LDG.E", "RET", "S2R"])
        # modeled ops never appear as unmodeled
        flat = [op for ops in sass.values() for op in ops]
        self.assertFalse(any(o.startswith(("LDL", "STL", "BAR"))
                             for o in flat))

    def test_no_sass_section_is_analysis_not_run_not_zero(self):
        text = (
            "ptxas info    : Compiling entry function 'k' for 'sm_89'\n"
            "ptxas info    : Function properties for k\n"
            "    Used 24 registers\n")
        rec = xray._cuda_ptxas_sass_text(text, "mem:<no-sass>")
        unk = [u for u in rec["evidence"]["unknowns"]
               if u["kernel"] == "k [sm_89]"]
        self.assertEqual(unk[0]["what"], "SASS instruction mix")
        self.assertIn("analysis not run", unk[0]["values"][0])
        # and no attribution row claims zero instructions
        self.assertFalse(any("SASS instrs" in a["label"]
                             for a in rec["attribution"]))

    def test_ane_op_names_record_verbatim_as_observations(self):
        obs = {v for u in self.report["evidence"]["observations"]
               if u["what"] == "ANE operation" for v in u["values"]}
        self.assertEqual({"conv2d", "matmul"}, obs)

    def test_ane_plan_missing_fields_are_unknowns(self):
        d = {"schema": "mil-hwxc.h13-linux-plan.v1",
             "programs": [{"file": "x.mil"}]}
        rec = xray._hwxc_plan(d, "mem:<sparse-plan>")
        unk = rec["evidence"]["unknowns"]
        self.assertEqual(unk[0]["what"], "plan program fields absent")
        self.assertEqual(sorted(unk[0]["values"]),
                         ["encoder", "operation", "taskDescriptors"])

    def test_skipped_receipt_is_a_limitation(self):
        rep = xray.build_report(
            [], [{"src": "bad.txt", "error": "unrecognized receipt format"}])
        self.assertEqual(rep["evidence"]["limitations"],
                         ["bad.txt: unrecognized receipt format"])

    def test_ptxas_multi_arch_no_phantom_rows(self):
        # One kernel name under two target SMs: one row per arch, zero
        # arch-less phantom rows, and arch-less "Function properties"
        # headers fold onto the kernel in flight.
        text = (
            "ptxas info    : Compiling entry function 'kern' for 'sm_80'\n"
            "ptxas info    : Function properties for kern\n"
            "    Used 20 registers, 8 bytes spill stores, 4 bytes spill loads\n"
            "ptxas info    : Compiling entry function 'kern' for 'sm_90'\n"
            "ptxas info    : Function properties for kern\n"
            "    Used 30 registers, 16 bytes spill stores, 4 bytes spill loads\n"
        )
        rec = xray._cuda_ptxas_sass_text(text, "mem:<two-arch>")
        rows = [a for a in rec["attribution"] if a["unit"] in ("registers", "spill-B")]
        labels = {r["label"]: r for r in rows}
        self.assertEqual(sorted(labels), [
            "kern [sm_80]", "kern [sm_80] spill bytes",
            "kern [sm_90]", "kern [sm_90] spill bytes"])
        self.assertEqual(labels["kern [sm_80]"]["value"], 20)
        self.assertEqual(labels["kern [sm_80] spill bytes"]["value"], 12)
        self.assertEqual(labels["kern [sm_90]"]["value"], 30)
        self.assertEqual(labels["kern [sm_90] spill bytes"]["value"], 20)

    def test_cpu_xray_pprof_rows(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "cpu-xray:pprof-text"]
        self.assertEqual(len(rows), 3)
        top = rows[0]
        self.assertEqual(top["label"], "matmul")
        self.assertAlmostEqual(top["value"], 38.5)
        self.assertAlmostEqual(top["share"], 0.385, places=3)  # real flat%, not renormalized
        self.assertIn("src/mm.c:88", top["note"])

    def test_metal_tgsram_occupancy_rows(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "metal-xray:analyze"]
        peak = next(r for r in rows if r["label"] == "peak threadgroup (disjoint)")
        self.assertEqual(peak["value"], 16840)
        cap = next(r for r in rows if r["label"] == "PSO max threads/TG")
        self.assertEqual(cap["value"], 576)
        self.assertEqual(cap["prov"], "reflection")
        self.assertIn("not_occupancy", cap["note"])
        bca = next(r for r in rows if r["label"] == "bank-conflict arrays")
        self.assertEqual(bca["value"], 2)
        self.assertEqual(bca["unit"], "arrays")
        self.assertIn("tileA[32x64]", bca["note"])
        self.assertIn("static_layout_hypothesis", bca["note"])
        flags = " ".join(self.report["flags"])
        self.assertIn("bank conflicts", flags)
        self.assertIn("tileB[64x16]", flags)

    def test_omarchy_census_shares(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "omarchy-mlx:op-census"]
        top = next(r for r in rows if r["label"] == "fixture_gemm_bf16")
        self.assertAlmostEqual(top["share"], 980.2 / 1820.5, places=3)
        busy = [h for h in self.report["headroom"] if h.get("tool_kind") == "omarchy-mlx:op-census"]
        self.assertEqual(busy[0]["value"], 91.0)

    def test_gpu_profile_dispatch_spans(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "omarchy-mlx:gpu-profile"]
        self.assertTrue(any(r["label"] == "gemv_q" and r["unit"] == "ms" for r in rows))
        host = [r for r in rows if r["component"] == "host"]
        self.assertTrue(any(r["label"] == "join wait" for r in host))

    def test_vulkan_compile_and_trace(self):
        comp = [c for c in self.report["compile"] if c.get("tool") == "vulkan"]
        self.assertTrue(any(c["label"] == "comp compiles" and c["value"] == 2 for c in comp))
        tracks = [t for t in self.report["timeline"] if t.get("tool") == "vulkan"]
        self.assertTrue(any(t["track"] == "gpu" and t["spans"] == 3 for t in tracks))

    def test_shaderdb_spill_pressure(self):
        # Real Honeykrisp AGX capture (omarchy-mlx receipt ns2397
        # 2026-10-07-bf16-direct-gemm/jw16/nnprobe-shaderdb-venv-c1.txt): all six
        # unique CS shaders are spill-free, so rows surface register counts.
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "shaderdb:agx/xe-stats"]
        self.assertEqual(len(rows), 6)
        cs = rows[0]
        self.assertEqual(cs["label"], "CS shader (337 instrs)")
        self.assertEqual(cs["value"], 111)
        self.assertEqual(cs["unit"], "gprs")
        self.assertIn("259 alu", cs["note"])
        self.assertIn("60 preamble inst", cs["note"])
        spill_free = [h for h in self.report["headroom"]
                      if h.get("tool_kind") == "shaderdb:agx/xe-stats"
                      and h["label"] == "spill-free shader share"]
        self.assertAlmostEqual(spill_free[0]["value"], 100.0, places=1)
        alu = [h for h in self.report["headroom"]
               if h.get("tool_kind") == "shaderdb:agx/xe-stats"
               and h["label"] == "ALU instruction share"]
        self.assertAlmostEqual(alu[0]["value"], 90.0, places=1)

    def test_ane_and_hwxc_latencies(self):
        rows = [a for a in self.report["attribution"] if a.get("tool_kind") == "ane-run:exec-time"]
        enc = next(r for r in rows if r["label"] == "encoder.m1")
        self.assertAlmostEqual(enc["value"], 1.55, places=2)
        comp = [c for c in self.report["compile"] if c.get("tool") == "mil-hwxc"]
        self.assertTrue(any("conv2d" in c["label"] and c["value"] == 4 for c in comp))

    def test_chrome_trace_spans(self):
        tracks = [t for t in self.report["timeline"] if t.get("tool") == "chrome-trace"]
        self.assertTrue(any(t["track"] == "fixture-server" for t in tracks))


class Summary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = ingest_all()
        cls.summary = xray.summarize(cls.report)

    def test_schema_and_counts(self):
        s = self.summary
        self.assertEqual(s["schema"], "coreglass/xray-summary/v1")
        self.assertEqual(s["counts"]["receipts"], 49)
        self.assertEqual(s["counts"]["skipped"], 1)
        self.assertEqual(s["counts"]["attribution"], len(self.report["attribution"]))
        self.assertEqual(len(s["tools"]), 49)

    def test_bottlenecks_ranked_by_share(self):
        shares = [b["share"] for b in self.summary["bottlenecks"] if b["share"] is not None]
        self.assertEqual(shares, sorted(shares, reverse=True))
        for i, b in enumerate(self.summary["bottlenecks"]):
            self.assertEqual(b["rank"], i + 1)
            self.assertIn("tool", b)
            self.assertIn("src", b)
        # the top measured share across the whole ingest leads the list
        top = self.summary["bottlenecks"][0]
        self.assertGreater(top["share"], 0.3)

    def test_shareless_rows_sort_last(self):
        bottlenecks = self.summary["bottlenecks"]
        none_idx = [i for i, b in enumerate(bottlenecks) if b["share"] is None]
        if none_idx:
            first_none = none_idx[0]
            self.assertTrue(all(b["share"] is None for b in bottlenecks[first_none:]))

    def test_headroom_ranked_by_factor(self):
        factors = [h["factor"] for h in self.summary["headroom"]]
        self.assertEqual(factors, sorted(factors, reverse=True))
        self.assertTrue(all(h["factor"] and h["factor"] > 1.0 for h in self.summary["headroom"]))

    def test_tracks_ranked_by_busy_pct(self):
        pcts = [t["busy_pct"] for t in self.summary["tracks"]]
        self.assertEqual(pcts, sorted(pcts, reverse=True))
        self.assertTrue(any(t["track"] == "gpu" for t in self.summary["tracks"]))

    def test_top_bounds_each_list(self):
        s = xray.summarize(self.report, top=3)
        self.assertLessEqual(len(s["bottlenecks"]), 3)
        self.assertLessEqual(len(s["headroom"]), 3)
        self.assertLessEqual(len(s["tracks"]), 3)
        s = xray.summarize(self.report, top=0)
        self.assertEqual(len(s["bottlenecks"]), 1)  # top clamps to at least 1

    def test_caveats_and_skipped_passthrough(self):
        self.assertTrue(any("spill" in c for c in self.summary["caveats"]))
        self.assertEqual(self.summary["skipped"], self.report["skipped"])

    def test_empty_report(self):
        s = xray.summarize(xray.build_report([], []))
        self.assertEqual(s["schema"], "coreglass/xray-summary/v1")
        self.assertEqual(s["bottlenecks"], [])
        self.assertEqual(s["headroom"], [])
        self.assertEqual(s["tracks"], [])
        self.assertEqual(s["counts"]["receipts"], 0)

    def test_cli_summary_flag(self):
        paths = [str(p) for p in fixture_paths()]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["xray", *paths, "--summary", "--top", "5"])
        out = json.loads(buf.getvalue())
        self.assertEqual(out["schema"], "coreglass/xray-summary/v1")
        self.assertLessEqual(len(out["bottlenecks"]), 5)
        self.assertEqual(out["counts"]["receipts"], 49)

    def test_cli_summary_default_and_out_file(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "summary.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main(["xray", str(FIXTURES / "cuda-analyze.json"),
                          "--summary", "-o", str(out_file)])
            out = json.loads(out_file.read_text())
        self.assertEqual(out["schema"], "coreglass/xray-summary/v1")
        self.assertEqual(len(out["bottlenecks"]), 2)  # both spill/local rows
        self.assertIn("attribution rows", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
