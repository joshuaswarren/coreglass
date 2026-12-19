import unittest
from pathlib import Path as P

from coreglass import verify_ptx
from coreglass import xray

FIXTURE_PTXAS = P(__file__).resolve().parent / "fixtures" / "xray" / "cuda-ptxas.log"

CLEAN_PTX = """
.version 8.0
.target sm_90
.visible .entry gemm() {
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f16.f16 {%r0}, %r1, %r2, %p0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    st.shared.u32 [%r3], %r4;
    bar.sync 0;
    ld.shared.u32 %r5, [%r3];
}
"""

CLEAN_TWO_ENTRY = """
.version 8.0
.entry a() {
    st.shared.u32 [%r1], %r2;
    bar.sync 0;
    ld.shared.u32 %r3, [%r1];
}
.entry b() {
    st.shared.u32 [%r4], %r5;
}
"""

BAD_SMEM = """
.version 8.0
.entry race() {
    st.shared.u32 [%r1], %r2;
    ld.shared.u32 %r3, [%r1];
}
"""

BAD_COND_BAR = """
.version 8.0
.entry pred_bar() {
    @%p1 bar.sync 0;
    st.shared.u32 [%r1], %r2;
}
"""

BAD_WGMMA = """
.version 8.0
.entry hopper() {
    wgmma.mma_async.sync.aligned.m64n64k16.f16.f16 {%r0}, %r1, %r2, %p0;
    ld.global.f32 %r3, [%rd1];
}
"""

BAD_WGMMA_FENCE = """
.version 8.0
.entry need_fence() {
    st.shared.u32 [%r1], %r2;
    wgmma.mma_async.sync.aligned.m64n64k16.f16.f16 {%r0}, %r1, %r2, %p0;
}
"""

LOCAL_RISK_PTX = """
.version 8.0
.entry spillish() {
    ld.local.f32 %r1, [%rd1];
}
"""

SAME_LINE_PTX = """
.version 8.0
.entry packed() {
    st.shared.u32 [%r1], %r2; ld.shared.u32 %r3, [%r1];
}
"""

COMMENT_MASKED = """
.version 8.0
.entry ok_comment() {
    st.shared.u32 [%r1], %r2;
    // ld.shared.u32 %r3, [%r1];
    bar.sync 0;
    ld.shared.u32 %r4, [%r1];
}
"""

PTX_MATCH_LOG = """
.version 8.0
.entry gemm_tiled_kernel() {
    ret;
}
.entry rmsnorm_kernel() {
    ret;
}
"""


class VerifyPtx(unittest.TestCase):
    def rules(self, src, **kw):
        return {f["rule"] for f in verify_ptx.verify(src, "k.ptx", **kw)["findings"]}

    def test_clean_single_entry(self):
        rep = verify_ptx.verify(CLEAN_PTX, "k.ptx")
        self.assertEqual(rep["schema"], "coreglass/ptx-gate-report/v1")
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["meta"]["entries_scanned"], 1)

    def test_empty_source_raises(self):
        with self.assertRaises(ValueError):
            verify_ptx.verify("", "k.ptx")
        with self.assertRaises(ValueError):
            verify_ptx.verify("   \n", "k.ptx")

    def test_cuda_source_rejected(self):
        with self.assertRaises(ValueError):
            verify_ptx.verify("__global__ void k() {}", "k.cu")

    def test_malformed_ptx_rejected(self):
        with self.assertRaises(ValueError):
            verify_ptx.verify("not ptx at all", "k.ptx")

    def test_ptxas_log_empty_or_unrelated(self):
        with self.assertRaises(ValueError):
            verify_ptx.verify(CLEAN_PTX, "k.ptx", ptxas_log="")
        with self.assertRaises(ValueError):
            verify_ptx.verify(CLEAN_PTX, "k.ptx", ptxas_log="hello world")

    def test_smem_missing_barrier(self):
        self.assertIn("smem-missing-barrier", self.rules(BAD_SMEM))

    def test_conditional_bar_sync(self):
        self.assertIn("conditional-bar-sync", self.rules(BAD_COND_BAR))

    def test_wgmma_ordering(self):
        rules = self.rules(BAD_WGMMA)
        self.assertTrue({"wgmma-commit-missing", "wgmma-wait-missing"} & rules)

    def test_wgmma_fence_missing(self):
        self.assertIn("wgmma-fence-missing", self.rules(BAD_WGMMA_FENCE))

    def test_local_mem_is_risk_not_evidence(self):
        self.assertIn("ptx-local-mem-risk", self.rules(LOCAL_RISK_PTX))

    def test_same_line_instructions(self):
        self.assertIn("smem-missing-barrier", self.rules(SAME_LINE_PTX))

    def test_comments_do_not_trigger_false_race(self):
        self.assertNotIn("smem-missing-barrier", self.rules(COMMENT_MASKED))

    def test_cross_entry_no_bleed(self):
        rep = verify_ptx.verify(CLEAN_TWO_ENTRY, "k.ptx")
        self.assertEqual(rep["meta"]["entries_scanned"], 2)
        self.assertTrue(rep["ok"])
        ptx = ".entry a(){ st.shared.u32 [%r1], %r2; } .entry b(){ ld.shared.u32 %r3, [%r1]; }"
        self.assertEqual(self.rules(ptx), set())

    def test_divergent_branches_and_negated_predicates(self):
        for code in ("@!%p bar.sync 0;", "@%p bra SKIP; bar.sync 0; SKIP: ret;",
                     "@%p bra.uni SKIP; bar.sync 0; SKIP: ret;",
                     "@!%p bra.sync SKIP; bar.sync 0; @%q bra SKIP; SKIP: ret;"):
            with self.subTest(code=code):
                self.assertIn("conditional-bar-sync", self.rules(".entry k() { " + code + " }"))
        self.assertEqual(self.rules(".entry k() { @%p bra.uni JOIN; JOIN: bar.sync 0; ret; }"), set())

    def test_unconditional_jump_cannot_credit_a_skipped_barrier(self):
        src = (".entry k() {\n st.shared.u32 [%r1], %r2;\n bra SKIP;\n bar.sync 0;\n"
               "SKIP:\n ld.shared.u32 %r3, [%r1];\n ret;\n}")
        report = verify_ptx.verify(src, "k.ptx")
        self.assertEqual([(f["line"], f["rule"]) for f in report["findings"]], [(3, "skipped-bar-sync")])
        self.assertEqual(self.rules(src.replace("bra SKIP;", "")), set())

    def test_conditional_wgmma_wait_does_not_prove_completion(self):
        src = CLEAN_PTX.replace("wgmma.wait_group", "@!%p0 wgmma.wait_group")
        self.assertIn("conditional-wgmma", self.rules(src))

    def test_grouped_mma_and_accumulator_ordering(self):
        issue = "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%f0,%f1,%f2,%f3}, %rd0,%rd1,1,1,1,0,0;"
        ptx = (".entry k() { wgmma.fence.sync.aligned; " + issue * 2 +
               "wgmma.commit_group.sync.aligned; ld.global.u32 %r1, [%rd2]; "
               "wgmma.wait_group.sync.aligned 0; add.f32 %f4, %f0, %f2; ret; }")
        self.assertEqual(self.rules(ptx), set())
        self.assertIn("wgmma-wait-missing", self.rules(ptx.replace("aligned 0;", "aligned 1;")))
        self.assertIn("wgmma-wait-missing", self.rules(ptx.replace("ld.global.u32 %r1", "ld.global.f32 %f1")))
        self.assertIn("wgmma-commit-missing", self.rules(ptx.replace("wgmma.commit_group.sync.aligned;", "")))
        self.assertIn("wgmma-fence-missing", self.rules(ptx.replace("wgmma.fence.sync.aligned;", "")))

    def test_no_false_pass_from_comment_or_header_only(self):
        for src in ("// .entry fake() { ret; }", ".version 8.0", ".entry k() {", ".entry k() {}"):
            with self.assertRaises(ValueError):
                self.rules(src)

    def test_ptxas_spill_evidence_from_fixture(self):
        log = FIXTURE_PTXAS.read_text()
        rep = verify_ptx.verify(
            PTX_MATCH_LOG,
            "k.ptx",
            ptxas_log=log,
            log_path="cuda-ptxas.log",
        )
        rules = {f["rule"] for f in rep["findings"]}
        self.assertIn("register-spill-evidence", rules)
        self.assertNotIn("register-occupancy-risk", rules)
        spill = [f for f in rep["findings"] if f["rule"] == "register-spill-evidence"][0]
        self.assertEqual(spill["file"], "cuda-ptxas.log")

    def test_high_regs_without_spill_is_occupancy_risk_only(self):
        log = (
            "ptxas info    : Compiling entry function \'big\' for \'sm_89\'\n"
            "ptxas info    : Function properties for big\n"
            "ptxas info    : Used 168 registers, 0 bytes smem\n"
        )
        ptx = ".version 8.0\n.entry big() { ret; }\n"
        rules = self.rules(ptx, ptxas_log=log)
        self.assertIn("register-occupancy-risk", rules)
        self.assertNotIn("register-spill-evidence", rules)

    def test_receipt_xray_ingest(self):
        import json
        import tempfile

        rep = verify_ptx.verify(BAD_SMEM, "race.ptx")
        self.assertFalse(rep["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            path = P(tmp) / "receipt.json"
            path.write_text(json.dumps(rep))
            rec = xray.parse(path)
        self.assertEqual(rec["kind"], "ptx-gate-report")
        self.assertTrue(rec["flags"])


if __name__ == "__main__":
    unittest.main()
