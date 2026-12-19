import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import guards, xray


def write(tmp, name, obj):
    path = Path(tmp) / name
    if isinstance(obj, str):
        path.write_text(obj)
    else:
        path.write_text(json.dumps(obj))
    return path


COMPILED_SRC = """
import torch
import torch.nn as nn


class DraftBlock(nn.Module):
    def __init__(self, idx):
        self.layer_idx = idx
        self.is_first = idx == 0

    def forward(self, x):
        if self.layer_idx == 0:
            return x * 2
        if 47 in self.taps:
            return x
        if self.layer_idx in [0, 47]:
            return x + 1
        if self.is_first:
            return x * 3
        return x


@torch.compile
def helper(self, x):
    return x + 1 if self.rank < 4 else x


@torch.compile(fullgraph=True)
def helper2(self, x):
    if self.depth >= 2:
        return x
    return x


def cold_path(self, x):
    if self.aux == 1:
        return x - 1
    return x
"""

DYNAMO_LOG = """
I1218 10:00:00 torch._dynamo hit recompile limit on function 'forward' in /m/model.py:10
Recompiling function forward in /m/model.py:10 triggered by the following guard failure: L['self'].layer_idx == 0
Recompiling function forward in /m/model.py:10 triggered by the following guard failure: L['self'].layer_idx == 1
Recompiling function forward in /m/model.py:10 triggered by the following guard failure: L['self'].layer_idx == 2
Recompiling function forward in /m/model.py:10 triggered by the following guard failure: L['self'].layer_idx == 3
Recompiling function forward in /m/model.py:10 triggered by the following guard failure: L['self'].layer_idx == 4
Recompiling function forward in /m/model.py:10 triggered by the following guard failure: L['self'].layer_idx == 5
Recompiling function forward in /m/model.py:10 triggered by the following guard failure: L['self'].layer_idx == 6
Recompiling function step in /m/train.py:20 triggered by shape change
"""


class IntAttrScan(unittest.TestCase):
    def test_flags_nn_module_int_attr_compares(self):
        findings = guards.scan_int_attr_guards(COMPILED_SRC, "m.py")
        attrs = {(f["func"], f["attr"]) for f in findings}
        self.assertIn(("forward", "layer_idx"), attrs)
        self.assertIn(("helper", "rank"), attrs)
        self.assertIn(("helper2", "depth"), attrs)

    def test_list_membership_flags(self):
        findings = guards.scan_int_attr_guards(COMPILED_SRC, "m.py")
        exprs = [f["expr"] for f in findings if f["attr"] == "layer_idx"]
        self.assertTrue(any("in [0, 47]" in e for e in exprs))

    def test_cold_function_not_flagged(self):
        findings = guards.scan_int_attr_guards(COMPILED_SRC, "m.py")
        self.assertNotIn(("cold_path", "aux"), {(f["func"], f["attr"]) for f in findings})

    def test_boolean_flag_compare_not_flagged(self):
        findings = guards.scan_int_attr_guards(COMPILED_SRC, "m.py")
        self.assertFalse(any("is_first" in f["expr"] for f in findings))

    def test_plain_attribute_index_not_flagged(self):
        # `47 in self.taps` has no int comparison against a self attribute.
        findings = guards.scan_int_attr_guards(COMPILED_SRC, "m.py")
        self.assertFalse(any(f["attr"] == "taps" for f in findings))

    def test_unparseable_source_reports(self):
        findings = guards.scan_int_attr_guards("def broken(:\n", "bad.py")
        self.assertEqual(len(findings), 1)
        self.assertIn("does not parse", findings[0]["note"])

    def test_clean_source_no_findings(self):
        src = "import torch\n\n@torch.compile\ndef f(x):\n    return x * 2\n"
        self.assertEqual(guards.scan_int_attr_guards(src, "ok.py"), [])


class RecompileStorm(unittest.TestCase):
    def test_storm_at_limit(self):
        ok, reasons = guards.recompile_storm(DYNAMO_LOG)
        self.assertFalse(ok)
        self.assertTrue(any("forward" in r and "8 recompiles" in r for r in reasons))

    def test_int_attr_guard_named(self):
        ok, reasons = guards.recompile_storm(DYNAMO_LOG)
        self.assertTrue(any("self.layer_idx" in r for r in reasons))

    def test_below_limit_clean(self):
        log = "Recompiling function f in /x.py:1\n" * 4
        ok, reasons = guards.recompile_storm(log)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

    def test_records_structure(self):
        recs = guards.recompile_records(DYNAMO_LOG)
        by_name = {r["name"]: r for r in recs}
        self.assertEqual(by_name["forward"]["recompiles"], 8)
        self.assertEqual(len(by_name["forward"]["guard_failures"]), 7)
        self.assertEqual(by_name["step"]["recompiles"], 1)

    def test_item_access_spelling(self):
        log = "guard failure: self[\"n_layers\"] == 3\n"
        self.assertEqual(guards.int_guard_attr(log), "n_layers")

    def test_membership_spelling(self):
        self.assertEqual(guards.int_guard_attr("L['self'].tap in [0"), "tap")

    def test_limit_must_be_positive(self):
        with self.assertRaises(ValueError):
            guards.recompile_storm("x", limit=0)


class IsoTokenGuard(unittest.TestCase):
    def test_iso_token_without_wall_fails(self):
        ok, reasons = guards.iso_token_guard(
            {"baseline": {"tokens": 64}, "candidate": {"tokens": 64},
             "speedup": 1.8})
        self.assertFalse(ok)
        self.assertTrue(any("iso-token" in r for r in reasons))

    def test_overstated_claim_fails(self):
        ok, reasons = guards.iso_token_guard(
            {"baseline": {"tokens": 64, "wall_s": 1.0},
             "candidate": {"tokens": 64, "wall_s": 0.9}, "speedup": 1.8})
        self.assertFalse(ok)
        self.assertTrue(any("1.111x" in r for r in reasons))

    def test_no_parity_fails(self):
        ok, reasons = guards.iso_token_guard(
            {"baseline": {"tokens": 64, "wall_s": 1.0},
             "candidate": {"tokens": 64, "wall_s": 1.0}, "speedup": 1.4})
        self.assertFalse(ok)
        self.assertTrue(any("parity" in r for r in reasons))

    def test_honest_claim_passes(self):
        ok, reasons = guards.iso_token_guard(
            {"baseline": {"tokens": 64, "wall_s": 1.0},
             "candidate": {"tokens": 64, "wall_s": 0.5}, "speedup": 1.8})
        self.assertTrue(ok)

    def test_arms_list_form(self):
        ok, reasons = guards.iso_token_guard(
            {"arms": [{"name": "a", "tokens": 32},
                      {"name": "b", "tokens": 32}], "speedup": 2.0})
        self.assertFalse(ok)

    def test_wall_ms_unit(self):
        ok, reasons = guards.iso_token_guard(
            {"baseline": {"tokens": 64, "wall_ms": 1000},
             "candidate": {"tokens": 64, "wall_ms": 500}, "speedup": 1.8})
        self.assertTrue(ok)

    def test_single_arm_fails(self):
        ok, reasons = guards.iso_token_guard({"baseline": {"tokens": 64}})
        self.assertFalse(ok)

    def test_non_positive_tokens_fail(self):
        ok, _ = guards.iso_token_guard(
            {"baseline": {"tokens": 0}, "candidate": {"tokens": 0}})
        self.assertFalse(ok)

    def test_iso_time_claim_passes(self):
        ok, _ = guards.iso_token_guard(
            {"baseline": {"tokens": 64, "wall_s": 1.0},
             "candidate": {"tokens": 128, "wall_s": 1.0}, "speedup": 1.9})
        self.assertTrue(ok)


class QuantManifestGuard(unittest.TestCase):
    def test_fp8_on_conv_projection_violates(self):
        ok, reasons = guards.quant_manifest_guard(
            {"layers": [{"name": "blk0.conv.kernel_projection", "dtype": "FP8"},
                        {"name": "blk0.attn.q", "dtype": "FP8"}]})
        self.assertFalse(ok)
        self.assertEqual(len(reasons), 1)
        self.assertIn("kernel_projection", reasons[0])

    def test_int4_on_selector_violates(self):
        ok, reasons = guards.quant_manifest_guard(
            {"layers": [{"name": "candidate_selector.w", "dtype": "INT4"}]})
        self.assertFalse(ok)

    def test_missing_dtype_on_norm_unverified(self):
        ok, reasons = guards.quant_manifest_guard(
            {"layers": [{"name": "blk0.norm.weight"}]})
        self.assertFalse(ok)
        self.assertTrue(any("unverified" in r for r in reasons))

    def test_bf16_protected_passes(self):
        ok, _ = guards.quant_manifest_guard(
            {"layers": [{"name": "blk0.conv.kernel_projection", "dtype": "BF16"},
                        {"name": "candidate_selector.w", "dtype": "FP32"},
                        {"name": "blk0.attn.q", "dtype": "FP8"}]})
        self.assertTrue(ok)

    def test_flat_map_form(self):
        ok, _ = guards.quant_manifest_guard(
            {"blk0.attn.q": "FP8", "blk0.norm": "BF16"})
        self.assertTrue(ok)

    def test_tensors_key_form(self):
        ok, _ = guards.quant_manifest_guard(
            {"tensors": [{"name": "head.weight", "dtype": "INT4"}]})
        self.assertTrue(ok)

    def test_empty_manifest_fails_closed(self):
        ok, reasons = guards.quant_manifest_guard({})
        self.assertFalse(ok)
        self.assertTrue(any("nothing verified" in r for r in reasons))

    def test_quant_dtypes_recognized(self):
        for dtype in ("FP8", "INT4", "NF4", "Q4_K", "E4M3", "INT8", "float8"):
            ok, _ = guards.quant_manifest_guard(
                {"layers": [{"name": "x.norm", "dtype": dtype}]})
            self.assertFalse(ok, dtype)

    def test_bool_tokens_fail_closed(self):
        ok, reasons = guards.iso_token_guard(
            {"baseline": {"tokens": True, "wall_s": 1},
             "candidate": {"tokens": 64, "wall_s": 1}})
        self.assertFalse(ok)
        self.assertTrue(any("token count" in r for r in reasons))

    def test_bool_wall_fail_closed(self):
        ok, reasons = guards.iso_token_guard(
            {"baseline": {"tokens": 64, "wall_s": True},
             "candidate": {"tokens": 64, "wall_s": 1.0},
             "speedup": 2.0})
        self.assertFalse(ok)
        self.assertTrue(any("wall-clock" in r for r in reasons))

    def test_module_init_comparison_not_flagged(self):
        src = """
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.layer_idx = idx
        if self.layer_idx == 0:
            self.first = True

    def forward(self, x):
        if self.layer_idx == 0:
            return x * 2
        return x
"""
        hits = guards.scan_int_attr_guards(src, "m.py")
        self.assertEqual([h["func"] for h in hits], ["forward"])


class GuardCli(unittest.TestCase):
    def test_recompiles_static_scan_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "model.py", COMPILED_SRC)
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "recompiles", str(p)])
            self.assertEqual(e.exception.code, 1)

    def test_recompiles_log_exit_1_and_emit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "dynamo.log", DYNAMO_LOG)
            emit = Path(tmp) / "receipt.json"
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "recompiles", str(p), "--emit", str(emit)])
            self.assertEqual(e.exception.code, 1)
            receipt = json.loads(emit.read_text())
            self.assertEqual(receipt["schema"], "coreglass/torch-compile-report/v1")
            fwd = next(o for o in receipt["code_objects"] if o["name"] == "forward")
            self.assertEqual(fwd["recompiles"], 8)

    def test_clean_log_exit_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "quiet.log", "Recompiling function f in /x.py:1\n")
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "recompiles", str(p)])
            self.assertEqual(e.exception.code, 0)

    def test_quant_manifest_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "manifest.json",
                      {"layers": [{"name": "conv.kernel_projection", "dtype": "FP8"}]})
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "quant-manifest", str(p)])
            self.assertEqual(e.exception.code, 1)

    def test_iso_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "claim.json",
                      {"baseline": {"tokens": 64}, "candidate": {"tokens": 64}})
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "iso", str(p)])
            self.assertEqual(e.exception.code, 1)

    def test_iso_bad_json_exit_2_not_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "claim.json", "{not json")
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "iso", str(p)])
            self.assertEqual(e.exception.code, 2)

    def test_emit_static_findings_into_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "model.py", COMPILED_SRC)
            emit = Path(tmp) / "receipt.json"
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "recompiles", str(p), "--emit", str(emit)])
            self.assertEqual(e.exception.code, 1)
            receipt = json.loads(emit.read_text())
            self.assertTrue(receipt["static_findings"])
            rec = xray.parse(emit)
            self.assertTrue(any("static scan" in f for f in rec["flags"]))


class GuardReceipts(unittest.TestCase):
    def test_torch_compile_report_receipt(self):
        receipt = {
            "schema": "coreglass/torch-compile-report/v1",
            "recompile_limit": 8,
            "code_objects": [
                {"name": "forward", "recompiles": 9,
                 "guard_failures": [{"reason": "L['self'].layer_idx == 4"}]},
                {"name": "step", "recompiles": 2, "guard_failures": []},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "tcr.json", receipt))
        self.assertEqual(rec["kind"], "torch-compile-report")
        self.assertTrue(any("recompile storm" in f for f in rec["flags"]))
        self.assertTrue(any("self.layer_idx" in f for f in rec["flags"]))
        self.assertEqual(rec["meta"]["code_objects"], 2)

    def test_iso_claim_receipt(self):
        receipt = {
            "schema": "coreglass/iso-claim/v1",
            "baseline": {"tokens": 64, "wall_s": 1.0},
            "candidate": {"tokens": 64, "wall_s": 0.9},
            "speedup": 1.8,
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "claim.json", receipt))
        self.assertEqual(rec["kind"], "iso-claim")
        self.assertFalse(rec["meta"]["iso_guard_ok"])
        self.assertTrue(any("iso guard" in f for f in rec["flags"]))
        rates = {r["label"]: r["value"] for r in rec["attribution"]}
        self.assertEqual(rates["candidate wall-clock throughput"], 71.11)

    def test_iso_claim_string_wall_not_dropped(self):
        receipt = {
            "schema": "coreglass/iso-claim/v1",
            "baseline": {"tokens": 64, "wall_s": "1.0"},
            "candidate": {"tokens": 64, "wall_s": 0.9},
            "speedup": 1.8,
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "claim.json", receipt))
        self.assertEqual(rec["kind"], "iso-claim")
        labels = {r["label"] for r in rec["attribution"]}
        self.assertNotIn("baseline wall-clock throughput", labels)
        self.assertIn("candidate wall-clock throughput", labels)

    def test_quant_manifest_receipt(self):
        receipt = {
            "schema": "coreglass/quant-manifest/v1",
            "layers": [{"name": "blk0.conv.kernel_projection", "dtype": "FP8"},
                       {"name": "candidate_selector.w", "dtype": "BF16"},
                       {"name": "blk0.attn.q", "dtype": "FP8"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec = xray.parse(write(tmp, "manifest.json", receipt))
        self.assertEqual(rec["kind"], "quant-manifest")
        self.assertFalse(rec["meta"]["guard_ok"])
        self.assertEqual(rec["meta"]["protected_entries"], 2)
        self.assertTrue(any("kernel_projection" in f for f in rec["flags"]))


BAD_CU = """
__global__ void paged_attn(float *out, const float *k_cache,
                           const float *scale, int kv_len, int stride) {
    int kv_off = token_idx * stride;
    for (int j = 0; j < kv_len; ++j)
        out[j] = k_cache[kv_off + j];
    int splits = pages / kv_len;
    *(float4 *)dst = *(const float4 *)scale;
}
"""

CLEAN_CU = """
__global__ void attn(float *out, const float *k_cache,
                     const float *scale, int kv_len, int64_t stride) {
    if (kv_len <= 0) return;
    if (((uintptr_t)scale % 16) != 0) return;
    int64_t kv_off = (int64_t)token_idx * stride;
    for (int j = 0; j < kv_len; ++j)
        out[j] = k_cache[kv_off + j];
    int splits = pages / kv_len;
}
"""

BAD_PTX = """
.visible .entry attn() {
    mad.lo.s32 %r1, %r2, %r3, %r4;
    cvt.u64.u32 %rd1, %r1;
    ld.global.b32 %r5, [%rd1];
    st.shared::cta.b32 [%r6], %r5;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes
        [%r6], [%rd1, {%r2, %r3}], [%rd2];
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%rd2], %r7;
    tcgen05.mma.cta_group::1.kind::f16 [%rd3], %rd4, %rd5, %r7, %p2;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%rd4], 64;
    elect.sync %r8|%p3, 0xffffffff;
    setp.eq.s32 %p4, %laneid, 0;
}
"""

CLEAN_PTX = """
.visible .entry attn() {
    mad.wide.s32 %rd1, %r2, %r3, %r4;
    mbarrier.expect_tx.shared::cta.b64 _, [%rd2], 32768;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes
        [%r6], [%rd1, {%r2, %r3}], [%rd2];
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%rd2], %r7;
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;
    tcgen05.mma.cta_group::1.kind::f16 [%rd3], %rd4, %rd5, %r7, %p2;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%rd2];
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%rd4], 64;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %rd4, 64;
    elect.sync %r8|%p3, 0xffffffff;
    fence.proxy.async.shared::cta;
}
"""


class PtxStaticGate(unittest.TestCase):
    def rules(self, src, path="k.ptx"):
        return {r["rule"] for r in guards.ptx_static_guard(src, path)}

    def test_int32_product_in_index_var(self):
        self.assertIn("int32-index-wrap", self.rules(BAD_CU, "k.cu"))

    def test_int32_narrow_cast(self):
        src = "long long off = (int)(n * stride) + base;\n"
        self.assertIn("int32-narrow-cast", self.rules(src, "k.cu"))

    def test_ptx_mad_lo_feeding_address(self):
        self.assertIn("int32-index-wrap", self.rules(BAD_PTX))

    def test_ptx_mad_wide_clean(self):
        self.assertNotIn("int32-index-wrap", self.rules(CLEAN_PTX))

    def test_ptx_narrow_reg_in_address_operand(self):
        src = (".entry k() {\n mul.lo.s32 %r1, %r2, %r3;\n"
               " ld.global.b32 %r4, [%r5+%r1];\n}\n")
        self.assertIn("int32-index-wrap", self.rules(src))

    def test_late_guard_does_not_cover_division(self):
        src = ("__global__ void k(int kv_len) {\n"
               "    int splits = pages / kv_len;\n"
               "    if (kv_len <= 0) return;  // guard comes after the div\n"
               "}\n")
        self.assertIn("empty-kv-div", self.rules(src, "k.cu"))

    def test_tcgen05_pairing(self):
        rules = self.rules(BAD_PTX)
        self.assertIn("tcgen05-no-commit", rules)
        self.assertIn("tcgen05-alloc-leak", rules)

    def test_bulk_commit_and_expect_tx(self):
        rules = self.rules(BAD_PTX)
        self.assertIn("bulk-no-commit-group", rules)
        self.assertIn("expect-tx-order", rules)

    def test_st_bulk_unordered(self):
        src = ".entry k() {\n st.bulk.weak.shared::cta [%r1], [%r2], 4096;\n}\n"
        self.assertIn("st-bulk-unordered", self.rules(src))

    def test_mbarrier_wait_no_producer(self):
        src = (".entry k() {\n mbarrier.init.shared::cta.b64 [%r1], 4;\n"
               " mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], %r2;\n}\n")
        self.assertIn("mbarrier-no-producer", self.rules(src))

    def test_async_proxy_fence(self):
        self.assertIn("no-async-proxy-fence", self.rules(BAD_PTX))
        self.assertNotIn("no-async-proxy-fence", self.rules(CLEAN_PTX))

    def test_mixed_election(self):
        self.assertIn("mixed-election", self.rules(BAD_PTX))
        self.assertNotIn("mixed-election", self.rules(CLEAN_PTX))

    def test_empty_kv_division(self):
        self.assertIn("empty-kv-div", self.rules(BAD_CU, "k.cu"))
        self.assertNotIn("empty-kv-div", self.rules(CLEAN_CU, "k.cu"))

    def test_empty_kv_deref(self):
        self.assertIn("empty-kv-deref", self.rules(BAD_CU, "k.cu"))
        self.assertNotIn("empty-kv-deref", self.rules(CLEAN_CU, "k.cu"))

    def test_scale_alignment(self):
        self.assertIn("scale-align", self.rules(BAD_CU, "k.cu"))
        self.assertNotIn("scale-align", self.rules(CLEAN_CU, "k.cu"))

    def test_clean_sources_no_findings(self):
        self.assertEqual(guards.ptx_static_guard(CLEAN_CU, "k.cu"), [])
        self.assertEqual(guards.ptx_static_guard(CLEAN_PTX, "k.ptx"), [])

    def test_guard_ptx_cli_exit_1_and_emit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "bad.ptx", BAD_PTX)
            emit = Path(tmp) / "receipt.json"
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "ptx", str(p), "--emit", str(emit)])
            self.assertEqual(e.exception.code, 1)
            receipt = json.loads(emit.read_text())
            self.assertEqual(receipt["schema"], "coreglass/ptx-gate-report/v1")
            self.assertFalse(receipt["ok"])
            rec = xray.parse(emit)
            self.assertEqual(rec["kind"], "ptx-gate-report")
            self.assertTrue(rec["flags"])

    def test_guard_ptx_cli_clean_exit_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, "ok.cu", CLEAN_CU)
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "ptx", str(p)])
            self.assertEqual(e.exception.code, 0)

    def test_guard_ptx_directory_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "kernels"
            (sub / "a").mkdir(parents=True)
            (sub / "a" / "bad.cu").write_text(BAD_CU)
            (sub / "skip.py").write_text(BAD_CU)  # not a scanned extension
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "ptx", str(sub), "--json"])
            self.assertEqual(e.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
