import json
import re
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

    def test_storm_accepts_parsed_records(self):
        # the CLI parses once for the receipt and once for the storm
        recs = guards.recompile_records(DYNAMO_LOG)
        self.assertEqual(guards.recompile_storm(DYNAMO_LOG, records=recs),
                         guards.recompile_storm(DYNAMO_LOG))

    def test_records_match_the_per_line_regex_reference(self):
        # retired scan: _GUARD_REASON + _RECOMPILE_LINE on every line
        ref_line = re.compile(r"recompil", re.IGNORECASE)
        log = "\n".join([
            "eval frame ran 3 guards ok",                       # noise
            "SELF.layer_idx == 0 guard failure on fn `upper`",  # SELF uppercase
            "guard failure L['self'].depth == 2 on function `m.forward`",
            "Recompiling function m.forward triggered by L['self'].depth == 2",
            "guard failure L['self'].depth == 2 on function `m.forward`",  # dup
            "Recompiling function m.forward triggered by shape change",
            "hit recompile limit on function `m.forward`",
            "guard failure on function `lonely`",               # no int attr
        ])
        want = {}
        for line in log.splitlines():
            attr = guards.int_guard_attr(line)
            is_recompile = ref_line.search(line)
            if not attr and not is_recompile:
                continue
            fn = guards._FUNC_NAME.search(line)
            name = fn.group(1) if fn else "?"
            rec = want.setdefault(name, {"name": name, "recompiles": 0,
                                         "guard_failures": []})
            if is_recompile:
                rec["recompiles"] += 1
            if attr and line.strip() not in rec["guard_failures"]:
                rec["guard_failures"].append(line.strip())
        got = guards.recompile_records(log)
        self.assertEqual(got, list(want.values()))
        by_name = {r["name"]: r for r in got}
        # the duplicate guard line lands once in guard_failures
        self.assertEqual(len(by_name["m.forward"]["guard_failures"]), 2)
        self.assertEqual(by_name["upper"]["guard_failures"],
                         ["SELF.layer_idx == 0 guard failure on fn `upper`"])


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

    def test_the_schema_of_a_flat_manifest_is_no_tensor(self):
        """xray knows a manifest by its "schema". In the flat form that key was a tensor named "schema": a manifest
        without any tensor passed, and xray counted one tensor too many."""
        schema = {"schema": "coreglass/quant-manifest/v1"}
        ok, reasons = guards.quant_manifest_guard(schema)
        self.assertEqual((ok, reasons), (False, ["manifest carries no (name, dtype) entries — nothing verified"]))
        flat = {**schema, "blk0.attn.q": "FP8", "blk0.norm": "BF16"}
        self.assertEqual(guards.quant_manifest_entries(flat), [("blk0.attn.q", "FP8"), ("blk0.norm", "BF16")])
        self.assertTrue(guards.quant_manifest_guard(flat)[0])
        self.assertFalse(guards.quant_manifest_guard({**schema, "blk0.norm": "FP8"})[0])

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


class SpecVerifyCliff(unittest.TestCase):
    def rows(self, ms):
        return [{"batch": b, "ms": m} for b, m in enumerate(ms, 1)]

    def test_flat_sweep_has_no_cliff(self):
        ok, reasons = guards.spec_verify_cliff(self.rows([16.0] * 16))
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

    def test_cliff_at_first_regressing_width(self):
        # flat 16ms through B=8, then 20ms — verify stops scaling at B=9
        ok, reasons = guards.spec_verify_cliff(
            self.rows([16.0] * 8 + [20.0] * 8))
        self.assertFalse(ok)
        self.assertIn("B=9", reasons[0])

    def test_missing_widths_fail_closed(self):
        ok, reasons = guards.spec_verify_cliff(self.rows([16.0] * 8))
        self.assertFalse(ok)
        self.assertTrue(any("missing widths" in r for r in reasons))

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok_p = write(tmp, "sweep.json",
                         {"rows": [{"batch": b, "ms": 16.0} for b in range(1, 17)]})
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "spec-cliff", str(ok_p)])
            self.assertEqual(e.exception.code, 0)
            bad_p = write(tmp, "cliff.json",
                          [{"batch": b, "ms": 16.0 if b < 9 else 30.0}
                           for b in range(1, 17)])
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "spec-cliff", str(bad_p)])
            self.assertEqual(e.exception.code, 1)


class Ne00AlignmentDrops(unittest.TestCase):
    def test_unaligned_slow_width_flagged(self):
        rows = [{"ne0": n, "ms": 1.0} for n in (256, 512, 768, 1024)]
        rows.append({"ne0": 1000, "ms": 2.0})   # unaligned + slow per element
        ok, reasons = guards.ne00_alignment_drops(rows)
        self.assertFalse(ok)
        self.assertTrue(any("ne0=1000" in r for r in reasons))

    def test_unaligned_but_fast_is_fine(self):
        rows = [{"ne0": n, "ms": 1.0} for n in (256, 512)]
        rows.append({"ne0": 300, "ms": 1.1})
        ok, reasons = guards.ne00_alignment_drops(rows)
        self.assertTrue(ok)

    def test_all_unaligned_fails_closed(self):
        ok, reasons = guards.ne00_alignment_drops([{"ne0": 100, "ms": 1.0}])
        self.assertFalse(ok)


class DflashHostcopyCanary(unittest.TestCase):
    def test_h2d_inside_prefill_flagged(self):
        ok, reasons = guards.dflash_hostcopy_canary([
            {"kind": "kernel", "t0": 0.0, "t1": 10.0,
             "prefill_start": 0.0, "prefill_end": 10.0},
            {"kind": "memcpy_h2d", "name": "kv_stage", "t0": 4.0, "t1": 5.0},
        ])
        self.assertFalse(ok)
        self.assertIn("kv_stage", reasons[0])

    def test_copy_after_prefill_clean(self):
        ok, reasons = guards.dflash_hostcopy_canary([
            {"kind": "kernel", "t0": 0.0, "t1": 10.0,
             "prefill_start": 0.0, "prefill_end": 10.0},
            {"kind": "memcpy_h2d", "t0": 11.0, "t1": 12.0},
        ])
        self.assertTrue(ok)

    def test_phase_tagged_copy_flagged(self):
        ok, _ = guards.dflash_hostcopy_canary(
            [{"kind": "memcpy_d2h", "phase": "prefill"}])
        self.assertFalse(ok)


class VulkanTimestampGuard(unittest.TestCase):
    def test_pool_over_4096_flagged(self):
        ok, reasons = guards.vulkan_timestamp_guard({"query_pool_size": 4096})
        self.assertFalse(ok)
        self.assertIn("4096", reasons[0])
        ok, _ = guards.vulkan_timestamp_guard({"query_pool_size": 4095})
        self.assertTrue(ok)

    def test_zero_timestamps_need_fallback(self):
        ok, reasons = guards.vulkan_timestamp_guard(
            {"timestamps": [100, 0, 200]})
        self.assertFalse(ok)
        self.assertTrue(any("zero" in r for r in reasons))

    def test_duplicate_timestamps_need_fallback(self):
        ok, reasons = guards.vulkan_timestamp_guard(
            {"timestamps": [100, 200, 200, 300]})
        self.assertFalse(ok)
        self.assertTrue(any("duplicated" in r for r in reasons))

    def test_fallback_recorded_allows_faulty_pool(self):
        ok, _ = guards.vulkan_timestamp_guard(
            {"timestamps": [100, 0, 200], "per_dispatch_cb": True})
        self.assertTrue(ok)

    def test_clean_pool_passes(self):
        ok, reasons = guards.vulkan_timestamp_guard(
            {"query_pool_size": 128, "timestamps": [1.0, 2.0, 3.0]})
        self.assertTrue(ok)
        self.assertEqual(reasons, [])


class GdnSplitInvariance(unittest.TestCase):
    def tensor(self, vals):
        return {"dtype": "f32", "shape": [len(vals)], "data": list(vals)}

    def test_identical_across_splits(self):
        ok, _ = guards.gdn_split_invariance({"outputs": [
            {"split": 1, "tensor": self.tensor([1.0, 2.5, -3.0])},
            {"split": 4, "tensor": self.tensor([1.0, 2.5, -3.0])}]})
        self.assertTrue(ok)

    def test_drift_flagged(self):
        ok, reasons = guards.gdn_split_invariance({"outputs": [
            {"split": 1, "tensor": self.tensor([1.0, 2.5])},
            {"split": 4, "tensor": self.tensor([1.0, 2.6])}]})
        self.assertFalse(ok)
        self.assertIn("split 4", reasons[0])

    def test_single_output_fails_closed(self):
        ok, reasons = guards.gdn_split_invariance(
            {"outputs": [{"split": 1, "tensor": self.tensor([1.0])}]})
        self.assertFalse(ok)

    def test_negative_values_order_correctly(self):
        # ULP check with negatives: -1.0 vs -2.0 is a huge distance
        ok, reasons = guards.gdn_split_invariance({"outputs": [
            {"split": 1, "tensor": self.tensor([-1.0])},
            {"split": 2, "tensor": self.tensor([-2.0])}]}, ulp_bound=4)
        self.assertFalse(ok)
        ok, _ = guards.gdn_split_invariance({"outputs": [
            {"split": 1, "tensor": self.tensor([-1.0])},
            {"split": 2, "tensor": self.tensor([-1.0])}]}, ulp_bound=4)
        self.assertTrue(ok)


class SparkBlockingSync(unittest.TestCase):
    def test_missing_flag_on_spark_fails(self):
        ok, reasons = guards.spark_blocking_sync(
            {"device": "DGX Spark GB10", "env": {"CUDA_VISIBLE_DEVICES": "0"}})
        self.assertFalse(ok)
        self.assertIn("CU_CTX_SCHED_BLOCKING_SYNC", reasons[0])

    def test_env_flag_passes(self):
        ok, _ = guards.spark_blocking_sync(
            {"device": "spark", "env": {"CU_CTX_SCHED_BLOCKING_SYNC": "1"}})
        self.assertTrue(ok)

    def test_ctx_flag_passes(self):
        ok, _ = guards.spark_blocking_sync(
            {"gpu": "GB10", "ctx_flags": ["CU_CTX_SCHED_BLOCKING_SYNC"]})
        self.assertTrue(ok)

    def test_non_spark_skipped(self):
        ok, _ = guards.spark_blocking_sync({"device": "m5", "env": {}})
        self.assertTrue(ok)

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = write(tmp, "r.json", {"device": "DGX Spark GB10", "env": {}})
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "spark-sync", str(bad)])
            self.assertEqual(e.exception.code, 1)
            good = write(tmp, "g.json",
                         {"device": "DGX Spark GB10",
                          "env": {"CU_CTX_SCHED_BLOCKING_SYNC": "1"}})
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "spark-sync", str(good)])
            self.assertEqual(e.exception.code, 0)


class Fp16ScalePromotion(unittest.TestCase):
    BAD_METAL = """
kernel void dequant_mm(const device half *scales,
                       device float *acc,
                       uint gid) {
    half d = scales[gid];
    for (uint k = 0; k < 256; ++k) {
        acc[gid] += float(d) * vals[k];
    }
}
"""

    CLEAN_METAL = """
kernel void dequant_mm(const device half *scales,
                       device float *acc,
                       uint gid) {
    float d = float(scales[gid]);   // promoted once, outside the loop
    for (uint k = 0; k < 256; ++k) {
        acc[gid] += d * vals[k];
    }
}
"""

    def test_fp16_scale_in_fp32_acc_flagged(self):
        src = ("kernel void k(half dscale, device float *acc) {\n"
               "    acc[0] += dscale * x;\n}")
        f = guards.scan_fp16_scale_promotion(src, "k.metal")
        self.assertEqual([r["rule"] for r in f], ["fp16-scale-in-fp32-acc"])

    def test_per_element_promote_in_loop_flagged(self):
        f = guards.scan_fp16_scale_promotion(self.BAD_METAL, "bad.metal")
        rules = {r["rule"] for r in f}
        self.assertIn("per-element-scale-promote", rules)

    def test_hoisted_promote_clean(self):
        self.assertEqual(
            guards.scan_fp16_scale_promotion(self.CLEAN_METAL, "ok.metal"), [])

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = write(tmp, "bad.metal", self.BAD_METAL)
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "fp16-promote", str(bad)])
            self.assertEqual(e.exception.code, 1)
            good = write(tmp, "ok.metal", self.CLEAN_METAL)
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "fp16-promote", str(good)])
            self.assertEqual(e.exception.code, 0)


class IjPosEncoding(unittest.TestCase):
    def test_flag_true_passes(self):
        ok, _ = guards.ij_pos_encoding_guard(
            {"vision_config": {"use_ij_pos_encoding": True}})
        self.assertTrue(ok)

    def test_flag_false_fails(self):
        ok, reasons = guards.ij_pos_encoding_guard(
            {"vision_config": {"use_ij_pos_encoding": False}})
        self.assertFalse(ok)
        self.assertTrue(reasons)

    def test_missing_flag_fails(self):
        ok, reasons = guards.ij_pos_encoding_guard(
            {"vision_config": {"hidden_size": 1024}})
        self.assertFalse(ok)
        self.assertTrue(any("absent" in r for r in reasons))

    def test_pos_encoding_ij_alternative_passes(self):
        ok, _ = guards.ij_pos_encoding_guard(
            {"vision_tower": {"pos_encoding": "ij"}})
        self.assertTrue(ok)

    def test_no_vision_section_fails_closed(self):
        ok, reasons = guards.ij_pos_encoding_guard({"hidden_size": 4096})
        self.assertFalse(ok)

    def test_top_level_flag_found(self):
        ok, _ = guards.ij_pos_encoding_guard({"use_ij_pos_encoding": True})
        self.assertTrue(ok)

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = write(tmp, "cfg.json", {"vision_config": {"hidden_size": 1}})
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "vision-enc", str(bad)])
            self.assertEqual(e.exception.code, 1)
            good = write(tmp, "cfg.json",
                         {"vision_config": {"use_ij_pos_encoding": True}})
            with self.assertRaises(SystemExit) as e:
                cli.main(["guard", "vision-enc", str(good)])
            self.assertEqual(e.exception.code, 0)


class KvBf16Guard(unittest.TestCase):
    def test_bf16_passes(self):
        ok, _ = guards.kv_bf16_guard({"kv_dtype": "bf16"})
        self.assertTrue(ok)

    def test_fp16_and_fp8_fail(self):
        for d in ("fp16", "fp8_e4m3", "int8"):
            ok, reasons = guards.kv_bf16_guard({"kv_cache_dtype": d})
            self.assertFalse(ok, d)
            self.assertIn(d, reasons[0])

    def test_missing_field_fails_closed(self):
        ok, reasons = guards.kv_bf16_guard({"model": "x"})
        self.assertFalse(ok)


class MoeWarGuard(unittest.TestCase):
    def test_unbarriered_write_after_read_flagged(self):
        ok, reasons = guards.moe_war_guard([
            {"op": "read", "buffer": "expert0", "t0": 1.0, "t1": 3.0, "queue": "q0"},
            {"op": "write", "buffer": "expert0", "t0": 4.0, "t1": 5.0, "queue": "q0"}])
        self.assertFalse(ok)
        self.assertIn("expert0", reasons[0])

    def test_barrier_clears_the_hazard(self):
        ok, _ = guards.moe_war_guard([
            {"op": "read", "buffer": "expert0", "t0": 1.0, "t1": 3.0, "queue": "q0"},
            {"op": "barrier", "buffer": "expert0", "t0": 3.5},
            {"op": "write", "buffer": "expert0", "t0": 4.0, "t1": 5.0, "queue": "q0"}])
        self.assertTrue(ok)

    def test_overlapping_cross_queue_flagged(self):
        ok, _ = guards.moe_war_guard([
            {"op": "read", "buffer": "e", "t0": 1.0, "t1": 6.0, "queue": "q0"},
            {"op": "write", "buffer": "e", "t0": 4.0, "t1": 5.0, "queue": "q1"}])
        self.assertFalse(ok)

    def test_disjoint_buffers_clean(self):
        ok, _ = guards.moe_war_guard([
            {"op": "read", "buffer": "e0", "t0": 1.0, "t1": 3.0, "queue": "q0"},
            {"op": "write", "buffer": "e1", "t0": 1.5, "t1": 2.0, "queue": "q0"}])
        self.assertTrue(ok)


class AffineScaleGuard(unittest.TestCase):
    def test_mixed_scale_bias_dtypes_flagged(self):
        ok, reasons = guards.affine_scale_guard(
            {"scale_dtype": "bf16", "bias_dtype": "fp16"})
        self.assertFalse(ok)
        self.assertTrue(any("mix" in r for r in reasons))

    def test_bf16_scale_on_fp16_weights_flagged(self):
        ok, reasons = guards.affine_scale_guard(
            {"scale_dtype": "bf16", "weight_dtype": "fp16",
             "kernel": "affine_q4"})
        self.assertFalse(ok)

    def test_matching_dtypes_clean(self):
        ok, _ = guards.affine_scale_guard(
            {"scale_dtype": "bf16", "bias_dtype": "bf16",
             "weight_dtype": "bf16"})
        self.assertTrue(ok)

    def test_missing_scale_dtype_fails_closed(self):
        ok, _ = guards.affine_scale_guard({"kernel": "affine_q4"})
        self.assertFalse(ok)


class SpdeSub4Guard(unittest.TestCase):
    def test_sub4_critical_tensor_flagged(self):
        ok, reasons = guards.spde_sub4_guard({"tensors": [
            {"name": "blk.0.attn_k.weight", "type": "iq3_xxs"},
            {"name": "blk.0.attn_q.weight", "type": "q4_k_m"}]})
        self.assertFalse(ok)
        self.assertIn("attn_k", reasons[0])

    def test_q4_and_above_clean(self):
        ok, _ = guards.spde_sub4_guard({"tensors": [
            {"name": "token_embd.weight", "type": "q4_k_m"},
            {"name": "blk.0.attn_v.weight", "bpw": 4.85},
            {"name": "output_norm.weight", "type": "f32"}]})
        self.assertTrue(ok)

    def test_explicit_bpw_field_wins(self):
        ok, _ = guards.spde_sub4_guard(
            [{"name": "lm_head.weight", "bpw": 3.9}])
        self.assertFalse(ok)

    def test_noncritical_sub4_ignored(self):
        ok, _ = guards.spde_sub4_guard({"tensors": [
            {"name": "blk.0.ffn_down.weight", "type": "iq2_xxs"}]})
        self.assertTrue(ok)

    def test_untyped_critical_fails_closed(self):
        ok, reasons = guards.spde_sub4_guard({"tensors": [
            {"name": "token_embd.weight"}]})
        self.assertFalse(ok)
        self.assertIn("cannot certify", reasons[0])

    def test_empty_manifest_fails_closed(self):
        ok, _ = guards.spde_sub4_guard({"tensors": []})
        self.assertFalse(ok)


class KiloRegressions(unittest.TestCase):
    def test_write_after_write_is_not_a_war(self):
        # Kilo WARNING: a write stored as pending read must not false-positive
        ok, _ = guards.moe_war_guard([
            {"op": "read", "buffer": "e", "t0": 1.0, "t1": 2.0, "queue": "q0"},
            {"op": "barrier", "buffer": "e", "t0": 2.5},
            {"op": "write", "buffer": "e", "t0": 3.0, "t1": 3.5, "queue": "q0"},
            {"op": "write", "buffer": "e", "t0": 4.0, "t1": 4.5, "queue": "q0"}])
        self.assertTrue(ok)

    def test_cliff_boundary_is_inclusive(self):
        rows = [{"batch": b, "ms": 16.0} for b in range(1, 4)]
        rows += [{"batch": b, "ms": 16.0 * guards.SPEC_VERIFY_CLIFF_RATIO}
                 for b in range(4, 17)]
        ok, reasons = guards.spec_verify_cliff(rows)
        self.assertFalse(ok)
        self.assertIn("B=4", reasons[0])

    def test_ne00_zero_rate_fails_closed_not_zero_div(self):
        ok, reasons = guards.ne00_alignment_drops(
            [{"ne0": 256, "tok_s": 0.0}])
        self.assertFalse(ok)
        self.assertIn("positive", reasons[0])

    def test_ne00_zero_ms_fails_closed(self):
        ok, _ = guards.ne00_alignment_drops([{"ne0": 256, "ms": 0.0}])
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()


class AnecQuantLint(unittest.TestCase):
    """Workbook #224 (@anemll): static quant lint on ANEC manifests — silent
    FP16 fallback, FP8 groups >64, and zp=-128 must all flag, by name."""

    def test_silent_fp16_fallback_flagged(self):
        manifest = {"programs": [{"operation": "matmul", "inputs": [
            {"name": "w", "dtype": "float16",
             "quantization": {"scheme": "fp8_e4m3", "groupSize": 64}}]}]}
        (v,) = guards.anec_quant_lint(manifest)
        self.assertIn("w", v)
        self.assertIn("FP16 fallback", v)
        self.assertIn("fp8_e4m3", v)

    def test_requested_precision_vs_emitted_dtype(self):
        manifest = {"programs": [{"file": "program-0.anec",
                                  "requestedPrecision": "int8", "precision": "f16"}]}
        (v,) = guards.anec_quant_lint(manifest)
        self.assertIn("program-0.anec", v)
        self.assertIn("FP16 fallback", v)

    def test_fp8_group_over_64_flagged(self):
        manifest = {"programs": [{"inputs": [
            {"name": "w", "dtype": "fp8_e4m3",
             "quantization": {"scheme": "fp8", "groupSize": 128}}]}]}
        vs = guards.anec_quant_lint(manifest)
        self.assertTrue(any("groupSize=128" in v for v in vs))

    def test_fp8_group_64_is_clean(self):
        manifest = {"programs": [{"inputs": [
            {"name": "w", "dtype": "fp8_e4m3",
             "quantization": {"scheme": "fp8", "groupSize": 64}}]}]}
        self.assertEqual(guards.anec_quant_lint(manifest), [])

    def test_zero_point_edge_flagged(self):
        manifest = {"constantInputs": {
            "w": {"quant": {"scheme": "int8", "zeroPoint": -128, "scale": 0.02}}}}
        (v,) = guards.anec_quant_lint(manifest)
        self.assertIn("-128", v)
        self.assertIn("zeroPoint", v)

    def test_clean_manifest_silent(self):
        manifest = {"programs": [{"inputs": [
            {"name": "w", "dtype": "int8",
             "quantization": {"scheme": "int8", "groupSize": 32, "zeroPoint": 0}}]}]}
        self.assertEqual(guards.anec_quant_lint(manifest), [])

    def test_xray_anec_package_surfaces_flags(self):
        pkg = {"schema": "mil-hwxc.h13-anec-package.v1", "target": "H13",
               "artifactFormat": "anec", "dispatchPlan": [0],
               "programs": [{"file": "program-0.anec", "operation": "matmul",
                             "taskDescriptors": 1, "bytes": 100, "constantBytes": 10,
                             "inputs": [{"name": "w", "dtype": "float16",
                                         "quantization": {"scheme": "fp8_e4m3",
                                                          "groupSize": 128,
                                                          "zeroPoint": -128}}],
                             "outputs": []}]}
        with tempfile.TemporaryDirectory() as td:
            path = write(td, "pkg.json", pkg)
            rec = xray.parse(str(path))
        self.assertEqual(rec["kind"], "anec-package")
        self.assertTrue(any("FP16 fallback" in f for f in rec["flags"]))
        self.assertTrue(any("groupSize=128" in f for f in rec["flags"]))
        self.assertTrue(any("-128" in f for f in rec["flags"]))


class MacosThermalGuardCLI(unittest.TestCase):
    def test_guard_exits_1_on_silent_throttle(self):
        receipt = {"samples": [{"thermal_pressure": 0, "cpu_speed_limit": 80}]}
        with tempfile.TemporaryDirectory() as td:
            path = write(td, "cap.json", receipt)
            with self.assertRaises(SystemExit) as cm:
                cli.main(["guard", "macos-thermal", str(path)])
        self.assertEqual(cm.exception.code, 1)

    def test_guard_clean_on_nominal_full_speed(self):
        receipt = {"samples": [{"thermal_pressure": 0, "cpu_speed_limit": 100,
                                "cpu_scheduler_limit": 100, "power_source": "AC Power"}]}
        with tempfile.TemporaryDirectory() as td:
            path = write(td, "cap.json", receipt)
            with self.assertRaises(SystemExit) as cm:
                cli.main(["guard", "macos-thermal", str(path)])
        self.assertEqual(cm.exception.code, 0)


class DequantRoofline(unittest.TestCase):
    """Workbook #262: dequant-redundancy roofline + event-vs-HW-timer split."""

    def test_dequant_then_matmul_reread_flags(self):
        trace = {"kernels": [
            {"name": "dequantize_row_q4_k", "output_bytes": 40 * 1024 * 1024, "gpu_ms": 1.2},
            {"name": "gemv_f16", "weight_bytes": 40 * 1024 * 1024, "gpu_ms": 2.0},
        ]}
        ok, findings = guards.dequant_redundancy_guard(trace)
        self.assertFalse(ok)
        self.assertTrue(any("dequant-redundancy" in f for f in findings))
        self.assertTrue(any("one weight read" in f for f in findings))

    def test_fused_direct_path_is_clean(self):
        trace = {"kernels": [
            {"name": "gemv_q4_k_direct", "weight_bytes": 20 * 1024 * 1024, "gpu_ms": 2.0},
        ]}
        self.assertEqual(guards.dequant_redundancy_guard(trace), (True, []))

    def test_small_partial_output_does_not_flag(self):
        trace = {"kernels": [
            {"name": "dequantize_row_q8", "output_bytes": 1024, "gpu_ms": 0.1},
            {"name": "gemv_f16", "weight_bytes": 40 * 1024 * 1024, "gpu_ms": 2.0},
        ]}
        self.assertEqual(guards.dequant_redundancy_guard(trace), (True, []))

    def test_timer_split_flags_event_hw_divergence(self):
        trace = {"kernels": [
            {"name": "gemv", "timer_ms": {"event": 3.0, "hw": 2.0}},
        ]}
        ok, findings = guards.dequant_redundancy_guard(trace)
        self.assertFalse(ok)
        self.assertTrue(any("event" in f and "hw" in f for f in findings))
        self.assertTrue(any("overlap" in f for f in findings))

    def test_agreeing_timers_stay_clean(self):
        trace = {"kernels": [
            {"name": "gemv", "timer_ms": {"event": 2.0, "hw": 2.02}},
        ]}
        self.assertEqual(guards.dequant_redundancy_guard(trace), (True, []))

    def test_unmeasured_kernels_are_skipped(self):
        self.assertEqual(guards.dequant_redundancy_guard({"kernels": [{"name": "x"}]}), (True, []))
        self.assertEqual(guards.dequant_redundancy_guard({}), (True, []))

    def test_malformed_trace_is_a_finding_not_a_clean_pass(self):
        for trace in ([1], {"kernels": {"name": "x"}}, {"kernels": ["x", {"name": "gemm"}]}):
            with self.subTest(trace=trace):
                for guard in (guards.dequant_redundancy_guard, guards.lora_fusion_break_guard):
                    ok, findings = guard(trace)
                    self.assertFalse(ok)
                    self.assertIn("malformed trace", findings[0])

    def test_impossible_measurements_are_findings(self):
        for kernel in ({"output_bytes": float("nan")}, {"weight_bytes": -1}, {"output_bytes": "40"},
                       {"timer_ms": {"event": float("inf"), "hw": 1.0}},
                       {"timer_ms": {"event": -1.0, "hw": 1.0}}):
            with self.subTest(kernel=kernel):
                ok, findings = guards.dequant_redundancy_guard({"kernels": [{"name": "k", **kernel}]})
                self.assertFalse(ok)
                self.assertEqual(len(findings), 1)
                self.assertIn("not a finite non-negative number", findings[0])

    def test_redundancy_threshold_is_half_the_weight_volume(self):
        for out_b, clean in ((49, True), (50, False)):
            with self.subTest(out_b=out_b):
                ok, _ = guards.dequant_redundancy_guard({"kernels": [
                    {"name": "requant_row", "output_bytes": out_b}, {"name": "gemm", "weight_bytes": 100}]})
                self.assertEqual(ok, clean)

    def test_cli_dequant_roofline(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "t.json"
            path.write_text(json.dumps({"kernels": [
                {"name": "dequantize_row_q4_k", "output_bytes": 40 * 1024 * 1024, "gpu_ms": 1.2},
                {"name": "gemv_f16", "weight_bytes": 40 * 1024 * 1024, "gpu_ms": 2.0},
            ]}))
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                cli.main(["guard", "dequant-roofline", str(path)])
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("dequant-redundancy", buf.getvalue())


class LoraFusionBreak(unittest.TestCase):
    """Workbook #260: the dequant/recast split that breaks LoRA fusion."""

    def test_dequant_recast_then_adapter_flags(self):
        layer = {"kernels": [
            {"name": "dequantize_row_q4_k", "bytes": 40 * 1024 * 1024},
            {"name": "cvt_f32_to_f16", "bytes": 40 * 1024 * 1024},
            {"name": "lora_a_matmul", "bytes": 1024 * 1024},
            {"name": "lora_b_matmul", "bytes": 2048 * 1024},
        ]}
        ok, findings = guards.lora_fusion_break_guard(layer)
        self.assertFalse(ok)
        self.assertTrue(any("fusion broke" in f for f in findings))
        self.assertTrue(any("dequant" in f and "recast" in f for f in findings))

    def test_direct_lora_on_quant_weights_is_clean(self):
        layer = {"kernels": [
            {"name": "gemv_q4_k_with_lora", "bytes": 20 * 1024 * 1024},
        ]}
        self.assertEqual(guards.lora_fusion_break_guard(layer), (True, []))

    def test_recast_without_dequant_is_not_a_break(self):
        layer = {"kernels": [
            {"name": "cvt_f32_to_f16", "bytes": 1024},
            {"name": "lora_a_matmul", "bytes": 1024 * 1024},
        ]}
        self.assertEqual(guards.lora_fusion_break_guard(layer), (True, []))

    def test_broadcast_is_not_a_recast(self):
        layer = {"kernels": [
            {"name": "dequantize_row_q4_k", "bytes": 40 * 1024 * 1024},
            {"name": "broadcast", "bytes": 40 * 1024 * 1024},
            {"name": "lora_a_matmul", "bytes": 1024 * 1024},
        ]}
        self.assertEqual(guards.lora_fusion_break_guard(layer), (True, []))

    def test_adapter_copy_is_not_an_adapter_matmul(self):
        layer = {"kernels": [
            {"name": "dequantize_row_q4_k", "bytes": 40 * 1024 * 1024},
            {"name": "cast_f16", "bytes": 40 * 1024 * 1024},
            {"name": "adapter_copy", "bytes": 1024},
        ]}
        self.assertEqual(guards.lora_fusion_break_guard(layer), (True, []))

    def test_cli_lora_fusion_break(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "l.json"
            path.write_text(json.dumps({"kernels": [
                {"name": "dequantize_row_q4_k", "bytes": 40 * 1024 * 1024},
                {"name": "cvt_f32_to_f16", "bytes": 40 * 1024 * 1024},
                {"name": "lora_a_matmul", "bytes": 1024 * 1024},
            ]}))
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                cli.main(["guard", "lora-fusion-break", str(path)])
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("fusion broke", buf.getvalue())


class Wb294NanStaticGuard(unittest.TestCase):
    """Workbook #294 Transfer #3 static kernel audit: ffast-math-unsafe
    isnan(), unclamped 0x7fffffff router sentinels, NaN-swallowing
    min/clamp/fminf/fmaxf across MSL/CUDA/WGSL/GLSL."""

    def test_isnan_flagged_msl(self):
        src = "kernel void f(device float* x) {\n    if (isnan(x[0])) return;\n}"
        hits = guards.scan_ffastmath_isnan(src, "k.metal")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["rule"], "ffastmath-isnan")
        self.assertEqual(hits[0]["line"], 2)

    def test_isnan_flagged_cuda_and_glsl(self):
        for src, path in (
                ("__global__ void k(float* x){ if (isnan(x[0])) x[0]=0.f; }",
                 "k.cu"),
                ("void main(){ if (isnan(v)) discard; }", "k.glsl")):
            self.assertTrue(guards.scan_ffastmath_isnan(src, path), path)

    def test_bit_test_isnan_free_passes(self):
        src = ("kernel void f(device float* x) {\n"
               "    bool bad = (as_type<uint>(x[0]) & 0x7fffffffu) > 0x7f800000u;\n"
               "    if (bad) return;\n}")
        self.assertEqual(guards.scan_ffastmath_isnan(src, "k.metal"), [])

    def test_isnan_in_comment_ignored(self):
        src = "// isnan() would fold under -ffast-math here\nfloat y = 1.0;\n"
        self.assertEqual(guards.scan_ffastmath_isnan(src, "k.cu"), [])

    def test_unclamped_router_sentinel_flagged(self):
        src = ("int expert = logits > thresh ? pick : 0x7fffffff;\n"
               "w = expert_w[expert];\n")
        hits = guards.scan_router_sentinel(src, "router.wgsl")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["rule"], "router-sentinel-unclamped")

    def test_clamped_sentinel_passes(self):
        src = "int e = min(int(0x7fffffff), n_experts - 1);\n"
        self.assertEqual(guards.scan_router_sentinel(src, "router.cu"), [])

    def test_int_max_spelling_flagged(self):
        src = "uint sel = miss ? INT_MAX : top;\n"
        self.assertTrue(guards.scan_router_sentinel(src, "r.metal"))

    def test_fminf_fmaxf_flagged(self):
        src = "acc = fminf(acc, val);\nout = fmaxf(out, 0.f);\n"
        hits = guards.scan_nan_swallow(src, "reduce.cu")
        self.assertEqual(len(hits), 2)
        self.assertTrue(all(h["rule"] == "nan-swallow-minmax" for h in hits))

    def test_clamp_flagged_wgsl(self):
        src = "let s = clamp(score, 0.0, 1.0);\n"
        self.assertTrue(guards.scan_nan_swallow(src, "k.wgsl"))

    def test_float_min_flagged_int_min_clean(self):
        fl = "float m = min(score, 1.0f);\n"
        idx = "int n = min(tid, length);\n"
        self.assertEqual(len(guards.scan_nan_swallow(fl, "k.cu")), 1)
        self.assertEqual(guards.scan_nan_swallow(idx, "k.cu"), [])

    def test_the_recommended_bit_test_is_not_a_sentinel(self):
        # ffastmath-isnan recommends this exact mask; it must not trip the sentinel rule.
        for src in ("bool bad = (bits & 0x7fffffff) > 0x7f800000;\n",
                    "bool bad = (bits & 0x7FFFFFFFu) > 0x7f800000u;\n",
                    "uint m = 0x7fffffff & bits;\n"):
            self.assertEqual(guards.scan_router_sentinel(src, "k.cu"), [], src)
        self.assertEqual(guards.nan_static_guard(
            "bool bad = (bits & 0x7fffffff) > 0x7f800000;\n", "k.cu"), [])

    def test_a_suffixed_sentinel_is_still_a_sentinel(self):
        self.assertTrue(guards.scan_router_sentinel("uint e = 0x7fffffffu;\n", "r.cu"))

    def test_a_decimal_sentinel_clamped_in_the_statement_passes(self):
        src = "int e = min(2147483647, n_experts - 1);\n"
        self.assertEqual(guards.scan_router_sentinel(src, "r.cu"), [])
        self.assertTrue(guards.scan_router_sentinel("int e = 2147483647;\n", "r.cu"))

    def test_integer_clamp_is_not_a_nan_surface(self):
        self.assertEqual(guards.scan_nan_swallow("int i = clamp(idx, 0, n);\n", "k.cu"), [])
        self.assertTrue(guards.scan_nan_swallow("float s = clamp(x, 0.0f, 1.0f);\n", "k.cu"))

    def test_metal_qualified_min_flagged(self):
        src = "float m = metal::min(a, b);\n"
        self.assertTrue(guards.scan_nan_swallow(src, "k.metal"))

    def test_clean_kernel_no_findings(self):
        src = ("kernel void f(device const float* a, device float* b, "
               "uint i [[thread_position_in_grid]]) {\n"
               "    b[i] = a[i] * 2.0f + 1.0f;\n}")
        self.assertEqual(guards.nan_static_guard(src, "k.metal"), [])

    def test_cli_nan_guard(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "k.metal"
            p.write_text("kernel void f(device float* x) {\n"
                         "    if (isnan(x[0])) x[0] = 0.0f;\n}")
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                cli.main(["guard", "nan", str(p)])
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("ffastmath-isnan", buf.getvalue())

    def test_cli_nan_clean_exit0(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "k.wgsl"
            p.write_text("fn f(x: f32) -> f32 { return x * 2.0; }\n")
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                cli.main(["guard", "nan", str(p)])
            self.assertEqual(cm.exception.code, 0)


class Wb294WeightResidency(unittest.TestCase):
    """Pre-Ready Weight Residency Gate: wired bytes verified before
    Request #1 with speculative decode OFF."""

    GOOD = {"wired_bytes": 7_500_000_000, "expected_bytes": 7_600_000_000,
            "requests_served": 0, "spec_decode": "off"}

    def test_clean_receipt_passes(self):
        ok, reasons = guards.weight_residency_gate(dict(self.GOOD))
        self.assertTrue(ok, reasons)
        self.assertEqual(reasons, [])

    def test_missing_requests_field_fails(self):
        d = dict(self.GOOD)
        del d["requests_served"]
        ok, reasons = guards.weight_residency_gate(d)
        self.assertFalse(ok)
        self.assertTrue(any("Request #1" in r or "requests" in r
                            for r in reasons))

    def test_measured_after_first_request_fails(self):
        ok, reasons = guards.weight_residency_gate(
            {**self.GOOD, "requests_served": 3})
        self.assertFalse(ok)
        self.assertTrue(any("requests_served=3" in r for r in reasons))

    def test_spec_decode_on_fails(self):
        for v in (True, "on", "enabled", "eagle"):
            d = dict(self.GOOD)
            if v == "eagle":
                d = {**self.GOOD, "draft_model": "eagle"}
                del d["spec_decode"]
            else:
                d["spec_decode"] = v
            ok, reasons = guards.weight_residency_gate(d)
            self.assertFalse(ok, v)
            self.assertTrue(any("speculative decode" in r for r in reasons), v)

    def test_spec_decode_off_spellings_pass(self):
        for v in (False, "off", "disabled", "false", 0, None):
            ok, _ = guards.weight_residency_gate(
                {**self.GOOD, "spec_decode": v})
            self.assertTrue(ok, v)

    def test_under_wired_fails(self):
        ok, reasons = guards.weight_residency_gate(
            {**self.GOOD, "wired_bytes": 7_000_000_000})
        self.assertFalse(ok)
        self.assertTrue(any("not fully resident" in r for r in reasons))

    def test_over_wired_fails(self):
        ok, reasons = guards.weight_residency_gate(
            {**self.GOOD, "wired_bytes": 8_000_000_000})
        self.assertFalse(ok)
        self.assertTrue(any("more than the weights" in r for r in reasons))

    def test_missing_wired_and_expected_fail(self):
        ok, reasons = guards.weight_residency_gate({"requests_served": 0})
        self.assertFalse(ok)
        self.assertTrue(any("wired_bytes" in r for r in reasons))
        self.assertTrue(any("expected_bytes" in r for r in reasons))

    def test_a_receipt_silent_on_spec_decode_fails(self):
        d = {"requests_served": 0, "wired_bytes": 100, "expected_bytes": 100}
        ok, reasons = guards.weight_residency_gate(d)
        self.assertFalse(ok)
        self.assertTrue(any("missing spec_decode" in r for r in reasons))

    def test_byte_counts_must_be_finite_and_positive(self):
        for wired, expected in ((float("nan"), 7_600_000_000), (0, 0), (100, float("inf")),
                                (float("-inf"), 100), (-5, 100)):
            ok, reasons = guards.weight_residency_gate(
                {**self.GOOD, "wired_bytes": wired, "expected_bytes": expected})
            self.assertFalse(ok, (wired, expected))
            self.assertTrue(any("finite positive" in r for r in reasons), (wired, expected))

    def test_every_request_counter_must_be_zero(self):
        ok, reasons = guards.weight_residency_gate({**self.GOOD, "requests_completed": 2})
        self.assertFalse(ok)
        self.assertTrue(any("requests_completed=2" in r for r in reasons))
        ok, reasons = guards.weight_residency_gate({**self.GOOD, "requests_served": float("nan")})
        self.assertFalse(ok)

    def test_cli_weight_residency_fails_an_unverifiable_receipt(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as td:
            for name, record in (("silent", {"requests_served": 0, "wired_bytes": 100, "expected_bytes": 100}),
                                 ("nan", {**self.GOOD, "wired_bytes": float("nan")})):
                path = Path(td) / f"{name}.json"
                path.write_text(json.dumps(record))
                buf = io.StringIO()
                with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                    cli.main(["guard", "weight-residency", str(path)])
                self.assertEqual(cm.exception.code, 1, name)
                self.assertNotIn("clean", buf.getvalue(), name)

    def test_pre_ready_phase_marker_passes(self):
        d = dict(self.GOOD)
        del d["requests_served"]
        d["phase"] = "pre-ready"
        ok, _ = guards.weight_residency_gate(d)
        self.assertTrue(ok)

    def test_cli_weight_residency(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "r.json"
            good.write_text(json.dumps(self.GOOD))
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                cli.main(["guard", "weight-residency", str(good)])
            self.assertEqual(cm.exception.code, 0)
            bad = Path(td) / "b.json"
            bad.write_text(json.dumps(
                {**self.GOOD, "requests_served": 1}))
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                cli.main(["guard", "weight-residency", str(bad)])
            self.assertEqual(cm.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
