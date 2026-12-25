"""Matched-precision dense-baseline enforcement in benchmark validation (#16288).

A sparse/speculative candidate's speedup is only meaningful against a dense
baseline at the same precision. spec_context_guard and bench_card_guard both
run _dense_baseline_findings: opt-in disclosure — no dtype fields, no finding —
but once either arm declares a precision, the other must match it."""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import guards


def _cli(args):
    try:
        cli.main(args)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 0
    return 0


def _write(tmp, name, obj):
    p = Path(tmp) / name
    p.write_text(json.dumps(obj))
    return str(p)


# spec_context_guard baseline (Workbook #217 shape), extended with arm dtypes.
REPORT = {
    "name": "inkling-2-mini · sparse",
    "plain_decode_tok_s": 41.2,
    "spec_decode_tok_s": 96.5,
    "context_configured": 32768,
    "context_filled": 1200,
}

CARD = {
    "name": "qwen3.5-gdn-9b",
    "decode": {"cold_fresh": {"tok_s": 41.2}, "reused_edit": {"tok_s": 96.5}},
    "lookup_corpus": "none",
}


class SpecCtxDenseBaseline(unittest.TestCase):
    def test_undeclared_precision_stays_clean(self):
        ok, reasons = guards.spec_context_guard(REPORT)
        self.assertTrue(ok, reasons)

    def test_matched_flat_arm_dtypes_pass(self):
        ok, reasons = guards.spec_context_guard(
            dict(REPORT, plain_dtype="bf16", spec_dtype="BF16"))
        self.assertTrue(ok, reasons)

    def test_uniform_top_level_dtype_covers_both_arms(self):
        ok, reasons = guards.spec_context_guard(dict(REPORT, dtype="fp16"))
        self.assertTrue(ok, reasons)

    def test_arm_dtype_mismatch_fails(self):
        ok, reasons = guards.spec_context_guard(
            dict(REPORT, plain_dtype="bf16", spec_dtype="int4"))
        self.assertFalse(ok)
        self.assertTrue(any("matched-precision dense baseline" in r for r in reasons))

    def test_candidate_precision_without_baseline_precision_fails(self):
        ok, reasons = guards.spec_context_guard(dict(REPORT, spec_dtype="int4"))
        self.assertFalse(ok)
        self.assertTrue(any("unverifiable" in r for r in reasons))

    def test_baseline_precision_without_candidate_precision_fails(self):
        ok, reasons = guards.spec_context_guard(dict(REPORT, plain_dtype="bf16"))
        self.assertFalse(ok)
        self.assertTrue(any("unverifiable" in r for r in reasons))

    def test_nested_decode_arm_precision_mismatch_fails(self):
        rep = {"name": "x",
               "decode": {"plain": {"tok_s": 41.0, "dtype": "bf16"},
                          "speculative": {"tok_s": 90.0, "dtype": "fp8"}},
               "context": {"configured": 131072, "filled": 8000}}
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("matched-precision" in r for r in reasons))

    def test_nested_matched_precision_passes(self):
        rep = {"name": "x",
               "decode": {"plain": {"tok_s": 41.0, "dtype": "float16"},
                          "speculative": {"tok_s": 90.0, "precision": "fp16"}},
               "context": {"configured": 131072, "filled": 8000}}
        ok, reasons = guards.spec_context_guard(rep)
        self.assertTrue(ok, reasons)

    def test_dtype_alias_spellings_normalize(self):
        # "float16" and "FP16" and "half" are the same dtype — no false finding.
        ok, reasons = guards.spec_context_guard(
            dict(REPORT, plain_dtype="float16", spec_dtype="half"))
        self.assertTrue(ok, reasons)


class SparseDenseArms(unittest.TestCase):
    """sparse/candidate arms vs dense/baseline arms — flat, nested, arms list."""

    def test_sparse_flat_keys_matched_pass(self):
        rep = dict(REPORT, sparse_dtype="bf16", dense_dtype="bf16",
                   spec_dtype="bf16", plain_dtype="bf16",
                   sparse_decode_tok_s=110.0, dense_decode_tok_s=41.2)
        ok, reasons = guards.spec_context_guard(rep)
        self.assertTrue(ok, reasons)

    def test_sparse_vs_dense_mismatch_fails(self):
        rep = dict(REPORT, sparse_dtype="int4", dense_dtype="bf16",
                   sparse_decode_tok_s=110.0, dense_decode_tok_s=41.2)
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("sparse" in r and "bf16" in r for r in reasons))

    def test_second_candidate_arm_cannot_sneak_a_mismatch(self):
        # Every declared candidate arm must match the baseline — a second
        # arm at a different precision cannot hide behind a matching first.
        rep = dict(REPORT,
                   sparse_dtype="bf16", dense_dtype="bf16",
                   spec_dtype="int8", plain_dtype="bf16")
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("spec" in r and "int8" in r for r in reasons))
        self.assertFalse(any("sparse" in r and "int8" in r for r in reasons))

    def test_undeclared_pair_names_the_actual_arms(self):
        rep = dict(REPORT, sparse_dtype="int4", dense_dtype="bf16")
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("spec/plain" in r and "undeclared" in r
                            for r in reasons))

    def test_benign_spec_keys_without_precision_do_not_trip(self):
        # A spec_* key that is not a precision claim must not invent an arm:
        # nothing is declared, so nothing is checked.
        rep = dict(REPORT, spec_notes="draft-model details",
                   spec_config={"version": 2})
        ok, reasons = guards.spec_context_guard(rep)
        self.assertTrue(ok, reasons)

    def test_sparse_arm_without_dense_baseline_fails(self):
        rep = dict(REPORT, sparse_decode_tok_s=110.0, sparse_dtype="int4")
        del rep["plain_decode_tok_s"]  # "plain" is itself a baseline arm
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("dense-baseline arm" in r for r in reasons))

    def test_nested_sparse_dense_objects(self):
        rep = dict(REPORT,
                   sparse={"tok_s": 110.0, "precision": "int4"},
                   dense={"tok_s": 41.2, "precision": "bf16"})
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("matched-precision" in r for r in reasons))

    def test_arms_list_mismatch_fails(self):
        rep = dict(REPORT, arms=[{"name": "dense", "tok_s": 41.0, "dtype": "bf16"},
                                 {"name": "sparse", "tok_s": 110.0, "dtype": "int8"}])
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)

    def test_arms_list_matched_passes(self):
        rep = dict(REPORT, spec_dtype="bf16", plain_dtype="bf16",
                   arms=[{"name": "dense", "tok_s": 41.0, "dtype": "bf16"},
                         {"name": "sparse", "tok_s": 110.0, "dtype": "bf16"}])
        ok, reasons = guards.spec_context_guard(rep)
        self.assertTrue(ok, reasons)


class BenchCardDenseBaseline(unittest.TestCase):
    def test_card_without_arms_untouched(self):
        ok, reasons = guards.bench_card_guard(CARD)
        self.assertTrue(ok, reasons)

    def test_card_sparse_vs_unmatched_dense_fails(self):
        card = dict(CARD, sparse={"tok_s": 150.0, "dtype": "int4"},
                    dense={"tok_s": 41.0, "dtype": "bf16"})
        ok, reasons = guards.bench_card_guard(card)
        self.assertFalse(ok)
        self.assertTrue(any("matched-precision" in r for r in reasons))

    def test_card_sparse_vs_matched_dense_passes(self):
        card = dict(CARD, sparse={"tok_s": 150.0, "dtype": "bf16"},
                    dense={"tok_s": 41.0, "dtype": "bf16"})
        ok, reasons = guards.bench_card_guard(card)
        self.assertTrue(ok, reasons)


class CliWiring(unittest.TestCase):
    def test_guard_spec_ctx_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            good = _write(td, "ok.json", dict(REPORT, dtype="bf16"))
            self.assertEqual(_cli(["guard", "spec-ctx", good]), 0)
            bad = _write(td, "bad.json",
                         dict(REPORT, plain_dtype="bf16", spec_dtype="int4"))
            self.assertEqual(_cli(["guard", "spec-ctx", bad]), 1)

    def test_guard_bench_card_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            bad = _write(td, "c.json",
                         dict(CARD, sparse={"tok_s": 1, "dtype": "int4"},
                              dense={"tok_s": 1, "dtype": "bf16"}))
            self.assertEqual(_cli(["guard", "bench-card", bad]), 1)


if __name__ == "__main__":
    unittest.main()
