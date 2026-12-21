import json
import tempfile
import unittest
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import guards


def _cli(args):
    """Run the CLI, return the SystemExit code."""
    try:
        cli.main(args)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 0
    return 0


def _write(tmp, name, obj):
    p = Path(tmp) / name
    p.write_text(json.dumps(obj))
    return str(p)


SYCL_DIRTY = """
#include <sycl/sycl.hpp>
sycl::queue q{sycl::property::queue::enable_profiling{}};
void run() {
    auto e = q.submit([&](sycl::handler& h) { /* kernel */ });
    auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
}
"""

SYCL_CLEAN = """
#include <sycl/sycl.hpp>
sycl::queue q{};
void run() {
    q.submit([&](sycl::handler& h) { /* kernel */ });
}
"""

SYCL_ALLOWED = """
sycl::queue q{sycl::property::queue::enable_profiling{}};  // coreglass: allow
"""


class SyclProfilingLint(unittest.TestCase):
    def test_dirty_source_flags_property_and_read(self):
        hits = guards.sycl_profiling_lint(SYCL_DIRTY, "q.cpp")
        rules = {h["rule"] for h in hits}
        self.assertIn("sycl-enable-profiling", rules)
        self.assertIn("sycl-get-profiling-info", rules)

    def test_clean_source_passes(self):
        self.assertEqual(guards.sycl_profiling_lint(SYCL_CLEAN), [])

    def test_in_order_queue_detail_mentions_timestamp(self):
        src = ("sycl::queue q{sycl::property::queue::in_order{},\n"
               "    sycl::property::queue::enable_profiling{}};\n")
        hits = guards.sycl_profiling_lint(src, "q.cpp")
        self.assertTrue(hits)
        self.assertIn("in-order", hits[0]["detail"])

    def test_allow_comment_suppresses(self):
        self.assertEqual(guards.sycl_profiling_lint(SYCL_ALLOWED), [])

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "q.cpp"
            bad.write_text(SYCL_DIRTY)
            self.assertEqual(_cli(["guard", "sycl-prof", str(bad)]), 1)
            good = Path(td) / "ok.cpp"
            good.write_text(SYCL_CLEAN)
            self.assertEqual(_cli(["guard", "sycl-prof", str(good)]), 0)

    def test_cli_scans_directories(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "sub").mkdir()
            (Path(td) / "sub" / "a.hpp").write_text(SYCL_DIRTY)
            (Path(td) / "sub" / "b.txt").write_text(SYCL_DIRTY)
            self.assertEqual(_cli(["guard", "sycl-prof", td]), 1)


CLEAN_REPORT = {
    "name": "qwen3.8-2b · sycl-lm",
    "plain_decode_tok_s": 41.2,
    "spec_decode_tok_s": 96.5,
    "context_configured": 32768,
    "context_filled": 1200,
}


class SpecContextGuard(unittest.TestCase):
    def test_clean_report_passes(self):
        ok, reasons = guards.spec_context_guard(CLEAN_REPORT)
        self.assertTrue(ok, reasons)

    def test_nested_shapes_pass(self):
        rep = {"name": "x",
               "decode": {"plain": {"tok_s": 41.0},
                          "speculative": {"tok_s": 90.0}},
               "context": {"configured": 131072, "filled": 8000}}
        ok, reasons = guards.spec_context_guard(rep)
        self.assertTrue(ok, reasons)

    def test_bare_decode_tok_s_fails(self):
        rep = dict(CLEAN_REPORT)
        del rep["plain_decode_tok_s"], rep["spec_decode_tok_s"]
        rep["decode_tok_s"] = 96.5
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("plain vs speculative" in r for r in reasons))

    def test_spec_without_plain_fails(self):
        rep = dict(CLEAN_REPORT)
        del rep["plain_decode_tok_s"]
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("plain decode baseline" in r for r in reasons))

    def test_missing_context_filled_fails(self):
        rep = dict(CLEAN_REPORT)
        del rep["context_filled"]
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("context_filled" in r for r in reasons))

    def test_bare_context_fails(self):
        rep = dict(CLEAN_REPORT)
        del rep["context_configured"], rep["context_filled"]
        rep["context"] = 32768
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("configured vs filled" in r for r in reasons))

    def test_filled_exceeds_configured_fails(self):
        rep = dict(CLEAN_REPORT, context_filled=40000)
        ok, reasons = guards.spec_context_guard(rep)
        self.assertFalse(ok)
        self.assertTrue(any("exceeds" in r for r in reasons))

    def test_reports_list_names_each(self):
        bad = dict(CLEAN_REPORT, name="bad-one")
        del bad["context_filled"]
        doc = {"reports": [CLEAN_REPORT, bad]}
        ok, reasons = guards.spec_context_guard(doc)
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("bad-one:") for r in reasons))
        self.assertFalse(any(r.startswith("qwen") for r in reasons))

    def test_empty_reports_fails_closed(self):
        ok, reasons = guards.spec_context_guard({"reports": []})
        self.assertFalse(ok)

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            good = _write(td, "r.json", CLEAN_REPORT)
            self.assertEqual(_cli(["guard", "spec-ctx", good]), 0)
            bad = _write(td, "b.json", {"decode_tok_s": 90, "context": 32768})
            self.assertEqual(_cli(["guard", "spec-ctx", bad]), 1)


CLEAN_RECEIPT = {
    "prompt_tokens": 24000,
    "staging_slot": {"reset": True, "bytes_after_prompt": 0},
    "baseline_decode_tok_s": 95.0,
    "post_prompt_decode_tok_s": 92.0,
}


class StagingResetGuard(unittest.TestCase):
    def test_clean_receipt_passes(self):
        ok, reasons = guards.staging_reset_guard(CLEAN_RECEIPT)
        self.assertTrue(ok, reasons)

    def test_short_prompt_not_applicable(self):
        rec = dict(CLEAN_RECEIPT, prompt_tokens=512)
        del rec["staging_slot"]
        ok, reasons = guards.staging_reset_guard(rec)
        self.assertTrue(ok, reasons)

    def test_no_prompt_size_fails_closed(self):
        rec = dict(CLEAN_RECEIPT)
        del rec["prompt_tokens"]
        ok, reasons = guards.staging_reset_guard(rec)
        self.assertFalse(ok)

    def test_missing_reset_fails(self):
        rec = dict(CLEAN_RECEIPT)
        rec["staging_slot"] = {"reset": False}
        ok, reasons = guards.staging_reset_guard(rec)
        self.assertFalse(ok)
        self.assertTrue(any("staging-slot reset" in r for r in reasons))

    def test_resident_bytes_after_prompt_fails(self):
        rec = dict(CLEAN_RECEIPT)
        rec["staging_slot"] = {"reset": True, "bytes_after_prompt": 1 << 20}
        ok, reasons = guards.staging_reset_guard(rec)
        self.assertFalse(ok)
        self.assertTrue(any("not drained" in r for r in reasons))

    def test_post_prompt_regression_fails(self):
        rec = dict(CLEAN_RECEIPT, post_prompt_decode_tok_s=70.0)
        ok, reasons = guards.staging_reset_guard(rec)
        self.assertFalse(ok)
        self.assertTrue(any("regressed" in r for r in reasons))

    def test_within_tolerance_passes(self):
        rec = dict(CLEAN_RECEIPT, post_prompt_decode_tok_s=86.0)
        ok, reasons = guards.staging_reset_guard(rec)
        self.assertTrue(ok, reasons)

    def test_missing_parity_fields_fails(self):
        rec = dict(CLEAN_RECEIPT)
        del rec["post_prompt_decode_tok_s"]
        ok, reasons = guards.staging_reset_guard(rec)
        self.assertFalse(ok)

    def test_long_prompt_nested_shape(self):
        rec = {"long_prompt": {"tokens": 40000},
               "staging": {"reset_after_prompt": True},
               "baseline_decode_tok_s": 50.0,
               "post_decode_tok_s": 49.0}
        ok, reasons = guards.staging_reset_guard(rec)
        self.assertTrue(ok, reasons)

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            good = _write(td, "ok.json", CLEAN_RECEIPT)
            self.assertEqual(_cli(["guard", "staging-reset", good]), 0)
            bad = _write(td, "bad.json", {"prompt_tokens": 30000})
            self.assertEqual(_cli(["guard", "staging-reset", bad]), 1)


if __name__ == "__main__":
    unittest.main()
