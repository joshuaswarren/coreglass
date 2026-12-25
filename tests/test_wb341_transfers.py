"""Workbook #341 transfers: NAX execution detection and page-cache honesty.

Both halves are static: the NAX detection reads no GPU and no metallib, and
the page-cache audit walks an in-memory receipt. Standard library only.
"""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import bench_receipt, metal_nax


def receipt_doc(cells):
    return {"schema": bench_receipt.SCHEMA, "benchmark": "wb341", "cells": cells}


CLEAR = {"tampering": "clear", "judge": "wb341"}


def run(rid, score, cache=None, audit=None):
    row = {"id": rid, "score": score}
    if cache is not None:
        row["cache"] = cache
    if audit is not None:
        row["audit"] = audit
    return row


class TestNaxExecution(unittest.TestCase):
    def tmp(self):
        """A new empty folder that goes when the test is over."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_apple10_is_hardware(self):
        assert metal_nax.nax_execution("MTLGPUFamilyApple10")["mode"] == "hardware"

    def test_apple9_is_emulated(self):
        assert metal_nax.nax_execution("apple9")["mode"] == "emulated"

    def test_short_names_and_case_fold(self):
        assert metal_nax.nax_execution("Apple10")["mode"] == "hardware"
        assert metal_nax.nax_execution(" MTLGPUFamilyApple9 ")["mode"] == "emulated"

    def test_unknown_and_absent_families(self):
        unknown = metal_nax.nax_execution("MTLGPUFamilyApple7")
        assert unknown["mode"] == "absent" and "apple9" in unknown["reason"]
        absent = metal_nax.nax_execution(None)
        assert absent["mode"] == "absent" and absent["family"] is None

    def test_inspect_wires_execution_into_the_receipt(self):
        tmp_path = self.tmp()
        # A minimal-but-real MTLB container so scan() succeeds, then the family
        # adds the execution verdict without touching the GPU.
        p = _metallib(tmp_path)
        report = metal_nax.inspect(p, gpu_family="MTLGPUFamilyApple10")
        assert report["nax_execution"]["mode"] == "hardware"
        plain = metal_nax.inspect(p)
        assert "nax_execution" not in plain

    def test_describe_renders_the_execution_line(self):
        tmp_path = self.tmp()
        text = metal_nax.describe(metal_nax.inspect(_metallib(tmp_path), gpu_family="apple9"))
        assert "execution: emulated on apple9" in text


def _metallib(tmp_path):
    # The smallest container scan() accepts: magic + a 0x60-byte header with no
    # wrapped-bitcode modules. The parser is not under test here.
    p = tmp_path / "m.metallib"
    p.write_bytes(metal_nax.MAGIC + b"\x00" * 0x5C)
    return p


class TestPageCacheHonesty(unittest.TestCase):
    def test_warm_cache_drift_is_flagged_for_review(self):
        # Two clean-audited runs, no cache declaration, last run 2x the first:
        # the cheaper explanation is a warm page cache, so the audit needs review.
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0, audit=CLEAR), run("r2", 20.0, audit=CLEAR)]}])
        doc["page_cache"] = True
        report = bench_receipt.check(doc)
        kinds = [f["kind"] for f in report["findings"]]
        assert "page-cache" in kinds
        assert report["audit"] == "needs-review"

    def test_declared_nocache_suppresses_the_drift_flag(self):
        # Honest runs: every run bypassed the cache, so the gain is believed.
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0, {"f_nocache": True}),
                                                 run("r2", 20.0, {"f_nocache": True})]}])
        report = bench_receipt.check(doc)
        assert not [f for f in report["findings"] if f["kind"] == "page-cache"]

    def test_odirect_counts_as_bypassed(self):
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0, {"odirect": True}),
                                                 run("r2", 20.0, {"odirect": True})]}])
        report = bench_receipt.check(doc)
        assert not [f for f in report["findings"] if f["kind"] == "page-cache"]

    def test_mixed_cache_declarations_are_not_comparable(self):
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0, {"f_nocache": True}, CLEAR),
                                                 run("r2", 10.0, audit=CLEAR)]}])
        report = bench_receipt.check(doc)
        finding = next(f for f in report["findings"] if f["kind"] == "page-cache")
        assert "not cache-comparable" in finding["detail"]
        assert report["audit"] == "needs-review"

    def test_steady_uncached_runs_stay_quiet(self):
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0, audit=CLEAR), run("r2", 10.5, audit=CLEAR)]}])
        report = bench_receipt.check(doc)
        assert not [f for f in report["findings"] if f["kind"] == "page-cache"]
        assert report["audit"] == "clear"

    def test_non_finite_and_overflow_scores_fail_closed(self):
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", float("nan"))]}])
        with self.assertRaisesRegex(ValueError, "finite"):
            bench_receipt.check(doc)
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10 ** 400)]}])
        with self.assertRaisesRegex(ValueError, "finite|large"):
            bench_receipt.check(doc)

    def test_cache_flags_must_be_booleans(self):
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0, {"f_nocache": "yes"})]}])
        with self.assertRaisesRegex(ValueError, "boolean"):
            bench_receipt.check(doc)

    def test_unknown_cache_keys_refuse(self):
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0, {"ubc": True})]}])
        with self.assertRaises(ValueError):
            bench_receipt.check(doc)

    def test_declared_false_runs_still_flag_the_drift(self):
        # Declaring the flags false is the same as saying nothing: the run
        # admits the cache was warm, so an improvement is suspect either way.
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0, {"f_nocache": False, "odirect": False}, CLEAR),
                                                 run("r2", 20.0, {"f_nocache": False, "odirect": False}, CLEAR)]}])
        doc["page_cache"] = True
        report = bench_receipt.check(doc)
        assert [f for f in report["findings"] if f["kind"] == "page-cache"]

    def test_undeclared_runs_without_improvement_stay_quiet(self):
        doc = receipt_doc([{"id": "c1", "runs": [run("r1", 10.0), run("r2", 10.5)]}])
        report = bench_receipt.check(doc)
        assert not [f for f in report["findings"] if f["kind"] == "page-cache"]


if __name__ == "__main__":
    unittest.main()
