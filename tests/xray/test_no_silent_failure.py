"""A recognized xray receipt whose analyzer produces no rows must fail closed.

The analyzer dispatch is content-sniffed, so a regression inside one analyzer can otherwise turn a recognized input
into a well-formed record whose tool and kind look valid while every report section is empty. These tests patch one
analyzer into that failure mode; the receipt itself is valid enough to reach the analyzer.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import xray, xray_parse

FIXTURE = Path(__file__).parent.parent / "fixtures" / "xray" / "cuda-analyze.json"


class XrayNoSilentFailure(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "analyze.json"
        self.path.write_bytes(FIXTURE.read_bytes())

    @staticmethod
    def empty_record():
        return {"tool": "cuda-xray", "kind": "analyze", "attribution": [], "headroom": [],
                "flags": [], "timeline": [], "compile": []}

    def test_analyzer_returning_zero_rows_no_silent_failure(self):
        with mock.patch.object(xray_parse, "_cuda_analyze", return_value=self.empty_record()), \
                self.assertRaises(xray.XrayEmptyReceiptError) as raised:
            xray.parse(self.path)
        message = str(raised.exception)
        self.assertIn("cuda-xray:analyze", message)
        self.assertIn("empty receipt", message)
        self.assertIn("zero rows", message)

    def test_empty_analyzer_result_is_not_ingested_as_a_valid_receipt(self):
        with mock.patch.object(xray_parse, "_cuda_analyze", return_value=self.empty_record()):
            report = xray.ingest([self.path])
        self.assertEqual(report["tools"], [])
        self.assertFalse(report["attribution"])
        self.assertFalse(report["headroom"])
        self.assertFalse(report["timeline"])
        self.assertFalse(report["compile"])
        self.assertEqual(len(report["skipped"]), 1)
        self.assertEqual(report["skipped"][0]["src"], str(self.path))
        self.assertIn("empty receipt", report["skipped"][0]["error"])

    def test_zero_rows_with_evidence_are_not_a_silent_failure(self):
        rec = {**self.empty_record(),
               "evidence": {"unknowns": [{"what": "kernels unavailable", "values": ["kernels"]}]}}
        with mock.patch.object(xray_parse, "_cuda_analyze", return_value=rec):
            parsed = xray.parse(self.path)
            report = xray.ingest([self.path])
        self.assertIs(parsed, rec)
        self.assertEqual(report["skipped"], [])
        self.assertEqual(report["tools"], ["cuda-xray:analyze"])
        self.assertIn({"what": "kernels unavailable", "values": ["kernels"]},
                      report["evidence"]["unknowns"])
        self.assertFalse(xray.judges_to_a_row(report))

    def test_zero_rows_with_a_diagnostic_flag_are_not_a_silent_failure(self):
        rec = {**self.empty_record(), "flags": ["zero_spill gate failed: 32 B spilled"]}
        with mock.patch.object(xray_parse, "_cuda_analyze", return_value=rec):
            parsed = xray.parse(self.path)
            report = xray.ingest([self.path])
        self.assertIs(parsed, rec)
        self.assertEqual(report["skipped"], [])
        self.assertEqual(report["tools"], ["cuda-xray:analyze"])
        self.assertTrue(xray.judges_to_a_row(report))

    def test_litertlm_empty_receipt_is_skipped_by_ingest(self):
        with mock.patch.object(xray.litertlm, "read_header", return_value={}), \
                mock.patch.object(xray, "_litertlm", return_value=self.empty_record()):
            report = xray.ingest([self.path], litertlm_metrics={"rows": 1})
        self.assertEqual(report["skipped"][0]["src"], str(self.path))
        self.assertIn("empty receipt", report["skipped"][0]["error"])
        self.assertEqual(report["tools"], [])

    def test_clean_odr_scan_is_empty_but_not_silent(self):
        path = self.path.parent / "odr.json"
        path.write_text(json.dumps({"schema": "coreglass/odr-elfmap/1", "objects": [
            {"path": "a.so", "symbols": [{"name": "local_fn", "type": "t"}]},
            {"path": "b.so", "symbols": [{"name": "missing_fn", "type": "U"}]},
        ]}), encoding="utf-8")
        rec = xray.parse(path)
        self.assertEqual(rec["attribution"], [])
        self.assertEqual(rec["evidence"]["observations"], [
            {"what": "objects scanned without duplicate-capable global symbols", "values": ["a.so", "b.so"]}])
        report = xray.ingest([path])
        self.assertEqual(report["skipped"], [])
        self.assertFalse(xray.judges_to_a_row(report))


if __name__ == "__main__":
    unittest.main()
