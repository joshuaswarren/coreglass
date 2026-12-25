"""A cuobjdump function header is an observation even if its counters are missing."""

import tempfile
import unittest
from pathlib import Path

from coreglass import bench_gates, gate, xray

COMPLETE = "Resource usage:\n Function good:\n  REG:40 STACK:0 SHARED:1024 LOCAL:0\n"


class CuobjdumpResourceCompleteness(unittest.TestCase):
    def test_truncated_final_function_is_not_hidden_by_a_clean_one(self):
        text = COMPLETE + " Function truncated:"
        ok, reasons = bench_gates.cuobjdump_local_zero_gate(text)
        self.assertIs(ok, False)
        self.assertEqual(reasons, ["cuobjdump truncated: missing LOCAL count"])
        report = gate.static_check({"static": {"resources": text}}, Path("."))
        self.assertFalse(report["ok"])
        self.assertEqual(report["kernels"], 2)
        self.assertEqual(report["violations"], [
            "truncated spill unmeasured — cannot certify LOCAL:0/ceiling",
            "truncated smem unmeasured — cannot certify LOCAL:0/ceiling",
        ])

    def test_a_header_only_capture_is_failed_evidence_not_an_unknown_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated.log"
            path.write_text("Resource usage:\n Function truncated:\n", encoding="utf-8")
            receipt = xray.parse(path)
            self.assertIsNotNone(receipt)
            self.assertEqual(receipt["kind"], "cuobjdump-resource")
            self.assertIs(receipt["meta"]["local_ok"], False)
            self.assertEqual(receipt["flags"], ["cuobjdump truncated: missing LOCAL count"])
            report = xray.ingest([path])
            self.assertEqual(report["skipped"], [])
            self.assertTrue(any("truncated: missing LOCAL count" in flag for flag in report["flags"]))

    def test_same_function_name_in_next_image_has_its_own_observation(self):
        text = ("Fatbin elf code:\narch = sm_80\n" + COMPLETE
                + "Fatbin elf code:\narch = sm_90\nResource usage:\n Function good:\n")
        ok, reasons = bench_gates.cuobjdump_local_zero_gate(text)
        self.assertIs(ok, False)
        self.assertEqual(reasons, ["cuobjdump good: missing LOCAL count"])
        verdict = gate.static_check({"static": {"resources": text}}, Path("."))
        self.assertFalse(verdict["ok"])
        self.assertEqual(verdict["kernels"], 2)

    def test_unscoped_rows_in_the_next_image_do_not_fill_the_previous_header(self):
        text = ("Resource usage:\n Function truncated:\n"
                "Fatbin elf code:\narch = sm_90\n REG:40 SHARED:1024 LOCAL:0\n")
        self.assertEqual(bench_gates.cuobjdump_local_zero_gate(text),
                         (False, ["cuobjdump truncated: missing LOCAL count"]))
        verdict = gate.static_check({"static": {"resources": text}}, Path("."))
        self.assertFalse(verdict["ok"])
        self.assertEqual(verdict["kernels"], 1)
        self.assertEqual(len(verdict["violations"]), 2)

    def test_complete_wrapped_rows_and_sass_only_text_keep_their_meanings(self):
        wrapped = "Resource usage:\n Function good:\n  REG:40\n  SHARED:1024\n  LOCAL:0\n"
        self.assertEqual(bench_gates.cuobjdump_local_zero_gate(wrapped), (True, []))
        self.assertTrue(gate.static_check({"static": {"resources": wrapped}}, Path("."))["ok"])
        sass = "Function : good\n /*0000*/ EXIT ;\n"
        self.assertEqual(bench_gates.cuobjdump_local_zero_gate(sass), (None, []))
