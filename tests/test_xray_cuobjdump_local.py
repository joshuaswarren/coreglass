"""Regression coverage for LOCAL inside actual cuobjdump resource rows."""

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coreglass import bench_gates, xray


def _resources(name, local):
    return (f"\t\tFunction {name}:\n"
            f"\t\tREG:40 STACK:0 SHARED:1024 LOCAL:{local} CONSTANT[0]:364 TEXTURE:0 SURFACE:0 SAMPLER:0\n")


class CuobjdumpLocalTest(unittest.TestCase):
    def test_bare_resource_gate_sees_nonzero_inline_local(self):
        ok, reasons = bench_gates.cuobjdump_local_zero_gate(_resources("_Z3foov", 0) + _resources("_Z3barv", 16))
        self.assertFalse(ok)
        self.assertEqual(1, len(reasons))
        self.assertIn("LOCAL != 0 on 1 function", reasons[0])
        self.assertIn("16", reasons[0])

    def test_standalone_resource_dump_is_not_skipped_by_ingest(self):
        for local in (0, 16):
            with self.subTest(local=local), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "resource.txt"
                path.write_text("Resource usage:\n Common:\n GLOBAL:0\n" + _resources("_Z3foov", local))
                record = xray.parse(path)
                self.assertEqual("cuobjdump-resource", record["kind"])
                self.assertIs(local == 0, record["meta"]["local_ok"])
                self.assertIs(local != 0, bool(record["flags"]))
                report = xray.ingest([path])
                self.assertFalse(report["skipped"])
                self.assertIs(local != 0,
                              any("LOCAL != 0" in flag for flag in report["flags"]))

    def test_malformed_local_cannot_be_confused_with_a_measured_zero(self):
        for value in ("-1", "0x10", "0.5", "", "NaN", "18446744073709551616"):
            with self.subTest(value=value):
                ok, reasons = bench_gates.cuobjdump_local_zero_gate(_resources("known", 0) + _resources("bad", value))
                self.assertFalse(ok)
                self.assertTrue(any("invalid LOCAL" in reason for reason in reasons))

    def test_missing_local_in_a_named_resource_block_is_not_a_pass(self):
        text = _resources("known", 0) + "Function missing:\n REG:32 STACK:0 SHARED:2048\n"
        ok, reasons = bench_gates.cuobjdump_local_zero_gate(text)
        self.assertFalse(ok)
        self.assertTrue(any("missing" in reason and "LOCAL" in reason for reason in reasons))

    def test_legacy_standalone_fields_and_wrapped_fields_stay_supported(self):
        text = "Resource usage:\n LOCAL:0\n Function wrapped:\n REG:32 STACK:0\n  local :  0000\n"
        self.assertEqual((True, []), bench_gates.cuobjdump_local_zero_gate(text))
        self.assertIs(False, bench_gates.cuobjdump_local_zero_gate(text + " LOCAL:4\n")[0])

    def test_sass_and_non_resource_log_text_do_not_imply_zero_local(self):
        text = ("Function : sample\n /*0000*/ EXIT ;\n"
                "Note: LOCAL:16 is mentioned here, not measured.\n"
                " GLOBAL_LOCAL:12\n")
        self.assertEqual((None, []), bench_gates.cuobjdump_local_zero_gate(text))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "sass.txt"
            path.write_text(text)
            record = xray.parse(path)
            self.assertEqual("ptxas-sass", record["kind"])
            self.assertNotIn("local_ok", record["meta"])

    def test_mixed_capture_keeps_inline_local_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "mixed.log"
            path.write_text(_resources("sample", 8) + "Function : sample\n /*0000*/ EXIT ;\n")
            record = xray.parse(path)
            self.assertEqual("ptxas-sass", record["kind"])
            self.assertIs(False, record["meta"]["local_ok"])
            self.assertTrue(any("LOCAL != 0" in flag for flag in record["flags"]))


if __name__ == "__main__":
    unittest.main()
