import json
import struct
import tempfile
import unittest
from pathlib import Path

from coreglass import metal_nax, xray


def _tag_list(names):
    body = b""
    for i, name in enumerate(names):
        body += b"NAME" + struct.pack("<H", len(name)) + name
        body += b"TYPE" + struct.pack("<H", 1) + b"\x02"
        body += b"OFFT" + struct.pack("<H", 24) + b"\x00" * 24
        body += b"ENDT" + struct.pack("<I", i)
    return struct.pack("<II", len(body), len(names)) + body


def _wrapped_module(payload: bytes) -> bytes:
    return (metal_nax.WRAPPER_MAGIC + b"\x00" * 4
            + struct.pack("<II", 20, len(payload) + 24)
            + b"\xff" * 4 + metal_nax.BITCODE_MAGIC + payload)


def _metallib(modules, major=0x8001, minor=2) -> bytes:
    hdr = (metal_nax.MAGIC + struct.pack("<HH", major, minor)
           + struct.pack("<QQQ", 0x1234, 0, 0x58)
           + b"\x00" * (0x58 - 0x20))
    return hdr + _tag_list([b"f1", b"f2"]) + b"".join(modules)


class MetalNaxTests(unittest.TestCase):
    def _write(self, data: bytes) -> Path:
        p = Path(self._tmp.name) / "t.metallib"
        p.write_bytes(data)
        return p

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_rejects_non_metallib(self):
        p = self._write(b"not a metallib" * 64)
        with self.assertRaises(metal_nax.ScanError):
            metal_nax.scan(p)

    def test_rejects_empty(self):
        p = self._write(b"")
        with self.assertRaises(metal_nax.ScanError):
            metal_nax.scan(p)

    def test_clean_library_no_nax(self):
        p = self._write(_metallib([_wrapped_module(b"plain llvm code")]))
        r = metal_nax.scan(p)
        self.assertEqual(r["modules"]["wrapped_bitcode"], 1)
        self.assertEqual(r["modules"]["nax_ops_present"], 0)
        self.assertIn("no NAX", metal_nax.describe(r))

    def test_cooperative_matmul2d_census(self):
        payload = (b"...__tensorops_impl_matmul2d_op_run_cooperative_f32_f32_f32..."
                   b"__tensorops_impl_matmul2d_op_cooperative_tensor_init..."
                   b"__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer..."
                   b"matmul2d_descriptor...metal20execution_simdgroupsILm1E..."
                   b"qmm_t_nax_tgp_impl...air64_v28-apple-macosx26.2.0")
        p = self._write(_metallib([_wrapped_module(payload),
                                   _wrapped_module(b"no nax here")]))
        r = metal_nax.scan(p)
        self.assertEqual(r["modules"]["wrapped_bitcode"], 2)
        self.assertEqual(r["modules"]["nax_ops_present"], 1)
        self.assertEqual(r["modules"]["cooperative_execution"], 1)
        h = r["nax_op_histogram"]
        self.assertEqual(h["matmul2d_run"], 1)
        self.assertEqual(h["tensor_init"], 1)
        self.assertEqual(h["tensor_address"], 1)
        self.assertEqual(h["descriptor"], 1)
        self.assertEqual(r["kernel_family_mentions"]["qmm_t_nax_tgp"], 1)
        self.assertIn("air64_v28-apple-macosx26.2.0", r["air_targets"])
        self.assertEqual(r["metallib"]["version"], "1.2")
        self.assertEqual(r["prov"]["counts"], "measured")

    def test_simdgroup_matrix_signature(self):
        payload = (b"air.simdgroup_matrix_8x8_multiply_accumulate"
                   b".v64f32.v64f32.v64f32.v64f32\x00")
        p = self._write(_metallib([_wrapped_module(payload)]))
        r = metal_nax.scan(p)
        self.assertEqual(r["nax_op_histogram"]["mma_8x8"], 1)
        self.assertIn("air.simdgroup_matrix_8x8_multiply_accumulate",
                      next(iter(r["simdgroup_matrix_signatures"])))

    def test_symbol_matches_respect_module_bounds_and_counting_rules(self):
        matrix = b"air.simdgroup_matrix_8x8_load.v64f32"
        target = b"air64_v28-apple-macosx26.2.0"
        first = (b"air64_vbroken\x00" + target + b"\x00" + matrix + b"\x00" + matrix
                 + b"\x00gemm_splitk_nax_gemm_splitk_nax\x00"
                 + b"matmul2d_descriptorELi8ELi32ELi")
        second = b"128E\x00matmul2d_descriptorELi0ELimatmul2d_descriptorELi16ELi32ELi128E"
        report = metal_nax.scan(self._write(_metallib([_wrapped_module(first), _wrapped_module(second)])))
        self.assertEqual(report["air_targets"], [target.decode()])
        self.assertEqual(report["simdgroup_matrix_signatures"], {matrix.decode(): 2})
        self.assertEqual(report["nax_op_histogram"], {"descriptor": 2, "matrix_load": 1})
        self.assertEqual(report["kernel_family_mentions"], {"gemm_splitk_nax": 2, "generic_nax_suffix": 2})
        self.assertEqual(report["matmul2d_shapes"], [{"m": 16, "n": 32, "k": 128, "modules": 1}])

    def test_describe_lists_ops(self):
        payload = b"gemm_splitk_nax..matmul2d_descriptor..air.simdgroup_matrix_8x8_load"
        r = metal_nax.inspect(self._write(_metallib([_wrapped_module(payload)])))
        text = metal_nax.describe(r)
        self.assertIn("descriptor", text)
        self.assertIn("gemm_splitk_nax", text)



class Matmul2dTypesTest(unittest.TestCase):
    """Symbols as Xcode's metal compiler writes them with -std=metal4.0, back to back in one string table."""

    INT8 = (b"_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi8ELi32ELi128EEEi8_rows8"
            b"__tensorops_impl_matmul2d_op_run_dv_i8_dv_i8_dv_i32llvm.memcpy.p0i8.p0i8.i64")
    COOPERATIVE = (b"_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi64ELi64ELi128ELb0ELb1EEE"
                   b"__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32llvm.memcpy")
    HALF = (b"_ZTAXtlN3mpp10tensor_ops19matmul2d_descriptorELi16ELi32ELi128EEEf16_rows16"
            b"__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f16llvm.memcpy")

    def scan(self, *payloads):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.metallib"
            path.write_bytes(_metallib([_wrapped_module(p) for p in payloads]))
            return metal_nax.inspect(path)

    def test_int8_products_are_counted_apart(self):
        r = self.scan(self.INT8, self.INT8, self.COOPERATIVE, self.HALF)
        self.assertEqual(r["int8_int32_modules"], 3)
        self.assertEqual(r["matmul2d_runs"], {
            "f16 x f16 -> f16": {"modules": 1, "cooperative": 0, "direct": 1},
            "i8 x i8 -> i32": {"modules": 3, "cooperative": 1, "direct": 2}})
        self.assertIn("matmul2d i8 x i8 -> i32: 3 modules (1 cooperative, 2 direct)", metal_nax.describe(r))

    def test_direct_fp8_run_without_descriptor_is_a_matrix_op(self):
        r = self.scan(b"__tensorops_impl_matmul2d_op_run_dv_fp8e4m3_dv_fp8e4m3_dv_f16llvm.memcpy")
        self.assertEqual(r["modules"]["nax_ops_present"], 1)
        self.assertEqual(r["nax_op_histogram"], {"matmul2d_run": 1})
        self.assertEqual(r["matmul2d_runs"]["fp8e4m3 x fp8e4m3 -> f16"],
                         {"modules": 1, "cooperative": 0, "direct": 1})
        self.assertEqual(r["fp8_fp8_modules"], 1)
        self.assertEqual(r["fp8_mixed_modules"], 0)
        text = metal_nax.describe(r)
        self.assertNotIn("no NAX", text)
        self.assertIn("FP8 x FP8", text)

    def test_fp8_pairs_count_modules_not_symbols_or_output_types(self):
        direct = b"__tensorops_impl_matmul2d_op_run_dv_fp8e4m3_dv_fp8e4m3_dv_f16"
        coop = b"__tensorops_impl_matmul2d_op_run_cooperative_dv_fp8e4m3_tg_fp8e5m2_f32_v2"
        r = self.scan(direct + direct + coop, coop, self.HALF)
        self.assertEqual(r["fp8_fp8_modules"], 2)
        self.assertEqual(r["nax_op_histogram"]["matmul2d_run"], 3)
        self.assertEqual(r["modules"]["nax_ops_present"], 3)

    def test_fp8_requires_two_inputs_in_the_same_run(self):
        run = b"__tensorops_impl_matmul2d_op_run_"
        r = self.scan(run + b"dv_f16_tg_fp8e5m2_f32" + run + b"dv_fp8e4m3_dv_f16_f32",
                      b"kernel_fp8e4m3_fp8e4m3", run + b"dv_fp8e4m3_", b"dv_fp8e4m3_dv_f16")
        self.assertEqual(r["fp8_fp8_modules"], 0)
        self.assertEqual(r["nax_op_histogram"], {"matmul2d_run": 1})
        self.assertNotIn("FP8 x FP8", metal_nax.describe(r))

    def test_every_form_of_the_symbol(self):
        for symbol, want in ((b"run_dv_b16_dv_b16_dv_f32", "b16 x b16 -> f32"),
                             (b"run_cooperative_f16_f16_dv_f32_v2", "f16 x f16 -> f32"),
                             (b"run_cooperative_b16_dv_i4_b16", "b16 x i4 -> b16"),
                             (b"run_single_thread_th_f16_dv_ui8_th_f32", "f16 x ui8 -> f32"),
                             (b"run_dv_f16_tg_fp8e5m2_tg_f32_v2", "f16 x fp8e5m2 -> f32")):
            with self.subTest(symbol):
                r = self.scan(b"__tensorops_impl_matmul2d_op_" + symbol + b"llvm.memcpy")
                self.assertEqual(list(r["matmul2d_runs"]), [want])

    def test_a_module_that_runs_twice_counts_once(self):
        r = self.scan(self.INT8 + self.INT8 + self.COOPERATIVE)
        self.assertEqual(r["matmul2d_runs"]["i8 x i8 -> i32"], {"modules": 1, "cooperative": 1, "direct": 1})

    def test_fp8_input_counts_are_per_module_not_per_symbol(self):
        run = b"__tensorops_impl_matmul2d_op_run_"
        pair = run + b"dv_fp8e4m3_dv_fp8e4m3_dv_f16"
        coop = run + b"cooperative_dv_fp8e5m2_tg_fp8e5m2_f32"
        mixed = run + b"dv_f16_tg_fp8e5m2_tg_f32_v2"
        r = self.scan(pair + pair + coop + mixed, coop, mixed + mixed, self.HALF)
        self.assertEqual(r["nax_op_histogram"]["matmul2d_run"], 4)
        self.assertEqual(r["fp8_fp8_modules"], 2)
        self.assertEqual(r["fp8_mixed_modules"], 2)
        self.assertIn("one FP8 input", metal_nax.describe(r))

    def test_fp8_text_and_truncated_runs_do_not_imply_fp8_inputs(self):
        r = self.scan(b"fp8e4m3__tensorops_impl_matmul2d_op_run_dv_fp8e4m3_dv_fp8e4m3_",
                      b"dv_f16", self.INT8)
        self.assertEqual(r["nax_op_histogram"]["matmul2d_run"], 1)
        self.assertEqual(r["fp8_fp8_modules"], 0)
        self.assertEqual(r["fp8_mixed_modules"], 0)
        self.assertEqual(r["int8_int32_modules"], 1)

    def parse_receipt(self, report):
        with tempfile.TemporaryDirectory() as d:
            receipt = Path(d) / "scan.json"
            receipt.write_text(json.dumps(report))
            return xray.parse(receipt)

    def test_xray_reads_static_counts_not_dispatches(self):
        r = self.scan(b"__tensorops_impl_matmul2d_op_run_dv_fp8e4m3_dv_fp8e4m3_dv_f16")
        rec = self.parse_receipt(r)
        self.assertEqual((rec["tool"], rec["kind"]), ("metal-nax", "air-census"))
        self.assertEqual(rec["attribution"], [])
        counts = {row["label"]: row["value"] for row in rec["compile"]}
        self.assertEqual(counts["matmul2d two FP8 inputs"], 1)
        self.assertEqual(counts["matmul2d one FP8 input"], 0)
        self.assertTrue(all(row["unit"] == "modules" and row["prov"] == "measured" for row in rec["compile"]))

    def test_xray_rejects_impossible_counts(self):
        r = self.scan(self.HALF)
        r.update(fp8_mixed_modules=True, fp8_fp8_modules=2)
        rec = self.parse_receipt(r)
        self.assertFalse(any("FP8" in row["label"] for row in rec["compile"]))
        self.assertIn("unknowns", rec["evidence"])
        r["modules"] = None
        self.assertIsNone(self.parse_receipt(r))

    def test_old_receipt_does_not_invent_fp8_counts(self):
        r = self.scan(self.HALF)
        r.pop("fp8_fp8_modules")
        r.pop("fp8_mixed_modules")
        self.assertNotIn("FP8 input", metal_nax.describe(r))
        self.assertFalse(any("FP8" in row["label"] for row in self.parse_receipt(r)["compile"]))

    def test_small_batches_are_noted(self):
        r = self.scan(self.INT8, self.HALF)
        self.assertEqual([(s["m"], s["n"], s["k"]) for s in r["matmul2d_shapes"]], [(8, 32, 128), (16, 32, 128)])
        self.assertEqual([(n["kind"], n["shapes"]) for n in r["notes"]], [("small-batch-nax", [[8, 32, 128]])])
        self.assertEqual(self.scan(self.HALF)["notes"], [])

    def test_the_batch_can_be_on_n(self):
        r = self.scan(self.HALF.replace(b"ELi16ELi32E", b"ELi64ELi8E"))
        self.assertEqual(r["notes"][0]["shapes"], [[64, 8, 128]])

    def test_a_dynamic_side_is_not_a_small_batch(self):
        self.assertEqual(self.scan(self.HALF.replace(b"ELi16ELi32E", b"ELi0ELi32E"))["notes"], [])


if __name__ == "__main__":
    unittest.main()
