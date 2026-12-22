import struct
import unittest
from pathlib import Path

from coreglass import metal_nax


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

    def test_describe_lists_ops(self):
        payload = b"gemm_splitk_nax..matmul2d_descriptor..air.simdgroup_matrix_8x8_load"
        r = metal_nax.inspect(self._write(_metallib([_wrapped_module(payload)])))
        text = metal_nax.describe(r)
        self.assertIn("descriptor", text)
        self.assertIn("gemm_splitk_nax", text)


if __name__ == "__main__":
    unittest.main()
