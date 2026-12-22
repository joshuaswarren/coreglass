import io
import json
import struct
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import dead_scan


def bf16(value):
    """Round-trip a float through BF16 bits."""
    (b32,) = struct.unpack("<I", struct.pack("<f", value))
    return ((b32 + 0x7FFF + ((b32 >> 16) & 1)) >> 16) & 0xFFFF


def write_safetensors(path, tensors):
    """Minimal .safetensors: {name: (dtype, shape, [values])}."""
    header, data = {}, b""
    pos = 0
    for name, (dtype, shape, values) in tensors.items():
        if dtype == "BF16":
            blob = b"".join(struct.pack("<H", bf16(v)) for v in values)
        elif dtype == "F16":
            blob = b"".join(struct.pack("<e", v) for v in values)
        elif dtype == "F32":
            blob = b"".join(struct.pack("<f", v) for v in values)
        elif dtype == "I8":
            blob = bytes(values)
        else:
            raise ValueError(dtype)
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [pos, pos + len(blob)]}
        data += blob
        pos += len(blob)
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def bf16_negzero_row(cols):
    return [-0.0] * cols


class Scan(unittest.TestCase):
    def test_clean_model_is_ok(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "w": ("BF16", [2, 4], [0.5, -1.0, 2.0, 0.25,
                                       1.5, 0.5, -0.5, 3.0])})
            report = dead_scan.inspect(p)
        self.assertTrue(report["ok"])
        self.assertEqual(report["totals"]["dead_rows"], 0)
        self.assertEqual(report["totals"]["dead_pct"], 0.0)

    def test_dead_poszero_row_flagged(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "w": ("BF16", [3, 2], [1.0, 2.0, 0.0, 0.0, 3.0, 4.0])})
            report = dead_scan.inspect(p)
        self.assertFalse(report["ok"])
        t = report["tensors"][0]
        self.assertEqual(t["dead_rows"], 1)
        self.assertEqual(t["dead_pos_rows"], 1)
        self.assertEqual(t["dead_neg_rows"], 0)
        self.assertAlmostEqual(t["dead_pct"], 100.0 / 3)

    def test_negzero_trap_counted_separately(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "w": ("BF16", [2, 2], [-0.0, -0.0, 0.0, -0.0])})
            report = dead_scan.inspect(p)
        t = report["tensors"][0]
        self.assertEqual(t["dead_rows"], 2)
        self.assertEqual(t["dead_neg_rows"], 2)   # both carry a -0.0 bit
        self.assertEqual(t["dead_pos_rows"], 0)

    def test_f16_and_f32_dead_rows(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "a": ("F16", [1, 3], [0.0, 0.0, 0.0]),
                "b": ("F32", [2, 2], [1.0, 1.0, 0.0, -0.0])})
            report = dead_scan.inspect(p)
        by_name = {t["name"]: t for t in report["tensors"]}
        self.assertEqual(by_name["a"]["dead_rows"], 1)
        self.assertEqual(by_name["b"]["dead_neg_rows"], 1)

    def test_near_zero_plateau_not_dead(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "w": ("BF16", [2, 4], [1e-5, -1e-5, 1e-5, 1e-5,
                                       1.0, 1.0, 1.0, 1.0])})
            report = dead_scan.inspect(p)
        t = report["tensors"][0]
        self.assertEqual(t["dead_rows"], 0)
        self.assertEqual(t["near_zero_rows"], 1)
        self.assertTrue(report["ok"])   # near-zero alone never fails

    def test_near_fail_pct(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "w": ("BF16", [2, 4], [1e-5] * 4 + [1.0] * 4)})
            report = dead_scan.inspect(p, near_fail_pct=40.0)
        self.assertFalse(report["ok"])
        self.assertEqual(report["findings"][0]["rule"],
                         dead_scan.RULE_NEAR_ZERO)

    def test_near_fail_pct_zero_needs_a_near_zero_row(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "clean": ("BF16", [1, 2], [1.0, 2.0]),
                "faded": ("BF16", [1, 2], [1e-5, 1e-5])})
            report = dead_scan.inspect(p, near_fail_pct=0.0)
        self.assertEqual([f["tensor"] for f in report["findings"]],
                         ["m.safetensors:faded"])

    def test_empty_tensor_is_skipped_not_scored(self):
        for shape in ([0, 4], [4, 0]):
            with self.subTest(shape=shape), TemporaryDirectory() as tmp:
                p = Path(tmp) / "m.safetensors"
                write_safetensors(p, {
                    "none": ("F32", shape, []),
                    "w": ("F32", [1, 2], [1.0, 2.0])})
                report = dead_scan.inspect(p)
                self.assertTrue(report["ok"])
                self.assertEqual(report["totals"]["rows"], 1)
                self.assertEqual([(t["name"], t["reason"])
                                  for t in report["skipped"]],
                                 [("none", "empty")])

    def test_fail_pct_threshold(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "w": ("BF16", [10, 1], [0.0] + [1.0] * 9)})
            ok = dead_scan.inspect(p, fail_pct=15.0)
            bad = dead_scan.inspect(p, fail_pct=10.0)
        self.assertTrue(ok["ok"])
        self.assertFalse(bad["ok"])

    def test_quant_dtype_not_measurable(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "w": ("BF16", [1, 2], [1.0, 2.0]),
                "packed": ("I8", [1, 4], [0, 0, 0, 0])})
            report = dead_scan.inspect(p)
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["not_measurable"]), 1)
        self.assertEqual(report["not_measurable"][0]["name"], "packed")

    def test_non_2d_skipped(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "bias": ("BF16", [4], [0.0, 0.0, 0.0, 0.0]),
                "w": ("BF16", [1, 2], [1.0, 1.0])})
            report = dead_scan.inspect(p)
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["skipped"]), 1)

    def test_row_weighted_totals(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {
                "big": ("BF16", [4, 1], [0.0, 1.0, 1.0, 1.0]),   # 25% dead
                "small": ("BF16", [1, 1], [1.0])})              # 0% dead
            report = dead_scan.inspect(p)
        # row-weighted: 1/5 = 20%, not mean(25, 0) = 12.5%
        self.assertAlmostEqual(report["totals"]["dead_pct"], 20.0)

    def test_directory_scans_all_shards(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_safetensors(d / "a.safetensors",
                              {"w": ("BF16", [1, 2], [0.0, 0.0])})
            write_safetensors(d / "b.safetensors",
                              {"v": ("BF16", [1, 2], [1.0, 2.0])})
            report = dead_scan.inspect(d)
        self.assertFalse(report["ok"])
        self.assertEqual(report["totals"]["rows"], 2)
        self.assertEqual(report["totals"]["dead_rows"], 1)

    def test_truncated_data_rejected(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {"w": ("BF16", [2, 2], [1.0] * 4)})
            raw = bytearray(p.read_bytes())
            p.write_bytes(bytes(raw[:-2]))   # drop the last row's bytes
            with self.assertRaises(dead_scan.ScanError):
                dead_scan.inspect(p)


class Cli(unittest.TestCase):
    def _run(self, args):
        out = io.StringIO()
        with redirect_stdout(out):
            try:
                cli.main(args)
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 0
            else:
                code = 0
        return code, out.getvalue()

    def test_clean_exit_0(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {"w": ("BF16", [1, 2], [1.0, 2.0])})
            code, out = self._run(["dead-scan", str(p)])
        self.assertEqual(code, 0)
        self.assertIn("total:", out)

    def test_bad_input_exits_2_never_1(self):
        # 1 means dead rows were found; a gate must not read a bad file as that
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {"w": ("BF16", [1, 2], [1.0, 2.0])})
            cut = Path(tmp) / "cut.safetensors"
            cut.write_bytes(p.read_bytes()[:-1])
            short = Path(tmp) / "short.safetensors"
            short.write_bytes(b"\x01")
            for args in ([str(cut)], [str(short)],
                         [str(Path(tmp) / "missing.safetensors")],
                         [str(p), "--fail-pct", "-1"]):
                with self.subTest(args=args), \
                        redirect_stderr(io.StringIO()) as err:
                    code, _ = self._run(["dead-scan", *args])
                self.assertEqual(code, 2)
                self.assertIn("dead-scan: error:", err.getvalue())

    def test_dead_exit_1(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {"w": ("BF16", [1, 2], [-0.0, -0.0])})
            code, out = self._run(["dead-scan", str(p)])
        self.assertEqual(code, 1)
        self.assertIn(dead_scan.RULE_DEAD_ROWS, out)


if __name__ == "__main__":
    unittest.main()
