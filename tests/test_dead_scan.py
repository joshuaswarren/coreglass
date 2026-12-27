import io
import json
import random
import struct
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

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


def encode(values, dtype):
    """Tensor bytes for a flat value list; BF16 keeps the top half of the float32."""
    if dtype == "F32":
        return struct.pack(f"<{len(values)}f", *values)
    if dtype == "F16":
        return struct.pack(f"<{len(values)}e", *values)
    words = struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    return struct.pack(f"<{len(values)}H", *(w >> 16 for w in words))


def row_kinds(cols, near_rms, rng):
    """Rows that sit on every branch of the scan, for one width."""
    nan, inf = float("nan"), float("inf")
    weights = [rng.gauss(0.0, 0.02) for _ in range(cols)]
    tiny = [rng.uniform(-1e-5, 1e-5) for _ in range(cols)]
    edge = near_rms or 1e-4  # every element at the threshold: RMS lands on either side of it
    return [
        [0.0] * cols,                                   # dead, +0.0
        [-0.0] * cols,                                  # dead, -0.0
        [0.0] * (cols - 1) + [-0.0],                    # dead, -0.0 only at the end
        [0.0] * (cols - 1) + [0.5],                     # zeros, then live at the end
        [0.0] * (cols - 1) + [1e-6],                    # zeros, then a value too small to matter
        [-0.0] + [0.0] * (cols - 2) + [3.0],            # -0.0 first, live at the end
        weights,                                        # ordinary: live inside the probe
        tiny,                                           # near-zero to the end
        tiny[:-1] + [2.0],                              # undecided until the last element
        [edge] * cols,
        [edge * 0.999] * cols,
        [edge * 1.001] * cols,
        [nan] + weights[1:],                            # NaN before anything settles
        weights[:-1] + [nan],                           # NaN after the row is live
        tiny[:-1] + [nan],                              # NaN at the end of an undecided row
        [0.0] * (cols - 1) + [nan],
        [inf] + tiny[1:],
        tiny[:-1] + [-inf],
        [1e-30] * cols,                                 # nonzero bits, squares near nothing
    ]


class PrefixScan(unittest.TestCase):
    """_scan_prefix must return exactly what a full decode of every element returns."""

    def both(self, blob, dtype, rows, cols, near_rms):
        full = dead_scan._scan_full(io.BytesIO(blob), 0, len(blob), dtype, rows, cols, near_rms)
        prefix = dead_scan._scan_prefix(io.BytesIO(blob), 0, len(blob), dtype, rows, cols, near_rms)
        return full, prefix

    def test_matches_full_decode_on_every_branch(self):
        rng = random.Random(389)
        checked = 0
        for chunk, probe, step in ((8 << 20, 16, 4096), (64, 2, 3), (8, 1, 1), (4096, 16, 5)):
            with mock.patch.object(dead_scan, "CHUNK_BYTES", chunk), \
                    mock.patch.object(dead_scan, "_PROBE_ELEMS", probe), \
                    mock.patch.object(dead_scan, "_STEP_ELEMS", step):
                for cols in (8, 9, 17, 100):
                    for near_rms in (0.0, 1e-4, 0.5):
                        kinds = row_kinds(cols, near_rms, rng)
                        rng.shuffle(kinds)
                        flat = [v for row in kinds for v in row]
                        for dtype in ("BF16", "F16", "F32"):
                            blob = encode(flat, dtype)
                            full, prefix = self.both(blob, dtype, len(kinds), cols, near_rms)
                            with self.subTest(chunk=chunk, probe=probe, step=step, cols=cols,
                                              near_rms=near_rms, dtype=dtype):
                                self.assertEqual(prefix, full)
                                self.assertGreaterEqual(full["dead_rows"], 3)
                            checked += 1
        self.assertEqual(checked, 4 * 4 * 3 * 3)

    def test_zero_threshold_still_counts_dead_rows(self):
        # With near_rms 0 every prefix "reaches the threshold"; a row is live
        # only once it has also shown a nonzero element.
        for dtype in ("BF16", "F16", "F32"):
            blob = encode([0.0] * 64 + [-0.0] * 64 + [0.0] * 63 + [1.0], dtype)
            full, prefix = self.both(blob, dtype, 3, 64, 0.0)
            self.assertEqual(prefix, full)
            self.assertEqual((prefix["dead_rows"], prefix["dead_pos_rows"], prefix["dead_neg_rows"],
                              prefix["near_zero_rows"]), (2, 1, 1, 0))

    def test_late_value_decides_a_zero_prefixed_row(self):
        cols = dead_scan._STEP_ELEMS * 2 + 5  # the nonzero element sits past two skipped zero windows
        for last, near in ((0.75, 0), (1e-6, 1)):
            blob = encode([0.0] * (cols - 1) + [last], "F32")
            full, prefix = self.both(blob, "F32", 1, cols, 1e-4)
            self.assertEqual(prefix, full)
            self.assertEqual((prefix["dead_rows"], prefix["near_zero_rows"]), (0, near))

    def test_row_split_across_chunks(self):
        rng = random.Random(7)
        cols = 37
        flat = [v for row in row_kinds(cols, 1e-4, rng) for v in row]
        rows = len(flat) // cols
        for chunk in (4, 12, 148, 152):  # 148 is one F32 row exactly; the others cut rows open
            with mock.patch.object(dead_scan, "CHUNK_BYTES", chunk):
                full, prefix = self.both(encode(flat, "F32"), "F32", rows, cols, 1e-4)
            self.assertEqual(prefix, full, chunk)

    def test_short_data_is_still_rejected(self):
        blob = encode([0.5] * 64, "F32")
        for scan in (dead_scan._scan_full, dead_scan._scan_prefix):
            with self.assertRaisesRegex(dead_scan.ScanError, "short read"):
                scan(io.BytesIO(blob[:-4]), 0, len(blob), "F32", 4, 16, 1e-4)

    def test_narrow_tensors_keep_the_full_decode(self):
        seen = []
        with mock.patch.object(dead_scan, "_scan_full", lambda *a: seen.append("full")), \
                mock.patch.object(dead_scan, "_scan_prefix", lambda *a: seen.append("prefix")):
            for cols in (1, dead_scan._PREFIX_MIN_COLS - 1, dead_scan._PREFIX_MIN_COLS, 4096):
                dead_scan._scan_tensor(None, 0, 0, "F32", 1, cols, 1e-4)
        self.assertEqual(seen, ["full", "full", "prefix", "prefix"])

    def test_report_is_unchanged_end_to_end(self):
        rng = random.Random(11)
        cols = 48
        kinds = row_kinds(cols, 1e-4, rng)
        flat = [v for row in kinds for v in row]
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            write_safetensors(p, {"w": ("F32", [len(kinds), cols], flat)})
            report = dead_scan.inspect(p)
            with mock.patch.object(dead_scan, "_PREFIX_MIN_COLS", cols + 1):
                reference = dead_scan.inspect(p)
        self.assertEqual(report, reference)
        self.assertEqual(report["totals"]["dead_rows"], 3)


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


def decode_bf16_reference(buf, dtype="BF16"):
    """The BF16 arm _decode shipped before the array shift: one struct.pack
    per element. Kept here as the equivalence reference."""
    import struct
    words = struct.unpack(f"<{len(buf) // 2}H", buf)
    return struct.unpack(f"<{len(words)}f",
                         b"".join(struct.pack("<I", w << 16)
                                 for w in words))


class TestDecodeEquivalence(unittest.TestCase):
    """The array-shift BF16 decode must produce the same bytes, element for
    element, as the struct.pack loop it replaced, and the scan counts must
    not move when the two arms are swapped in."""

    @staticmethod
    def _bits(buf):
        """The decoded floats as bytes, so NaN payloads compare equal too."""
        return struct.pack(f"<{len(buf) // 2}f", *dead_scan._decode(buf, "BF16"))

    @staticmethod
    def _bits_reference(buf):
        return struct.pack(f"<{len(buf) // 2}f", *decode_bf16_reference(buf))

    def test_decode_bit_exact_on_random_inputs(self):
        rng = random.Random(20261226)
        self.assertEqual(self._bits(b""), b"")
        # every 16-bit pattern, in a shuffle: covers +-0.0, subnormals,
        # infinities and every NaN payload
        all_words = list(range(1 << 16))
        rng.shuffle(all_words)
        buf = struct.pack(f"<{len(all_words)}H", *all_words)
        self.assertEqual(self._bits(buf), self._bits_reference(buf))
        for _ in range(32):
            n = rng.randrange(0, 4097) * 2   # even byte counts only
            blob = bytes(rng.randrange(256) for _ in range(n))
            with self.subTest(n=n):
                self.assertEqual(self._bits(blob), self._bits_reference(blob))

    def test_scan_counts_unchanged_under_decode_swap(self):
        rng = random.Random(77)
        for cols, rows in ((16, 7), (40, 5), (3, 9)):
            flat = []
            for _ in range(rows):
                for _ in range(cols):
                    pick = rng.random()
                    if pick < 0.3:
                        flat.append(0.0 if rng.random() < 0.5 else -0.0)
                    elif pick < 0.4:
                        flat.append(rng.uniform(-1e-5, 1e-5))
                    else:
                        flat.append(rng.gauss(0.0, 0.02))
            blob = encode(flat, "BF16")
            near_rms = 1e-4
            with mock.patch.object(dead_scan, "CHUNK_BYTES", 256), \
                    mock.patch.object(dead_scan, "_PROBE_ELEMS", 4), \
                    mock.patch.object(dead_scan, "_STEP_ELEMS", 3):
                new_full = dead_scan._scan_full(io.BytesIO(blob), 0, len(blob), "BF16", rows, cols, near_rms)
                new_prefix = dead_scan._scan_prefix(io.BytesIO(blob), 0, len(blob), "BF16", rows, cols, near_rms)
                with mock.patch.object(dead_scan, "_decode", decode_bf16_reference):
                    old_full = dead_scan._scan_full(io.BytesIO(blob), 0, len(blob), "BF16", rows, cols, near_rms)
                    old_prefix = dead_scan._scan_prefix(io.BytesIO(blob), 0, len(blob), "BF16", rows, cols, near_rms)
            self.assertEqual(new_full, old_full)
            self.assertEqual(new_prefix, old_prefix)
            self.assertEqual(new_full["rows_done"], rows)


if __name__ == "__main__":
    unittest.main()
