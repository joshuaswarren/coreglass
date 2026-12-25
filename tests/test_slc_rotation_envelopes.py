import unittest

from coreglass.bench_gates import slc_rotation_gate


_ROTATION = {"buffers": 8, "weight_bytes": 12 << 20, "slc_bytes": 32 << 20}
_GOOD = {"weight_buffer_rotation": _ROTATION}
_UNDECLARED = {"decode_tok_s": 120.0}


class SlcRotationEnvelopeTests(unittest.TestCase):
    def test_rejects_competing_collections_of_valid_receipts(self):
        ok, reasons = slc_rotation_gate({"runs": [_GOOD], "benchmarks": [_GOOD]})

        self.assertFalse(ok)
        self.assertRegex("\n".join(reasons), r"runs.*benchmarks")

    def test_rejects_competing_collections_with_missing_evidence(self):
        for runs, benchmarks in (
            ([_GOOD], [_UNDECLARED]), ([_GOOD], []), (None, [_GOOD]), ([_GOOD], None),
        ):
            with self.subTest(runs=runs, benchmarks=benchmarks):
                ok, reasons = slc_rotation_gate({"runs": runs, "benchmarks": benchmarks})
                self.assertFalse(ok)
                self.assertRegex("\n".join(reasons), r"runs.*benchmarks")

    def test_never_falls_back_from_a_malformed_collection(self):
        for key in ("runs", "benchmarks"):
            for malformed in (None, {}, "not an array", 1):
                with self.subTest(key=key, malformed=malformed):
                    ok, reasons = slc_rotation_gate({**_GOOD, key: malformed})
                    self.assertFalse(ok)
                    self.assertRegex("\n".join(reasons), rf"receipt\.{key}.*array")

    def test_requires_each_collection_entry_to_declare_rotation(self):
        for key in ("runs", "benchmarks"):
            with self.subTest(key=key):
                ok, reasons = slc_rotation_gate({**_GOOD, key: [_GOOD, _UNDECLARED]})
                self.assertFalse(ok)
                self.assertRegex("\n".join(reasons), r"receipts\[1\].*no weight_buffer_rotation")

    def test_rejects_empty_collection_even_with_top_level_rotation(self):
        for key in ("runs", "benchmarks"):
            with self.subTest(key=key):
                ok, reasons = slc_rotation_gate({**_GOOD, key: []})
                self.assertFalse(ok)
                self.assertIn("empty document", "\n".join(reasons))

    def test_preserves_unambiguous_receipt_shapes(self):
        for doc in (
            _GOOD, [_GOOD, _GOOD], {"runs": [_GOOD, _GOOD]}, {"benchmarks": [_GOOD]},
            {**_GOOD, "runs": [_GOOD]}, {"weight_buffer_rotation": [_ROTATION, _ROTATION]},
        ):
            with self.subTest(doc=doc):
                self.assertEqual(slc_rotation_gate(doc), (True, []))
