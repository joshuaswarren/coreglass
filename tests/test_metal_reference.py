"""M5/M6 NAX reference Metal kernel profiles (Workbook #271/#274 transfer).

The reference registry declares the three kernels' measured-shape facts so a
metal-xray dispatch-profile receipt can be gated against them; the committed
fixtures are the reference receipts themselves.
"""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import metal_reference, xray

FIXTURES = Path(__file__).parent / "fixtures" / "xray"


def _fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class Registry(unittest.TestCase):
    def test_four_reference_kernels_declared(self):
        names = set(metal_reference.REFERENCE_KERNELS)
        self.assertEqual(names, {
            "nax_grouped_tile_slc_swizzle",
            "nax_nan_preserving_amax",
            "nax_halo_snakebeta",
            "nax_settled_q8_projection",
        })

    def test_swizzle_reference_facts(self):
        ref = metal_reference.REFERENCE_KERNELS["nax_grouped_tile_slc_swizzle"]
        self.assertEqual(ref["rows_per_group"], 4)
        self.assertEqual(ref["swizzle"], "slc")
        self.assertTrue(ref["dispatches"] >= 1)

    def test_amax_reference_keeps_nan_payloads(self):
        ref = metal_reference.REFERENCE_KERNELS["nax_nan_preserving_amax"]
        self.assertEqual(ref["dispatches"], 1)
        self.assertTrue(ref["nan_payload_preserving"])
        self.assertEqual(ref["compare_width"], "uint")

    def test_snakebeta_reference_is_single_dispatch_with_halo(self):
        ref = metal_reference.REFERENCE_KERNELS["nax_halo_snakebeta"]
        self.assertEqual(ref["dispatches"], 1)
        self.assertTrue(ref["threadgroup_halo"])
        self.assertFalse(ref["boundary_dispatches"])

    def test_every_reference_targets_m5_or_m6(self):
        for name, ref in metal_reference.REFERENCE_KERNELS.items():
            self.assertIn(ref["chip"], ("m5", "m6"), name)


class Gate(unittest.TestCase):
    def test_matching_row_is_clean(self):
        ref = metal_reference.REFERENCE_KERNELS["nax_nan_preserving_amax"]
        row = {"name": "nax::amax_nan_preserve<uint>", "reference": "nax_nan_preserving_amax",
               "calls": ref["dispatches"], "static_tg_bytes": ref["static_tg_bytes"],
               "max_threads_per_tg": ref["max_threads_per_tg"], "simd_width": ref["simd_width"]}
        self.assertEqual(metal_reference.metal_reference_gate(row), [])

    def test_dispatch_count_mismatch_flags(self):
        ref = metal_reference.REFERENCE_KERNELS["nax_nan_preserving_amax"]
        row = {"name": "nax::amax_nan_preserve<uint>", "reference": "nax_nan_preserving_amax",
               "calls": ref["dispatches"] + 1, "static_tg_bytes": ref["static_tg_bytes"],
               "max_threads_per_tg": ref["max_threads_per_tg"]}
        flags = metal_reference.metal_reference_gate(row)
        self.assertTrue(any("dispatches" in f for f in flags))

    def test_threadgroup_bytes_mismatch_flags(self):
        ref = metal_reference.REFERENCE_KERNELS["nax_halo_snakebeta"]
        row = {"name": "nax::snake_beta_halo<f32>", "reference": "nax_halo_snakebeta",
               "calls": ref["dispatches"], "static_tg_bytes": ref["static_tg_bytes"] + 1,
               "max_threads_per_tg": ref["max_threads_per_tg"]}
        self.assertTrue(any("threadgroup" in f for f in metal_reference.metal_reference_gate(row)))

    def test_nan_preserving_lost_flags(self):
        ref = metal_reference.REFERENCE_KERNELS["nax_nan_preserving_amax"]
        row = {"name": "nax::amax_nan_preserve<uint>", "reference": "nax_nan_preserving_amax",
               "calls": ref["dispatches"], "static_tg_bytes": ref["static_tg_bytes"],
               "max_threads_per_tg": ref["max_threads_per_tg"], "nan_payload_preserving": False}
        self.assertTrue(any("NaN payload" in f for f in metal_reference.metal_reference_gate(row)))

    def test_settled_q8_matching_row_is_clean(self):
        row = {"name": "Qwen4ExpAccelQ8", "reference": "nax_settled_q8_projection",
               "matrix_units": "metal4", "settled_fraction": 0.97,
               "fallback": "scalar", "bit_exact": True, "error_bound": "2^-12",
               "simd_width": 32}
        self.assertEqual(metal_reference.metal_reference_gate(row), [])

    def test_settled_fraction_outside_certified_band_flags(self):
        row = {"name": "q8", "reference": "nax_settled_q8_projection",
               "matrix_units": "metal4", "settled_fraction": 0.90,
               "fallback": "scalar"}
        flags = metal_reference.metal_reference_gate(row)
        self.assertTrue(any("settled_fraction" in f and "certified" in f for f in flags), flags)

    def test_open_outputs_without_fallback_flags(self):
        row = {"name": "q8", "reference": "nax_settled_q8_projection",
               "matrix_units": "metal4", "settled_fraction": 0.97}
        flags = metal_reference.metal_reference_gate(row)
        self.assertTrue(any("fallback" in f for f in flags), flags)

    def test_bit_exact_without_error_bound_flags(self):
        row = {"name": "q8", "reference": "nax_settled_q8_projection",
               "matrix_units": "metal4", "settled_fraction": 0.97,
               "fallback": "scalar", "bit_exact": True}
        flags = metal_reference.metal_reference_gate(row)
        self.assertTrue(any("error bound" in f for f in flags), flags)

    def test_wrong_matrix_units_flags(self):
        row = {"name": "q8", "reference": "nax_settled_q8_projection",
               "matrix_units": "metal3", "settled_fraction": 0.97, "fallback": "scalar"}
        flags = metal_reference.metal_reference_gate(row)
        self.assertTrue(any("matrix_units" in f for f in flags), flags)

    def test_settled_reference_declares_no_measured_shape(self):
        ref = metal_reference.REFERENCE_KERNELS["nax_settled_q8_projection"]
        self.assertNotIn("dispatches", ref)
        row = {"name": "q8", "reference": "nax_settled_q8_projection",
               "matrix_units": "metal4", "settled_fraction": 0.97,
               "fallback": "scalar", "calls": 64}
        self.assertEqual(metal_reference.metal_reference_gate(row), [])

    def test_unknown_and_unreferenced_rows_are_skipped(self):
        self.assertEqual(metal_reference.metal_reference_gate({"name": "matmul"}), [])
        self.assertEqual(metal_reference.metal_reference_gate({}), [])


class Fixtures(unittest.TestCase):
    """The committed reference receipts parse, gate clean, and flag when mutated."""

    def test_reference_receipts_parse_and_gate_clean(self):
        for name in ("metal-nax-swizzle.json", "metal-nax-amax.json", "metal-nax-snakebeta.json",
                     "metal-nax-settled-q8.json"):
            receipt = _fixture(name)
            path = FIXTURES / name
            rec = xray.parse(path)
            self.assertEqual((rec["tool"], rec["kind"]), ("metal-xray", "dispatch-profile"), name)
            self.assertEqual(rec["flags"], [], name)
            for kernel in receipt["kernels"]:
                self.assertEqual(metal_reference.metal_reference_gate(kernel), [], name)
            chip = receipt["chip"]
            self.assertIn(chip["chip_id"], ("m5", "m6"), name)

    def test_mutated_reference_receipt_flags(self):
        receipt = _fixture("metal-nax-amax.json")
        receipt["kernels"][0]["calls"] += 1
        self.assertTrue(any("dispatches" in f for f in metal_reference.metal_reference_gate(receipt["kernels"][0])))
    def test_parser_gates_a_reference_kernel_row_public_path(self):
        # wBM's repro: the committed fixture with calls bumped must flag through xray.parse,
        # not only through the unit-level gate.
        receipt = _fixture("metal-nax-amax.json")
        receipt["kernels"][0]["calls"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metal-nax-amax-mutated.json"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            rec = xray.parse(path)
        self.assertEqual(rec["tool"], "metal-xray")
        self.assertTrue(any("dispatches" in flag for flag in rec["flags"]), rec["flags"])

    def test_parser_keeps_unreferenced_rows_clean(self):
        rec = xray.parse(FIXTURES / "metal-nax-amax.json")
        self.assertEqual(rec["flags"], [])
    def test_parser_gates_rows_past_the_display_cap(self):
        # wBM: the drifted kernel sat at row 13, past the 12-row display cap, and passed.
        receipt = _fixture("metal-nax-amax.json")
        bad = dict(receipt["kernels"][0])
        bad["calls"] = 2
        receipt["kernels"] = [{"name": f"filler{i}"} for i in range(12)] + [bad]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "row13.json"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            rec = xray.parse(path)
        self.assertTrue(any("dispatches" in flag for flag in rec["flags"]), rec["flags"])


if __name__ == "__main__":
    unittest.main()
