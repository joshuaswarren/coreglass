import json
import unittest

from coreglass.locate_error import SCHEMA, describe, locate


class LocateOk(unittest.TestCase):
    def test_identical_named_layers(self):
        ref = {"layers": [{"name": "blk0", "values": [1.0, 2.0]}, {"name": "blk1", "values": [[3.0]]}]}
        rep = locate(ref, ref)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["schema"], SCHEMA)
        self.assertIsNone(rep["first_index"])

    def test_empty_traces_cannot_pass_a_gate(self):
        for empty in ([], {"layers": []}, [[]]):
            with self.assertRaises(ValueError):
                locate(empty, empty)

    def test_scalar_checkpoint_array(self):
        ref = [0.0, 1.0, 2.0]
        rep = locate(ref, list(ref))
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["reference_checkpoints"], 3)

    def test_layer_list_without_wrapper(self):
        ref = [{"values": [1.0]}, {"name": "tail", "values": 2.0}]
        rep = locate(ref, ref)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["layer"], None)


class LocateMismatch(unittest.TestCase):
    def test_first_witness_in_both_halves_and_at_boundaries(self):
        ref = [0] * 17
        for index in range(len(ref)):
            cand = ref.copy()
            cand[index] = 1
            cand[-1] = 2
            with self.subTest(index=index):
                self.assertEqual(locate(ref, cand)["first_index"], index)

    def test_reordered_layers_cannot_match_by_value(self):
        trace = [{"name": "q", "values": 1}, {"name": "k", "values": 1}]
        rep = locate(trace, trace[::-1])
        self.assertEqual((rep["first_index"], rep["reason"]), (0, "layer_mismatch"))

    def test_equal_non_finite_values_are_not_parity(self):
        for v in (float("nan"), float("inf"), -float("inf")):
            rep = locate([v], [v])
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["reason"], "non_finite")
            self.assertIsNone(rep["candidate_value"])

    def test_large_integer_difference_is_not_lost_in_a_float_cast(self):
        rep = locate([[2**60]], [[2**60 + 1]], atol=0, rtol=0)
        self.assertEqual(rep["abs_diff"], 1)

    def test_first_checkpoint_even_when_later_reconverges(self):
        ref = [[1.0], [9.0], [3.0]]
        cand = [[1.0], [2.0], [3.0]]
        rep = locate(ref, cand)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["first_index"], 1)
        self.assertEqual(rep["layer"], "1")
        self.assertEqual(rep["tensor_index"], [0])
        self.assertEqual(rep["reference_value"], 9.0)
        self.assertEqual(rep["candidate_value"], 2.0)
        self.assertEqual(rep["reason"], "numerical_mismatch")

    def test_first_tensor_index_with_later_reconvergence(self):
        ref = {"layers": [{"name": "x", "values": [0.0, 5.0, 0.0, 0.0]}]}
        cand = {"layers": [{"name": "x", "values": [0.0, 0.0, 0.0, 0.0]}]}
        rep = locate(ref, cand)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["first_index"], 0)
        self.assertEqual(rep["layer"], "x")
        self.assertEqual(rep["tensor_index"], [1])
        self.assertEqual(rep["reference_value"], 5.0)

    def test_nested_tensor_path(self):
        ref = [[[[1.0]]]]
        cand = [[[[2.0]]]]
        rep = locate(ref, cand)
        self.assertEqual(rep["tensor_index"], [0, 0, 0])
        self.assertEqual(rep["first_index"], 0)

    def test_rtol_uses_reference_magnitude(self):
        ref = [1.0]
        cand = [1.0 + 2e-5]
        rep = locate(ref, cand, atol=0.0, rtol=1e-5)
        self.assertFalse(rep["ok"])
        self.assertAlmostEqual(rep["tolerance"], 1e-5)

    def test_within_absolute_tolerance(self):
        ref = [1.0]
        cand = [1.0 + 9e-6]
        rep = locate(ref, cand, atol=1e-5, rtol=0.0)
        self.assertTrue(rep["ok"])

    def test_nan_mismatch(self):
        ref = [float("nan")]
        cand = [0.0]
        rep = locate(ref, cand)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["reason"], "non_finite")
        self.assertIsNone(rep["reference_value"])

    def test_checkpoint_count_mismatch(self):
        ref = [1.0, 2.0]
        cand = [1.0]
        rep = locate(ref, cand)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["first_index"], 1)
        self.assertEqual(rep["reason"], "checkpoint_count_mismatch")
        self.assertEqual(rep["evidence"]["missing_side"], "candidate")

    def test_shape_mismatch_same_index(self):
        ref = {"layers": [{"name": "a", "values": [[1.0, 2.0]]}]}
        cand = {"layers": [{"name": "a", "values": [[1.0]]}]}
        rep = locate(ref, cand)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["reason"], "shape_mismatch")
        self.assertIn("reference_shape", rep["evidence"])


class LocateInvalid(unittest.TestCase):
    def test_bad_tolerance(self):
        with self.assertRaises(ValueError):
            locate([1.0], [1.0], atol=-1.0)
        with self.assertRaises(ValueError):
            locate([1.0], [1.0], rtol=float("inf"))

    def test_null_trace(self):
        with self.assertRaises(ValueError):
            locate(None, [1.0])

    def test_checkpoint_with_string_element(self):
        with self.assertRaises(ValueError):
            locate([1.0, "x"], [1.0, 2.0])


class Restoration(unittest.TestCase):
    def setUp(self):
        self.ref = [{"name": "state.0", "values": [[3, 4]]}, {"name": "key.3", "values": [2]}]
        self.losses = {f"p{i}": 2.0 for i in range(32)}
        self.state = {"name": "state.0", "values": [[0, 0]],
                      "restored_nll": dict(self.losses, p0=6)}
        self.key = {"name": "key.3", "values": [2.25],
                    "restored_nll": dict(self.losses, p1=0, p2=1),
                    "direction": {"head_dim": 4, "query_dot_direction": 3,
                                  "key_error_parallel": [-1, 1]}}
        self.cand = {"quantized_nll": self.losses, "layers": [self.state, self.key]}

    def test_recover_lower_loss_not_largest_error(self):
        report = locate(self.ref, self.cand)
        self.assertEqual(report["first_index"], 0)
        self.assertFalse(report["ok"])
        key, state = report["kv_restoration"]["layers"]
        self.assertEqual(key, {"layer": "key.3", "gain": 3 / 32, "post_residual_nmse": 1 / 64,
                               "directional_logit_variance": 2.25})
        self.assertEqual(state, {"layer": "state.0", "gain": -0.125, "post_residual_nmse": 1})
        self.assertIn("key.3: gain +0.09375", describe(report))
        self.assertIn("32 prompts", describe(report))

    def test_same_gain_order_when_residual_errors_swap(self):
        self.state["values"] = [[3, 4]]
        self.key["values"] = [0]
        rows = locate(self.ref, self.cand)["kv_restoration"]["layers"]
        self.assertEqual([row["layer"] for row in rows], ["key.3", "state.0"])
        self.assertEqual([row["post_residual_nmse"] for row in rows], [1, 0])

    def test_equal_number_of_different_prompts_is_not_paired(self):
        losses = self.state["restored_nll"]
        losses["other"] = losses.pop("p1")
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            locate(self.ref, self.cand)

    def test_reject_corrupt_evidence_even_after_first_mismatch(self):
        for field, bad in (("restored_nll", {}), ("restored_nll", dict(self.losses, p1=-1)),
                           ("values", [float("nan")]), ("values", [2, 3]), ("direction", {}),
                           ("direction", dict(self.key["direction"], query_dot_direction=True))):
            self.cand["layers"][1] = {**self.key, field: bad}
            with self.subTest(field=field), self.assertRaises(ValueError):
                locate(self.ref, self.cand)

    def test_zero_reference_is_not_zero_error(self):
        self.ref[1]["values"] = [0]
        with self.assertRaisesRegex(ValueError, "zero post-residual"):
            locate(self.ref, self.cand)


class LocateJson(unittest.TestCase):
    def test_receipt_is_strict_json(self):
        ref = {"layers": [{"name": "n", "values": [float("inf")]}]}
        cand = {"layers": [{"name": "n", "values": [0.0]}]}
        rep = locate(ref, cand)
        text = json.dumps(rep, allow_nan=False)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["reason"], "non_finite")
        self.assertNotIn("NaN", text)
        loaded = json.loads(text)
        self.assertEqual(loaded["schema"], SCHEMA)


if __name__ == "__main__":
    unittest.main()
