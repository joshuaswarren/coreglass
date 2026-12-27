import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from coreglass import gate, xray


def tensor(dtype, shape, data):
    return {"dtype": dtype, "shape": shape, "data": data}


def f32(values):
    return [struct.unpack(">f", struct.pack(">f", v))[0] for v in values]


def nextafter32(x, direction=1):
    """One f32 ULP step via bit pattern."""
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    if x >= 0:
        bits += direction
    else:
        bits -= direction
    return struct.unpack(">f", struct.pack(">I", bits & 0xFFFFFFFF))[0]


PTXAS_CLEAN = """
ptxas info    : Compiling entry function '_Z3foov' for 'sm_90'
ptxas info    : Function properties for _Z3foov
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 1 barriers
ptxas info    : Compile time = 12.345 ms
"""

PTXAS_SPILL = """
ptxas info    : Compiling entry function '_Z3barv' for 'sm_90'
ptxas info    : Function properties for _Z3barv
    0 bytes stack frame, 128 bytes spill stores, 256 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 1024 bytes smem
"""

CUOBJDUMP_CLEAN = """
		Function _Z3foov:
		REG:40 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:364 TEXTURE:0 SURFACE:0 SAMPLER:0
"""

CUOBJDUMP_SPILL = """
		Function _Z3barv:
		REG:255 STACK:8 SHARED:2048 LOCAL:16 CONSTANT[0]:364 TEXTURE:0 SURFACE:0 SAMPLER:0
"""

SASS_LOCAL = """
		Function : _Z3bazv
	/*0000*/ IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
	/*0010*/ LDL R2, [R3] ;
	/*0020*/ STL [R4], R5 ;
"""

METAL_ANALYZE = {
    "chip": {"chip_id": "apple10"},
    "cost_estimate": {"function_name": "gemm_kernel",
                      "primary_bottleneck": "compute"},
    "air_profile": {"function_name": "gemm_kernel",
                    "est_live_regs_32b": 96,
                    "static_tg_bytes": 8192,
                    "disjoint_tg_peak_bytes": 8192,
                    "private_alloca_bytes": 0},
}

METAL_SPILL = {
    "cost_estimate": {"function_name": "spill_kernel"},
    "air_profile": {"function_name": "spill_kernel",
                    "static_tg_bytes": 4096,
                    "private_alloca_bytes": 512},
}


def base_case(**over):
    case = {
        "schema": gate.CASE_SCHEMA,
        "name": "unit",
        "static": {"resources": PTXAS_CLEAN},
        "accuracy": {"candidate": tensor("f32", [4], [1.0, 2.0, 3.0, 4.0]),
                     "reference": tensor("f32", [4], [1.0, 2.0, 3.0, 4.0])},
        "determinism": [tensor("f32", [4], [1.0, 2.0, 3.0, 4.0]) for _ in range(5)],
        "kl": {"candidate": tensor("f32", [8], [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0]),
               "reference": tensor("f32", [8], [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0])},
        "batch": {"single": tensor("f32", [4], [1.0, 2.0, 3.0, 4.0]),
                  "batched": tensor("f32", [16, 4],
                                    [1.0, 2.0, 3.0, 4.0] * 16)},
    }
    case.update(over)
    return case


class TensorTests(unittest.TestCase):
    def test_rejects_bad_dtype_shape_count(self):
        with self.assertRaises(ValueError):
            gate._tensor({"dtype": "f64", "shape": [2], "data": [1, 2]}, "t")
        with self.assertRaises(ValueError):
            gate._tensor({"dtype": "f32", "shape": [3], "data": [1, 2]}, "t")
        with self.assertRaises(ValueError):
            gate._tensor({"dtype": "f32", "shape": [2], "data": [1, "x"]}, "t")

    def test_bits_roundtrip(self):
        v = 1.5
        self.assertEqual(gate._bits(v, "f32"),
                         struct.unpack(">I", struct.pack(">f", v))[0])
        self.assertEqual(gate._bits(1.5, "f16"),
                         struct.unpack(">H", struct.pack(">e", 1.5))[0])
        # bf16 keeps the high half of the f32 pattern
        self.assertEqual(gate._bits(1.5, "bf16"), 0x3FC0)


class UlpTests(unittest.TestCase):
    def test_identical_is_zero(self):
        self.assertEqual(gate._ulp(1.0, 1.0, "f32"), 0)

    def test_one_ulp_step(self):
        up = nextafter32(1.0, 1)
        self.assertEqual(gate._ulp(1.0, up, "f32"), 1)
        self.assertEqual(gate._ulp(up, 1.0, "f32"), 1)

    def test_sign_adjacent_and_crossing(self):
        # -0.0 and +0.0 are adjacent IEEE values: exactly 1 ULP apart
        self.assertEqual(gate._ulp(-0.0, 0.0, "f32"), 1)
        self.assertGreater(gate._ulp(-1.0, 1.0, "f32"), 1000)

    def test_nan_and_inf_categories(self):
        self.assertEqual(gate._ulp(math.nan, math.nan, "f32"), 0)
        self.assertEqual(gate._ulp(math.nan, 1.0, "f32"), math.inf)
        self.assertEqual(gate._ulp(math.inf, math.inf, "f32"), 0)
        self.assertEqual(gate._ulp(math.inf, 1.7976931348623157e308, "f32"), math.inf)

    def test_f16_ulp(self):
        # adjacent f16 values around 1.0
        a = struct.unpack(">e", struct.pack(">e", 1.0))[0]
        bits = struct.unpack(">H", struct.pack(">e", 1.0))[0]
        b = struct.unpack(">e", struct.pack(">H", bits + 1))[0]
        self.assertEqual(gate._ulp(a, b, "f16"), 1)


class StaticTests(unittest.TestCase):
    def test_ptxas_clean_passes(self):
        c = gate.static_check(base_case(), Path("."))
        self.assertTrue(c["ok"], c)
        self.assertEqual(c["kernels"], 1)

    def test_ptxas_spill_fails(self):
        case = base_case(static={"resources": PTXAS_SPILL})
        c = gate.static_check(case, Path("."))
        self.assertFalse(c["ok"])
        self.assertTrue(any("spill" in v for v in c["violations"]))

    def test_cuobjdump_local_zero_passes(self):
        case = base_case(static={"resources": CUOBJDUMP_CLEAN})
        c = gate.static_check(case, Path("."))
        self.assertTrue(c["ok"], c)

    def test_cuobjdump_local_nonzero_fails(self):
        case = base_case(static={"resources": CUOBJDUMP_SPILL})
        c = gate.static_check(case, Path("."))
        self.assertFalse(c["ok"])
        self.assertTrue(any("LOCAL=16" in v for v in c["violations"]))

    def test_sass_local_ops_fail(self):
        case = base_case(static={"resources": SASS_LOCAL})
        c = gate.static_check(case, Path("."))
        self.assertFalse(c["ok"])
        self.assertTrue(any("LDL/STL" in v for v in c["violations"]))

    def test_smem_ceiling(self):
        # 1024 B smem inside the 48 KiB default passes; a tiny budget fails
        case = base_case(static={"resources": PTXAS_SPILL.replace("255 registers", "40 registers")
                                 .replace("128 bytes spill stores, 256 bytes spill loads",
                                          "0 bytes spill stores, 0 bytes spill loads")})
        self.assertTrue(gate.static_check(case, Path("."))["ok"])
        case["smem_budget"] = 512
        c = gate.static_check(case, Path("."))
        self.assertFalse(c["ok"])
        self.assertTrue(any("smem" in v for v in c["violations"]))

    def test_metal_analyze_receipt(self):
        case = base_case(static={"receipt": METAL_ANALYZE})
        self.assertTrue(gate.static_check(case, Path("."))["ok"])
        case = base_case(static={"receipt": METAL_SPILL})
        c = gate.static_check(case, Path("."))
        self.assertFalse(c["ok"])
        self.assertTrue(any("alloca" in v for v in c["violations"]))

    def test_metal_dispatch_profile_fails_unmeasured_spill(self):
        # dispatch-profile receipts carry threadgroup bytes but no spill counter:
        # the LOCAL:0 half of the static check is unmeasured, so the gate fails
        # closed even under the SMEM ceiling (w71 finding on 2ab6224).
        d = {"schema_version": "metal_xray.dispatch_profile.v1",
             "kernels": [{"name": "k", "static_tg_bytes": 8192}]}
        c = gate.static_check(base_case(static={"receipt": d}), Path("."))
        self.assertFalse(c["ok"])
        self.assertTrue(any("spill unmeasured" in v for v in c["violations"]))

    def test_metal_analyze_without_alloca_fails_unmeasured_spill(self):
        d = {"cost_estimate": {"function_name": "k"},
             "air_profile": {"static_tg_bytes": 2048}}
        c = gate.static_check(base_case(static={"receipt": d}), Path("."))
        self.assertFalse(c["ok"])
        self.assertTrue(any("spill unmeasured" in v for v in c["violations"]))

    def test_cuobjdump_reg_only_row_fails_unmeasured(self):
        # a resource row with only REG verifies neither LOCAL nor SHARED
        text = "\t\tFunction _Z3regv:\n\t\tREG:32 STACK:0 CONSTANT[0]:364\n"
        c = gate.static_check(base_case(static={"resources": text}), Path("."))
        self.assertFalse(c["ok"])
        self.assertTrue(any("spill unmeasured" in v for v in c["violations"]))
        self.assertTrue(any("smem unmeasured" in v for v in c["violations"]))

    def test_ptxas_without_spill_lines_is_measured_zero(self):
        # a full ptxas -v block always carries the spill triple; registers +
        # compile_ms mark it sourced, so absent spill lines read as measured 0
        text = ("ptxas info    : Compiling entry function '_Z3foov' for 'sm_90'\n"
                "ptxas info    : Used 40 registers, used 1 barriers\n"
                "ptxas info    : Compile time = 1.0 ms\n")
        c = gate.static_check(base_case(static={"resources": text}), Path("."))
        self.assertTrue(c["ok"], c)

    def test_resources_file_relative_to_case(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "res.txt").write_text(PTXAS_CLEAN)
            case = base_case(static={"resources_file": "res.txt"})
            self.assertTrue(gate.static_check(case, p)["ok"])

    def test_missing_or_garbage_fails_closed(self):
        self.assertFalse(gate.static_check({}, Path("."))["ok"])
        self.assertFalse(gate.static_check({"static": {"resources": "hello"}},
                                           Path("."))["ok"])
        self.assertFalse(gate.static_check({"static": {"resources": "{bad json"}},
                                           Path("."))["ok"])


class NumericalTests(unittest.TestCase):
    def test_accuracy_pass_and_fail(self):
        self.assertTrue(gate.accuracy_check(base_case())["ok"])
        up = nextafter32(1.0, 1)
        case = base_case(accuracy={"candidate": tensor("f32", [4], [up, 2.0, 3.0, 4.0]),
                                   "reference": tensor("f32", [4], [1.0, 2.0, 3.0, 4.0])})
        self.assertTrue(gate.accuracy_check(case)["ok"])  # 1 ULP inside bound
        case["accuracy"]["candidate"]["data"][0] = nextafter32(up, 1)
        c = gate.accuracy_check(case)
        self.assertFalse(c["ok"])
        self.assertEqual(c["max_ulp"], 2)

    def test_accuracy_dtype_and_shape_mismatch(self):
        case = base_case(accuracy={"candidate": tensor("f16", [4], [1, 2, 3, 4]),
                                   "reference": tensor("f32", [4], [1, 2, 3, 4])})
        self.assertFalse(gate.accuracy_check(case)["ok"])

    def test_nan_matches_nan_in_accuracy(self):
        case = base_case(accuracy={"candidate": tensor("f32", [2], [math.nan, 1.0]),
                                   "reference": tensor("f32", [2], [math.nan, 1.0])})
        self.assertTrue(gate.accuracy_check(case)["ok"])

    def test_determinism_pass_and_fail(self):
        runs = [tensor("f32", [4], [1.0, 2.0, 3.0, 4.0]) for _ in range(5)]
        self.assertTrue(gate.determinism_check(base_case(determinism=runs))["ok"])
        runs[3] = tensor("f32", [4], [1.0, 2.0, 3.0, 4.5])
        c = gate.determinism_check(base_case(determinism=runs))
        self.assertFalse(c["ok"])
        self.assertEqual(c["mismatched_runs"], [3])

    def test_determinism_nan_payload_insensitive_but_value_sensitive(self):
        runs = [tensor("f32", [2], [math.nan, 1.0]) for _ in range(2)]
        self.assertTrue(gate.determinism_check(base_case(determinism=runs))["ok"])
        runs[1] = tensor("f32", [2], [math.nan, 2.0])
        self.assertFalse(gate.determinism_check(base_case(determinism=runs))["ok"])

    def test_determinism_requires_two_runs(self):
        self.assertFalse(gate.determinism_check(
            base_case(determinism=[tensor("f32", [2], [1.0, 2.0])]))["ok"])

    def test_kl_identical_is_zero(self):
        c = gate.kl_check(base_case())
        self.assertTrue(c["ok"], c)
        self.assertEqual(c["max_kl"], 0.0)

    def test_kl_detects_shift(self):
        # perturbing one logit changes the top-k distribution (a uniform
        # shift of every logit would leave softmax invariant and is not a bug)
        cand = tensor("f32", [8], [3.5, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0])
        case = base_case(kl={"candidate": cand,
                             "reference": tensor("f32", [8],
                                                 [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0])})
        c = gate.kl_check(case)
        self.assertFalse(c["ok"])
        self.assertGreater(c["max_kl"], 0.0)

    @staticmethod
    def kl_of(cand, ref, **spec):
        shape = [len(ref), len(ref[0])] if isinstance(ref[0], list) else [len(ref)]
        flat = [[v for row in rows for v in row] if len(shape) == 2 else rows for rows in (cand, ref)]
        return gate.kl_check(base_case(kl={"candidate": tensor("f32", shape, flat[0]),
                                           "reference": tensor("f32", shape, flat[1]), **spec}))

    def test_kl_equivalent_distributions_ignore_large_logit_offsets(self):
        for k in (1, 2):
            for offset in (-float(2**54), float(2**54)):
                with self.subTest(top_k=k, offset=offset):
                    c = self.kl_of([offset, offset], [0.0, 0.0], top_k=k)
                    self.assertTrue(c["ok"], c)
                    self.assertEqual(c["max_kl"], 0.0)

    def test_kl_large_reference_offset_does_not_hide_drift(self):
        # k=1 uses the top-vs-tail mass term; k=2 uses the top-k conditional term.
        p = 1 / (1 + math.exp(-1))
        expected = p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p))
        for k in (1, 2):
            with self.subTest(top_k=k):
                c = self.kl_of([1.0, 0.0], [float(2**54)] * 2, top_k=k)
                self.assertFalse(c["ok"], c)
                self.assertAlmostEqual(c["max_kl"], expected, places=12)

    def test_kl_top_k_limits_support(self):
        # how the probability outside the top-k is spread over its tokens must not count
        ref = [5.0, 4.5, 4.0, 3.9, 1.0]
        cand = [5.0, 4.5, 4.0, 1.0, 3.9]
        c = self.kl_of(cand, ref, top_k=3)
        self.assertTrue(c["ok"], c)
        self.assertAlmostEqual(c["max_kl"], 0.0, places=12)
        self.assertFalse(self.kl_of(cand, ref, top_k=5)["ok"])

    def test_kl_counts_probability_that_moves_to_a_token_outside_the_top_k(self):
        # the default top 20 of 40 tokens agree exactly; the candidate would still emit token 30
        ref = [10.0 - 0.3 * i for i in range(20)] + [0.0] * 20
        cand = list(ref)
        cand[30] = 30.0
        c = self.kl_of(cand, ref)
        self.assertFalse(c["ok"], c)
        self.assertGreater(c["max_kl"], 1.0)

    def test_kl_counts_probability_that_leaves_the_tokens_outside_the_top_k(self):
        # the reference gives e/(e + e^2), 27 %, to the last three tokens and the candidate nothing
        c = self.kl_of([2.0, 2.0, 2.0, -50.0, -50.0, -50.0], [2.0, 2.0, 2.0, 1.0, 1.0, 1.0], top_k=3)
        self.assertFalse(c["ok"], c)
        self.assertAlmostEqual(c["max_kl"], math.log(1 + math.exp(-1)), places=12)

    def test_kl_refuses_nan_in_any_row_and_any_column(self):
        not_refused = []
        for row in range(3):
            for col in range(4):
                clean = [[3.0, 2.0, 1.0, 0.0] for _ in range(3)]
                bad = [list(r) for r in clean]
                bad[row][col] = math.nan
                for side, cand, ref in (("candidate", bad, clean), ("reference", clean, bad)):
                    c = self.kl_of(cand, ref, top_k=2)
                    if c["ok"] or c["max_kl"] != "nan":
                        not_refused.append((side, row, col))
        self.assertEqual(not_refused, [])

    def test_kl_of_a_token_masked_on_both_sides_is_zero(self):
        row = [3.0, 2.0, 1.0, -math.inf, -math.inf]
        checks = [self.kl_of(row, list(row), top_k=k) for k in (2, 3, 4, 20)]
        self.assertEqual([(c["ok"], c["max_kl"]) for c in checks], [(True, 0.0)] * 4)

    def test_kl_multi_row(self):
        spec = {"candidate": tensor("f32", [2, 8],
                                    [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0] * 2),
                "reference": tensor("f32", [2, 8],
                                    [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0] * 2)}
        c = gate.kl_check(base_case(kl=spec))
        self.assertTrue(c["ok"])
        self.assertEqual(c["rows"], 2)

    def test_batch_row_compare(self):
        # single equals row 0 of the batch; move it to row 5 and re-check
        batched_data = [[1.0, 2.0, 3.0, 4.0] for _ in range(16)]
        batched_data[5] = [9.0, 9.0, 9.0, 9.0]
        spec = {"single": tensor("f32", [4], [1.0, 2.0, 3.0, 4.0]),
                "batched": tensor("f32", [16, 4], [v for row in batched_data for v in row]),
                "row": 5}
        c = gate.batch_check(base_case(batch=spec))
        self.assertFalse(c["ok"])
        spec["row"] = 0
        self.assertTrue(gate.batch_check(base_case(batch=spec))["ok"])

    def test_batch_rejects_bad_geometry(self):
        spec = {"single": tensor("f32", [4], [1.0] * 4),
                "batched": tensor("f32", [16, 8], [1.0] * 128)}
        self.assertFalse(gate.batch_check(base_case(batch=spec))["ok"])
        spec["batched"] = tensor("f32", [4], [1.0] * 4)  # no batch dim
        self.assertFalse(gate.batch_check(base_case(batch=spec))["ok"])


class PackedParityTests(unittest.TestCase):
    def test_tied_peak_keeps_first_flat_index_after_equal_block(self):
        n = 2 * gate._TENSOR_BLOCK + 7
        first = gate._TENSOR_BLOCK
        values = [1.0] * n
        for dtype, step in (("f32", 2**-23), ("f16", 2**-10), ("bf16", 2**-7)):
            with self.subTest(dtype=dtype):
                changed = values.copy()
                changed[first] = changed[-1] = 1.0 + step
                reference = tensor(dtype, [n], values)
                candidate = tensor(dtype, [n], changed)
                accuracy = gate.accuracy_check({"accuracy": {"candidate": candidate, "reference": reference}})
                batch = gate.batch_check({"batch": {"single": reference, "row": 1,
                                                    "batched": tensor(dtype, [2, n], values + changed)}})
                for report in (accuracy, batch):
                    self.assertEqual((report["ok"], report["max_ulp"], report["argmax"]), (True, 1, first))
                deterministic = gate.determinism_check({"determinism": [reference, candidate, reference]})
                self.assertEqual(deterministic["mismatched_runs"], [1])

    def test_bf16_truncation_and_signed_zero_still_use_scalar_rules(self):
        n = gate._TENSOR_BLOCK + 3
        reference = tensor("bf16", [n], [1.0] * (n - 1) + [0.0])
        rounded = tensor("bf16", [n], [1.0 + 2**-23] * (n - 1) + [0.0])
        negative_zero = tensor("bf16", [n], rounded["data"][:-1] + [-0.0])
        deterministic = gate.determinism_check({"determinism": [reference, rounded, negative_zero]})
        self.assertEqual(deterministic["mismatched_runs"], [2])
        accuracy = gate.accuracy_check({"accuracy": {"candidate": negative_zero, "reference": reference}})
        self.assertEqual((accuracy["max_ulp"], accuracy["argmax"]), (1, n - 1))


class GateDriverTests(unittest.TestCase):
    def test_full_case_passes(self):
        r = gate.gate(base_case())
        self.assertTrue(r["ok"], json.dumps(r, indent=1))
        self.assertEqual(r["schema"], gate.SCHEMA)
        self.assertEqual(set(r["checks"]), set(gate.CHECKS))

    def test_any_failed_check_fails_report(self):
        case = base_case(static={"resources": PTXAS_SPILL})
        r = gate.gate(case)
        self.assertFalse(r["ok"])
        self.assertFalse(r["checks"]["static"]["ok"])
        self.assertTrue(r["checks"]["accuracy"]["ok"])

    def test_checks_subset(self):
        case = base_case(checks=["accuracy"])
        case.pop("static")
        case.pop("determinism")
        case.pop("kl")
        case.pop("batch")
        r = gate.gate(case)
        self.assertTrue(r["ok"])
        self.assertEqual(list(r["checks"]), ["accuracy"])

    def test_missing_selected_section_fails(self):
        case = base_case()
        case.pop("kl")
        r = gate.gate(case)
        self.assertFalse(r["ok"])
        self.assertFalse(r["checks"]["kl"]["ok"])

    def test_bad_schema_and_checks_rejected(self):
        with self.assertRaises(ValueError):
            gate.gate({"schema": "other/9"})
        with self.assertRaises(ValueError):
            gate.gate(base_case(checks=["bogus"]))
        with self.assertRaises(ValueError):
            gate.gate(base_case(checks=[]))

    def test_report_is_json_serializable(self):
        # a failing kl with -inf logits must not leak non-finite floats
        case = base_case(kl={"candidate": tensor("f32", [4], [-math.inf] * 4),
                             "reference": tensor("f32", [4], [1.0, 2.0, 3.0, 4.0])})
        r = gate.gate(case)
        json.dumps(r, allow_nan=False)
        self.assertFalse(r["ok"])

    def test_run_reads_case_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "case.json"
            p.write_text(json.dumps(base_case()))
            r = gate.run(p)
            self.assertTrue(r["ok"], json.dumps(r, indent=1))

    def test_describe_marks_failures(self):
        case = base_case(static={"resources": PTXAS_SPILL})
        text = gate.describe(gate.gate(case))
        self.assertIn("FAIL", text)
        self.assertIn("static", text)


class XrayIngestTests(unittest.TestCase):
    def test_gate_report_detected_and_summarized(self):
        r = gate.gate(base_case(static={"resources": PTXAS_SPILL}))
        out = xray._gate_report(r, "case.json")
        self.assertEqual(out["kind"], "gate-report")
        self.assertFalse(out["meta"]["gate_ok"])
        self.assertEqual(out["meta"]["checks_failed"], 1)
        self.assertTrue(any("spill" in f for f in out["flags"]))

    def test_gate_report_passes_clean(self):
        r = gate.gate(base_case())
        out = xray._gate_report(r, "case.json")
        self.assertTrue(out["meta"]["gate_ok"])
        self.assertEqual(out["meta"]["checks_failed"], 0)

    def test_gate_report_units_follow_check_metrics(self):
        # w70 finding: the accuracy row must carry unit "ulp" (key is
        # max_ulp) and the kl row "nats" — not the "ok" fallback.
        r = gate.gate(base_case())
        out = xray._gate_report(r, "case.json")
        units = {a["label"]: a["unit"] for a in out["attribution"]}
        self.assertEqual(units["gate accuracy"], "ulp")
        self.assertEqual(units["gate kl"], "nats")
        self.assertEqual(units["gate static"], "ok")


class HugeIntOverflowTests(unittest.TestCase):
    """A JSON int too large for a float (10**400) must fail the check with a
    readable detail, not escape as a raw OverflowError past the ValueError
    handlers every check installs (the checks catch ValueError only)."""

    def test_tensor_rejects_huge_int_as_value_error(self):
        with self.assertRaises(ValueError):
            gate._tensor({"dtype": "f32", "shape": [1], "data": [10**400]}, "t")

    def test_accuracy_fails_closed(self):
        case = base_case(accuracy={"candidate": tensor("f32", [1], [10**400]),
                                   "reference": tensor("f32", [1], [1.0])})
        report = gate.gate(case)
        check = report["checks"]["accuracy"]
        self.assertFalse(report["ok"])
        self.assertFalse(check["ok"])
        self.assertIn("does not fit a float", check["detail"])

    def test_kl_fails_closed(self):
        case = base_case(kl={"candidate": tensor("f32", [2], [10**400, 0.0]),
                             "reference": tensor("f32", [2], [0.0, 0.0])})
        report = gate.gate(case)
        check = report["checks"]["kl"]
        self.assertFalse(check["ok"])
        self.assertIn("does not fit a float", check["detail"])

    def test_batch_fails_closed(self):
        case = base_case(batch={"single": tensor("f32", [2], [1.0, 2.0]),
                                "batched": tensor("f32", [1, 2], [10**400, 2.0]),
                                "row": 0})
        report = gate.gate(case)
        check = report["checks"]["batch"]
        self.assertFalse(check["ok"])
        self.assertIn("does not fit a float", check["detail"])

    def test_determinism_fails_closed(self):
        case = base_case(determinism=[tensor("f32", [1], [10**400]),
                                      tensor("f32", [1], [10**400])])
        report = gate.gate(case)
        check = report["checks"]["determinism"]
        self.assertFalse(check["ok"])
        self.assertIn("does not fit a float", check["detail"])

    def test_run_via_file_fails_closed_not_crash(self):
        # the CLI path: gate.run must return a FAIL report, never raise
        import json as _json
        case = base_case(accuracy={"candidate": tensor("f32", [1], [10**400]),
                                   "reference": tensor("f32", [1], [1.0])})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "case.json"
            path.write_text(_json.dumps(case))
            report = gate.run(str(path))
        self.assertFalse(report["ok"])


if __name__ == "__main__":
    unittest.main()
