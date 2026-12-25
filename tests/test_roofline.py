import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import roofline
from test_app_output import printed


class Roofline(unittest.TestCase):
    profile = {"name": "Test GPU", "F": 2e12, "BW": 100e9}

    def test_compute_memory_and_ridge(self):
        for flops, bound, floor, ceiling in ((4e9, "compute", 2, 2), (1e9, "memory", 1, 1),
                                             (2e9, "balanced", 1, 2), (0, "memory", 1, 0)):
            with self.subTest(flops=flops):
                r = roofline.calculate(self.profile, flops, 1e8)
                self.assertEqual(r["bound"], bound)
                self.assertEqual(r["floor_ms"], floor)
                self.assertEqual(r["ceiling_tflops"], ceiling)
                self.assertEqual(r["ridge_flops_per_byte"], 20)
                self.assertEqual(r["arithmetic_intensity"], flops / 1e8)
                self.assertEqual(r["prov"], "modeled")
                self.assertNotIn("measured_ms", r)

    def test_proofline_calibration_and_dependent_stages(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "device.json"
            p.write_text(json.dumps(dict(self.profile, tau_graph=0.0005, F_fp32=1e12)))
            r = roofline.calculate(roofline.load_profile(p), 1e9, 1e8, stages=4, measured_ms=3)
        self.assertEqual(r["bound"], "launch")
        self.assertEqual(r["floor_ms"], 2)
        self.assertEqual(r["ceiling_tflops"], 0.5)
        self.assertEqual(r["measured_ms"], 3)
        self.assertEqual(r["profile"]["name"], "Test GPU")

    def test_each_calibration_sets_a_real_limit(self):
        for key in ("gb10", "m5-max", "m1-ultra", "rx9070", "b60", "rtx3090"):
            with self.subTest(profile=key):
                profile = roofline.load_profile(key)
                self.assertTrue(profile["sources"])
                self.assertEqual(profile["prov"], "replay")
                r = roofline.calculate(profile, profile["F"], profile["BW"] / 2)
                self.assertEqual((r["bound"], r["floor_ms"]), ("compute", 1000))
                r = roofline.calculate(profile, profile["F"] / 2, profile["BW"])
                self.assertEqual((r["bound"], r["floor_ms"]), ("memory", 1000))

    def test_rejects_missing_or_impossible_inputs(self):
        for profile in (None, {}, dict(self.profile, F=True), dict(self.profile, BW=0),
                        dict(self.profile, F=math.inf), dict(self.profile, BW="25")):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                roofline.calculate(profile, 1, 1)
        for flops, traffic in ((-1, 1), (1, 0), (math.nan, 1), (1, math.inf), (True, 1)):
            with self.subTest(flops=flops, traffic=traffic), self.assertRaises(ValueError):
                roofline.calculate(self.profile, flops, traffic)
        with self.assertRaisesRegex(ValueError, "tau_graph"):
            roofline.calculate(self.profile, 1, 1, stages=1)
        with self.assertRaises(ValueError):
            roofline.calculate(self.profile, 1, 1, measured_ms=0)

    def test_the_float_range_boundary_is_checked_before_coercing_integers(self):
        largest = float.fromhex("0x1.fffffffffffffp1023")
        r = roofline.calculate(dict(self.profile, F=largest, BW=largest), 1, largest)
        self.assertEqual(r["floor_ms"], 1000)
        for field, call in (
            ("F", lambda: roofline.calculate(dict(self.profile, F=10**400), 1, 1)),
            ("flops", lambda: roofline.calculate(self.profile, 10**400, 1)),
            ("stages", lambda: roofline.calculate(dict(self.profile, tau_graph=1e-6), 1, 1, stages=10**400)),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"^{field}"):
                call()

    def test_an_explicit_context_is_refused_only_when_it_changes_the_default(self):
        for other in (("--list",), ("--gpu", "b60", "--flops", "1e12", "--bytes", "1e9")):
            with self.subTest(other=other):
                code, _, error = printed("roofline", *other, "--context", "4096")
                self.assertEqual(code, 2)
                self.assertIn("--list takes only --json" if other[0] == "--list" else "--context only applies to --model",
                              error)
                # A form may send the default explicitly: it is the same as not sending it.
                code, _, _ = printed("roofline", *other, "--context", "8192")
                self.assertEqual(code, 0)

    def test_model_bounds_units(self):
        stats = {"schema": "coreglass/model-stats/v1", "per_token_bytes": 9e9,
                 "per_token_params": 5e9, "kv_bytes_per_token": 1e6}
        r = roofline.model_bounds(self.profile, stats, context=1000)
        # decode: 10 GB at 100 GB/s = 100 ms; prefill: 1e13 FLOP at 2 TFLOP/s = 5 s
        self.assertEqual(r["decode"]["bound"], "memory")
        self.assertAlmostEqual(r["decode"]["floor_ms"], 100)
        self.assertAlmostEqual(r["decode"]["tps_ceiling"], 10)
        self.assertEqual(r["prefill"]["bound"], "compute")
        self.assertAlmostEqual(r["prefill"]["floor_ms"], 5000)
        self.assertAlmostEqual(r["prefill"]["tps_ceiling"], 200)

    def test_causal_prefill_counts_dense_and_bounded_attention_on_each_device(self):
        stats = {"schema": "coreglass/model-stats/v1", "per_token_bytes": 1000, "per_token_params": 100,
                 "kv_banks": [
                     {"bytes_per_token": 4, "reads": 1, "flops_per_token": 120_000},
                     {"bytes_per_token": 4, "reads": 2, "flops_per_token": 50_000, "window": 4, "topk": 2},
                     {"bytes_per_token": 2, "reads": 3, "flops_per_token": 10_000, "window": 3},
                 ]}
        # Dense: 1+2+3+4+5+6, top-k: 1+2+2+2+2+2, windowed: 1+2+3+3+3+3.
        flops = 2 * 100 * 6 + 120_000 * 21 + 2 * 50_000 * 11 + 3 * 10_000 * 15
        for key in ("gb10", "rtx3090", "rx9070", "m1-ultra", "m5-max"):
            with self.subTest(profile=key):
                profile = roofline.load_profile(key)
                report = roofline.model_bounds(profile, stats, context=6)
                self.assertEqual(report["decode"]["flops"], 2 * 100 + 120_000 * 6 + 2 * 50_000 * 2 + 3 * 10_000 * 3)
                self.assertEqual(report["prefill"]["flops"], flops)
                self.assertEqual(report["prefill"]["bytes"], 1046)
                self.assertEqual(report["prefill"]["bound"], "compute")
                floor = 1000 * flops / profile["F"]
                self.assertAlmostEqual(report["prefill"]["floor_ms"], floor, delta=floor * 1e-12)

    def test_prefill_can_use_attention_shape_without_explicit_kv_banks(self):
        stats = {"schema": "coreglass/model-stats/v1", "per_token_bytes": 1000, "per_token_params": 100,
                 "dims": {"heads": 2, "head_dim": 8, "layers": 3}, "recurrent": {"layers": 1}}
        report = roofline.model_bounds(self.profile, stats, context=4)
        self.assertEqual(report["prefill"]["flops"], 2 * 100 * 4 + 4 * 2 * 8 * 2 * 10)

    def test_model_summary_names_calibration_precision_and_known_zero_kv(self):
        stats = {"schema": "coreglass/model-stats/v1", "file": "model.gguf", "weight_bytes": 1000,
                 "per_token_bytes": 1000, "per_token_params": 100, "kv_bytes_per_token": 0}
        report = roofline.model_bounds(roofline.load_profile("rtx3090"), stats, context=1)
        summary = roofline.describe_model(report)
        self.assertIn("fp32 calibration", summary)
        self.assertIn("KV 0 KB/token", summary)
