import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import kv_cert_probe as kvp


def telemetry(*layers, **extra):
    """A valid ``kv-cert-telemetry/v1`` dict; ``extra`` overrides top-level fields."""
    doc = {"schema": kvp.TELEMETRY_SCHEMA, "layers": list(layers)}
    doc.update(extra)
    return doc


def layer(n, decisions, fallbacks, *, priming=1048576, warm=71680, dense=131072):
    return {"layer": n, "decisions": decisions, "fallbacks": fallbacks,
            "priming_bytes": priming, "warm_bytes": warm, "dense_bytes": dense}


# Layer 0 falls back on most certificate decisions; layer 27 rarely falls back.
LAYER0 = layer(0, 4096, 3277)
LAYER27 = layer(27, 4096, 205)


class TileBytes(unittest.TestCase):
    def test_default_10b_k_6b_v_tile_is_half_of_bf16(self):
        t = kvp.tile_bytes(128, head_dim=128, kv_heads=2)
        self.assertEqual(t["elements"], 32768)
        self.assertEqual(t["k_bits"], 10)
        self.assertEqual(t["v_bits"], 6)
        self.assertTrue(t["asymmetric"])
        self.assertEqual(t["k_bytes"], 40960)
        self.assertEqual(t["v_bytes"], 24576)
        self.assertEqual(t["meta_bytes"], 0)
        self.assertEqual(t["total_bytes"], 65536)
        self.assertEqual(t["dense_bytes"], 131072)  # BF16: 16 bits K + 16 bits V
        self.assertEqual(t["ratio"], 0.5)

    def test_meta_bytes_are_added_to_the_tile(self):
        t = kvp.tile_bytes(128, head_dim=128, kv_heads=2, meta_bytes=1024)
        self.assertEqual(t["total_bytes"], 66560)
        self.assertAlmostEqual(t["ratio"], 66560 / 131072)

    def test_partial_byte_rounds_up_per_plane(self):
        t = kvp.tile_bytes(1, head_dim=1, kv_heads=1)
        self.assertEqual(t["k_bytes"], 2)   # 10 bits -> 2 bytes
        self.assertEqual(t["v_bytes"], 1)   # 6 bits -> 1 byte
        self.assertEqual(t["total_bytes"], 3)
        self.assertEqual(t["dense_bytes"], 4)
        self.assertEqual(t["ratio"], 0.75)

    def test_symmetric_widths_are_not_asymmetric(self):
        t = kvp.tile_bytes(8, head_dim=8, kv_heads=1, k_bits=8, v_bits=8)
        self.assertFalse(t["asymmetric"])
        self.assertEqual(t["total_bytes"], 8 * 8 * 2)
        self.assertEqual(t["ratio"], 0.5)

    def test_rejects_bad_arguments(self):
        for kwargs in ({"rows": 0, "head_dim": 8, "kv_heads": 1},
                       {"rows": 1, "head_dim": 0, "kv_heads": 1},
                       {"rows": 1, "head_dim": 8, "kv_heads": 0},
                       {"rows": 1, "head_dim": 8, "kv_heads": 1, "k_bits": 0},
                       {"rows": 1, "head_dim": 8, "kv_heads": 1, "v_bits": -1},
                       {"rows": 1, "head_dim": 8, "kv_heads": 1, "meta_bytes": -1}):
            with self.subTest(**kwargs), self.assertRaises(kvp.ProbeError):
                kvp.tile_bytes(kwargs["rows"], head_dim=kwargs["head_dim"],
                               kv_heads=kwargs["kv_heads"], k_bits=kwargs.get("k_bits", 10),
                               v_bits=kwargs.get("v_bits", 6),
                               meta_bytes=kwargs.get("meta_bytes", 0))


class FallbackRate(unittest.TestCase):
    def test_rates(self):
        self.assertAlmostEqual(kvp.fallback_rate(4096, 3277), 3277 / 4096)
        self.assertAlmostEqual(kvp.fallback_rate(4096, 205), 205 / 4096)
        self.assertEqual(kvp.fallback_rate(10, 0), 0.0)
        self.assertEqual(kvp.fallback_rate(10, 10), 1.0)

    def test_rejects_bad_counts(self):
        for decisions, fallbacks in ((0, 0), (10, 11), (-1, 0), (10, -1)):
            with self.subTest(decisions=decisions, fallbacks=fallbacks), \
                    self.assertRaises(kvp.ProbeError):
                kvp.fallback_rate(decisions, fallbacks)

    def test_non_integer_counts_refused(self):
        with self.assertRaises(kvp.ProbeError):
            kvp.fallback_rate(True, 0)
        with self.assertRaises(kvp.ProbeError):
            kvp.fallback_rate(10.5, 2)


class Breakeven(unittest.TestCase):
    def test_exact_break_even_at_horizon(self):
        be = kvp.breakeven(1000, 100, 200, horizon_calls=10)  # saving 100/call
        self.assertEqual(be["saving_bytes_per_call"], 100)
        self.assertEqual(be["break_even_calls"], 10)
        self.assertEqual(be["net_bytes_at_horizon"], 0)
        self.assertTrue(be["warm_profitable"])

    def test_rounds_up_and_misses_horizon(self):
        self.assertEqual(kvp.breakeven(1005, 100, 200, horizon_calls=10)["break_even_calls"], 11)
        be = kvp.breakeven(1005, 100, 200, horizon_calls=10)
        self.assertEqual(be["net_bytes_at_horizon"], -5)
        self.assertFalse(be["warm_profitable"])
        self.assertTrue(kvp.breakeven(1005, 100, 200, horizon_calls=11)["warm_profitable"])

    def test_zero_priming_is_already_paid_back(self):
        be = kvp.breakeven(0, 100, 200, horizon_calls=1)
        self.assertEqual(be["break_even_calls"], 0)
        self.assertTrue(be["warm_profitable"])

    def test_no_warm_saving_never_breaks_even(self):
        for warm, dense in ((131072, 131072), (200000, 131072)):
            with self.subTest(warm=warm, dense=dense):
                be = kvp.breakeven(1048576, warm, dense, horizon_calls=32)
                self.assertIsNone(be["break_even_calls"])
                self.assertFalse(be["warm_profitable"])
                self.assertLessEqual(be["saving_bytes_per_call"], 0)

    def test_one_mebibyte_priming_math(self):
        be = kvp.breakeven(1048576, 71680, 131072, horizon_calls=32)
        self.assertEqual(be["saving_bytes_per_call"], 59392)
        self.assertEqual(be["break_even_calls"], 18)  # ceil(1048576 / 59392)
        self.assertEqual(be["net_bytes_at_horizon"], 32 * 59392 - 1048576)
        self.assertTrue(be["warm_profitable"])

    def test_rejects_negative_bytes(self):
        for args in ((-1, 100, 200), (100, -1, 200), (100, 100, -1), (100, 100, 200)):
            with self.subTest(args=args):
                with self.assertRaises(kvp.ProbeError):
                    kvp.breakeven(*args, horizon_calls=-1 if args == (100, 100, 200) else 1)


class Probe(unittest.TestCase):
    def test_flags_high_fallback_early_layer_and_keeps_deep_layer(self):
        report = kvp.probe(telemetry(LAYER0, LAYER27, horizon_calls=32))
        self.assertFalse(report["ok"])
        self.assertEqual(report["schema"], kvp.SCHEMA)
        self.assertEqual(report["excluded_layers"], [0])
        self.assertEqual(report["certified_layers"], [27])
        self.assertEqual(len(report["findings"]), 1)
        self.assertEqual(report["findings"][0]["rule"], kvp.RULE_HIGH_FALLBACK)
        self.assertEqual(report["findings"][0]["layer"], 0)
        self.assertIn("80.0%", report["findings"][0]["detail"])
        early, deep = report["layers"]
        self.assertTrue(early["excluded"])
        self.assertEqual(early["reasons"], [kvp.RULE_HIGH_FALLBACK])
        self.assertEqual(early["certified"], 4096 - 3277)
        self.assertAlmostEqual(early["fallback_rate"], 3277 / 4096)
        self.assertFalse(deep["excluded"])
        self.assertEqual(deep["reasons"], [])
        self.assertAlmostEqual(deep["fallback_rate"], 205 / 4096)
        self.assertEqual(deep["break_even_calls"], 18)

    def test_all_layers_kept_is_ok(self):
        low0 = layer(0, 4096, 100)
        report = kvp.probe(telemetry(low0, LAYER27, horizon_calls=32))
        self.assertTrue(report["ok"])
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["excluded_layers"], [])
        self.assertEqual(report["certified_layers"], [0, 27])

    def test_priming_not_amortized_excludes_a_low_fallback_layer(self):
        report = kvp.probe(telemetry(LAYER27, horizon_calls=17))
        self.assertFalse(report["ok"])
        self.assertEqual(report["excluded_layers"], [27])
        self.assertEqual([f["rule"] for f in report["findings"]], [kvp.RULE_NOT_AMORTIZED])
        self.assertIn("18 calls > horizon 17", report["findings"][0]["detail"])
        self.assertEqual(report["layers"][0]["reasons"], [kvp.RULE_NOT_AMORTIZED])

    def test_high_fallback_and_not_amortized_both_reported(self):
        report = kvp.probe(telemetry(LAYER0, horizon_calls=4))
        self.assertEqual(set(report["layers"][0]["reasons"]),
                         {kvp.RULE_HIGH_FALLBACK, kvp.RULE_NOT_AMORTIZED})
        self.assertEqual(sorted(f["rule"] for f in report["findings"]),
                         [kvp.RULE_HIGH_FALLBACK, kvp.RULE_NOT_AMORTIZED])

    def test_no_warm_saving_excludes_with_detail(self):
        costly = layer(27, 4096, 205, warm=131072, dense=131072)
        report = kvp.probe(telemetry(costly, horizon_calls=32))
        self.assertEqual(report["excluded_layers"], [27])
        self.assertIsNone(report["layers"][0]["break_even_calls"])
        self.assertIn("no warm saving", report["findings"][0]["detail"])

    def test_threshold_comes_from_the_receipt(self):
        # layer 0's 80% fallback rate passes a 90% threshold; both layers kept
        report = kvp.probe(telemetry(LAYER0, LAYER27, horizon_calls=32,
                                     fallback_rate_threshold=0.9))
        self.assertTrue(report["ok"])
        # layer 27's ~5% rate fails a 4% threshold
        report = kvp.probe(telemetry(LAYER27, horizon_calls=32, fallback_rate_threshold=0.04))
        self.assertEqual(report["excluded_layers"], [27])

    def test_horizon_boundary_flips_warm_profitability(self):
        report = kvp.probe(telemetry(LAYER27, horizon_calls=18))
        self.assertTrue(report["ok"])
        report = kvp.probe(telemetry(LAYER27, horizon_calls=17))
        self.assertFalse(report["ok"])

    def test_tile_section_is_accounted(self):
        report = kvp.probe(telemetry(LAYER27, horizon_calls=32,
                                     tile={"rows": 128, "head_dim": 128, "kv_heads": 2}))
        tile = report["tile"]
        self.assertEqual(tile["k_bits"], 10)
        self.assertEqual(tile["v_bits"], 6)
        self.assertEqual(tile["total_bytes"], 65536)
        self.assertEqual(tile["dense_bytes"], 131072)
        self.assertEqual(tile["ratio"], 0.5)

    def test_no_tile_section_when_absent(self):
        self.assertIsNone(kvp.probe(telemetry(LAYER27, horizon_calls=32))["tile"])

    def test_per_layer_tile_override(self):
        with_tile = dict(LAYER27, tile={"rows": 64, "head_dim": 128, "kv_heads": 2,
                                        "meta_bytes": 512})
        report = kvp.probe(telemetry(with_tile, horizon_calls=32))
        tile = report["layers"][0]["tile"]
        self.assertEqual(tile["rows"], 64)
        self.assertEqual(tile["total_bytes"], 32768 + 512)

    def test_layer_order_is_preserved(self):
        report = kvp.probe(telemetry(LAYER27, LAYER0, horizon_calls=32))
        self.assertEqual([r["layer"] for r in report["layers"]], [27, 0])
        self.assertEqual(report["excluded_layers"], [0])

    def test_defaults_applied(self):
        report = kvp.probe(telemetry(LAYER27))
        self.assertEqual(report["horizon_calls"], kvp.DEFAULT_HORIZON_CALLS)
        self.assertEqual(report["fallback_rate_threshold"], kvp.DEFAULT_FALLBACK_RATE_THRESHOLD)

    def test_rejects_malformed_telemetry(self):
        cases = [
            "not a dict",
            {},
            {"layers": []},
            {"layers": "nope"},
            telemetry(["not a layer"]),
            telemetry({"layer": 0, "decisions": 10}),              # missing byte fields
            telemetry({"layer": 0, "decisions": 10, "fallbacks": 11,
                       "priming_bytes": 0, "warm_bytes": 0, "dense_bytes": 1}),
            telemetry(LAYER0, LAYER0),                              # duplicate layer id
            telemetry(LAYER0, fallback_rate_threshold=1.5),
            telemetry(LAYER0, fallback_rate_threshold=-0.1),
            telemetry(LAYER0, horizon_calls=-1),
            telemetry(LAYER0, schema="coreglass/other/v1"),
            telemetry(LAYER0, tile={"rows": 0, "head_dim": 8, "kv_heads": 1}),
            telemetry(dict(LAYER0, layer=1.5)),
            telemetry(dict(LAYER0, decisions=True)),
        ]
        for doc in cases:
            with self.subTest(doc=doc), self.assertRaises(kvp.ProbeError):
                kvp.probe(doc)


class InspectFile(unittest.TestCase):
    def write(self, tmp, doc):
        p = Path(tmp) / "telemetry.json"
        p.write_text(json.dumps(doc))
        return p

    def test_reads_json_and_records_the_file(self):
        with TemporaryDirectory() as tmp:
            path = self.write(tmp, telemetry(LAYER0, LAYER27, horizon_calls=32))
            report = kvp.inspect(path)
        self.assertEqual(report["file"], str(path))
        self.assertEqual(report["excluded_layers"], [0])

    def test_invalid_json_raises_probe_error(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text("{not json")
            with self.assertRaises(kvp.ProbeError):
                kvp.inspect(p)

    def test_missing_file_is_oserror(self):
        with self.assertRaises(OSError):
            kvp.inspect("/nonexistent/kv-telemetry.json")


class Describe(unittest.TestCase):
    def test_describes_layers_tile_and_exclusions(self):
        report = kvp.probe(telemetry(LAYER0, LAYER27, horizon_calls=32,
                                     tile={"rows": 128, "head_dim": 128, "kv_heads": 2}))
        text = kvp.describe(report)
        self.assertIn("layer 0: fallback 80.0% (3277/4096), break-even 18 calls vs horizon 32 -> EXCLUDE",
                      text)
        self.assertIn("(high-fallback)", text)
        self.assertIn("layer 27: fallback 5.0% (205/4096), break-even 18 calls vs horizon 32 -> keep",
                      text)
        self.assertIn("tile 128x128x2: K 40960 B (10b) + V 24576 B (6b) + meta 0 B = 65536 B", text)
        self.assertIn("0.50x", text)
        self.assertIn("auto-excluded layers: 0", text)

    def test_describes_none_excluded_and_never_break_even(self):
        costly = layer(27, 4096, 205, warm=131072, dense=131072)
        text = kvp.describe(kvp.probe(telemetry(costly, fallback_rate_threshold=0.9,
                                                horizon_calls=32)))
        self.assertIn("break-even never", text)
        self.assertIn("auto-excluded layers: 27", text)
        text = kvp.describe(kvp.probe(telemetry(LAYER27, horizon_calls=32)))
        self.assertIn("auto-excluded layers: none", text)


class Cli(unittest.TestCase):
    def path(self, tmp, doc):
        p = Path(tmp) / "telemetry.json"
        p.write_text(json.dumps(doc))
        return p

    def test_exit_one_on_findings(self):
        with TemporaryDirectory() as tmp:
            path = self.path(tmp, telemetry(LAYER0, LAYER27, horizon_calls=32))
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit) as cm:
                cli.main(["kv-cert-probe", str(path)])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("auto-excluded layers: 0", out.getvalue())

    def test_clean_exits_zero(self):
        with TemporaryDirectory() as tmp:
            path = self.path(tmp, telemetry(LAYER27, horizon_calls=32))
            out = io.StringIO()
            with redirect_stdout(out):
                cli.main(["kv-cert-probe", str(path)])
        self.assertIn("-> keep", out.getvalue())

    def test_json_output(self):
        with TemporaryDirectory() as tmp:
            path = self.path(tmp, telemetry(LAYER0, LAYER27, horizon_calls=32,
                                            tile={"rows": 128, "head_dim": 128, "kv_heads": 2}))
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit):
                cli.main(["kv-cert-probe", str(path), "--json"])
        report = json.loads(out.getvalue())
        self.assertEqual(report["schema"], kvp.SCHEMA)
        self.assertEqual(report["excluded_layers"], [0])
        self.assertEqual(report["tile"]["total_bytes"], 65536)

    def test_bad_telemetry_is_a_usage_error(self):
        with TemporaryDirectory() as tmp:
            path = self.path(tmp, {"layers": []})
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
                cli.main(["kv-cert-probe", str(path)])
            self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
