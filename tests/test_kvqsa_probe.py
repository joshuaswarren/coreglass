import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import kvqsa_probe as kq


def telemetry(**sections):
    doc = {"schema": kq.TELEMETRY_SCHEMA}
    doc.update(sections)
    return doc


# Muse-Glimmer-1.5-30B geometry: 52 layers = 39 SWA (window 2048) + 13 global,
# 2 KV heads x D128, F16 KV -> 1024 B per token per layer.
MODEL = {"layers": 52, "swa_layers": 39, "swa_window": 2048,
         "context_tokens": 32768, "kv_heads": 2, "head_dim": 128,
         "bytes_per_elem": 2}

BYTES_PER_TOKEN_LAYER = 2 * 2 * 128 * 2  # K+V x kv_heads x head_dim x f16
OPTIMAL = (39 * 2048 + 13 * 32768) * BYTES_PER_TOKEN_LAYER
FULL = 52 * 32768 * BYTES_PER_TOKEN_LAYER


class KvFootprint(unittest.TestCase):
    def test_hybrid_footprint(self):
        fp = kq.kv_footprint(MODEL)
        self.assertEqual(fp["bytes_per_token_layer"], 1024)
        self.assertEqual(fp["optimal_bytes"], OPTIMAL)
        self.assertEqual(fp["full_bytes"], FULL)
        self.assertAlmostEqual(fp["bloat_ratio"], FULL / OPTIMAL)
        self.assertGreater(fp["bloat_ratio"], 3.0)
        self.assertEqual(fp["wasted_bytes"], FULL - OPTIMAL)

    def test_window_larger_than_context_caps_at_context(self):
        fp = kq.kv_footprint({**MODEL, "context_tokens": 1024})
        self.assertEqual(fp["optimal_bytes"], FULL // 32)
        self.assertEqual(fp["bloat_ratio"], 1.0)

    def test_all_global_model_has_no_bloat(self):
        fp = kq.kv_footprint({**MODEL, "swa_layers": 0, "swa_window": 0})
        self.assertEqual(fp["bloat_ratio"], 1.0)

    def test_swa_layers_need_a_window(self):
        with self.assertRaises(kq.ProbeError):
            kq.kv_footprint({**MODEL, "swa_window": 0})

    def test_swa_layers_cannot_exceed_layers(self):
        with self.assertRaises(kq.ProbeError):
            kq.kv_footprint({**MODEL, "swa_layers": 53})


class SwaFullFindings(unittest.TestCase):
    def test_swa_full_flags_bloat(self):
        report = kq.probe(telemetry(model=MODEL, swa_full=True))
        self.assertFalse(report["ok"])
        self.assertEqual([f["rule"] for f in report["findings"]],
                         [kq.RULE_SWA_FULL_BLOAT])
        self.assertIn("3.37x", report["findings"][0]["detail"])

    def test_swa_full_off_is_clean(self):
        report = kq.probe(telemetry(model=MODEL, swa_full=False))
        self.assertTrue(report["ok"])
        self.assertEqual(report["findings"], [])

    def test_swa_full_on_global_only_model_is_clean(self):
        report = kq.probe(telemetry(model={**MODEL, "swa_layers": 0, "swa_window": 0},
                                    swa_full=True))
        self.assertTrue(report["ok"])

    def test_measured_allocation_matching_full_is_flagged(self):
        report = kq.probe(telemetry(model=MODEL, swa_full=True,
                                    measured_kv_bytes=FULL))
        rules = [f["rule"] for f in report["findings"]]
        self.assertIn(kq.RULE_SWA_FULL_MEASURED, rules)

    def test_measured_allocation_below_full_is_not_confirmed(self):
        report = kq.probe(telemetry(model=MODEL, swa_full=True,
                                    measured_kv_bytes=OPTIMAL))
        rules = [f["rule"] for f in report["findings"]]
        self.assertNotIn(kq.RULE_SWA_FULL_MEASURED, rules)

    def test_measured_allocation_on_global_only_model_is_clean(self):
        # No SWA layers -> optimal == full; a full allocation is the correct size.
        report = kq.probe(telemetry(
            model={**MODEL, "swa_layers": 0, "swa_window": 0},
            swa_full=True, measured_kv_bytes=FULL))
        self.assertTrue(report["ok"])
        self.assertEqual(report["findings"], [])

    def test_measured_allocation_on_short_context_model_is_clean(self):
        # swa_window >= context_tokens -> optimal == full (wasted_bytes == 0).
        report = kq.probe(telemetry(
            model={**MODEL, "swa_window": 32768},
            swa_full=True, measured_kv_bytes=FULL))
        self.assertTrue(report["ok"])
        self.assertEqual(report["findings"], [])

    def test_measured_full_with_swa_full_off_still_flags_live_bloat(self):
        report = kq.probe(telemetry(model=MODEL, swa_full=False,
                                    measured_kv_bytes=FULL))
        rules = [f["rule"] for f in report["findings"]]
        self.assertEqual(rules, [kq.RULE_SWA_FULL_MEASURED])

    def test_model_without_swa_full_defaults_to_off(self):
        report = kq.probe(telemetry(model=MODEL))
        self.assertTrue(report["ok"])
        self.assertIs(report["kv"]["swa_full"], False)

    def test_bloat_threshold_is_honored(self):
        report = kq.probe(telemetry(model=MODEL, swa_full=True,
                                    swa_bloat_threshold=4.0))
        self.assertTrue(report["ok"])

    def test_non_bool_swa_full_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe(telemetry(model=MODEL, swa_full=1))


class HadamardDrift(unittest.TestCase):
    def test_drifted_layer_is_flagged(self):
        report = kq.probe(telemetry(hadamard={
            "layers": [{"layer": 3, "cosine": 0.9999},
                       {"layer": 7, "cosine": 0.98}]}))
        self.assertFalse(report["ok"])
        self.assertEqual([f["layer"] for f in report["findings"]], [7])
        self.assertEqual(report["hadamard"]["worst_layer"], 7)
        self.assertEqual(report["hadamard"]["drifted_layers"], [7])

    def test_clean_rotation_passes(self):
        report = kq.probe(telemetry(hadamard={
            "layers": [{"layer": 3, "cosine": 0.99999},
                       {"layer": 7, "cosine": 0.99998}]}))
        self.assertTrue(report["ok"])
        self.assertAlmostEqual(report["hadamard"]["worst_cosine"], 0.99998)

    def test_custom_threshold(self):
        report = kq.probe(telemetry(hadamard={
            "drift_threshold": 0.9999,
            "layers": [{"layer": 3, "cosine": 0.9998}]}))
        self.assertFalse(report["ok"])

    def test_negative_cosine_is_drift_not_a_malformed_receipt(self):
        # A sign-flipped Hadamard rotation yields cosine in [-1, 0): a finding,
        # not a ProbeError (exit 2).
        report = kq.probe(telemetry(hadamard={
            "layers": [{"layer": 3, "cosine": -0.2}]}))
        self.assertFalse(report["ok"])
        self.assertEqual([f["rule"] for f in report["findings"]],
                         [kq.RULE_HADAMARD_DRIFT])
        self.assertEqual(report["hadamard"]["worst_cosine"], -0.2)

    def test_cosine_below_negative_one_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe(telemetry(hadamard={"layers": [{"layer": 0, "cosine": -1.5}]}))

    def test_cosine_above_one_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe(telemetry(hadamard={"layers": [{"layer": 0, "cosine": 1.5}]}))

    def test_duplicate_layer_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe(telemetry(hadamard={"layers": [{"layer": 3, "cosine": 0.99},
                                                    {"layer": 3, "cosine": 0.98}]}))


class QsaAccounting(unittest.TestCase):
    def test_clean_sparse_path(self):
        report = kq.probe(telemetry(qsa={
            "indexer_bytes": 262144, "indexer_ns": 12000,
            "gather_bytes": 4194304, "gather_ns": 80000,
            "dense_bytes": 16777216}))
        self.assertTrue(report["ok"])
        qsa = report["qsa"]
        self.assertAlmostEqual(qsa["savings_vs_dense"],
                               1.0 - (262144 + 4194304) / 16777216)
        self.assertAlmostEqual(qsa["gather_bw_bps"], 4194304e9 / 80000)

    def test_gather_bigger_than_dense_flags_bloat(self):
        report = kq.probe(telemetry(qsa={
            "indexer_bytes": 1024, "gather_bytes": 20000000,
            "dense_bytes": 16777216}))
        self.assertEqual([f["rule"] for f in report["findings"]],
                         [kq.RULE_QSA_GATHER_BLOAT])

    def test_indexer_dominating_gather_is_flagged(self):
        report = kq.probe(telemetry(qsa={
            "indexer_bytes": 8388608, "gather_bytes": 4194304,
            "dense_bytes": 16777216}))
        self.assertEqual([f["rule"] for f in report["findings"]],
                         [kq.RULE_QSA_INDEXER_DOMINATES])

    def test_missing_dense_bytes_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe(telemetry(qsa={"indexer_bytes": 1, "gather_bytes": 2}))


class PackedInt4Guard(unittest.TestCase):
    TP = {"format": "packed-int4", "baseline_format": "f16",
          "prefill_tps": 1500.0, "decode_tps": 42.0,
          "baseline_prefill_tps": 1500.0, "baseline_decode_tps": 42.0}

    def test_prefill_regression_is_flagged(self):
        report = kq.probe(telemetry(throughput={**self.TP, "prefill_tps": 1200.0}))
        self.assertFalse(report["ok"])
        self.assertIn("prefill", report["findings"][0]["detail"])

    def test_decode_regression_is_flagged(self):
        report = kq.probe(telemetry(throughput={**self.TP, "decode_tps": 30.0}))
        self.assertFalse(report["ok"])
        self.assertIn("decode", report["findings"][0]["detail"])

    def test_within_floor_passes(self):
        report = kq.probe(telemetry(throughput={**self.TP, "decode_tps": 40.0}))
        self.assertTrue(report["ok"])

    def test_custom_regression_floor(self):
        report = kq.probe(telemetry(throughput={
            **self.TP, "decode_tps": 41.9, "max_phase_regression": 0.001}))
        self.assertFalse(report["ok"])

    def test_max_regression_of_one_disables_the_floor_and_is_an_error(self):
        # cur/base are always > 0, so ratio < 1.0 - max_phase_regression can
        # never fire once the knob reaches 1: the receipt declares "any
        # slowdown passes". Refuse it instead of certifying a 99.99% drop.
        with self.assertRaises(kq.ProbeError):
            kq.probe(telemetry(throughput={
                **self.TP, "decode_tps": 0.001,
                "max_phase_regression": 1.0}))
        report = kq.probe(telemetry(throughput={
            **self.TP, "decode_tps": 0.001, "max_phase_regression": 0.9999}))
        self.assertFalse(report["ok"])

    def test_single_phase_receipt_checks_only_that_phase(self):
        report = kq.probe(telemetry(throughput={
            "format": "packed-int4", "decode_tps": 41.0,
            "baseline_decode_tps": 42.0}))
        self.assertTrue(report["ok"])
        self.assertNotIn("prefill", report["throughput"]["phases"])

    def test_missing_format_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe(telemetry(throughput={"decode_tps": 1.0}))

    def test_throughput_without_a_measured_phase_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe(telemetry(throughput={"format": "packed-int4"}))


class ProbeEnvelope(unittest.TestCase):
    def test_empty_receipt_is_ok_with_null_sections(self):
        report = kq.probe(telemetry())
        self.assertTrue(report["ok"])
        self.assertIsNone(report["kv"])
        self.assertIsNone(report["hadamard"])
        self.assertIsNone(report["qsa"])
        self.assertIsNone(report["throughput"])

    def test_schema_mismatch_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe({"schema": "coreglass/other/v1"})

    def test_non_dict_telemetry_is_an_error(self):
        with self.assertRaises(kq.ProbeError):
            kq.probe([1, 2, 3])


def _write(tmp, doc):
    p = Path(tmp) / "telemetry.json"
    p.write_text(json.dumps(doc))
    return p


class Cli(unittest.TestCase):
    def test_exit_one_on_findings(self):
        with TemporaryDirectory() as tmp:
            path = _write(tmp, telemetry(model=MODEL, swa_full=True))
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit) as cm:
                cli.main(["kvqsa-probe", str(path)])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn(kq.RULE_SWA_FULL_BLOAT, out.getvalue())

    def test_clean_exits_zero(self):
        with TemporaryDirectory() as tmp:
            path = _write(tmp, telemetry(model=MODEL, swa_full=False))
            out = io.StringIO()
            with redirect_stdout(out):
                cli.main(["kvqsa-probe", str(path)])
        self.assertIn("findings: none", out.getvalue())

    def test_json_output(self):
        with TemporaryDirectory() as tmp:
            path = _write(tmp, telemetry(
                model=MODEL, swa_full=True,
                hadamard={"layers": [{"layer": 3, "cosine": 0.98}]}))
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit):
                cli.main(["kvqsa-probe", str(path), "--json"])
        report = json.loads(out.getvalue())
        self.assertEqual(report["schema"], kq.SCHEMA)
        self.assertEqual(len(report["findings"]), 2)
        self.assertEqual(report["kv"]["full_bytes"], FULL)

    def test_bad_telemetry_is_a_usage_error(self):
        with TemporaryDirectory() as tmp:
            path = _write(tmp, telemetry(model={"layers": "x"}, swa_full=True))
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
                cli.main(["kvqsa-probe", str(path)])
            self.assertEqual(cm.exception.code, 2)

    def test_negative_cosine_exits_one_not_two(self):
        with TemporaryDirectory() as tmp:
            path = _write(tmp, telemetry(hadamard={
                "layers": [{"layer": 3, "cosine": -0.2}]}))
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit) as cm:
                cli.main(["kvqsa-probe", str(path)])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn(kq.RULE_HADAMARD_DRIFT, out.getvalue())


if __name__ == "__main__":
    unittest.main()
