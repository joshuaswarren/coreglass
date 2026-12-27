import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import eval as evaluator, tco
from coreglass.__main__ import main


class CostModel(unittest.TestCase):
    def test_every_dispatched_device_is_in_the_table(self):
        for name in ("apple_m1", "apple_m2", "apple_m5", "arc_b60",
                     "rx_9070", "rx_7600", "gb10", "rtx_5060_ti",
                     "h100_sxm", "gb300_nvl72"):
            self.assertGreater(tco.cost_per_hour_usd(name), 0.0)

    def test_cost_model_components(self):
        # apple_m2: $500 / 26280h + 30W * $0.15/kWh, x1.10 overhead
        want = (500.0 / 26280 + 0.030 * 0.15) * 1.10
        self.assertAlmostEqual(tco.cost_per_hour_usd("apple_m2"), want, places=6)
        # overrides move the number honestly
        cheaper = tco.cost_per_hour_usd("apple_m2", usd_per_kwh=0.0)
        self.assertLess(cheaper, want)
        longer = tco.cost_per_hour_usd("apple_m2", amort_hours=26280 * 2)
        self.assertLess(longer, want)

    def test_datacenter_parts_cost_more_than_desk_parts(self):
        self.assertGreater(tco.cost_per_hour_usd("h100_sxm"),
                           tco.cost_per_hour_usd("rtx_5060_ti"))
        self.assertGreater(tco.cost_per_hour_usd("gb300_nvl72"),
                           tco.cost_per_hour_usd("h100_sxm"))

    def test_apple_tiers_cost_more_the_larger_the_chip(self):
        for tiers in (("m1", "m1_max", "m1_ultra"), ("m2", "m2_pro", "m2_max", "m2_ultra"), ("m4_pro", "m4_max"),
                      ("m5", "m5_pro", "m5_max", "m5_ultra")):
            costs = [tco.cost_per_hour_usd(f"apple_{t}") for t in tiers]
            self.assertEqual(costs, sorted(set(costs)), tiers)

    def test_unknown_device_is_refused(self):
        with self.assertRaises(ValueError):
            tco.cost_per_hour_usd("a100")


class RowAndReceipt(unittest.TestCase):
    def test_row_math_and_multiplier_direction(self):
        row = tco.tco_row(100.0, "rtx_5060_ti")
        self.assertEqual(row["prov"], "modeled")
        tpd = row["tokens_per_dollar"]
        self.assertGreater(tpd, 0)
        h = row["vs"]["h100_sxm"]
        self.assertAlmostEqual(h["tokens_per_dollar"] * h["effective_cluster_cost_multiplier"],
                               tpd, delta=tpd * 0.001)
        # a desk card at the same tok/s delivers far more tokens per dollar
        self.assertGreater(h["effective_cluster_cost_multiplier"], 10)

    def test_zero_rate_stays_none_not_fabricated(self):
        row = tco.tco_row(0.0, "apple_m5")
        self.assertIsNone(row["tokens_per_dollar"])
        self.assertIsNone(row["vs"]["h100_sxm"]["effective_cluster_cost_multiplier"])

    def test_receipt_declares_assumptions(self):
        rec = tco.tco_receipt([tco.tco_row(10.0, "gb10")], refs=["h100_sxm"])
        self.assertEqual(rec["schema"], "coreglass/tco/v1")
        self.assertEqual(rec["prov"], "modeled")
        self.assertEqual(rec["assumptions"]["amortization_hours"], 26280)


class EvalIntegration(unittest.TestCase):
    def _stream(self):
        runs = [{"label": "llm", "host": "h", "rc": 0,
                 "result": {"decode_tok_s": 45.0, "prefill_tok_s": 300.0},
                 "tokens": 10, "mem_samples": 0, "end_unix": 1.0}]
        rows = [{"label": "llm", "rtf": {}, "vram_drift": None}]
        return runs, rows, [], "h"

    def test_eval_receipt_without_tco_ref_uses_defaults(self):
        # omitted --tco-ref reaches eval_receipt as None: must fall back to
        # the H100/GB300 defaults, not TypeError on iterating None.
        out = evaluator.eval_receipt({"schema": "coreglass/eval/v1"},
                                     self._stream(), tco_device="apple_m2",
                                     tco_refs=None)
        row = out["tco"]["rows"][0]
        self.assertIn("h100_sxm", row["vs"])
        self.assertIn("gb300_nvl72", row["vs"])

    def test_eval_receipt_tolerates_a_run_without_label(self):
        runs, rows, skipped, host = self._stream()
        del runs[0]["label"]
        out = evaluator.eval_receipt({"schema": "coreglass/eval/v1"},
                                     (runs, rows, skipped, host),
                                     tco_device="apple_m2")
        self.assertIsNone(out["tco"]["rows"][0]["label"])

    def test_eval_receipt_stamps_tco_rows(self):
        out = evaluator.eval_receipt({"schema": "coreglass/eval/v1"},
                                     self._stream(), tco_device="apple_m2")
        block = out["tco"]
        self.assertEqual(block["prov"], "modeled")
        self.assertEqual(len(block["rows"]), 1)
        self.assertEqual(block["rows"][0]["tok_s"], 45.0)
        self.assertGreater(block["rows"][0]["vs"]["h100_sxm"]
                           ["effective_cluster_cost_multiplier"], 1)
        lines = evaluator.summary_lines(out)
        self.assertTrue(any(line.startswith("tco llm:") for line in lines))

    def test_eval_receipt_flags_empty_tco_block(self):
        out = evaluator.eval_receipt({"schema": "coreglass/eval/v1"},
                                     tco_device="apple_m2")
        self.assertEqual(out["tco"]["rows"], [])
        self.assertTrue(any("tco" in f for f in out["flags"]))


class Cli(unittest.TestCase):
    def test_tco_command_prints_and_emits_json(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["tco", "--tok-s", "45", "--device", "apple_m2"])
        line = buf.getvalue()
        self.assertIn("apple_m2", line)
        self.assertIn("tok/$", line)
        self.assertIn("h100_sxm x", line)

        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["tco", "--tok-s", "45", "--device", "apple_m2",
                  "--ref", "rx_9070", "--json"])
        rec = json.loads(buf.getvalue())
        self.assertEqual(rec["schema"], "coreglass/tco/v1")
        self.assertEqual(rec["refs"], ["rx_9070"])
        self.assertEqual(rec["rows"][0]["tok_s"], 45.0)

    def test_tco_command_rejects_bad_rate(self):
        buf = io.StringIO()
        with redirect_stdout(buf), self.assertRaises(SystemExit):
            main(["tco", "--tok-s", "0", "--device", "apple_m2"])


class CompareRefusesUnpricedRates(unittest.TestCase):
    """compare has no unpriced shape to yield (tco_row gives None fields): a
    rate it cannot price is a named refusal, never a ZeroDivisionError
    traceback and never a NaN-poisoned verdict."""

    def test_a_zero_before_rate_is_a_named_refusal(self):
        with self.assertRaisesRegex(ValueError, "before tok/s must be a finite positive number"):
            tco.compare(0.0, "apple_m2", 5.0, "apple_m2")

    def test_a_nan_after_rate_is_a_named_refusal_not_a_nan_verdict(self):
        with self.assertRaisesRegex(ValueError, "after tok/s must be a finite positive number"):
            tco.compare(5.0, "apple_m2", float("nan"), "apple_m2")

    def test_negative_and_non_numeric_rates_are_named_refusals(self):
        for before, after in ((-1.0, 5.0), ("fast", 5.0), (True, 5.0), (10 ** 400, 5.0), (5.0, 10 ** 400)):
            with self.assertRaisesRegex(ValueError, "must be a finite positive number"):
                tco.compare(before, "apple_m2", after, "apple_m2")

    def test_a_healthy_pair_still_compares(self):
        # 100 -> 200 tok/s on the same device: the after side prices at half
        # the cost per token, so the multiplier is 2.0 (same as main), and
        # the reading calls it faster.
        out = tco.compare(100.0, "apple_m2", 200.0, "apple_m2")
        self.assertEqual(out["multiplier"], 2.0)
        self.assertIn("faster", out["reading"])


if __name__ == "__main__":
    unittest.main()
