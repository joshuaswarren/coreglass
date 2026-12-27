import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import eval as evaluator
from coreglass import tco, tco_diff, xray
from coreglass.__main__ import main


def receipt(devices, label="receipt"):
    return {"schema": "coreglass/tco/v1", "label": label, "devices": devices}


def write(tmp, name, data):
    p = Path(tmp) / name
    p.write_text(json.dumps(data))
    return str(p)


FLEET = [
    {"device": "Apple M4 Max", "price_usd": 3499, "decode_tok_s": 48.0, "watts": 60},
    {"device": "Intel Arc Pro B60", "price_usd": 500, "decode_tok_s": 40.0, "watts": 200},
    {"device": "AMD RX 9070", "price_usd": 550, "decode_tok_s": 55.0, "watts": 220},
    {"device": "RTX 5060 Ti", "price_usd": 429, "decode_tok_s": 61.0, "watts": 180},
    {"device": "DGX Spark GB10", "price_usd": 3999, "decode_tok_s": 59.0, "watts": 140},
]


class DeviceKey(unittest.TestCase):
    def test_fleet_aliases_normalize(self):
        self.assertEqual(tco_diff.device_key("Apple M4 Max"), "apple-m4-max")
        self.assertEqual(tco_diff.device_key("apple silicon"), "apple-silicon")
        self.assertEqual(tco_diff.device_key("Intel Arc Pro B60"), "arc-b60")
        self.assertEqual(tco_diff.device_key("Radeon RX 9070 (gfx1201)"), "rx-9070")
        self.assertEqual(tco_diff.device_key("RTX 5060 Ti 16GB"), "rtx-5060-ti")
        self.assertEqual(tco_diff.device_key("NVIDIA GB10 (SM121)"), "gb10")
        self.assertEqual(tco_diff.device_key("DGX Spark"), "gb10")

    def test_longest_alias_wins(self):
        # "arc pro b60" must beat the shorter "b60"; "dgx spark" beats "spark".
        self.assertEqual(tco_diff.device_key("an Arc Pro B60 card"), "arc-b60")

    def test_different_products_never_share_a_key(self):
        for name, want in (("Apple M1", "apple-m1"), ("apple_m5", "apple-m5"), ("m5-max", "apple-m5-max"),
                           ("Mac Studio (M1 Ultra)", "apple-m1-ultra"), ("Apple M5, 10 GPU cores", "apple-m5"),
                           ("AMD Radeon RX 9070 XT", "rx-9070-xt"), ("rx_9070", "rx-9070")):
            self.assertEqual(tco_diff.device_key(name), want, name)

    def test_unknown_device_keeps_its_own_slug(self):
        self.assertEqual(tco_diff.device_key("Frobnicate X9"), "frobnicate-x9")


class LoadReceipt(unittest.TestCase):
    def test_rows_keyed_and_derived(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = tco_diff.load_receipt(write(tmp, "r.json", receipt(FLEET, "base")))
        self.assertEqual(set(got["rows"]), {"apple-m4-max", "arc-b60", "rx-9070",
                                            "rtx-5060-ti", "gb10"})
        b60 = got["rows"]["arc-b60"]
        self.assertAlmostEqual(b60["tok_per_usd"], 40.0 / 500)
        self.assertAlmostEqual(b60["j_per_token"], 200 / 40.0)

    def test_missing_fields_stay_none_never_fabricated(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = tco_diff.load_receipt(write(tmp, "r.json", receipt(
                [{"device": "GB10"}])))
        row = got["rows"]["gb10"]
        self.assertIsNone(row["price_usd"])
        self.assertIsNone(row["tok_per_usd"])
        self.assertIsNone(row["j_per_token"])

    def test_rejects_non_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = write(tmp, "bad.json", {"schema": "coreglass/v1"})
            with self.assertRaises(tco_diff.ReceiptError):
                tco_diff.load_receipt(bad)


class Diff(unittest.TestCase):
    def test_regression_flags_and_worst(self):
        cand = [dict(d, decode_tok_s=d["decode_tok_s"]) for d in FLEET]
        cand[3]["decode_tok_s"] = 50.0   # RTX 5060 Ti falls 61 -> 50
        cand[2]["decode_tok_s"] = 60.0   # RX 9070 improves 55 -> 60
        b = {"label": "base", "rows": {r["key"]: r for r in
             map(lambda d: tco_diff._device_row(d, "b"), FLEET)}}
        c = {"label": "cand", "rows": {r["key"]: r for r in
             map(lambda d: tco_diff._device_row(d, "c"), cand)}}
        report = tco_diff.diff(b, c)
        by_key = {r["key"]: r for r in report["rows"]}
        self.assertEqual(by_key["rtx-5060-ti"]["status"], "regressed")
        self.assertEqual(by_key["rx-9070"]["status"], "improved")
        self.assertEqual(by_key["gb10"]["status"], "flat")
        self.assertAlmostEqual(report["worst_regression_pct"], (50.0 - 61.0) / 61.0 * 100, places=3)
        self.assertFalse(report["ok"])

    def test_new_and_removed_devices(self):
        b = {"label": "b", "rows": {r["key"]: r for r in
             map(lambda d: tco_diff._device_row(d, "b"), FLEET[:2])}}
        c = {"label": "c", "rows": {r["key"]: r for r in
             map(lambda d: tco_diff._device_row(d, "c"), FLEET[1:3])}}
        report = tco_diff.diff(b, c)
        by_key = {r["key"]: r for r in report["rows"]}
        self.assertEqual(by_key["apple-m4-max"]["status"], "removed")
        self.assertEqual(by_key["rx-9070"]["status"], "new")
        self.assertEqual(by_key["arc-b60"]["status"], "flat")
        self.assertTrue(report["ok"])

    def test_unpriced_rows_diff_on_throughput(self):
        dev = [{"device": "GB10", "decode_tok_s": 59.0}]
        b = {"label": "b", "rows": {r["key"]: r for r in
             map(lambda d: tco_diff._device_row(d, "b"), dev)}}
        c = {"label": "c", "rows": {r["key"]: r for r in
             map(tco_diff._device_row,
                 [{"device": "GB10", "decode_tok_s": 50.0}], ["c"])}}
        report = tco_diff.diff(b, c)
        row = report["rows"][0]
        self.assertEqual(row["status"], "regressed")
        self.assertIsNone(row["deltas"]["tok_per_usd_pct"])
        self.assertLess(row["deltas"]["decode_tok_s_pct"], 0)

    def test_fleet_order(self):
        report = tco_diff.diff(
            {"label": "b", "rows": {r["key"]: r for r in map(lambda d: tco_diff._device_row(d, "b"), FLEET)}},
            {"label": "c", "rows": {r["key"]: r for r in map(lambda d: tco_diff._device_row(d, "c"), FLEET)}})
        self.assertEqual([r["key"] for r in report["rows"]],
                         ["apple-m4-max", "arc-b60", "rx-9070", "rtx-5060-ti", "gb10"])


M1 = {"device": "Apple M1", "price_usd": 400, "decode_tok_s": 20}
M5_MAX = {"device": "Apple M5 Max", "price_usd": 3500, "decode_tok_s": 100}


class DistinctMachines(unittest.TestCase):
    def load(self, *devices):
        with tempfile.TemporaryDirectory() as tmp:
            return tco_diff.load_receipt(write(tmp, "r.json", receipt(list(devices))))

    def test_two_apple_chips_both_survive(self):
        self.assertEqual(list(self.load(M1, M5_MAX)["rows"]), ["apple-m1", "apple-m5-max"])

    def test_one_chip_is_not_the_baseline_of_another(self):
        report = tco_diff.diff(self.load(M1), self.load(M5_MAX))
        self.assertEqual([r["status"] for r in report["rows"]], ["removed", "new"])
        self.assertIsNone(report["worst_regression_pct"])
        self.assertEqual(report["compared"], 0)
        self.assertFalse(report["ok"])  # nothing was compared, so nothing passed

    def test_a_repeated_device_is_kept_and_paired_in_order(self):
        slow = dict(M1, decode_tok_s=10)
        report = tco_diff.diff(self.load(M1, M1), self.load(M1, slow))
        self.assertEqual([(r["device"], r["status"]) for r in report["rows"]],
                         [("Apple M1", "flat"), ("Apple M1 #2", "regressed")])


class CoreglassReceipts(unittest.TestCase):
    """What `tco`, `eval --device` and `xray --device` write, `tco-diff` reads."""

    def load(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            return tco_diff.load_receipt(write(tmp, "r.json", data))

    def tco(self, *rates, device="gb10", **kw):
        rows = [{"label": label, **tco.tco_row(rate, device, **kw)} for label, rate in rates]
        return self.load(tco.tco_receipt(rows, **kw))

    def test_modeled_rows_compare_on_tokens_per_dollar(self):
        report = tco_diff.diff(self.tco(("decode", 60.0), ("prefill", 900.0)),
                               self.tco(("decode", 45.0), ("prefill", 990.0)))
        self.assertEqual(report["cost_basis"], "hourly")
        self.assertEqual(report["compared"], 2)
        self.assertEqual([(r["key"], r["status"]) for r in report["rows"]],
                         [("gb10/decode", "regressed"), ("gb10/prefill", "improved")])
        self.assertAlmostEqual(report["worst_regression_pct"], -25.0, places=3)
        text = tco_diff.markdown(report)
        self.assertIn("base tokens/$", text)
        self.assertNotIn("tok/s per $", text)

    def test_a_price_list_is_labeled_as_rate_per_dollar_of_price(self):
        side = self.load(receipt(FLEET))
        self.assertIn("base tok/s per $", tco_diff.markdown(tco_diff.diff(side, side)))

    def test_xray_report_is_read_from_its_tco_block(self):
        report = xray.build_report([{"tool": "demo", "kind": "k", "headroom": [], "flags": [],
                                     "meta": {"device": "GB10"}, "attribution": [
                                         {"component": "gpu", "label": "decode", "value": 50.0,
                                          "unit": "tok/s", "src": "mem:demo", "prov": "measured"}]}], [])
        self.assertEqual(report["devices"], ["GB10"])  # names only: this used to load as zero devices
        self.assertEqual(self.load(report)["rows"]["gb10/decode"]["decode_tok_s"], 50.0)

    def test_eval_receipt_is_read_from_its_tco_block(self):
        run = {"label": "llm", "result": {"decode_tok_s": 45.0}}
        got = evaluator.eval_receipt({"schema": "coreglass/eval/v1"}, ([run], [], [], "h"), tco_device="apple_m2")
        self.assertEqual(self.load(got)["rows"]["apple-m2/llm"]["decode_tok_s"], 45.0)

    def test_a_changed_cost_model_is_not_a_regression(self):
        report = tco_diff.diff(self.tco(("decode", 60.0)), self.tco(("decode", 63.0), amort_hours=8760))
        self.assertEqual(report["rows"][0]["status"], "improved")
        self.assertLess(report["rows"][0]["deltas"]["tokens_per_dollar_pct"], 0)
        self.assertIn("judged on tok/s", report["notes"][0])

    def test_a_price_list_against_modeled_rows_is_judged_on_rate(self):
        price = self.load(receipt([{"device": "GB10", "price_usd": 3999, "decode_tok_s": 60.0}]))
        report = tco_diff.diff(price, self.tco((None, 50.0)))
        self.assertEqual((report["cost_basis"], report["metric"]), ("mixed", "decode_tok_s"))
        self.assertAlmostEqual(report["worst_regression_pct"], -100 / 6, places=3)
        self.assertIn("price devices differently", tco_diff.markdown(report))

    def test_receipts_without_any_device_are_refused(self):
        for data in ({"devices": ["Apple M5"]}, {"devices": []}, {"tco": {"rows": []}}, [], {"rows": [{"device": "gb10"}]}):
            with self.assertRaises(tco_diff.ReceiptError):
                self.load(data)


class Cli(unittest.TestCase):
    def test_gate_fails_when_it_compared_nothing(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "b.json", receipt(FLEET[:1]))
            c = write(tmp, "c.json", receipt(FLEET[1:2]))
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                main(["tco-diff", b, c])  # without a gate it is only a report
                with self.assertRaises(SystemExit) as cm:
                    main(["tco-diff", b, c, "--fail-on-regression", "50"])
        self.assertEqual(cm.exception.code, 3)
        self.assertIn("checked nothing", err.getvalue())

    def test_markdown_and_json(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "b.json", receipt(FLEET, "base"))
            c = write(tmp, "c.json", receipt(FLEET, "cand"))
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["tco-diff", b, c])
            text = buf.getvalue()
            self.assertIn("| device | base tok/s |", text)
            self.assertIn("RTX 5060 Ti", text)
            self.assertIn("worst regression: none", text)
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["tco-diff", b, c, "--json"])
            report = json.loads(buf.getvalue())
            self.assertEqual(report["schema"], "coreglass/tco-diff/v1")
            self.assertTrue(report["ok"])

    def test_fail_on_regression_exit_3(self):
        import io
        from contextlib import redirect_stdout
        cand = [dict(d) for d in FLEET]
        cand[4]["decode_tok_s"] = 40.0   # GB10 falls 59 -> 40 = -32%
        with tempfile.TemporaryDirectory() as tmp:
            b = write(tmp, "b.json", receipt(FLEET, "base"))
            c = write(tmp, "c.json", receipt(cand, "cand"))
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    main(["tco-diff", b, c, "--fail-on-regression", "10"])
                self.assertEqual(cm.exception.code, 3)
                # a looser gate still passes
                main(["tco-diff", b, c, "--fail-on-regression", "40"])

    def test_gate_checks_unrounded_regression(self):
        import io
        from contextlib import redirect_stdout

        for rate, threshold, fails in ((94.99996, "5", True), (95, "5", False),
                                       (95.00004, "5", False), (93, "7", False), (99.99996, "0", True)):
            with self.subTest(rate=rate, threshold=threshold), tempfile.TemporaryDirectory() as tmp:
                b = write(tmp, "b.json", receipt([{"device": "GB10", "decode_tok_s": 100}]))
                c = write(tmp, "c.json", receipt([{"device": "GB10", "decode_tok_s": rate}]))
                out = io.StringIO()
                args = ["tco-diff", b, c, "--json", "--fail-on-regression", threshold]
                with redirect_stdout(out):
                    if fails:
                        with self.assertRaises(SystemExit) as caught:
                            main(args)
                        self.assertEqual(caught.exception.code, 3)
                    else:
                        main(args)
                self.assertAlmostEqual(json.loads(out.getvalue())["worst_regression_pct"], rate - 100, places=9)

    def test_bad_receipt_is_parser_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = write(tmp, "b.json", {"x": 1})
            with self.assertRaises(SystemExit) as cm:
                main(["tco-diff", bad, bad])
            self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
