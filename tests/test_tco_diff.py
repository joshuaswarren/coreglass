import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import tco_diff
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
        self.assertEqual(tco_diff.device_key("Apple M4 Max"), "apple-silicon")
        self.assertEqual(tco_diff.device_key("apple silicon"), "apple-silicon")
        self.assertEqual(tco_diff.device_key("Intel Arc Pro B60"), "arc-b60")
        self.assertEqual(tco_diff.device_key("Radeon RX 9070 (gfx1201)"), "rx-9070")
        self.assertEqual(tco_diff.device_key("RTX 5060 Ti 16GB"), "rtx-5060-ti")
        self.assertEqual(tco_diff.device_key("NVIDIA GB10 (SM121)"), "gb10")
        self.assertEqual(tco_diff.device_key("DGX Spark"), "gb10")

    def test_longest_alias_wins(self):
        # "arc pro b60" must beat the shorter "b60"; "dgx spark" beats "spark".
        self.assertEqual(tco_diff.device_key("an Arc Pro B60 card"), "arc-b60")

    def test_unknown_device_keeps_its_own_slug(self):
        self.assertEqual(tco_diff.device_key("Frobnicate X9"), "frobnicate-x9")


class LoadReceipt(unittest.TestCase):
    def test_rows_keyed_and_derived(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = tco_diff.load_receipt(write(tmp, "r.json", receipt(FLEET, "base")))
        self.assertEqual(set(got["rows"]), {"apple-silicon", "arc-b60", "rx-9070",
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
        self.assertEqual(by_key["apple-silicon"]["status"], "removed")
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
                         ["apple-silicon", "arc-b60", "rx-9070", "rtx-5060-ti", "gb10"])


class Cli(unittest.TestCase):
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

    def test_bad_receipt_is_parser_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = write(tmp, "b.json", {"x": 1})
            with self.assertRaises(SystemExit) as cm:
                main(["tco-diff", bad, bad])
            self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
