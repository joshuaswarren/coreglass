"""Throughput-per-dollar TCO multipliers in `coreglass xray` reports (WB #228).

Every measured tok/s row in an xray report keeps its raw rate at `prov:
measured` and gains a modeled `tco` object (tokens-per-dollar plus the
effective cluster-cost multiplier against each reference); the report adds a
top-level `coreglass/tco/v1` receipt that states the assumptions once. Hardware
profiles (Apple Silicon, Arc Pro B60, RX 9070/7600, GB10, RTX 5060 Ti) resolve
through `tco.device_for_profile`; an unknown profile or a zero rate never gets
a multiplier fabricated for it.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import tco, xray, xray_schema
from coreglass.__main__ import main

LLMPROBE = {
    "schema": "cuda-xray-llmprobe/1",
    "ok": True,
    "status": "CANDIDATE_FASTER",
    "mode": "same-model",
    "primary_metric": "decode_tok_s",
    "blocks": 4,
    "per_block_metrics": {
        "wall_ms": {"baseline": [5000.0, 5010.0, 4990.0, 5005.0],
                    "candidate": [4500.0, 4510.0, 4490.0, 4500.0]},
        "ttft_ms": {"baseline": [200.0, 210.0, 195.0, 205.0],
                    "candidate": [180.0, 175.0, 185.0, 180.0]},
        "decode_tok_s": {"baseline": [100.0, 101.0, 99.0, 100.5],
                         "candidate": [110.0, 111.0, 109.0, 110.5]},
    },
    "primary_stats": {"geom_speedup_pct": 10.04, "geom_speedup_pct_exact": 10.0432,
                      "p_value": 0.001, "holm_significant": True},
    "drift": {"ok": True, "violations": []},
    "output_parity": {"all_match": True, "mismatched_prompts": []},
    "generation_samples": {
        "baseline": ["The kernel launches on the default stream and the copy overlaps compute."],
        "candidate": ["The kernel launches on the default stream while the copy overlaps compute."],
    },
}


def _write(tmp, name, obj):
    path = Path(tmp) / name
    path.write_text(json.dumps(obj))
    return path


def _rate_record(value, device=None, unit="tok/s"):
    meta = {"device": device} if device else {}
    return {"tool": "demo", "kind": "k", "attribution": [
        {"component": "gpu", "label": "decode", "value": value, "unit": unit,
         "src": "mem:demo", "prov": "measured"}],
        "headroom": [], "flags": [], "meta": meta}


class ProfileMapping(unittest.TestCase):
    def test_profile_names_and_stems_map_to_device_keys(self):
        pairs = [
            ("Apple M5", "apple_m5"), ("apple_m5", "apple_m5"),
            ("Apple M1", "apple_m1"), ("Apple M2", "apple_m2"),
            ("Intel Arc Pro B60", "arc_b60"), ("b60", "arc_b60"),
            ("AMD Radeon RX 9070", "rx_9070"), ("rx9070", "rx_9070"), ("rx_9070", "rx_9070"),
            ("AMD Radeon RX 7600", "rx_7600"), ("rx7600", "rx_7600"),
            ("NVIDIA DGX Spark GB10", "gb10"), ("gb10", "gb10"),
            ("NVIDIA GeForce RTX 5060 Ti", "rtx_5060_ti"),
            ("rtx 5060 ti", "rtx_5060_ti"), ("rtx5060ti", "rtx_5060_ti"),
            ("h100_sxm", "h100_sxm"), ("gb300_nvl72", "gb300_nvl72"),
            ("NVIDIA H100 SXM", "h100_sxm"), ("GB300 NVL72", "gb300_nvl72"),
            ("Apple M1 Ultra", "apple_m1_ultra"), ("m1-ultra", "apple_m1_ultra"),
            ("Apple M5 Max", "apple_m5_max"), ("m5-max", "apple_m5_max"), ("Apple M4 Pro", "apple_m4_pro"),
        ]
        for name, want in pairs:
            self.assertEqual(tco.device_for_profile(name), want, name)

    def test_every_cost_table_device_resolves_from_its_own_key(self):
        for key in tco.device_names():
            self.assertEqual(tco.device_for_profile(key), key)
            self.assertEqual(tco.device_for_profile(key.replace("_", " ")), key)

    def test_unknown_profiles_resolve_to_none(self):
        for name in ("NVIDIA GeForce RTX 3090", "RTX 4090", "rtx3090", "", " ", None, "some laptop"):
            self.assertIsNone(tco.device_for_profile(name), repr(name))

    def test_unpriced_variants_resolve_to_none_not_a_family_price(self):
        # A tier or card variant without an entry of its own is not the machine
        # the family entry prices; borrowing that price would inflate the
        # multipliers. Apple gives no wall power for the laptop-only chips.
        for name in ("Apple M1 Pro", "m1-pro", "Apple M3 Pro", "Apple M3 Max", "m3-max",
                     "Mac Studio (M1 Ultra)", "Apple M4 Ultra", "Apple M5 Max Pro",
                     "NVIDIA H100 PCIe", "NVIDIA H100 NVL", "h100", "GB300", "NVIDIA GB200 NVL72"):
            self.assertIsNone(tco.device_for_profile(name), name)

    def test_bundled_profiles_agree_between_display_name_and_stem(self):
        profiles = Path(__file__).resolve().parents[1] / "coreglass" / "profiles"
        paths = sorted(profiles.glob("*.json"))
        self.assertTrue(paths)
        unpriced = {"rtx3090"}  # the cost table prices no such card
        for path in paths:
            name = json.loads(path.read_text()).get("name")
            by_name = tco.device_for_profile(name)
            by_stem = tco.device_for_profile(path.stem)
            self.assertEqual(by_name, by_stem, path.stem)
            if path.stem in unpriced:
                self.assertIsNone(by_name, path.stem)
            else:
                self.assertIsNotNone(by_name, name)


class XrayTcoAttachment(unittest.TestCase):
    def test_tok_s_rows_get_modeled_multipliers_alongside_raw_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            rep = xray.ingest([p], device="rx9070")
        rates = [a for a in rep["attribution"] if a["unit"] == "tok/s"]
        self.assertEqual([r["label"] for r in rates],
                         ["baseline decode_tok_s", "candidate decode_tok_s"])
        self.assertEqual([r["value"] for r in rates], [100.25, 110.25])
        # the raw rate stays measured; only the multiplier is modeled
        self.assertEqual([r["prov"] for r in rates], ["measured", "measured"])
        for row in rates:
            modeled = row["tco"]
            self.assertEqual(modeled["prov"], "modeled")
            self.assertEqual(modeled["device"], "rx_9070")
            self.assertEqual(modeled["tok_s"], row["value"])
            want = tco.tco_row(row["value"], "rx_9070")
            self.assertEqual(modeled["tokens_per_dollar"], want["tokens_per_dollar"])
            self.assertEqual(modeled["vs"], want["vs"])
            self.assertGreater(
                modeled["vs"]["h100_sxm"]["effective_cluster_cost_multiplier"], 1)
        for row in rep["attribution"]:
            if row["unit"] != "tok/s":
                self.assertNotIn("tco", row)

        block = rep["tco"]
        self.assertEqual(block["schema"], "coreglass/tco/v1")
        self.assertEqual(block["prov"], "modeled")
        self.assertEqual(block["refs"], list(tco.DEFAULT_REFS))
        self.assertEqual([r["label"] for r in block["rows"]],
                         ["baseline decode_tok_s", "candidate decode_tok_s"])
        self.assertEqual([r["device"] for r in block["rows"]], ["rx_9070", "rx_9070"])
        self.assertEqual([r["src"] for r in block["rows"]], [str(p), str(p)])
        self.assertEqual(xray_schema.report_findings(rep), [])

    def test_refs_and_cost_assumptions_flow_into_the_multipliers(self):
        kw = {"amort_hours": tco.AMORTIZATION_HOURS * 2, "usd_per_kwh": 0.30}
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            rep = xray.ingest([p], device="rx9070", refs=["rx_7600"], tco_kw=kw)
        block = rep["tco"]
        self.assertEqual(block["refs"], ["rx_7600"])
        self.assertEqual(block["assumptions"]["amortization_hours"], kw["amort_hours"])
        self.assertEqual(block["assumptions"]["usd_per_kwh"], kw["usd_per_kwh"])
        row = block["rows"][0]
        self.assertIn("rx_7600", row["vs"])
        self.assertNotIn("h100_sxm", row["vs"])
        want = tco.tco_row(100.25, "rx_9070", refs=["rx_7600"], **kw)
        self.assertEqual(row["cost_per_hour_usd"], want["cost_per_hour_usd"])
        self.assertEqual(row["vs"]["rx_7600"], want["vs"]["rx_7600"])

    def test_unknown_device_is_refused_not_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            with self.assertRaises(ValueError):
                xray.ingest([p], device="RTX 4090")

    def test_receipt_metadata_resolves_profile_when_device_omitted(self):
        rep = xray.build_report([_rate_record(50.0, device="Apple M5")], [])
        self.assertEqual(rep["tco"]["rows"][0]["device"], "apple_m5")
        self.assertEqual(rep["attribution"][0]["tco"]["device"], "apple_m5")

    def test_unpriced_variant_or_host_metadata_gets_no_multiplier(self):
        # "Apple M3 Max" is an unpriced tier and "m2" as host is only where
        # the run happened: neither may borrow a base-machine price.
        variant = xray.build_report([_rate_record(50.0, device="Apple M3 Max")], [])
        self.assertNotIn("tco", variant)
        rec = _rate_record(50.0)
        rec["meta"] = {"host": "m2"}
        hosted = xray.build_report([rec], [])
        self.assertNotIn("tco", hosted)
        self.assertNotIn("tco", hosted["attribution"][0])

    def test_no_device_means_no_tco_block(self):
        rep = xray.build_report([_rate_record(50.0)], [])
        self.assertNotIn("tco", rep)
        self.assertNotIn("tco", rep["attribution"][0])

    def test_zero_or_non_rate_rows_stay_unpriced(self):
        zero = xray.build_report([_rate_record(0.0)], [], device="gb10")
        self.assertEqual(zero["tco"]["rows"], [])
        self.assertNotIn("tco", zero["attribution"][0])
        self.assertTrue(any("tco block is empty" in f for f in zero["flags"]))

        # a tok-looking label with a non-rate unit is never priced as tok/s
        ms = xray.build_report([_rate_record(12.5, unit="ms")], [], device="gb10")
        self.assertEqual(ms["tco"]["rows"], [])
        self.assertNotIn("tco", ms["attribution"][0])

    def test_stale_inline_tco_does_not_survive_a_rebuild(self):
        rec = _rate_record(50.0, device="GB10")
        first = xray.build_report([rec], [])
        self.assertEqual(first["attribution"][0]["tco"]["device"], "gb10")
        rec["meta"] = {}
        second = xray.build_report([rec], [])
        self.assertNotIn("tco", second)
        self.assertNotIn("tco", second["attribution"][0])


class XrayTcoRendering(unittest.TestCase):
    def test_markdown_prints_multipliers_next_to_raw_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            rep = xray.ingest([p], device="gb10")
        md = xray.markdown(rep)
        self.assertIn("## Throughput per dollar (modeled)", md)
        row = rep["tco"]["rows"][0]
        mult = row["vs"]["h100_sxm"]["effective_cluster_cost_multiplier"]
        self.assertIn(f"x{mult:g}", md)
        self.assertIn("100.25 tok/s", md)
        self.assertIn("at the same tok/s, so a multiplier is a cost-per-hour ratio", md)
        self.assertIn("gb10", md)

    def test_markdown_without_tco_is_unchanged(self):
        rep = xray.build_report([_rate_record(50.0)], [])
        self.assertNotIn("Throughput per dollar", xray.markdown(rep))

    def test_summary_carries_the_tco_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            rep = xray.ingest([p], device="arc_b60")
        summary = xray.summarize(rep, top=2)
        self.assertEqual(summary["tco"], rep["tco"])
        self.assertNotIn("tco", xray.summarize(xray.build_report([_rate_record(50.0)], [])))


class XrayDiffTco(unittest.TestCase):
    """`xray --diff`: tokens per dollar next to tok/s, from rates measured on both sides."""

    def side(self, value, device=None, **kw):
        return xray.build_report([_rate_record(value, device=device, **kw)], [])

    def test_a_faster_card_can_cost_more_per_token(self):
        d = xray.diff(self.side(60.0), self.side(90.0), devices=("Apple M5", "rx9070"))
        row = d["tco"]["rows"][0]
        self.assertEqual((row["before"]["device"], row["after"]["device"]), ("apple_m5", "rx_9070"))
        self.assertEqual((row["before"]["tok_s"], row["after"]["tok_s"]), (60.0, 90.0))
        self.assertEqual(row["tok_s_pct"], 50.0)
        want = 1.5 * tco.cost_per_hour_usd("apple_m5") / tco.cost_per_hour_usd("rx_9070")
        self.assertAlmostEqual(row["multiplier"], want, places=4)
        self.assertLess(want, 1)
        self.assertEqual(row["reading"], "faster, fewer tokens per $")
        self.assertIn("| decode | apple_m5 -> rx_9070 | 60 -> 90 | +50% |", xray.diff_markdown(d))

    def test_the_same_rate_on_two_devices_is_still_priced(self):
        # the rate row did not move, so it is absent from the ranked deltas
        d = xray.diff(self.side(60.0), self.side(60.0), devices=("gb10", "arc_b60"))
        self.assertEqual(d["deltas"], [])
        self.assertEqual(d["tco"]["rows"][0]["reading"], "same speed, more tokens per $")

    def test_one_device_moves_with_the_rate(self):
        row = xray.diff(self.side(50.0), self.side(40.0), devices=("gb10", "gb10"))["tco"]["rows"][0]
        self.assertEqual((row["tok_s_pct"], row["tokens_per_dollar_pct"]), (-20.0, -20.0))
        self.assertEqual(row["reading"], "slower, fewer tokens per $")

    def test_devices_come_from_the_receipts_when_not_named(self):
        d = xray.diff(self.side(60.0, "Apple M5"), self.side(60.0, "GB10"))
        self.assertEqual(d["tco"]["rows"][0]["after"]["device"], "gb10")

    def test_a_side_without_a_known_device_is_said_not_guessed(self):
        d = xray.diff(self.side(60.0, "Apple M5"), self.side(90.0, "Apple M3 Max"))
        self.assertEqual((d["tco"]["rows"], d["tco"]["unpriced"]), ([], 1))
        self.assertIn("--device BEFORE --device AFTER", xray.diff_markdown(d))

    def test_apple_tiers_are_priced_and_say_what_the_price_is(self):
        d = xray.diff(self.side(60.0, "Apple M1 Ultra"), self.side(60.0, "Apple M5 Max"))
        self.assertEqual(d["tco"]["assumptions"]["devices"]["apple_m5_max"],
                         {"price_usd": 2499.0, "watts": 200.0,
                          "basis": "US launch price of the base Mac Studio (2026), Apple's maximum wall power"})
        self.assertIn("US launch price of the base Mac", xray.diff_markdown(d))
        d = xray.diff(self.side(60.0, "GB10"), self.side(60.0, "GB10"))
        self.assertNotIn("launch price", xray.diff_markdown(d))

    def test_no_device_leaves_the_diff_as_it_was(self):
        d = xray.diff(self.side(60.0), self.side(90.0))
        self.assertNotIn("tco", d)
        self.assertNotIn("per dollar", xray.diff_markdown(d))

    def test_repeated_rates_are_not_summed_into_a_price(self):
        twice = xray.build_report([_rate_record(60.0), _rate_record(70.0)], [])
        d = xray.diff(twice, twice, devices=("gb10", "gb10"))
        self.assertEqual((d["tco"]["rows"], d["tco"]["unpriced"]), ([], 1))

    def test_saved_reports_are_repriced_under_one_set_of_assumptions(self):
        old = xray.build_report([_rate_record(60.0, "GB10")], [], tco_kw={"amort_hours": 100})
        d = xray.diff(old, self.side(60.0, "GB10"), tco_kw={"amort_hours": 8760})
        self.assertEqual(d["tco"]["assumptions"]["amortization_hours"], 8760)
        self.assertEqual(d["tco"]["rows"][0]["multiplier"], 1.0)

    def test_price_never_trips_the_measured_gate(self):
        d = xray.diff(self.side(60.0), self.side(66.0), devices=("apple_m1", "gb10"))
        self.assertLess(d["tco"]["rows"][0]["multiplier"], 1)
        self.assertIsNone(xray.diff_gate(d))

    def test_top_bounds_the_rows_and_says_so(self):
        def side(k):
            rec = _rate_record(10.0)
            rec["attribution"] = [dict(rec["attribution"][0], label=f"run {i}", value=10.0 + k * i) for i in range(4)]
            return xray.build_report([rec], [])
        d = xray.diff(side(0), side(5), top=2, devices=("gb10", "gb10"))
        self.assertEqual([r["label"] for r in d["tco"]["rows"]], ["run 3", "run 2"])  # largest move first
        self.assertEqual(d["tco"]["matched"], 4)
        self.assertIn("2 more rows not shown", xray.diff_markdown(d))


class XrayTcoCli(unittest.TestCase):
    def test_device_flag_accepts_profile_name_and_emits_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main(["xray", str(p), "--device", "Intel Arc Pro B60", "--json"])
            rep = json.loads(buf.getvalue())
        self.assertEqual(rep["tco"]["rows"][0]["device"], "arc_b60")
        self.assertEqual(rep["attribution"][0]["tco"]["device"], "arc_b60")

    def test_device_flag_markdown_shows_the_multiplier_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main(["xray", str(p), "--device", "rx9070", "--tco-ref", "rx_7600"])
        out = buf.getvalue()
        self.assertIn("## Throughput per dollar (modeled)", out)
        self.assertIn("vs rx_7600", out)
        self.assertNotIn("vs h100_sxm", out)

    def test_summary_cli_includes_tco(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main(["xray", str(p), "--device", "gb10", "--summary"])
            summary = json.loads(buf.getvalue())
        self.assertEqual(summary["tco"]["rows"][0]["device"], "gb10")

    def test_diff_takes_one_device_or_a_before_and_after_pair(self):
        def run(*argv):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                main(["xray", *argv])
            return buf.getvalue()
        with tempfile.TemporaryDirectory() as tmp:
            p = str(_write(tmp, "llmprobe.json", LLMPROBE))
            d = json.loads(run("--diff", p, p, "--device", "gb10", "--device", "rx9070", "--usd-per-kwh", "0"))
            self.assertEqual(d["tco"]["assumptions"]["usd_per_kwh"], 0.0)
            self.assertEqual({(r["before"]["device"], r["after"]["device"]) for r in d["tco"]["rows"]},
                             {("gb10", "rx_9070")})
            d = json.loads(run("--diff", p, p, "--device", "gb10"))
            self.assertEqual(d["tco"]["rows"][0]["reading"], "same speed, same tokens per $")
            pair = ["--device", "gb10", "--device", "rx9070"]
            for bad in ([p, *pair], ["--diff", p, p, *pair, "--device", "b60"],
                        ["--diff", p, p, "--device", "m3-max"], ["--diff", p, p, "--tco-ref", "gb10"]):
                with self.assertRaises(SystemExit) as cm:
                    run(*bad)
                self.assertEqual(cm.exception.code, 2, bad)

    def test_unknown_device_flag_is_a_parser_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            for device in ("rtx3090", "m3-max", "Apple M3 Max", "NVIDIA H100 PCIe"):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["xray", str(p), "--device", device])

    def test_cost_assumption_flags_are_validated_at_the_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "llmprobe.json", LLMPROBE)
            for flag in (["--amortization-hours", "0"], ["--amortization-hours", "-100"],
                         ["--usd-per-kwh", "-1"], ["--usd-per-kwh", "nan"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["xray", str(p), "--device", "gb10", *flag])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main(["xray", str(p), "--device", "gb10", "--amortization-hours", "1",
                      "--usd-per-kwh", "0", "--json"])
            rep = json.loads(buf.getvalue())
        self.assertEqual(rep["tco"]["assumptions"]["amortization_hours"], 1)
        self.assertEqual(rep["tco"]["assumptions"]["usd_per_kwh"], 0.0)

    def test_cost_model_rejects_nonsense_assumptions(self):
        for kw in ({"amort_hours": 0}, {"amort_hours": -1}, {"usd_per_kwh": -0.1}):
            with self.assertRaises(ValueError):
                tco.cost_per_hour_usd("gb10", **kw)
        self.assertGreater(tco.cost_per_hour_usd("gb10", amort_hours=1, usd_per_kwh=0), 0)


class XrayTcoSchema(unittest.TestCase):
    def test_tco_block_and_inline_row_are_validated(self):
        rep = xray.build_report([_rate_record(50.0, device="GB10")], [])
        self.assertEqual(xray_schema.report_findings(rep), [])
        bad = json.loads(json.dumps(rep))
        bad["tco"]["rows"][0]["device"] = "rtx_9999"
        bad["tco"]["rows"][0]["prov"] = "measured"
        bad["attribution"][0]["tco"]["prov"] = "measured"
        paths = {f["path"] for f in xray_schema.report_findings(bad)
                 if f["severity"] == xray_schema.ERROR}
        self.assertIn("$.tco.rows[0].device", paths)
        self.assertIn("$.tco.rows[0].prov", paths)
        self.assertIn("$.attribution[0].tco.prov", paths)


if __name__ == "__main__":
    unittest.main()
