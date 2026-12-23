"""Workbook #304: ANEMLL Forge profile parser & comparison — M2 Max (#26) vs M5 Max (#27)."""
import json
import unittest

from coreglass import forge_profile

# Trimmed real-shape rows from Anemll/anemll-forge#26 (M2 Max 96 GB) and #27
# (M5 Max 128 GB), privacy-sanitized: no hostnames, no personal paths.
M2_MAX = {
    "schema_version": 1,
    "timestamp_utc": "2026-12-20T00:00:00Z",
    "system": {"chip": "Apple M2 Max", "ram_gb": 96, "macos": "27.0", "gpu_name": "Apple M2 Max"},
    "build": {"repo_commit": "52bb343"},
    "decode": [
        {"case": "c11_fp16_mtp5", "prompt": "c11", "kv_fmt": "fp16", "mtp": 5, "tag": "RUN2_WARM",
         "decode_tok_s": 130.5, "med_cyc_ms": 24.8, "mtp_ms_per_cyc": 2.8, "accept_pct": 59.2,
         "committed_tok_per_cyc": 3.11, "thermal": "nominal"},
        {"case": "c11_fp16_mtp5", "prompt": "c11", "kv_fmt": "fp16", "mtp": 5, "tag": "RUN1_COLD",
         "decode_tok_s": 109.91, "med_cyc_ms": 27.7, "mtp_ms_per_cyc": 3.6, "accept_pct": 55.0,
         "committed_tok_per_cyc": 3.0, "thermal": "fair"},
    ],
    "prefill": [
        {"case": "prefill4k_fp16_i8_15", "kv_fmt": "fp16", "i8_prefill": 15, "tag": "RUN2_WARM",
         "prompt_tokens": 4067, "prefill_ms": 3342.0, "prefill_tok_s": 1216.92,
         "post_prefill_decode_tok_s": 145.08, "passkey": "PASS", "thermal": "nominal"},
        {"case": "prefill16k_fp16_i8def", "kv_fmt": "fp16", "i8_prefill": None, "tag": "RUN2_WARM",
         "prompt_tokens": 15134, "prefill_ms": 14865.7, "prefill_tok_s": 1018.0,
         "post_prefill_decode_tok_s": 147.4, "passkey": "PASS", "thermal": "nominal"},
        {"case": "prefill64k_fp16_i8_15", "kv_fmt": "fp16", "i8_prefill": 15, "tag": "RUN1_COLD",
         "prompt_tokens": 63332, "prefill_ms": 79094.6, "prefill_tok_s": 800.7,
         "post_prefill_decode_tok_s": 96.3, "passkey": "PASS", "thermal": "fair"},
        {"case": "prefill64k_fp16_i8def", "kv_fmt": "fp16", "i8_prefill": None, "tag": "RUN2_WARM",
         "prompt_tokens": 63332, "prefill_ms": 67134.0, "prefill_tok_s": 943.4,
         "post_prefill_decode_tok_s": 117.5, "passkey": "PASS", "thermal": "nominal"},
    ],
    "gpu_profiles": {"mtp_stages": {"eh_proj": {"us": 76.1}, "qkv": {"us": 50.1}}},
}

M5_MAX = {
    "schema_version": 1,
    "timestamp_utc": "2026-12-21T00:00:00Z",
    "system": {"chip": "Apple M5 Max", "ram_gb": 128, "macos": "27.2", "gpu_name": "Apple M5 Max"},
    "build": {"repo_commit": "52bb343"},
    "decode": [
        {"case": "c11_fp16_mtp5", "prompt": "c11", "kv_fmt": "fp16", "mtp": 5, "tag": "RUN2_WARM",
         "decode_tok_s": 254.72, "med_cyc_ms": 12.6, "mtp_ms_per_cyc": 2.2, "accept_pct": 57.2,
         "committed_tok_per_cyc": 3.15, "thermal": "nominal"},
    ],
    "prefill": [
        {"case": "prefill4k_fp16_i8_15", "kv_fmt": "fp16", "i8_prefill": 15, "tag": "RUN2_WARM",
         "prompt_tokens": 4067, "prefill_ms": 726.3, "prefill_tok_s": 5599.51,
         "post_prefill_decode_tok_s": 339.77, "passkey": "PASS", "thermal": "nominal"},
        {"case": "prefill16k_fp16_i8def", "kv_fmt": "fp16", "i8_prefill": None, "tag": "RUN2_WARM",
         "prompt_tokens": 15134, "prefill_ms": 3108.0, "prefill_tok_s": 4868.0,
         "post_prefill_decode_tok_s": 332.0, "passkey": "PASS", "thermal": "nominal"},
        {"case": "prefill64k_fp16_i8def", "kv_fmt": "fp16", "i8_prefill": None, "tag": "RUN2_WARM",
         "prompt_tokens": 63332, "prefill_ms": 13500.0, "prefill_tok_s": 4691.0,
         "post_prefill_decode_tok_s": 320.0, "passkey": "PASS", "thermal": "nominal"},
    ],
}


class Parse(unittest.TestCase):
    def test_validate_accepts_real_shape(self):
        data = forge_profile.validate(json.loads(json.dumps(M2_MAX)))
        self.assertEqual(data["build"]["repo_commit"], "52bb343")

    def test_validate_rejects_missing_decode(self):
        bad = json.loads(json.dumps(M2_MAX))
        del bad["decode"]
        with self.assertRaises(forge_profile.ProfileError):
            forge_profile.validate(bad)

    def test_extract_from_markdown(self):
        md = "summary text\n```json\n" + json.dumps(M5_MAX) + "\n```\ntrailer"
        self.assertEqual(forge_profile.extract_from_markdown(md)["system"]["chip"], "Apple M5 Max")

    def test_extract_from_markdown_without_block(self):
        with self.assertRaises(forge_profile.ProfileError):
            forge_profile.extract_from_markdown("no fences here")


class DecodeTable(unittest.TestCase):
    def test_warm_row_wins_per_case(self):
        rows = forge_profile.decode_table(M2_MAX)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["decode_tok_s"], 130.5)   # RUN2_WARM, not RUN1_COLD
        self.assertEqual(rows[0]["mtp_ms_per_cyc"], 2.8)

    def test_thermal_captured(self):
        self.assertEqual(forge_profile.decode_table(M2_MAX)[0]["thermal"], "nominal")


class PrefillScaling(unittest.TestCase):
    def test_buckets_in_order_and_best_warm(self):
        rows = forge_profile.prefill_scaling(M2_MAX)
        self.assertEqual([r["prompt_size"] for r in rows], ["4K", "16K", "64K"])
        by = {r["prompt_size"]: r for r in rows}
        self.assertEqual(by["4K"]["prefill_tok_s"], 1216.92)
        # 64K bucket keeps the fastest warm row (943.4), not the colder 800.7.
        self.assertEqual(by["64K"]["prefill_tok_s"], 943.4)

    def test_scaling_ratio_4k_to_64k(self):
        by = {r["prompt_size"]: r for r in forge_profile.prefill_scaling(M5_MAX)}
        self.assertLess(by["64K"]["prefill_tok_s"], by["4K"]["prefill_tok_s"])


class MtpStages(unittest.TestCase):
    def test_stage_us_extracted(self):
        stages = forge_profile.mtp_step_latency(M2_MAX)
        self.assertEqual(stages["eh_proj"], 76.1)
        self.assertEqual(stages["qkv"], 50.1)

    def test_missing_profiles_is_none(self):
        data = json.loads(json.dumps(M5_MAX))
        data["gpu_profiles"] = {}
        self.assertIsNone(forge_profile.mtp_step_latency(data))


class Thermal(unittest.TestCase):
    def test_stable_when_all_nominal(self):
        self.assertEqual(forge_profile.thermal_stability(M5_MAX)["verdict"], "stable")

    def test_drift_on_fair(self):
        self.assertEqual(forge_profile.thermal_stability(M2_MAX)["verdict"], "drift")

    def test_events_listed(self):
        events = forge_profile.thermal_stability(M2_MAX)["events"]
        self.assertIn(("prefill", "RUN1_COLD", "prefill64k_fp16_i8_15", "fair"), events)


class Compare(unittest.TestCase):
    def test_prefill_speedup(self):
        report = forge_profile.compare(M2_MAX, M5_MAX)
        row = {r["prompt_size"]: r for r in report["prefill"]}["4K"]
        self.assertAlmostEqual(row["speedup"], 5599.51 / 1216.92, places=2)

    def test_decode_speedup(self):
        report = forge_profile.compare(M2_MAX, M5_MAX)
        row = report["decode"][0]
        self.assertAlmostEqual(row["speedup"], 254.72 / 130.5, places=2)

    def test_thermal_verdicts_pair(self):
        report = forge_profile.compare(M2_MAX, M5_MAX)
        self.assertEqual(report["thermal"], {"a": "drift", "b": "stable"})

    def test_markdown_renders(self):
        md = forge_profile.render_markdown(forge_profile.compare(M2_MAX, M5_MAX))
        self.assertIn("Apple M2 Max (96 GB)", md)
        self.assertIn("4.60x", md)  # 5599.51/1216.92 in the 4K row


if __name__ == "__main__":
    unittest.main()
