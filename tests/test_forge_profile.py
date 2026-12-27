"""Workbook #304: ANEMLL Forge profile parser & comparison — M2 Max (#26) vs M5 Max (#27)."""
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import forge_profile

ROOT = Path(__file__).resolve().parents[1]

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
    "gpu_profiles": {"mtp_1step_us": {"stages": {"eh_proj": 76.1, "qkv": 50.1}, "total_us": 817.7}},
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

    def test_a_non_finite_decode_rate_is_corrupt_not_a_rate(self):
        # json.loads accepts bare NaN/Infinity (and dumps writes them), so a
        # corrupt run ships them — decode_table must refuse by name, not pass
        # a nan/inf rate on to a "nanx"/"infx" speedup.
        for bad in (float("nan"), float("inf"), -float("inf"), "fast", True):
            data = json.loads(json.dumps(M2_MAX))
            data["decode"][0]["decode_tok_s"] = bad
            with self.subTest(bad=bad), self.assertRaises(forge_profile.ProfileError):
                forge_profile.decode_table(data)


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

    def test_an_infinite_prefill_rate_cannot_win_best(self):
        # inf tok/s beats every finite row in the "best" comparison and would
        # report an "infx" speedup — refuse the corrupt receipt instead.
        data = json.loads(json.dumps(M2_MAX))
        data["prefill"][0]["prefill_tok_s"] = float("inf")
        with self.assertRaises(forge_profile.ProfileError):
            forge_profile.prefill_scaling(data)

    def test_a_non_finite_prefill_rate_is_corrupt_not_a_rate(self):
        for bad in (float("nan"), -float("inf"), "slow"):
            data = json.loads(json.dumps(M2_MAX))
            data["prefill"][0]["prefill_tok_s"] = bad
            with self.subTest(bad=bad), self.assertRaises(forge_profile.ProfileError):
                forge_profile.prefill_scaling(data)


class MtpStages(unittest.TestCase):
    def test_stage_us_extracted(self):
        stages = forge_profile.mtp_step_latency(M2_MAX)
        self.assertEqual(stages["eh_proj"], 76.1)
        self.assertEqual(stages["qkv"], 50.1)

    def test_draft_stage_name_still_read(self):
        data = dict(M5_MAX, gpu_profiles={"mtp_stages": {"qkv": {"us": 28.5}}})
        self.assertEqual(forge_profile.mtp_step_latency(data), {"qkv": 28.5})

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

    def test_decode_pairs_each_variant_independently_in_reordered_sweeps(self):
        def decode(kv_fmt, mtp, rate, tag="RUN2_WARM"):
            return {"case": "c11", "kv_fmt": kv_fmt, "mtp": mtp, "decode_tok_s": rate, "tag": tag}

        baseline = dict(M2_MAX, decode=[
            decode("fp16", 0, 999, "RUN1_COLD"),
            decode("fp16", 5, 300),
            decode("int8", 0, 200),
            decode("fp16", 0, 100),
        ])
        candidate = dict(M5_MAX, decode=[
            decode("fp16", 0, 150),
            decode("int8", 0, 220),
            decode("fp16", 5, 600),
        ])
        report = forge_profile.compare(baseline, candidate)
        rates = {(r["case"], r["kv_fmt"], r["mtp"]): (r["a_tok_s"], r["b_tok_s"], r["speedup"])
                 for r in report["decode"]}
        self.assertEqual(len(report["decode"]), 3)
        self.assertEqual(rates, {
            ("c11", "fp16", 0): (100, 150, 1.5),
            ("c11", "fp16", 5): (300, 600, 2.0),
            ("c11", "int8", 0): (200, 220, 1.1),
        })
        md = forge_profile.render_markdown(report)
        self.assertIn("| KV format | MTP depth |", md)
        self.assertIn("| c11 | 100.00 | 150.00 | 1.50x | ? | ? | fp16 | 0 |", md)
        self.assertIn("| c11 | 300.00 | 600.00 | 2.00x | ? | ? | fp16 | 5 |", md)

    def test_a_non_finite_rate_in_either_profile_refuses_the_compare(self):
        for side in ("a", "b"):
            data = json.loads(json.dumps(M2_MAX if side == "a" else M5_MAX))
            data["decode"][0]["decode_tok_s"] = float("nan")
            a, b = (data, M5_MAX) if side == "a" else (M2_MAX, data)
            with self.subTest(side=side), self.assertRaises(forge_profile.ProfileError):
                forge_profile.compare(a, b)
        for section, key in (("decode", "decode_tok_s"), ("prefill", "prefill_tok_s")):
            with self.subTest(key=key):
                data = json.loads(json.dumps(M2_MAX))
                data[section][0][key] = 10 ** 400
                with self.assertRaises(forge_profile.ProfileError):
                    forge_profile.compare(data, M5_MAX)

    def test_decode_different_or_missing_settings_stay_unpaired(self):
        a_row = {"case": "c11", "kv_fmt": "fp16", "mtp": 0, "decode_tok_s": 100}
        for kv_fmt, mtp in (("int8", 0), ("fp16", 5), ("fp16", None)):
            with self.subTest(kv_fmt=kv_fmt, mtp=mtp):
                b_row = dict(a_row, kv_fmt=kv_fmt, mtp=mtp, decode_tok_s=400)
                report = forge_profile.compare(dict(M2_MAX, decode=[a_row]), dict(M5_MAX, decode=[b_row]))
                rates = {(r["kv_fmt"], r["mtp"]): (r["a_tok_s"], r["b_tok_s"], r["speedup"])
                         for r in report["decode"]}
                self.assertEqual(rates, {("fp16", 0): (100, None, None), (kv_fmt, mtp): (None, 400, None)})

    def test_a_whole_number_past_the_float_range_is_corrupt_not_a_rate(self):
        # w71: math.isfinite(10**400) raises OverflowError, which escaped as a
        # traceback instead of the named refusal.
        for key in ("decode_tok_s", "prefill_tok_s"):
            with self.subTest(key=key):
                with self.assertRaises(forge_profile.ProfileError):
                    forge_profile._finite_tok_s({key: 10 ** 400}, key)
        self.assertIsNone(forge_profile._finite_tok_s({"x": None}, "x"))

    def test_thermal_verdicts_pair(self):
        report = forge_profile.compare(M2_MAX, M5_MAX)
        self.assertEqual(report["thermal"], {"a": "drift", "b": "stable"})

    def test_markdown_renders(self):
        md = forge_profile.render_markdown(forge_profile.compare(M2_MAX, M5_MAX))
        self.assertIn("Apple M2 Max (96 GB)", md)
        self.assertIn("4.60x", md)  # 5599.51/1216.92 in the 4K row


class Cli(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.baseline = self.write("m2.json", json.dumps(M2_MAX))
        self.candidate = self.write("m5.md", "## Summary\n```json\n" + json.dumps(M5_MAX) + "\n```\n")

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                cli.main(["forge-profile", *argv])
                code = 0
            except SystemExit as exc:
                code = exc.code or 0
        return code, out.getvalue(), err.getvalue()

    def test_module_entrypoint_help(self):
        done = subprocess.run([sys.executable, "-m", "coreglass", "forge-profile", "--help"],
                              cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        for part in ("PROFILE", "CANDIDATE", "--json"):
            self.assertIn(part, done.stdout)

    def test_two_profiles_print_the_diff(self):
        code, out, _ = self.run_cli(self.baseline, self.candidate)
        self.assertEqual(code, 0)
        for part in ("A: Apple M2 Max (96 GB)", "thermal drift", "B: Apple M5 Max (128 GB)", "thermal stable",
                     "| 4K | 1,216.92 | 5,599.51 | 4.60x |", "| c11_fp16_mtp5 | 130.50 | 254.72 | 1.95x |"):
            self.assertIn(part, out)

    def test_two_profiles_json(self):
        code, out, _ = self.run_cli(self.baseline, self.candidate, "--json")
        report = json.loads(out)
        self.assertEqual((code, report["thermal"]), (0, {"a": "drift", "b": "stable"}))
        self.assertEqual([r["prompt_size"] for r in report["prefill"]], ["4K", "16K", "64K"])
        self.assertEqual([(row["kv_fmt"], row["mtp"]) for row in report["decode"]], [("fp16", 5)])

    def test_one_profile_prints_the_summary(self):
        code, out, _ = self.run_cli(self.baseline)
        self.assertEqual(code, 0)
        for part in ("Apple M2 Max (96 GB)", "| 64K | 943.40 | nominal |",
                     "| c11_fp16_mtp5 | 130.50 | 24.80 | 2.80 | 59.20 |", "| eh_proj | 76.10 |"):
            self.assertIn(part, out)
        code, out, _ = self.run_cli(self.baseline, "--json")
        self.assertEqual((code, json.loads(out)["mtp_stages_us"]), (0, {"eh_proj": 76.1, "qkv": 50.1}))

    def test_candidate_without_decode_rate_is_unknown_not_a_crash(self):
        rows = [{k: v for k, v in r.items() if k != "decode_tok_s"} for r in M5_MAX["decode"]]
        code, out, _ = self.run_cli(self.baseline, self.write("gap.json", json.dumps(dict(M5_MAX, decode=rows))))
        self.assertEqual(code, 0)
        self.assertIn("| c11_fp16_mtp5 | 130.50 | ? | ? |", out)

    def test_bad_input_exits_2(self):
        cases = {
            "missing file": str(self.dir / "absent.json"),
            "bad json": self.write("bad.json", "{"),
            "no fence": self.write("note.md", "no profile here"),
            "no decode": self.write("short.json", json.dumps({k: v for k, v in M2_MAX.items() if k != "decode"})),
            "scalar row": self.write("row.json", json.dumps(dict(M2_MAX, decode=[1]))),
            "scalar system": self.write("sys.json", json.dumps(dict(M2_MAX, system="M2"))),
            "empty name": "",
        }
        for label, path in cases.items():
            for argv in ((path,), (self.baseline, path)):
                with self.subTest(label, argv=len(argv)):
                    code, out, err = self.run_cli(*argv)
                    self.assertEqual((code, out), (2, ""))
                    self.assertIn("forge-profile:", err)


if __name__ == "__main__":
    unittest.main()
