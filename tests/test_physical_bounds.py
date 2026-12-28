"""Offline regression cases for the trace, device roof, and K-sharding models."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import __main__ as cli
from coreglass import physical_bounds as pb, xray, xray_schema

SAMPLE = Path(__file__).parent / "fixtures" / "receipts" / "physical-bounds.json"


def profile(**sections):
    return {"schema": pb.SCHEMA, **sections}


def ring(**values):
    # 4 ranks × 1 MB payload per rank, 1.5 MB TX per rank at 15 GB/s = 100 us.
    return {"name": "ring", "ranks": 4, "payload_bytes": 1_000_000,
            "link_bytes_per_s": 15_000_000_000, "observed_us": 100, **values}


def kernel(**values):
    return {"flops": 2_000_000, "hbm_bytes": 10_000, "peak_flops_per_s": 200_000_000_000_000,
            "hbm_bytes_per_s": 1_000_000_000_000, **values}


def swizzle(**values):
    return {"global_k": 1536, "tp": 16, "block_k": 256, **values}


class Collectives(unittest.TestCase):
    def test_ring_models_both_phases_once_and_only_the_tx_direction(self):
        for ranks, tx, floor in ((2, 1_000_000, 200 / 3), (4, 1_500_000, 100), (8, 1_750_000, 350 / 3)):
            with self.subTest(ranks=ranks):
                row = pb.analyze(profile(collectives=[ring(ranks=ranks)]))["collectives"][0]
                self.assertEqual(row["tx_bytes_per_rank"], tx)
                self.assertAlmostEqual(row["byte_floor_us"], floor)

    def test_trace_threshold_includes_exactly_five_and_the_quickreduce_like_gaps(self):
        for us, status in ((99, "below-bound"), (100, "within-threshold"), (499, "within-threshold"),
                           (500, "check-attribution"), (3000, "check-attribution"), (4900, "check-attribution")):
            with self.subTest(observed_us=us):
                r = pb.analyze(profile(collectives=[ring(observed_us=us)]))
                row = r["collectives"][0]
                self.assertAlmostEqual(row["trace_over_floor"], us / 100)
                self.assertEqual(row["status"], status)
                self.assertEqual(r["ok"], status == "within-threshold")
                self.assertNotIn("rank_arrival_spread_us", row)
                self.assertNotIn("host_stall_us", row)
                if status == "check-attribution":
                    self.assertIn("does not prove", row["note"])

    def test_rank_and_host_evidence_can_overlap_and_never_change_metric(self):
        r = pb.analyze(profile(collectives=[ring(observed_us=4900, rank_arrival_spread_us=4010, host_stall_us=4000)]))
        row = r["collectives"][0]
        self.assertEqual((row["rank_arrival_spread_us"], row["host_stall_us"], row["trace_over_floor"]), (4010, 4000, 49))
        self.assertIn("may overlap", pb.describe(r))

    def test_other_collectives_can_use_known_tx_bytes(self):
        row = {"ranks": 8, "wire_bytes_per_rank": 80_000, "link_bytes_per_s": 40_000_000_000, "observed_us": 3}
        r = pb.analyze(profile(collectives=[row]))
        result = r["collectives"][0]
        self.assertTrue(r["ok"])
        self.assertEqual(result["traffic_model"], "explicit-wire-bytes")
        self.assertAlmostEqual(result["byte_floor_us"], 2)
        self.assertAlmostEqual(result["trace_over_floor"], 1.5)


class DeviceRoof(unittest.TestCase):
    def test_classifies_both_sides_and_the_ridge_without_gating(self):
        flops = (0, 1_999_999, 2_000_000, 2_000_001)
        r = pb.analyze(profile(rooflines=[kernel(flops=n) for n in flops]))
        self.assertEqual([k["regime"] for k in r["rooflines"]], ["hbm-bound", "hbm-bound", "at-ridge", "compute-bound"])
        self.assertEqual([k["intensity_flops_per_byte"] for k in r["rooflines"]], [n / 10_000 for n in flops])
        self.assertEqual([k["ridge_flops_per_byte"] for k in r["rooflines"]], [200] * 4)
        self.assertTrue(r["ok"])

    def test_same_work_has_a_different_regime_on_a_different_roof(self):
        r = pb.analyze(profile(rooflines=[kernel(peak_flops_per_s=250e12), kernel(hbm_bytes_per_s=2e12)]))
        self.assertEqual([k["regime"] for k in r["rooflines"]], ["hbm-bound", "compute-bound"])


class SwizzlePadding(unittest.TestCase):
    def test_shard_then_round_up_exposes_high_tp_blowup(self):
        r = pb.analyze(profile(swizzles=[swizzle(tp=n) for n in (1, 3, 8, 16)]))
        rows = r["swizzles"]
        self.assertEqual([s["local_k"] for s in rows], [1536, 512, 192, 96])
        self.assertEqual([s["padded_local_k"] for s in rows], [1536, 512, 256, 256])
        self.assertEqual([s["efficiency"] for s in rows], [1, 1, 0.75, 0.375])
        self.assertEqual([s["tp1_efficiency"] for s in rows], [1] * 4)
        self.assertAlmostEqual(rows[-1]["padding_factor"], 8 / 3)
        self.assertEqual(len(r["findings"]), 2)

    def test_guard_accepts_equality_and_configured_minimum(self):
        for k, minimum, ok in ((204, 0.8, False), (205, 0.8, True), (192, 0.75, True), (192, 0.751, False)):
            with self.subTest(k=k, minimum=minimum):
                r = pb.analyze(profile(swizzles=[swizzle(global_k=k * 2, tp=2)], min_swizzle_efficiency=minimum))
                self.assertEqual(r["ok"], ok)


class RepeatJitter(unittest.TestCase):
    def test_workbook_like_split_uses_paired_sample_cv_and_keeps_stall_evidence_separate(self):
        r = pb.inspect(SAMPLE)
        (row,) = r["repeat_jitter"]
        self.assertAlmostEqual(row["gpu_compute_cv_pct"], 0.7)
        self.assertAlmostEqual(row["wall_rps_cv_pct"], 24)
        self.assertEqual(row["status"], "wall-only-jitter")
        self.assertEqual((row["host_stall_samples"], row["host_stall_min_us"], row["host_stall_max_us"]), (2, 0, 12000))
        self.assertIn("does not identify the cause", row["note"])
        self.assertIn("GPU compute CV 0.7% (stable <= 0.7%) vs wall RPS CV 24%", pb.describe(r))
        self.assertIn("Host stall measured in 2 of 3 repeats: 0 to 12000 us", pb.describe(r))

    def test_reports_which_series_varies_and_only_gates_wall_only_jitter(self):
        for gpu, wall, status in (
            ((993, 1000, 1007), (95, 100, 105), "wall-only-jitter"),
            ((993, 1000, 1007), (96, 100, 104), "repeatable"),
            ((992, 1000, 1008), (76, 100, 124), "both-vary"),
            ((992, 1000, 1008), (100, 100, 100), "gpu-varies"),
        ):
            with self.subTest(gpu=gpu, wall=wall):
                r = pb.analyze(profile(repeat_jitter=[{"repeats": [
                    {"gpu_compute_us": g, "wall_rps": w} for g, w in zip(gpu, wall, strict=True)
                ]}]))
                (row,) = r["repeat_jitter"]
                self.assertEqual(row["status"], status)
                self.assertEqual(r["ok"], status != "wall-only-jitter")
                self.assertEqual(row["host_stall_samples"], 0)
                self.assertIsNone(row["host_stall_min_us"])
                self.assertNotIn("Host stall measured in", pb.describe(r))

    def test_requires_enough_paired_repeats_to_compare(self):
        sample = {"gpu_compute_us": 1000, "wall_rps": 100}
        with self.assertRaisesRegex(ValueError, "at least three paired repeats"):
            pb.analyze(profile(repeat_jitter=[{"repeats": [sample, sample]}]))
        with self.assertRaisesRegex(ValueError, r"repeats\[1\].wall_rps"):
            pb.analyze(profile(repeat_jitter=[{"repeats": [sample, {"gpu_compute_us": 999}, sample]}]))


class Validation(unittest.TestCase):
    def test_wrong_schema_and_empty_or_malformed_sections_are_not_a_pass(self):
        for doc, message in (([], "expected a coreglass"), ({"schema": "wrong"}, "expected a coreglass"),
                             (profile(), "at least one row"), (profile(rooflines=[]), "at least one row"),
                             (profile(rooflines={}), "rooflines: expected an array"),
                             (profile(swizzles=[None]), r"swizzles\[0\]: expected an object"),
                             (profile(collectives=[ring(name=" ")]), r"collectives\[0\].name")):
            with self.subTest(doc=doc), self.assertRaisesRegex(ValueError, message):
                pb.analyze(doc)

    def test_refuses_ambiguous_units_and_shapes(self):
        missing = ring()
        del missing["payload_bytes"]
        for row in (missing, ring(wire_bytes_per_rank=100)):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                pb.analyze(profile(collectives=[row]))
        with self.assertRaisesRegex(ValueError, "divisible by tp"):
            pb.analyze(profile(swizzles=[swizzle(tp=7)]))
        with self.assertRaisesRegex(ValueError, "same trace window"):
            pb.analyze(profile(collectives=[ring(host_stall_us=101)]))

    def test_invalid_values_have_field_names(self):
        for section, make, key, value in (
            ("collectives", ring, "ranks", True), ("collectives", ring, "ranks", 1),
            ("collectives", ring, "payload_bytes", 1.5), ("collectives", ring, "link_bytes_per_s", 0),
            ("collectives", ring, "observed_us", float("nan")), ("collectives", ring, "observed_us", 10 ** 400),
            ("collectives", ring, "rank_arrival_spread_us", -1), ("rooflines", kernel, "hbm_bytes", 0),
            ("rooflines", kernel, "flops", -1), ("rooflines", kernel, "peak_flops_per_s", "200e12"),
            ("rooflines", kernel, "hbm_bytes_per_s", float("inf")), ("swizzles", swizzle, "block_k", 0),
            ("swizzles", swizzle, "tp", 2.0),
        ):
            with self.subTest(section=section, key=key, value=value), self.assertRaisesRegex(ValueError, key):
                pb.analyze(profile(**{section: [make(**{key: value})]}))
        for value in (0, 1.01, None, False):
            with self.subTest(minimum=value), self.assertRaisesRegex(ValueError, "min_swizzle_efficiency"):
                pb.analyze(profile(swizzles=[swizzle()], min_swizzle_efficiency=value))

    def test_derived_nonfinite_values_are_rejected(self):
        for doc, message in ((profile(collectives=[ring(link_bytes_per_s=5e-324)]), "byte floor"),
                             (profile(rooflines=[kernel(peak_flops_per_s=1e308, hbm_bytes_per_s=5e-324)]), "roofline ridge")):
            with self.subTest(doc=doc), self.assertRaisesRegex(ValueError, message):
                pb.analyze(doc)


class SharedMemory(unittest.TestCase):
    def test_partial_group_and_xray_recomputation(self):
        doc = profile(prefix_kv=[dict(agents=9, agents_per_read=8, prefix_kv_bytes=1000,
                                      dram_bytes_per_s=1e9, observed_us=4)],
                      macos_memory=[dict(phys_footprint_bytes=4000, ru_maxrss_bytes=8000,
                                         first_load_ms=13, specialization_ms=10)])
        report = pb.analyze(doc)
        self.assertTrue(report["ok"])
        row, = report["prefix_kv"]
        self.assertEqual((row["group_floor_us"], row["slot_floor_us"], row["group_floor_pct"]), (2, 9, 50))
        self.assertIn("2 prefix reads", pb.describe(report))
        row["group_floor_pct"] = 999
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "profile.json")
            path.write_text(json.dumps(report))
            parsed = xray.parse(path)
            self.assertEqual([a["value"] for a in parsed["attribution"]], [50, 4000, 8000, 13, 10])
            self.assertFalse(xray_schema.has_errors(xray_schema.receipt_findings(parsed)))

    def test_missing_counter_is_never_imputed(self):
        for key in ("phys_footprint_bytes", "ru_maxrss_bytes"):
            report = pb.analyze(profile(macos_memory=[{key: 100}]))
            self.assertFalse(report["ok"])
            row, = report["macos_memory"]
            self.assertEqual({k for k in row if k.endswith("_bytes")}, {key})
            self.assertIn(report["findings"][0], pb.describe(report))

    def test_cache_or_timer_mismatch_and_invalid_inputs(self):
        row = dict(agents=16, agents_per_read=8, prefix_kv_bytes=1000, dram_bytes_per_s=1e9, observed_us=1)
        self.assertIn("cache reuse", pb.analyze(profile(prefix_kv=[row]))["findings"][0])
        for bad in (dict(agents_per_read=0), dict(agents=True), dict(observed_us=float("nan"))):
            with self.assertRaises(ValueError):
                pb.analyze(profile(prefix_kv=[{**row, **bad}]))
        for bad in ({}, dict(ru_maxrss_bytes=-1), dict(phys_footprint_bytes=1, first_load_ms=-1)):
            with self.assertRaises(ValueError):
                pb.analyze(profile(macos_memory=[bad]))


class Integration(unittest.TestCase):
    def test_cli_gates_rank_traces_without_relabeling_host_stall(self):
        trace = json.loads(SAMPLE.with_name("rank-trace.json").read_text(encoding="utf-8"))
        jitter = json.loads(SAMPLE.read_text(encoding="utf-8"))["repeat_jitter"]
        with tempfile.TemporaryDirectory() as tmp:
            path, emitted = Path(tmp) / "trace.json", Path(tmp) / "report.json"

            def run_trace(doc):
                path.write_text(json.dumps(doc), encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, "-m", "coreglass", "physical-bounds", str(path), "--json", "--emit", str(emitted)],
                    capture_output=True, text=True, check=False,
                )
                report = json.loads(emitted.read_text(encoding="utf-8"))
                self.assertEqual(json.loads(proc.stdout), report)
                return proc.returncode, report

            code, report = run_trace({**trace, "repeat_jitter": jitter})
            self.assertEqual(code, 1)
            self.assertEqual(report["findings"],
                             ["allreduce.1: check-attribution", "synthetic serving repeats: wall-only-jitter"])
            self.assertEqual(xray.parse(emitted)["flags"], report["findings"])
            (result,) = report["collectives"]
            self.assertEqual(result["observed_us"], 2755)
            self.assertEqual(result["rank_arrival_spread_us"], 2405)
            self.assertAlmostEqual(result["trace_over_floor"], 27.55)
            self.assertNotIn("host_stall_us", result)

            for rank in trace["ranks"]:
                (span,) = [s for s in rank["spans"] if s["kind"] == "collective"]
                rank["spans"] = [{**span, "start_us": 100, "end_us": 300}]
            code, report = run_trace(trace)
            self.assertEqual(code, 0)
            self.assertEqual(report["findings"], [])
            self.assertAlmostEqual(report["collectives"][0]["trace_over_floor"], 2)

    def test_sample_exposes_findings_and_xray_recomputes_them(self):
        r = pb.inspect(SAMPLE)
        self.assertEqual(r["schema"], pb.REPORT_SCHEMA)
        self.assertEqual(r["findings"], ["synthetic all-reduce: check-attribution", "synthetic K sharding: excess-padding",
                                         "synthetic serving repeats: wall-only-jitter"])
        self.assertIn("30x", pb.describe(r))
        self.assertIn("37.50%", pb.describe(r))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / SAMPLE.name
            r["collectives"][0]["trace_over_floor"] = 1
            r["swizzles"][0]["efficiency"] = 1
            r["repeat_jitter"][0]["wall_rps_cv_pct"] = 0
            r["findings"] = []
            path.write_text(json.dumps(r, allow_nan=False), encoding="utf-8")
            parsed = xray.parse(path)
            self.assertEqual(parsed["kind"], "physical-bounds")
            self.assertEqual(len(parsed["attribution"]), 5)
            for row, expected in zip(parsed["attribution"], (30, 100, 8 / 3, 0.7, 24), strict=True):
                self.assertAlmostEqual(row["value"], expected)
            self.assertEqual(len(parsed["flags"]), 3)
            self.assertFalse(xray_schema.has_errors(xray_schema.receipt_findings(parsed)))

    def test_invalid_cli_input_is_usage_error_and_does_not_emit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, report = Path(tmp) / "bad.json", Path(tmp) / "report.json"
            path.write_text('{}', encoding="utf-8")
            parser = cli.build_parser()
            for flags in ((), ("--json",)):
                stdout, stderr = io.StringIO(), io.StringIO()
                with mock.patch.object(cli, "build_parser", return_value=parser), contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as end:
                    cli.main(["physical-bounds", str(path), "--emit", str(report), *flags])
                self.assertEqual(end.exception.code, 2)
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn(pb.SCHEMA, stderr.getvalue())
                self.assertFalse(report.exists())


class TimedRooflineAndBoundsGate(unittest.TestCase):
    def test_timed_roofline_gates_below_bound_and_attribution_gap(self):
        # 2e6 flops / 200e12 = 0.01 us compute; 1e4 bytes / 1e12 = 0.01 us HBM -> 0.01 us floor.
        for obs, status, ok in ((0.005, "below-bound", False), (0.02, "within-threshold", True),
                                (0.05, "check-attribution", False), (0.4, "check-attribution", False)):
            with self.subTest(observed_us=obs):
                r = pb.analyze(profile(rooflines=[kernel(name="moe_gemm", observed_us=obs)]))
                row = r["rooflines"][0]
                self.assertEqual(row["status"], status)
                self.assertEqual(r["ok"], ok)
                self.assertAlmostEqual(row["physical_floor_us"], 0.01)
                self.assertAlmostEqual(row["trace_over_floor"], obs / 0.01)
                self.assertAlmostEqual(row["achieved_pct"], 100.0 * 0.01 / obs)
                if not ok:
                    self.assertEqual(r["findings"], [f"moe_gemm: {status}"])
                    self.assertIn(status, pb.describe(r))

    def test_xray_bounds_gate_flags_roofline_gap_and_validates_schema(self):
        roof_gap = {
            "schema": "coreglass/roofline/v1",
            "prov": "modeled",
            "profile": {"name": "Test GPU", "F": 1e14, "BW": 1e12},
            "flops": 1e12,
            "bytes": 1e9,
            "measured_ms": 80.0,  # floor is 10 ms -> 8.0x gap
        }
        roof_fast = {**roof_gap, "measured_ms": 5.0}  # 0.5x -> below-bound
        roof_ok = {**roof_gap, "measured_ms": 20.0}  # 2.0x -> clean
        with tempfile.TemporaryDirectory() as tmp:
            p_gap = Path(tmp) / "gap.json"
            p_fast = Path(tmp) / "fast.json"
            p_ok = Path(tmp) / "ok.json"
            for path, doc in ((p_gap, roof_gap), (p_fast, roof_fast), (p_ok, roof_ok)):
                path.write_text(json.dumps(doc), encoding="utf-8")

            rep_gap = xray.ingest([p_gap])
            self.assertFalse(rep_gap["bounds_gate"]["ok"])
            self.assertEqual(rep_gap["bounds_gate"]["anomalies"][0]["kind"], "trace-exceeds-bound")
            self.assertAlmostEqual(rep_gap["bounds_gate"]["anomalies"][0]["ratio"], 8.0)
            self.assertIn("Physical-bounds anomaly gate", xray.markdown(rep_gap))
            self.assertEqual(xray_schema.report_findings(rep_gap), [])
            self.assertEqual(xray.summarize(rep_gap)["bounds_gate"], rep_gap["bounds_gate"])

            rep_fast = xray.ingest([p_fast])
            self.assertFalse(rep_fast["bounds_gate"]["ok"])
            self.assertEqual(rep_fast["bounds_gate"]["anomalies"][0]["kind"], "below-bound")
            self.assertEqual(xray_schema.report_findings(rep_fast), [])

            rep_ok = xray.ingest([p_ok])
            self.assertTrue(rep_ok["bounds_gate"]["ok"])
            self.assertEqual(rep_ok["bounds_gate"]["anomalies"], [])

    def test_bounds_gate_keeps_explicit_dram_limits(self):
        gate = pb.gate_report({
            "attribution": [{"tool_kind": "coreglass:mem-cliff", "label": "stream DRAM saturation",
                             "value": 1.2, "unit": "x", "src": "memory.json"}],
            "headroom": [{"label": "matmul launches/s at the DRAM floor", "value": 150,
                          "ceiling": 100, "unit": "launches/s", "src": "launch.json"}],
        })
        self.assertFalse(gate["ok"])
        self.assertEqual(gate["checks_evaluated"], 2)
        self.assertEqual([a["kind"] for a in gate["anomalies"]], ["above-roof", "below-bound"])

    def test_xray_cross_receipt_model_roofline_vs_measured_decode_join(self):
        model_roof = {
            "schema": "coreglass/model-roofline/v1",
            "prov": "modeled",
            "context": 1,
            "model": {"model": "demo-7b"},
            "profile": {"name": "Apple M5 Max", "F": 65e12, "BW": 560e9},
            "decode": {"flops": 14e9, "bytes": 4.48e9},   # floor = 8 ms -> 125 tok/s ceiling
            "prefill": {"flops": 14e12, "bytes": 4.48e9},
        }
        probe_identity = {"model": "demo-7b", "context": 1, "device": "Apple M5 Max"}
        # Measured decode at 12.5 / 15.0 tok/s -> 10x / 8.33x slower than 125 tok/s physical floor -> trace-exceeds-bound!
        llmprobe_slow = {
            "schema": "cuda-xray-llmprobe/1",
            "ok": True,
            **probe_identity,
            "per_block_metrics": {
                "decode_tok_s": {"baseline": [12.5, 12.5], "candidate": [15.0, 15.0]},
            },
        }
        # Impossible 250 tok/s > 125 tok/s physical floor -> below-bound!
        llmprobe_impossible = {
            "schema": "cuda-xray-llmprobe/1",
            "ok": True,
            **probe_identity,
            "per_block_metrics": {
                "decode_tok_s": {"baseline": [250.0, 250.0]},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            p_roof = Path(tmp) / "model-roof.json"
            p_slow = Path(tmp) / "slow.json"
            p_imp = Path(tmp) / "imp.json"
            p_roof.write_text(json.dumps(model_roof), encoding="utf-8")
            p_slow.write_text(json.dumps(llmprobe_slow), encoding="utf-8")
            p_imp.write_text(json.dumps(llmprobe_impossible), encoding="utf-8")

            rep_slow = xray.ingest([p_roof, p_slow])
            self.assertFalse(rep_slow["bounds_gate"]["ok"])
            kinds = [a["kind"] for a in rep_slow["bounds_gate"]["anomalies"]]
            self.assertEqual(kinds, ["trace-exceeds-bound", "trace-exceeds-bound"])
            self.assertEqual(xray_schema.report_findings(rep_slow), [])

            rep_imp = xray.ingest([p_roof, p_imp])
            self.assertFalse(rep_imp["bounds_gate"]["ok"])
            self.assertEqual(rep_imp["bounds_gate"]["anomalies"][0]["kind"], "below-bound")

    def test_xray_cross_receipt_decode_join_skips_mismatched_or_unidentified_workloads(self):
        model_roof = {
            "schema": "coreglass/model-roofline/v1",
            "prov": "modeled",
            "context": 8192,
            "model": {"model": "demo-7b"},
            "profile": {"name": "Apple M5 Max", "F": 65e12, "BW": 560e9},
            "decode": {"flops": 14e9, "bytes": 4.48e9},
            "prefill": {"flops": 14e12, "bytes": 4.48e9},
        }
        base_probe = {
            "schema": "cuda-xray-llmprobe/1",
            "ok": True,
            "model": "demo-7b",
            "context": 8192,
            "device": "Apple M5 Max",
            "per_block_metrics": {"decode_tok_s": {"baseline": [250.0, 250.0]}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            p_roof = Path(tmp) / "model-roof.json"
            p_roof.write_text(json.dumps(model_roof), encoding="utf-8")
            for name, probe in (
                ("other-model", {**base_probe, "model": "other-7b"}),
                ("other-context", {**base_probe, "context": 4096}),
                ("other-device", {**base_probe, "device": "NVIDIA GeForce RTX 3090"}),
                ("zero-context", {**base_probe, "context": 0}),
                ("text-context", {**base_probe, "context": "8192"}),
                ("unidentified", {k: v for k, v in base_probe.items() if k not in ("model", "device")}),
            ):
                with self.subTest(name):
                    p_probe = Path(tmp) / f"{name}.json"
                    p_probe.write_text(json.dumps(probe), encoding="utf-8")
                    rep = xray.ingest([p_roof, p_probe])
                    self.assertNotIn("bounds_gate", rep)
                    self.assertEqual(xray_schema.report_findings(rep), [])

    def test_bounds_gate_padding_and_jitter_are_advisory_not_evaluated_bounds(self):
        gate = pb.gate_report({"attribution": [
            {"tool_kind": "coreglass:physical-bounds", "label": "synthetic K padding", "value": 2.0,
             "unit": "x", "src": "bounds.json", "note": "excess-padding"},
            {"tool_kind": "coreglass:physical-bounds", "label": "synthetic wall RPS CV", "value": 24.0,
             "unit": "%", "src": "bounds.json", "note": "GPU compute repeats within the stability limit"},
        ]})
        self.assertEqual(gate["checks_evaluated"], 0)
        failure = pb.bounds_gate_failure(gate)
        self.assertIsNotNone(failure)
        self.assertIn("no physical-bound checks", failure)

    def test_decode_join_rejects_invalid_context_identity(self):
        def join(floor_context, measured_context):
            return pb.gate_report({
                "workloads": {
                    "floor.json": {"model": "demo-7b", "context": floor_context, "device": "Test GPU"},
                    "probe.json": {"model": "demo-7b", "context": measured_context, "device": "Test GPU"},
                },
                "attribution": [
                    {"tool_kind": "coreglass:model-roofline", "label": "decode latency floor", "value": 8,
                     "unit": "ms", "src": "floor.json"},
                    {"label": "baseline decode_tok_s", "value": 12.5, "unit": "tok/s",
                     "prov": "measured", "src": "probe.json"},
                ],
            })

        self.assertEqual(join(1, 1)["checks_evaluated"], 1)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(context=bad):
                self.assertEqual(join(bad, bad)["checks_evaluated"], 0)

    def test_decode_join_skips_malformed_workload_metadata(self):
        for bad in ("bad", 42, []):
            with self.subTest(workloads=bad):
                gate = pb.gate_report({
                    "workloads": {"floor.json": bad, "probe.json": bad},
                    "attribution": [
                        {"tool_kind": "coreglass:model-roofline", "label": "decode latency floor", "value": 8,
                         "unit": "ms", "src": "floor.json"},
                        {"label": "baseline decode_tok_s", "value": 12.5, "unit": "tok/s",
                         "prov": "measured", "src": "probe.json"},
                    ],
                })
                self.assertEqual(gate["checks_evaluated"], 0)

    def test_decode_join_requires_a_measured_decode_throughput_row(self):
        def join(row):
            return pb.gate_report({
                "workloads": {
                    "floor.json": {"model": "demo-7b", "context": 8192, "device": "Test GPU"},
                    "probe.json": {"model": "demo-7b", "context": 8192, "device": "Test GPU"},
                },
                "attribution": [
                    {"tool_kind": "coreglass:model-roofline", "label": "decode latency floor", "value": 8,
                     "unit": "ms", "src": "floor.json"},
                    row,
                ],
            })

        measured = {"label": "baseline decode_tok_s", "value": 12.5, "unit": "tok/s",
                    "prov": "measured", "src": "probe.json"}
        self.assertEqual(join(measured)["checks_evaluated"], 1)
        for change in ({"unit": "x"}, {"prov": "modeled"}, {"label": "baseline throughput"},
                       {"value": 0}, {"value": -1}, {"value": None}):
            with self.subTest(change=change):
                self.assertEqual(join({**measured, **change})["checks_evaluated"], 0)

    def test_xray_cli_bounds_gate_exit_codes_and_fail_closed_on_empty_bounds(self):
        ftlc_fixture = SAMPLE.with_name("ftlc-facts.json")
        roof_fixture = SAMPLE.with_name("roofline.json")
        parser = cli.build_parser()

        def run_cli(argv):
            stdout, stderr = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "build_parser", return_value=parser), \
                    contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    cli.main(argv)
                    code = 0
                except SystemExit as end:
                    code = end.code or 0
            return code, stderr.getvalue()

        for argv, expected_code, err_sub in (
            (["xray", str(roof_fixture), "--bounds-gate", "5", "--json"], 0, ""),
            (["xray", str(roof_fixture), "--bounds-gate", "3", "--json"], 3, "trace-exceeds-bound"),
            (["xray", str(SAMPLE), "--bounds-gate", "5", "--json"], 3, "trace-exceeds-bound"),
            (["xray", f"--facts={ftlc_fixture}", "--bounds-gate", "5", "--json"], 3, "no physical-bound checks"),
        ):
            with self.subTest(argv=argv):
                code, err = run_cli(argv)
                self.assertEqual(code, expected_code, err)
                if err_sub:
                    self.assertIn(err_sub, err)

        with tempfile.TemporaryDirectory() as tmp:
            swizzle_only = Path(tmp) / "swizzle-only.json"
            swizzle_only.write_text(json.dumps(profile(swizzles=[swizzle()])), encoding="utf-8")
            code, err = run_cli(["xray", str(swizzle_only), "--bounds-gate", "5", "--json"])
            self.assertEqual(code, 3, err)
            self.assertIn("no physical-bound checks", err)
