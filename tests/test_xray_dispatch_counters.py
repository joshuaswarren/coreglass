"""Counter dumps, with producer names and values intact:

* m5-nax-profiles.json: the two baseline NAX pairs from luix93/ComfyUI-AppleSilicon-Optimized
  ef8ae398, benchmarks/data/m5-ultra-h3-gpu-counters.json. This is M5 Ultra, not Max.
* sme2-cme.csv: header and 4 KiB block from jhan-positron/notebook 8b6313a9,
  artifacts/titan/cache-perf/asimov/results/membench-jibin-005/results/bootA/cme-latency-dram-small.csv.
* shaderdb-agx.log: Honeykrisp compiler stderr, source in the dump header.

The G17C grammar fixture and the small perf and Vulkan boundary cases below are synthetic.
"""
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import xray, xray_schema


FIXTURES = Path(__file__).parent / "fixtures"
DUMPS = FIXTURES / "receipts"


def counters(rec, scope=None):
    return {row["counter"]: row for row in rec["attribution"] if "counter" in row and row.get("scope") == scope}


class DispatchCounters(unittest.TestCase):
    def parse(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture"
            path.write_text(data if isinstance(data, str) else json.dumps(data))
            rec = xray.parse(path)
        assert rec is not None
        self.assertFalse(xray_schema.has_errors(xray_schema.receipt_findings(rec)))
        return rec

    def test_metal_profiles_keep_each_nax_limiter_with_its_own_utilization(self):
        rec = xray.parse(DUMPS / "m5-nax-profiles.json")
        high = counters(rec, "baseline_high")
        medium = counters(rec, "baseline_medium")
        self.assertEqual(high["neural_accelerator_utilization"]["value"], 80.878)
        self.assertEqual(medium["neural_accelerator_utilization"]["value"], 81.872)
        self.assertEqual(high["neural_accelerator_stall_points"]["value"], 1.565)
        self.assertEqual(medium["neural_accelerator_stall_points"]["value"], 1.466)
        self.assertNotIn("dispatch_stall_cycles", high)

    def test_sme2_membench_uses_unit_clock_and_excludes_best_summary(self):
        rec = xray.parse(DUMPS / "sme2-cme.csv")
        assert rec is not None
        rows = counters(rec, "dram cme-repeat 4096 B")
        cycles = rows["cme_cycles_per_load"]
        self.assertEqual((cycles["value"], cycles["unit"]), (42.9363, "cycles/load"))
        self.assertEqual(cycles["prov"], "modeled")
        self.assertEqual(rows["cme_l1d_refill_wr_per_load"]["value"], 0)
        self.assertEqual(rows["cme_l1d_refill_outer_per_load"]["value"], 0.0522)
        self.assertEqual({row["scope"] for row in rec["attribution"]}, {"dram cme-repeat 4096 B"})

    def test_zero_perf_coverage_contributes_no_cme_measurement(self):
        text = (DUMPS / "sme2-cme.csv").read_text().replace(",1.0000\n", ",0.0000\n")
        rec = self.parse(text)
        self.assertEqual(rec["attribution"], [])
        self.assertTrue(rec["flags"])

    def test_real_dumps_share_a_report_without_cross_device_shares(self):
        report = xray.ingest([DUMPS / "m5-nax-profiles.json", DUMPS / "sme2-cme.csv"])
        self.assertFalse(report["skipped"])
        self.assertFalse(xray_schema.has_errors(xray_schema.report_findings(report)))
        self.assertEqual({r["component"] for r in report["attribution"]}, {"gpu", "cpu"})
        self.assertFalse(any("share" in r for r in report["attribution"]))

    def test_perf_keeps_sme2_dispatch_stalls_per_queue_and_pmu(self):
        rec = self.parse(""" Performance counter stats for 'qmm':
  1,200 arm_c1_sme2_0/cme_cycles/
    900 arm_c1_sme2_0/cme_op_mmdp_issue/
     24 arm_c1_sme2_0/cme_dispatch_stall_iq_dp0/
      0 arm_c1_sme2_0/cme_dispatch_stall_iq_dp1/
     34 arm_c1_sme2_1/cme_dispatch_stall_iq_dp0/ (50.00%)
 <not counted> arm_c1_sme2_1/cme_dispatch_stall_iq_ld/
""")
        first = counters(rec, "arm_c1_sme2_0")
        second = counters(rec, "arm_c1_sme2_1")
        self.assertEqual(first["cme_cycles"]["value"], 1200)
        self.assertEqual(first["cme_op_mmdp_issue"]["unit"], "ops")
        self.assertEqual(first["cme_dispatch_stall_iq_dp0"]["value"], 24)
        self.assertEqual(first["cme_dispatch_stall_iq_dp1"]["value"], 0)
        self.assertEqual(second["cme_dispatch_stall_iq_dp0"]["prov"], "modeled")
        self.assertNotIn("cme_dispatch_stall_iq_ld", second)

    def test_perf_json_and_csv_never_count_speculation_as_retirement(self):
        for text in ('{"counter-value":"17","event":"SME_INST_SPEC:u"}\n',
                     '17,,sme-inst-spec:u,100,100\n500,,cycles:u,100,100\n'):
            with self.subTest(text=text):
                rows = counters(self.parse(text), "all CPUs:u")
                self.assertEqual(rows["sme_inst_spec"]["value"], 17)
                self.assertNotIn("cme_inst_retired", rows)

    def test_single_perf_event_and_bad_coverage(self):
        rec = self.parse("95,,cme_inst_retired,100,100\n")
        self.assertEqual(counters(rec, "all CPUs")["cme_inst_retired"]["value"], 95)
        for pct in ("0", "NaN", "101"):
            rec = self.parse({"counter-value": "95", "event": "CME_INST_RETIRED", "pcnt-running": pct})
            self.assertNotIn("cme_inst_retired", counters(rec, "all CPUs"))

    def test_modern_m5_max_and_older_streams_agree(self):
        text = (FIXTURES / "xray" / "hk-anatomy.log").read_text()
        for log in (text, text.replace("rq=0 matrix=", "rq=0 m5_rq=0 matrix=")):
            rec = self.parse(log)
            self.assertEqual(rec["meta"]["dispatches"], 8)
            rows = counters(rec)
            self.assertEqual(rows["nax_stream_dispatches"]["value"], 6)
            self.assertEqual(rows["nax_stream_time_ns"]["value"], 91344)
            self.assertNotIn("dispatch_stall_cycles", rows)
            occ = next(k["occupancy"] for k in rec["kernels"] if k["ident"] == "77b31f02")
            self.assertEqual((occ["subgroups_per_core"], occ["pct"], occ["prov"]), (28, 87.5, "modeled"))

    def test_missing_timestamp_is_not_zero_nax_time(self):
        text = (FIXTURES / "xray" / "hk-anatomy.log").read_text()
        rows = counters(self.parse(text.replace("ts_ns=40211388777,", "ts_ns=0,")))
        self.assertEqual(rows["nax_stream_dispatches"]["value"], 6)
        self.assertNotIn("nax_stream_time_ns", rows)

    def test_shaderdb_exposes_residency_not_runtime_occupancy(self):
        rec = xray.parse(FIXTURES / "xray" / "shaderdb-agx.log")
        assert rec is not None
        occ = next(k["occupancy"] for k in rec["kernels"] if k["counters"]["instructions"] == 337)
        self.assertEqual((occ["subgroups_per_core"], occ["pct"], occ["prov"]), (28, 87.5, "modeled"))
        self.assertEqual(len({r["label"] for r in rec["attribution"]}), 6)
        self.assertFalse(any(r.get("counter") == "subgroup_occupancy_pct" for r in rec["attribution"]))

    def test_gpu_dispatch_counters_stay_separate_from_cpu_waits_and_untimed_work(self):
        def span(t, track, **values):
            return {"track": track, "name": "qmm", "ts_ns": t, "dur_ns": 5, "counters": values}

        rec = self.parse({"schema": "vulkan-trace/1", "device": "Apple M5 Max (Honeykrisp)", "spans": [
            span(5, "gpu", subgroup_occupancy_pct=90, dispatch_stall_cycles=4, nax_active_cycles=14),
            span(55, "gpu", subgroup_occupancy_pct=0, dispatch_stall_cycles=6, nax_stall_cycles=0),
            span(65, "cpu", subgroup_occupancy_pct=50, dispatch_stall_cycles=1),
            span(70, "gpu", subgroup_occupancy_pct=120, dispatch_stall_cycles=-1, nax_active_cycles=True),
            span(75, "gpu", subgroup_occupancy_pct=100, dispatch_stall_cycles=2**64),
            span(None, "gpu", dispatch_stall_cycles=100), span(95, "gpu", dispatch_stall_cycles=2.5),
        ]})
        rows = counters(rec, "qmm")
        self.assertEqual(rows["subgroup_occupancy_pct"]["value"], 63.333)
        self.assertEqual(rows["dispatch_stall_cycles"]["value"], 10)
        self.assertEqual(rows["nax_active_cycles"]["value"], 14)
        self.assertEqual(rows["nax_stall_cycles"]["value"], 0)
        self.assertFalse(any("share" in r for r in rows.values()))
        self.assertTrue(any("invalid counter" in f for f in rec["flags"]))
