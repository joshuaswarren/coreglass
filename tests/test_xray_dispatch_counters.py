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

    def test_ane_compile_counters_cover_plan_package_and_slot_layout(self):
        plan = counters(xray.parse(FIXTURES / "xray" / "hwxc-plan.json"))
        self.assertEqual({key: row["value"] for key, row in plan.items()}, {
            "ane_programs": 2, "ane_task_descriptors": 6, "ane_surface_bindings": 5,
            "ane_surface_allocation_bytes": 23552,
        })
        anec = xray.ingest([FIXTURES / "xray" / "ane-package-v2.json"])
        rows = counters(anec)
        self.assertEqual({key: row["value"] for key, row in rows.items()}, {
            "ane_programs": 1, "ane_task_descriptors": 1, "ane_surface_bindings": 2,
            "ane_surface_allocation_bytes": 65536, "ane_surface_logical_bytes": 2048,
            "ane_program_bytes": 529024, "ane_constant_bytes": 524288, "ane_scratch_bytes": 0,
        })
        self.assertTrue(all(r["prov"] == "measured" and r["component"] == "ane" for r in rows.values()))
        self.assertEqual(rows["ane_scratch_bytes"]["unit"], "B")
        anep = counters(xray.parse(DUMPS / "anep-package.json"))
        self.assertEqual(anep["ane_slots"]["value"], 6)
        self.assertEqual(anep["ane_program_bytes"]["value"], 1500)
        self.assertNotIn("ane_surface_bindings", anep)
        log = self.parse("compiled target=H13 artifacts=2 format=anec output=programs\n")
        self.assertEqual(counters(log, "H13")["ane_artifacts"]["value"], 2)

    def test_ane_never_totals_partial_or_invalid_compile_dimensions(self):
        program = dict(operation="matmul", encoder="test", taskDescriptors=1, bytes=1024,
                       scratchBytes=0, constantBytes=512, inputs=[{"allocationBytes": 128}], outputs=[])
        fallback = self.parse({"schema": "mil-hwxc.h13-anec-package.v2", "bytes": None, "programs": [program]})
        self.assertEqual(fallback["meta"]["package_bytes"], 1024)
        self.assertEqual(fallback["headroom"][0]["value"], 50)
        for bad in (None, -1, 2.5, True, "64", 2**64):
            with self.subTest(value=bad):
                other = dict(program, taskDescriptors=bad, bytes=bad, scratchBytes=bad,
                             inputs=[{"allocationBytes": bad}])
                rec = self.parse({"schema": "mil-hwxc.h13-anec-package.v1", "programs": [program, other]})
                self.assertEqual(set(counters(rec)), {"ane_programs", "ane_constant_bytes", "ane_surface_bindings"})
                self.assertEqual(counters(rec)["ane_constant_bytes"]["value"], 1024)
                self.assertIsNone(rec["meta"]["task_descriptors"])
                self.assertIsNone(rec["meta"]["scratch_bytes"])
                self.assertEqual(len(rec["compile"]), 1)
                self.assertFalse(rec["headroom"])
        plan = self.parse({"schema": "mil-hwxc.h13-linux-plan.v1", "programs": [program, None]})
        self.assertNotIn("ane_task_descriptors", counters(plan))
        self.assertNotIn("ane_surface_allocation_bytes", counters(plan))

    def test_mil_chain_separates_task_counts_from_fused_consumer_results(self):
        program = dict(operation="chain", encoder="composed-chain", taskDescriptors=3, fused=["bias_out", "y"])
        chain = {"schedule": "chain", "programs": [program], "tasks": [
            {"index": i, "operation": op} for i, op in enumerate(("matmul", "matmul", "add"))]}
        rec = self.parse({"schema": "mil-hwxc.h14-anec-package.v1", **chain, **program})
        self.assertEqual(counters(rec, "MIL chain")["ane_op_programs"]["value"], 1)
        self.assertEqual(counters(rec, "MIL matmul")["ane_chain_tasks"]["value"], 2)
        self.assertEqual(counters(rec, "MIL add")["ane_chain_tasks"]["value"], 1)
        fused = counters(rec, "program 0 (chain)")["ane_fused_results"]
        self.assertEqual((fused["value"], fused["unit"], fused["note"]), (2, "results", "bias_out, y"))
        self.assertNotIn("ane_fused_ops", {r.get("counter") for r in rec["attribution"]})
        self.assertFalse(rec["evidence"]["unknowns"])
        self.assertIn("bias_out, y", xray.markdown(xray.build_report([rec], [])))

        # The dry-run writer keeps the tasks but drops the fused result names.
        del program["fused"]
        plan = self.parse({"schema": "mil-hwxc.h13-linux-plan.v1", **chain})
        self.assertEqual(counters(plan, "MIL matmul")["ane_chain_tasks"]["value"], 2)
        self.assertNotIn("ane_fused_results", counters(plan, "program 0 (chain)"))
        self.assertIn("fusion", str(plan["evidence"]["unknowns"]))

    def test_mil_breakdown_groups_programs_but_keeps_each_fusion_order(self):
        conv = dict(operation="conv", encoder="test", taskDescriptors=4)
        fused = dict(conv, fusedOps=["conv", "add", "relu"])
        rec = self.parse({"schema": "mil-hwxc.h13-linux-plan.v1", "programs": [conv, fused]})
        count = counters(rec, "MIL conv")["ane_op_programs"]
        self.assertEqual((count["value"], count["note"]), (2, "8 TDs"))
        self.assertNotIn("ane_fused_ops", counters(rec, "program 0 (conv)"))
        ops = counters(rec, "program 1 (conv)")["ane_fused_ops"]
        self.assertEqual((ops["value"], ops["unit"], ops["note"]), (3, "ops", "conv → add → relu"))
        top = self.parse({"schema": "mil-hwxc.h13-anec-package.v2", **fused})
        self.assertEqual(counters(top, "program 0 (conv)")["ane_fused_ops"]["note"], ops["note"])
        self.assertFalse(top["evidence"]["unknowns"])

    def test_mil_chain_requires_a_complete_indexed_descriptor_map(self):
        p = dict(operation="chain", encoder="test", taskDescriptors=1, fusedOps=[])
        for tasks in ([], None, [{"index": 1, "operation": "add"}], [{"index": 0, "operation": " "}]):
            with self.subTest(tasks=tasks):
                rec = self.parse({"schema": "mil-hwxc.h13-linux-plan.v1", "schedule": "chain",
                                  "programs": [p], "tasks": tasks})
                self.assertNotIn("ane_chain_tasks", {r.get("counter") for r in rec["attribution"]})
                self.assertEqual(counters(rec, "program 0 (chain)")["ane_fused_ops"]["value"], 0)
                self.assertEqual([u["values"] for u in rec["evidence"]["unknowns"]], [["tasks"]])

    def test_mil_invalid_fusion_or_partial_task_map_never_becomes_an_op_count(self):
        for bad in (None, "add", ["add", " "], [True], [[]]):
            with self.subTest(bad=bad):
                rec = self.parse({"schema": "mil-hwxc.h13-linux-plan.v1", "schedule": "chain",
                                  "programs": [dict(operation="chain", taskDescriptors=2, encoder="test",
                                                    fused=bad, fusedOps=bad)],
                                  "tasks": [{"index": 0, "operation": "conv"}, bad]})
                self.assertFalse(counters(rec, "program 0 (chain)"))
                self.assertFalse(counters(rec, "MIL conv"))
                self.assertIn("fusedOps", str(rec["evidence"]["unknowns"]))
                self.assertIn("tasks", str(rec["evidence"]["unknowns"]))

    def test_mil_sram_pressure_is_per_program_and_not_a_measured_dma_spill(self):
        first = dict(operation="conv", encoder="test", taskDescriptors=1, sramBytes=1024,
                     dmaReadBytes=100, dmaWriteBytes=200, dmaSpillBytes=0)
        second = dict(first, operation="pool", sramBudgetBytes=768, dmaReadBytes=150, dmaWriteBytes=0)
        rec = self.parse({"schema": "mil-hwxc.h13-linux-plan.v1", "sramBudgetBytes": 1024,
                          "programs": [first, second]})
        self.assertEqual(counters(rec, "program 0 (conv)")["ane_sram_bytes"]["value"], 1024)
        self.assertNotIn("ane_sram_over_budget_bytes", counters(rec, "program 0 (conv)"))
        excess = counters(rec, "program 1 (pool)")["ane_sram_over_budget_bytes"]
        self.assertEqual((excess["value"], excess["prov"], excess["unit"]), (256, "modeled", "B"))
        self.assertEqual([counters(rec)[key]["value"] for key in
                          ("ane_dma_read_bytes", "ane_dma_write_bytes", "ane_dma_spill_bytes")], [250, 200, 0])
        (flag,) = rec["flags"]
        self.assertIn("program 1 (pool)", flag)
        self.assertIn("SRAM", flag)
        self.assertIn("spill risk", flag)
        report = xray.build_report([rec], [])
        self.assertFalse(xray_schema.has_errors(xray_schema.report_findings(report)))
        self.assertEqual(report["evidence"]["inferences"][0]["value"], 256)

    def test_mil_invalid_program_fields_do_not_hide_valid_chain_counters(self):
        p = dict(operation="chain", encoder="test", taskDescriptors=1, sramBytes=128)
        package = {"schema": "mil-hwxc.h13-anec-package.v2", "sramBudgetBytes": 64, "schedule": "chain",
                   "scratch": {"bytes": 48}}
        self.assertFalse(self.parse(package)["attribution"])
        for bad in (None, True, -1, "48"):
            with self.subTest(bad=bad):
                rec = self.parse(dict(package, programs=[dict(p, sramBudgetBytes=bad, scratchBytes=bad)]))
                self.assertEqual(counters(rec)["ane_scratch_bytes"]["value"], 48)
                self.assertEqual(counters(rec, "program 0 (chain)")["ane_sram_over_budget_bytes"]["value"], 64)
        zero = self.parse(dict(package, programs=[dict(p, scratchBytes=0, sramBudgetBytes=0)]))
        self.assertEqual(counters(zero)["ane_scratch_bytes"]["value"], 0)
        self.assertIn("spill risk", zero["flags"][0])

    def test_mil_dma_spill_is_explicit_and_not_added_to_read_or_write_bytes(self):
        p = dict(operation="add", encoder="test", taskDescriptors=1, dmaSpillBytes=512, dmaReadBytes=800,
                 dmaWriteBytes=700, sramBytes=128)
        rec = self.parse({"schema": "mil-hwxc.h14-anec-package.v1", "programs": [p], **p})
        self.assertEqual([counters(rec)[key]["value"] for key in
                          ("ane_dma_spill_bytes", "ane_dma_read_bytes", "ane_dma_write_bytes")], [512, 800, 700])
        self.assertEqual(rec["flags"], ["program 0 (add): 512 B reported DMA spill"])
        self.assertIn("512 B reported DMA spill", xray.markdown(xray.build_report([rec], [])))

    def test_mil_invalid_or_missing_bytes_do_not_complete_a_total_or_set_a_budget(self):
        p = dict(operation="add", encoder="test", taskDescriptors=1, dmaSpillBytes=16, dmaReadBytes=64,
                 dmaWriteBytes=0, sramBytes=64)
        for bad in (None, -1, 1.5, True, "10", 2**64):
            with self.subTest(bad=bad):
                other = dict(p, sramBytes=bad, dmaSpillBytes=bad, dmaWriteBytes=bad)
                rec = self.parse({"schema": "mil-hwxc.h13-linux-plan.v1", "sramBudgetBytes": bad,
                                  "programs": [p, other]})
                self.assertNotIn("ane_dma_spill_bytes", counters(rec))
                self.assertNotIn("ane_dma_write_bytes", counters(rec))
                self.assertEqual(counters(rec)["ane_dma_read_bytes"]["value"], 128)
                self.assertNotIn("ane_sram_bytes", counters(rec, "program 1 (add)"))
                self.assertEqual(rec["flags"], ["program 0 (add): 16 B reported DMA spill"])

    def test_mil_chain_scratch_is_workspace_not_evidence_of_a_spill(self):
        p = dict(operation="chain", encoder="composed-chain", taskDescriptors=1)
        for schema in ("mil-hwxc.h13-linux-plan.v1", "mil-hwxc.h14-anec-package.v1"):
            with self.subTest(schema=schema):
                rec = self.parse({"schema": schema, "schedule": "chain", "programs": [p],
                                  "scratch": {"bytes": 512, "regions": {}}})
                self.assertEqual(counters(rec)["ane_scratch_bytes"]["value"], 512)
                self.assertNotIn("ane_dma_spill_bytes", counters(rec))
                self.assertIn("scratch workspace", rec["flags"][0])
                self.assertNotIn("spill", rec["flags"][0])

    def test_mil_chain_workspace_fallback_does_not_double_count_or_leak_to_per_op(self):
        p = dict(operation="chain", encoder="test", taskDescriptors=1)
        package = {"schema": "mil-hwxc.h13-anec-package.v2", "scratch": {"bytes": 48}}
        self.assertNotIn("ane_scratch_bytes", counters(self.parse(dict(package, programs=[p]))))
        chain = dict(package, schedule="chain")
        self.assertNotIn("ane_scratch_bytes", counters(self.parse(dict(chain, programs=[p, p]))))
        both = self.parse(dict(chain, programs=[dict(p, scratchBytes=48)]))
        self.assertEqual(counters(both)["ane_scratch_bytes"]["value"], 48)
        top = self.parse({**chain, **p})
        self.assertEqual(counters(top)["ane_scratch_bytes"]["value"], 48)

    def test_mil_in_place_name_is_not_a_cross_program_transfer(self):
        b = {"name": "state", "logicalBytes": 8}
        p = dict(operation="update", encoder="test", taskDescriptors=1, inputs=[b], outputs=[b])
        package = {"schema": "mil-hwxc.h13-anec-package.v1", "programs": [p, dict(p, inputs=[], outputs=[])]}
        rec = self.parse(package)
        self.assertNotIn("ane_intermediate_dma_bytes", counters(rec))
        self.assertFalse(rec["flags"])
        package["programs"][1]["inputs"] = [b]
        shared = self.parse(package)
        self.assertNotIn("ane_intermediate_binding_bytes", counters(shared))
        self.assertIn("ane_intermediate_dma_bytes", counters(shared))

    def test_mil_intermediate_traffic_counts_each_binding_not_each_producer_consumer_pair(self):
        def binding(name, size):
            return {"name": name, "logicalBytes": size, "allocationBytes": 4096}

        p = dict(operation="add", encoder="test", taskDescriptors=1, inputs=[binding("x", 24)],
                 outputs=[binding("sum", 32)])
        q = dict(p, inputs=[binding("sum", 32)], outputs=[binding("y", 16)])
        rec = self.parse({"schema": "mil-hwxc.h13-anec-package.v1", "programs": [p, q, dict(q, outputs=[])]})
        traffic = counters(rec)["ane_intermediate_dma_bytes"]
        self.assertEqual((traffic["value"], traffic["prov"]), (96, "modeled"))
        self.assertEqual(counters(rec)["ane_intermediate_binding_bytes"]["value"], 3 * 4096)
        self.assertNotIn("ane_dma_spill_bytes", counters(rec))
        self.assertIn("sum", rec["flags"][0])
        self.assertIn("possible DMA", rec["flags"][0])

        # Dry-run plans have tensor names and padded allocations, not logical bytes.
        p["outputs"] = q["inputs"] = [{"tensor": "sum", "allocationBytes": 1024}]
        plan = {"schema": "mil-hwxc.h13-linux-plan.v1", "programs": [p, q]}
        rec = self.parse(plan)
        self.assertEqual(counters(rec)["ane_intermediate_binding_bytes"]["value"], 2048)
        self.assertNotIn("ane_intermediate_dma_bytes", counters(rec))
        for invalid in (None, [None], [{"name": []}], [{"tensor": "not_sum"}]):
            with self.subTest(invalid=invalid):
                malformed = dict(plan, programs=[p, dict(q, inputs=invalid)])
                self.assertFalse(self.parse(malformed)["flags"])

    def test_vulkan_waits_cover_only_their_union_inside_each_marker(self):
        def span(track, name, start, end):
            return dict(track=track, name=name, ts_ns=start * 1_000_000, dur_ns=(end - start) * 1_000_000)

        spans = [
            span("host", "TTFT", 1, 11), span("cpu", "prefill", 2, 7),
            span("host", "vkWaitForFences", 0, 4), span("cpu", "vkWaitSemaphoresKHR", 3, 5),
            span("cpu", "vkQueueWaitIdle", 6, 9), span("cpu", "vkDeviceWaitIdle", 11, 12),
            span("cpu", "vkQueueSubmit2", 3, 4), span("host", "vkCreateComputePipelines", 1, 2),
            span("gpu", "vkCmdDispatch qmm", 3, 6), span("gpu", "vkCmdDispatch attn", 5, 8),
            span("gpu", "gpu.wait.event", 9, 10), span("gpu", "vkWaitForFences", 1, 10),
        ]
        rec = self.parse({"schema": "vulkan-trace/1", "device": "Apple (Honeykrisp)", "spans": spans})
        ttft, prefill = counters(rec, "ttft"), counters(rec, "prefill")
        self.assertEqual({key: r["value"] for key, r in ttft.items()}, {
            "ttft_ms": 10, "vk_wait_ms": 7, "vk_wait_max_ms": 3, "vk_wait_count": 3,
            "vk_queue_submit_ms": 1, "vk_pipeline_create_ms": 1, "vk_dispatch_ms": 5, "vk_gpu_wait_ms": 1,
        })
        self.assertEqual(prefill["vk_wait_ms"]["value"], 4)
        self.assertEqual(prefill["vk_wait_max_ms"]["value"], 2)
        self.assertEqual(prefill["vk_dispatch_ms"]["value"], 4)
        self.assertNotIn("vk_gpu_wait_ms", prefill)
        self.assertNotIn("vk_pipeline_create_ms", prefill)
        self.assertNotIn("dispatch_stall_cycles", ttft)
        self.assertIn("host wait on a GPU track", " ".join(rec["flags"]))
        self.assertTrue(all(row["prov"] == "measured" for row in ttft.values()))

    def test_queue_submit_latency_is_compared_even_when_count_is_unchanged(self):
        def report(duration):
            spans = [dict(track="host", name="prefill", ts_ns=0, dur_ns=10_000_000),
                     dict(track="cpu", name="vkQueueSubmit", ts_ns=0, dur_ns=duration)]
            rec = self.parse({"schema": "vulkan-trace/1", "spans": spans})
            return xray.build_report([rec], [])

        diff = xray.diff(report(1_000_000), report(3_000_000))
        counter = next(row for row in diff["deltas"] if row.get("counter") == "vk_queue_submit_ms")
        self.assertEqual(counter["direction"], "regression")

    def test_ambiguous_or_absent_windows_do_not_invent_ttft(self):
        marker = dict(track="cpu", name="prefill", ts_ns=0, dur_ns=100)
        wait = dict(track="cpu", name="vkQueueWaitIdle", ts_ns=10, dur_ns=0)
        rec = self.parse({"schema": "vulkan-trace/1", "spans": [marker, marker, wait]})
        self.assertFalse(counters(rec, "prefill"))
        self.assertTrue(any("multiple prefill" in f for f in rec["flags"]))
        rec = self.parse({"schema": "vulkan-trace/1", "spans": [marker, wait]})
        self.assertFalse(counters(rec, "ttft"))
        self.assertEqual(counters(rec, "prefill")["vk_wait_ms"]["value"], 0)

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
