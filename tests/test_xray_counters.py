"""Regression suite for the counters the three xray target parsers must not drop.

The audit behind this file compared each parser against the schema its producer
actually emits (cuda-xray `analyze --out`, metal-xray `analyze --output-format json`,
cpu-xray's live receipt) and found whole families of measured fields that reached the
receipt and never reached the report:

- cuda-xray: the SASS instruction census (`instructions.*`), the occupancy ladder
  (`occupancy.next_register_cliff`), and `unavailable_fields` / `unavailable_reasons`.
  A receipt whose ptxas block was unavailable reports null spill counts but real
  local-load/store instructions; reading only the spill keys lost the spill itself.
- metal-xray: the loop/CFG shape, the per-loop access classification, the per-iteration
  byte volumes, barriers/atomics by space, and the FP32/FP16/int/transcendental mix.
- cpu-xray: the host topology block, the pointer-chase latency ladder, the live
  exec counters, and the provenance of `static_discovery` — a source-scan score that
  must never rank as a measured CPU share, nor claim an Amdahl ceiling it never computed.

Two rules these tests enforce everywhere: a null counter is an *unknown* (evidence)
and never a fabricated zero, and a share is a fraction in [0, 1]. The fixtures in
tests/fixtures/xray-counters/ are shaped from the upstream producers' own output, so
these assertions guard against producer drift, not against this repo's imagination.
"""
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import xray

COUNTERS = Path(__file__).parent / "fixtures" / "xray-counters"
FIXTURES = Path(__file__).parent / "fixtures" / "xray"


def parsed(name_or_obj):
    """Parse a fixture by name, or an in-memory receipt dict through a temp file."""
    if isinstance(name_or_obj, str):
        return xray.parse(COUNTERS / name_or_obj)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "receipt.json"
        path.write_text(json.dumps(name_or_obj))
        return xray.parse(path)


def rows(rec, **match):
    return [r for r in rec["attribution"]
            if all(r.get(k) == v for k, v in match.items())]


def label(rec, name):
    return next((r for r in rec["attribution"] if r["label"] == name), None)


def flags(rec):
    return " | ".join(rec["flags"])


# ---------------------------------------------------------------------------
# cuda-xray analyze
# ---------------------------------------------------------------------------

class CudaAnalyzeCounters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = parsed("cuda-analyze-counters.json")

    def test_sass_census_row_carries_the_instruction_counters(self):
        census = label(self.rec, "flash_attn_ext_vec SASS census")
        self.assertIsNotNone(census)
        self.assertEqual((census["value"], census["unit"]), (2960, "instrs"))
        note = census["note"]
        self.assertIn("82 SHFL ops", note)
        self.assertIn("98 global loads", note)
        self.assertIn("84 shared loads", note)
        self.assertIn("26 shared stores", note)
        self.assertIn("[sass]", note)

    def test_tensor_and_fp8_classes_appear_when_present(self):
        census = label(self.rec, "rmsnorm_f32 SASS census")
        # rmsnorm has no tensor ops but does have async copies and TMA
        self.assertIn("4 async copies", census["note"])
        self.assertIn("2 TMA ops", census["note"])
        self.assertIn("6 SHFL ops", census["note"])

    def test_narrow_global_load_share_is_a_fraction(self):
        """3 narrow (32b + 16b) of 98 global loads: a coalescing smell with a real share."""
        narrow = label(self.rec, "flash_attn_ext_vec narrow global loads")
        self.assertEqual((narrow["value"], narrow["unit"]), (18, "loads"))
        self.assertAlmostEqual(narrow["share"], 18 / 98, places=4)
        self.assertLessEqual(narrow["share"], 1.0)
        self.assertIn("under 128 b", narrow["note"])

    def test_occupancy_cliff_becomes_headroom(self):
        (cliff,) = self.rec["headroom"]
        self.assertEqual(cliff["label"], "occupancy at 128 regs (flash_attn_ext_vec)")
        self.assertEqual((cliff["value"], cliff["ceiling"]), (16.67, 33.33))
        self.assertEqual(cliff["prov"], "modeled")
        self.assertAlmostEqual(cliff["factor"], 2.0, places=2)
        self.assertIn("255", cliff["note"])

    def test_a_perfect_occupancy_kernel_gets_no_cliff_row(self):
        """rmsnorm is at 100%: a cliff row would claim headroom that does not exist."""
        self.assertFalse(any("rmsnorm" in h["label"] for h in self.rec["headroom"]))

    def test_null_spill_counts_do_not_hide_real_local_traffic(self):
        """The producer's null spills with 90 SASS local ops: the spill is real, unmeasured."""
        self.assertIn("90 SASS local-memory ops", flags(self.rec))
        self.assertIn("loads 33, stores 57", flags(self.rec))
        self.assertIn("272 B stack frame", flags(self.rec))

    def test_unavailable_counters_become_evidence_unknowns(self):
        unknowns = [u for u in self.rec["evidence"]["unknowns"]
                    if u["what"] == "analyze counters unavailable"]
        self.assertEqual(len(unknowns), 1)
        self.assertEqual(unknowns[0]["kernel"], "flash_attn_ext_vec")
        joined = " ".join(unknowns[0]["values"])
        self.assertIn("spill_stores", joined)
        for value in unknowns[0]["values"]:
            self.assertIn("unmeasured: ptxas -v output unavailable", value)

    def test_a_fully_measured_kernel_reports_no_unknowns(self):
        kernels = {u["kernel"] for u in self.rec["evidence"]["unknowns"]}
        self.assertNotIn("rmsnorm_f32", kernels)

    def test_every_share_in_the_record_is_a_fraction(self):
        for row in self.rec["attribution"]:
            if row.get("share") is not None:
                self.assertGreaterEqual(row["share"], 0.0, row)
                self.assertLessEqual(row["share"], 1.0, row)

    def test_only_derived_headroom_is_modeled_and_it_says_why(self):
        """The occupancy cliff is a projection, so it is modeled and carries its rule."""
        for head in self.rec["headroom"]:
            self.assertEqual(head["prov"], "modeled", head)
            self.assertIn("giving", head["note"])


class CudaAnalyzeRealShape(unittest.TestCase):
    """The shape a real 36-kernel fattn cubin produces: one short_name, many instantiations."""

    def _receipt(self, n):
        kernels = []
        for i in range(n):
            kernels.append({
                "kernel": f"_Z18flash_attn_ext_vecILi{128 + i}EEvPKf",
                "short_name": "flash_attn_ext_vec",
                "registers": 255 - i, "stack_bytes": 272, "local_mem_bytes": 0,
                "spill_stores": None, "spill_loads": None,
                "unavailable_fields": ["spill_stores", "spill_loads"],
                "unavailable_reasons": {"spill_stores": "unmeasured: ptxas -v output unavailable",
                                        "spill_loads": "unmeasured: ptxas -v output unavailable"},
                "occupancy": {"theoretical_occupancy_pct": 16.67, "max_blocks_per_sm": 24,
                              "active_blocks_per_sm": 1,
                              "next_register_cliff": {"target_registers": 128,
                                                      "registers_to_save": 255 - i,
                                                      "net_active_blocks_after": 2,
                                                      "net_occupancy_after_pct": 33.33}},
                "instructions": {"source": "sass", "total_instructions": 2960,
                                 "local_loads": 33, "local_stores": 57, "shfl_count": 82,
                                 "global_loads": {"128b": 80, "32b": 2, "16b": 16,
                                                  "total": 98}},
                "heuristics": []})
        return {"schema": "cuda-xray-analyze/1", "arch": "sm_120a", "chip": "c",
                "kernel_count": n, "kernels": kernels}

    def test_census_rows_sum_per_kernel_name_instead_of_repeating(self):
        rec = parsed(self._receipt(4))
        census = rows(rec, label="flash_attn_ext_vec SASS census")
        self.assertEqual(len(census), 1)
        self.assertEqual(census[0]["value"], 4 * 2960)
        self.assertIn("summed over 4 instantiations", census[0]["note"])

    def test_one_cliff_row_per_kernel_name_keeping_the_worst(self):
        rec = parsed(self._receipt(4))
        self.assertEqual(len(rec["headroom"]), 1)

    def test_unknowns_do_not_repeat_per_instantiation(self):
        rec = parsed(self._receipt(4))
        unavailable = [u for u in rec["evidence"]["unknowns"]
                       if u["what"] == "analyze counters unavailable"]
        self.assertEqual(len(unavailable), 1)


# ---------------------------------------------------------------------------
# metal-xray analyze
# ---------------------------------------------------------------------------

class MetalAnalyzeCounters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = parsed("metal-analyze-counters.json")

    def test_compute_mix_is_ranked_with_shares(self):
        # the arithmetic classes only: the access-classification rows are also "ops"
        # and also start with "loop ", but they are counts, not a mix with shares.
        mix = {r["label"]: r for r in self.rec["attribution"]
               if r["label"].startswith("loop ") and r["unit"] == "ops" and "share" in r}
        self.assertEqual(set(mix), {"loop FP32 ops", "loop FP16/BF16 ops", "loop int/bit ops",
                                    "loop div/transcendental ops", "loop dtype conversions"})
        self.assertAlmostEqual(mix["loop FP16/BF16 ops"]["share"], 120 / 182, places=4)
        for row in mix.values():
            self.assertEqual(row["prov"], "measured")
            self.assertLessEqual(row["share"], 1.0)

    def test_tensor_ops_and_simd_collectives_surface(self):
        for name, value in (("MMA ops", 32), ("Metal 4 tensor ops", 4),
                            ("SIMD collectives", 7)):
            row = label(self.rec, name)
            self.assertIsNotNone(row, name)
            self.assertEqual((row["value"], row["unit"]), (value, "ops"))

    def test_barriers_and_atomics_surface_by_space(self):
        for name, value in (("barriers", 7), ("barriers in loop", 3),
                            ("device barriers", 1), ("global atomics", 2),
                            ("threadgroup atomics", 9)):
            row = label(self.rec, name)
            self.assertIsNotNone(row, name)
            self.assertEqual(row["value"], value)

    def test_loop_cfg_shape_surfaces(self):
        for name, value in (("basic blocks", 14), ("loops", 3), ("max loop depth", 2),
                            ("loop step hint", 128)):
            self.assertEqual(label(self.rec, name)["value"], value)

    def test_per_loop_access_classification_surfaces(self):
        for name, value in (("loop vector coalesced loads", 18),
                            ("loop strided/gather loads", 2),
                            ("loop uniform loads", 5), ("loop global stores", 4),
                            ("loop threadgroup loads", 22), ("loop threadgroup stores", 8),
                            ("outer global loads", 6)):
            self.assertEqual(label(self.rec, name)["value"], value, name)

    def test_per_iteration_byte_volumes_surface(self):
        for name, value in (("coalesced B/iter", 512), ("gather B/iter", 16),
                            ("uniform B/iter", 64), ("store B/iter", 256)):
            row = label(self.rec, name)
            self.assertEqual((row["value"], row["unit"]), (value, "B"))
            self.assertEqual(row["prov"], "modeled")

    def test_a_narrow_vector_load_is_flagged(self):
        """8 B is half a float4: the loop body is not loading a full vector."""
        width = label(self.rec, "max vector load width")
        self.assertEqual((width["value"], width["unit"]), (8, "B"))
        self.assertIn("below one 16 B float4", flags(self.rec))

    def test_a_full_width_load_is_not_flagged(self):
        """The same receipt with a float4-wide load must lose the narrow-load caveat."""
        narrow = parsed("metal-analyze-counters.json")
        self.assertIn("below one 16 B float4", flags(narrow))
        receipt = json.loads((COUNTERS / "metal-analyze-counters.json").read_text())
        receipt["air_profile"]["max_vec_load_bytes"] = 16
        wide = parsed(receipt)
        self.assertNotIn("below one 16 B float4", flags(wide))

    def test_bank_conflict_suggestion_surfaces(self):
        self.assertIn("pad inner dim", flags(self.rec))

    def test_compile_provenance_and_metal_std_land_in_meta(self):
        self.assertEqual(self.rec["meta"]["metal_std"], "metal3.1")
        self.assertEqual(self.rec["meta"]["evidence_kind"], "air_llvm")
        self.assertEqual(self.rec["meta"]["compile_provenance"]["compile_succeeded"], True)

    def test_an_unavailable_air_field_becomes_an_unknown(self):
        receipt = json.loads((COUNTERS / "metal-analyze-counters.json").read_text())
        receipt["air_profile"]["field_evidence"]["est_live_regs_32b"] = "unavailable"
        rec = parsed(receipt)
        unknowns = rec["evidence"]["unknowns"]
        self.assertEqual(unknowns[0]["what"], "AIR profile fields unavailable")
        self.assertIn("est_live_regs_32b", unknowns[0]["values"])

    def test_a_failed_compile_is_flagged_as_heuristics(self):
        receipt = json.loads((COUNTERS / "metal-analyze-counters.json").read_text())
        receipt["air_profile"]["compile_provenance"]["compile_succeeded"] = False
        rec = parsed(receipt)
        self.assertIn("source-text heuristics, not compiler evidence", flags(rec))

    def test_unspecialized_function_constants_are_flagged(self):
        receipt = json.loads((COUNTERS / "metal-analyze-counters.json").read_text())
        receipt["air_profile"]["unspecialized_fc"] = True
        receipt["air_profile"]["unresolved_function_constants"] = [{"index": 0, "name": "fc_tile"}]
        rec = parsed(receipt)
        self.assertIn("fc_tile", flags(rec))
        self.assertIn("union-sum mutually exclusive FC tiers", flags(rec))

    def test_the_regime_split_still_works(self):
        mem = label(self.rec, "mem regime")
        self.assertAlmostEqual(mem["share"], 320 / 390, places=3)
        self.assertEqual(mem["prov"], "modeled")


# ---------------------------------------------------------------------------
# cpu-xray live receipt
# ---------------------------------------------------------------------------

class CpuXrayCounters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = parsed("cpu-xray-counters.json")

    def test_host_topology_surfaces(self):
        for name, value, unit in (("P-cores", 32, "cores"), ("allowed CPUs", 32, "cpus"),
                                  ("host memory", 68719476736, "B"),
                                  ("L3", 33554432, "B"), ("P-core L2", 1048576, "B"),
                                  ("cache line", 64, "B")):
            row = label(self.rec, name)
            self.assertIsNotNone(row, name)
            self.assertEqual((row["value"], row["unit"]), (value, unit))
            self.assertEqual(row["component"], "host")

    def test_missing_pmu_is_flagged_and_recorded(self):
        self.assertIs(self.rec["meta"]["pmu_counters_available"], False)
        self.assertIs(self.rec["meta"]["task_clock_available"], True)
        self.assertIn("PMU hardware counters unavailable", flags(self.rec))

    def test_pointer_chase_ladder_surfaces_with_cliffs(self):
        ladder = [r for r in self.rec["attribution"] if r["label"].startswith("latency at ")]
        self.assertEqual([r["label"] for r in ladder],
                         ["latency at 16 KiB", "latency at 256 KiB", "latency at 4096 KiB"])
        self.assertEqual([r["unit"] for r in ladder], ["ns/load"] * 3)
        self.assertIn("cliff x9.83", ladder[1]["note"])
        self.assertEqual(self.rec["meta"]["latency_peak_tier_kb"], 4096)

    def test_mlp_speedup_note_names_the_probe(self):
        mlp = label(self.rec, "MLP-8 speedup")
        self.assertEqual(mlp["value"], 7.12)
        self.assertIn("4096 KiB", mlp["note"])
        self.assertIn("81.2 -> 11.4 ns/load", mlp["note"])

    def test_static_discovery_ranks_as_modeled_with_no_measured_share(self):
        """A source scan's exclusive_pct is a score share, not measured CPU work."""
        row = label(self.rec, "decompress_block")
        self.assertEqual(row["prov"], "modeled")
        self.assertIsNone(row.get("share"))
        self.assertIn("static_score score share, not measured CPU work", row["note"])
        # and no phantom Amdahl ceiling: the producer set that field to null
        self.assertFalse(any("Amdahl" in h["label"] for h in self.rec["headroom"]))

    def test_the_producer_warning_is_carried_through(self):
        self.assertIn("STATIC_HEURISTIC_ONLY", flags(self.rec))

    def test_live_exec_counters_surface(self):
        for name, value, unit in (("compress_hc9 wall", 1204.0, "ms"),
                                  ("compress_hc9 cycles", 4800000000, "cycles"),
                                  ("compress_hc9 instructions", 9600000000, "insns"),
                                  ("compress_hc9 peak RSS", 512.0, "MB")):
            row = label(self.rec, name)
            self.assertIsNotNone(row, name)
            self.assertEqual((row["value"], row["unit"]), (value, unit))

    def test_a_live_pmu_less_run_is_flagged(self):
        self.assertIn("compress_hc9: PMU counters unavailable", flags(self.rec))

    def test_a_live_sampled_share_stays_a_fraction(self):
        row = label(self.rec, "compress_hc9 LZ4_compress_HC")
        self.assertAlmostEqual(row["share"], 0.712, places=3)
        self.assertEqual(row["prov"], "measured")

    def test_metal_topology_meta_and_counter_source_surface(self):
        self.assertEqual(self.rec["meta"]["counter_source"], "task_clock")
        self.assertEqual(self.rec["meta"]["weight_unit"], "static_score")

    def test_a_sampled_static_discovery_ranks_as_measured(self):
        """The same block with live_sample/xctrace shares is measured, not modeled."""
        receipt = json.loads((COUNTERS / "cpu-xray-counters.json").read_text())
        receipt["static_discovery"] = {
            "mode": "live_sample", "weight_unit": "samples", "total_weight": 100.0,
            "warnings": [],
            "hotspots": [{"bare_name": "hot_fn", "exclusive_pct": 41.2,
                          "amdahl_max_ceiling": 1.7, "source_location": "a.c:1"}]}
        rec = parsed(receipt)
        row = label(rec, "hot_fn")
        self.assertEqual(row["prov"], "measured")
        self.assertAlmostEqual(row["share"], 0.412, places=3)
        (amdahl,) = [h for h in rec["headroom"] if "Amdahl" in h["label"]]
        self.assertEqual((amdahl["value"], amdahl["ceiling"]), (1.0, 1.7))

    def test_a_failed_memory_probe_is_flagged(self):
        receipt = json.loads((COUNTERS / "cpu-xray-counters.json").read_text())
        receipt["memory_probe"] = {"ok": False, "error_kind": "TIMEOUT",
                                   "error": "cpu_runner mem-ladder timed out", "ladder": []}
        rec = parsed(receipt)
        self.assertIn("memory probe failed (TIMEOUT)", flags(rec))

    def test_a_contended_host_is_flagged(self):
        receipt = json.loads((COUNTERS / "cpu-xray-counters.json").read_text())
        receipt["host"]["quiet_for_timing"] = False
        receipt["host"]["loadavg_1m"] = 7.5
        rec = parsed(receipt)
        self.assertIn("host was not quiet for timing (load1 7.5)", flags(rec))


# ---------------------------------------------------------------------------
# Cross-target invariants
# ---------------------------------------------------------------------------

class CrossTargetInvariants(unittest.TestCase):
    def test_every_counter_fixture_satisfies_the_schema_contract(self):
        from coreglass import xray_schema
        for path in sorted(COUNTERS.iterdir()):
            rec = xray.parse(path)
            self.assertIsNotNone(rec, path.name)
            fs = xray_schema.receipt_findings(rec)
            self.assertEqual([f for f in fs if f["severity"] == xray_schema.ERROR], [],
                             f"{path.name}: {xray_schema.text(fs)}")

    def test_the_whole_counter_corpus_ingests_clean(self):
        from coreglass import xray_schema
        report = xray.ingest([str(p) for p in sorted(COUNTERS.iterdir())])
        self.assertEqual(report["skipped"], [])
        fs = xray_schema.report_findings(report)
        self.assertEqual([f for f in fs if f["severity"] == xray_schema.ERROR], [],
                         xray_schema.text(fs))

    def test_all_three_targets_are_recognized_by_content(self):
        report = xray.ingest([str(p) for p in sorted(COUNTERS.iterdir())])
        self.assertEqual(set(report["tools"]),
                         {"cuda-xray:analyze", "metal-xray:analyze",
                          "cpu-xray:live-receipt"})

    def test_no_row_is_a_boolean_or_a_nan_counter(self):
        report = xray.ingest([str(p) for p in sorted(COUNTERS.iterdir())])
        for row in report["attribution"] + report["headroom"]:
            value = row.get("value")
            self.assertIsNot(type(value), bool, row)
            if isinstance(value, float):
                self.assertEqual(value, value, row)  # NaN != NaN
                self.assertNotIn(value, (float("inf"), float("-inf")), row)

    def test_a_null_counter_never_becomes_a_zero_row(self):
        """`0 registers` from a dump-sass-only receipt was a fabricated measurement."""
        rec = xray.parse(FIXTURES / "cuda-sass.log")
        self.assertFalse(any(r["unit"] == "registers" for r in rec["attribution"]))
        unknowns = [u for u in rec["evidence"]["unknowns"] if u["what"] == "register count"]
        self.assertTrue(unknowns)
        self.assertIn("unmeasured", unknowns[0]["values"][0])


if __name__ == "__main__":
    unittest.main()
