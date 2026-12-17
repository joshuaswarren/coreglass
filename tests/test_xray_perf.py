"""`perf stat` receipts (default text, -x CSV, -j JSON) on Apple hybrid CPUs.

The fixtures are real captures from an M1 under Linux (perf 7.3.7, one 1 s
python loop). Ground truth for the instruction count is the pinned runs: the
P-core-only `-e` runs (perf-stat.csv, perf-stat.jsonl) and the E-core-pinned
run both retire ~2.397e9 instructions at 100% counted time."""
import unittest
from pathlib import Path

from coreglass import xray

FIXTURES = Path(__file__).parent / "fixtures" / "xray"
TRUE_INSTRUCTIONS = 2.397e9


def rows(rec, prefix):
    return {r["label"]: r for r in rec["attribution"] if r["label"].startswith(prefix)}


class PerfStatHybrid(unittest.TestCase):
    def setUp(self):
        self.rec = xray.parse(FIXTURES / "perf-stat-hybrid.txt")

    def test_kind(self):
        self.assertEqual((self.rec["tool"], self.rec["kind"]), ("perf", "stat"))

    def test_cluster_counts_are_unscaled(self):
        # perf printed 1.08e9 (30.93%) + 2.99e9 (69.07%) = 4.07e9: each cluster
        # scaled by 1/(share of time on it). The raw counts sum to the truth.
        ins = rows(self.rec, "instructions, ")
        self.assertEqual(set(ins), {"instructions, E-cores (apple_icestorm_pmu)",
                                    "instructions, P-cores (apple_firestorm_pmu)"})
        total = sum(r["value"] for r in ins.values())
        self.assertAlmostEqual(total / TRUE_INSTRUCTIONS, 1.0, delta=0.005)
        self.assertEqual(ins["instructions, P-cores (apple_firestorm_pmu)"]["value"],
                         round(2986008123 * 69.07 / 100))
        self.assertTrue(all(r["prov"] == "measured" for r in ins.values()))
        self.assertTrue(any("scaled" in f for f in self.rec["flags"]))

    def test_ipc_and_branch_miss_per_cluster(self):
        ipc = rows(self.rec, "IPC, ")
        self.assertAlmostEqual(ipc["IPC, P-cores (apple_firestorm_pmu)"]["value"],
                               2986008123 / 495138254, places=3)
        self.assertAlmostEqual(ipc["IPC, E-cores (apple_icestorm_pmu)"]["value"],
                               1081508917 / 374077145, places=3)
        bm = rows(self.rec, "branch-miss rate, ")
        self.assertAlmostEqual(bm["branch-miss rate, E-cores (apple_icestorm_pmu)"]["value"],
                               100 * 1265588 / 201607315, places=3)

    def test_no_share_so_the_summary_ranking_is_untouched(self):
        self.assertTrue(all("share" not in r for r in self.rec["attribution"]))

    def test_task_clock_elapsed_and_user_only_caveat(self):
        self.assertEqual(rows(self.rec, "task-clock")["task-clock"]["value"], 193.83)
        self.assertAlmostEqual(rows(self.rec, "time elapsed")["time elapsed"]["value"], 202.488, places=3)
        self.assertTrue(any("user-space only" in f for f in self.rec["flags"]))


class PerfStatOtherShapes(unittest.TestCase):
    def test_repeat_runs_are_modeled_with_variance(self):
        rec = xray.parse(FIXTURES / "perf-stat-repeat.txt")
        self.assertEqual(rec["meta"]["runs"], 3)
        ins = rows(rec, "instructions, ")
        # -r averages perf's scaled counts across runs, so the rebuild is approximate
        self.assertAlmostEqual(sum(r["value"] for r in ins.values()) / TRUE_INSTRUCTIONS, 1.0, delta=0.03)
        self.assertTrue(all(r["prov"] == "modeled" for r in ins.values()))
        self.assertIn("+-0.85% over 3 runs", ins["instructions, P-cores (apple_firestorm_pmu)"]["note"])

    def test_ecore_pinned_run_names_the_idle_cluster(self):
        rec = xray.parse(FIXTURES / "perf-stat-ecore.txt")
        ins = rows(rec, "instructions, ")
        self.assertEqual(list(ins), ["instructions, E-cores (apple_icestorm_pmu)"])
        self.assertEqual(ins["instructions, E-cores (apple_icestorm_pmu)"]["value"], 2402907170)
        self.assertTrue(any("apple_firestorm_pmu" in f and "not counted" in f for f in rec["flags"]))

    def test_csv_and_json_match_the_pinned_truth(self):
        for name, ipc in (("perf-stat.csv", 2396880383 / 407404023),
                          ("perf-stat.jsonl", 2396887385 / 405588585)):
            with self.subTest(name):
                rec = xray.parse(FIXTURES / name)
                self.assertEqual((rec["tool"], rec["kind"]), ("perf", "stat"))
                ins = rows(rec, "instructions, ")
                self.assertAlmostEqual(sum(r["value"] for r in ins.values()) / TRUE_INSTRUCTIONS, 1.0, delta=0.005)
                self.assertAlmostEqual(rows(rec, "IPC, ")["IPC, P-cores (apple_firestorm_pmu)"]["value"], ipc, places=3)

    def test_repeat_csv_reads_pct_past_the_variance_column(self):
        # -r -x,: value,unit,event,variance%,runtime,pct; shares floored to 83 + 16 = 99
        rec = xray.parse(FIXTURES / "perf-stat-repeat.csv")
        self.assertIsNone(rec["meta"]["runs"])  # CSV does not print the run count
        ins = rows(rec, "instructions, ")
        p = ins["instructions, P-cores (apple_firestorm_pmu)"]
        self.assertEqual(p["value"], round(2829460707 * 83 / 100))
        self.assertEqual(ins["instructions, E-cores (apple_icestorm_pmu)"]["value"], round(722123947 * 16 / 100))
        self.assertEqual(p["prov"], "modeled")
        self.assertIn("+-1.85% over repeated runs", p["note"])

    def test_repeat_json_variance_key(self):
        rec = xray.parse(FIXTURES / "perf-stat-repeat.jsonl")
        ins = rows(rec, "instructions, ")
        self.assertEqual(list(ins), ["instructions, P-cores (apple_firestorm_pmu)"])
        p = ins["instructions, P-cores (apple_firestorm_pmu)"]
        self.assertEqual(p["value"], 2611689720)
        self.assertEqual(p["prov"], "measured")  # counted 100% of the time: nothing to rebuild
        self.assertIn("+-4.12% over repeated runs", p["note"])
        self.assertTrue(any("apple_icestorm_pmu" in f and "not counted" in f for f in rec["flags"]))

    def test_single_pmu_multiplexing_keeps_perf_estimate_and_flags_it(self):
        text = (" Performance counter stats for 'x':\n\n"
                "   1000000      cycles:u      (50.00%)\n"
                "   3000000      instructions:u      (50.00%)\n\n"
                "       0.1 seconds time elapsed\n")
        p = FIXTURES.parent / "_mux.txt"
        p.write_text(text)
        try:
            rec = xray.parse(p)
        finally:
            p.unlink()
        ins = rows(rec, "instructions, ")
        self.assertEqual(ins["instructions, all CPUs"]["value"], 3000000)
        self.assertEqual(ins["instructions, all CPUs"]["prov"], "modeled")
        self.assertTrue(any("multiplexed" in f for f in rec["flags"]))


if __name__ == "__main__":
    unittest.main()
