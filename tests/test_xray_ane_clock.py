"""ANE clock level and boost state in omarchy-ane's `ane_timeline` ring and `ane_stats` file (omarchy-ane#929).

The two fixtures are the driver's own output: ane/ane_stats_show.c and ane_stats_emit() built in user space with
synthetic times. 4 jobs of 100 us ran with no clock level held (aux 0), then 8 jobs of 60 us at level 5 (aux 6)."""
import tempfile
import unittest
from pathlib import Path

from coreglass import xray
from coreglass.xray_schema import receipt_findings, report_findings

FIXTURES = Path(__file__).parent / "fixtures" / "xray"
RING = (FIXTURES / "ane-timeline-clock.txt").read_text()
STATS = (FIXTURES / "ane_stats-clock.txt").read_text()
HEADER, *JOBS = RING.splitlines()


def parsed(text, name="ane.timeline"):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / name
        p.write_text(text)
        return xray.parse(p)


def ring(jobs, header=HEADER):
    return "\n".join([header, *jobs]) + "\n"


def with_aux(values):
    """The fixture's jobs with these aux values, newest first."""
    return [f"{job.rsplit(' ', 1)[0]} {aux}" for job, aux in zip(JOBS, values, strict=True)]


def by_label(rows):
    return {r["label"]: r for r in rows}


class RingClockLevels(unittest.TestCase):
    def test_a_ring_with_the_aux_column_is_a_receipt(self):
        rec = parsed(RING)
        self.assertEqual((rec["tool"], rec["kind"], rec["meta"]["rows"]), ("omarchy-ane", "ring-timeline", 12))
        rows = by_label(rec["timeline"])
        self.assertEqual([rows[k]["spans"] for k in ("exec", "dispatch", "host-gap")], [12, 12, 11])
        self.assertEqual(rows["host-gap"]["median_us"], 70.0)
        self.assertEqual(receipt_findings(rec), [])

    def test_the_aux_column_changes_no_other_number(self):
        old = parsed(ring([job.rsplit(" ", 1)[0] for job in JOBS], HEADER.replace(" aux", "")))
        new = parsed(RING)
        self.assertEqual([{**r, "src": ""} for r in new["timeline"][:3]], [{**r, "src": ""} for r in old["timeline"]])
        self.assertEqual([{**r, "src": ""} for r in new["headroom"]], [{**r, "src": ""} for r in old["headroom"]])
        self.assertNotIn("clock_levels", old["meta"])
        self.assertEqual((old["attribution"], old["flags"]), ([], []))

    def test_exec_time_is_split_by_clock_level(self):
        rec = parsed(RING)
        rows = by_label(rec["timeline"])
        fast, slow = rows["exec at clock level 5"], rows["exec with no clock level held"]
        self.assertEqual((fast["spans"], fast["median_us"], fast["busy_ms"]), (8, 60.0, 0.48))
        self.assertEqual((slow["spans"], slow["median_us"], slow["busy_ms"]), (4, 100.0, 0.4))
        # shares of one ring window, so they add up to the exec row
        self.assertEqual(fast["wall_ms"], rows["exec"]["wall_ms"])
        self.assertAlmostEqual(fast["busy_ms"] + slow["busy_ms"], rows["exec"]["busy_ms"])
        jobs = by_label(rec["attribution"])
        self.assertEqual(jobs["jobs at clock level 5"]["value"], 8)
        self.assertEqual(jobs["jobs with no clock level held"]["value"], 4)
        self.assertEqual(rec["meta"]["clock_levels"], {"5": 8, "none": 4})
        self.assertTrue(any("different clock levels" in f for f in rec["flags"]), rec["flags"])

    def test_one_level_needs_no_split_and_no_flag(self):
        rec = parsed(ring(with_aux([6] * 12)))
        self.assertEqual([r["label"] for r in rec["timeline"]], ["exec", "dispatch", "host-gap"])
        self.assertEqual([(a["label"], a["value"]) for a in rec["attribution"]], [("jobs at clock level 5", 12)])
        self.assertEqual(rec["flags"], [])

    def test_all_zero_aux_is_not_captured_never_level_0(self):
        # ane_t6021 always writes 0; ane.ko writes 0 whenever it holds no level
        rec = parsed(ring(with_aux([0] * 12)))
        self.assertEqual(rec["attribution"], [])
        self.assertEqual([r["label"] for r in rec["timeline"]], ["exec", "dispatch", "host-gap"])
        self.assertTrue(any("clock level not captured" in f for f in rec["flags"]), rec["flags"])
        self.assertNotIn("level 0:", " ".join(rec["flags"]))

    def test_aux_is_a_clock_level_only_on_a_ring_that_names_the_ane(self):
        gpu = parsed(RING.replace("ane_timeline", "agx_timeline"), "agx.timeline")
        self.assertEqual((gpu["tool"], gpu["attribution"]), ("omarchy-gpu", []))
        unnamed = parsed("\n".join(JOBS) + "\n", "dump.txt")
        self.assertEqual((unnamed["kind"], unnamed["attribution"]), ("ring-timeline", []))

    def test_columns_a_later_driver_appends_are_skipped(self):
        rec = parsed(ring([f"{job} 7 0x1f" for job in JOBS]))
        self.assertEqual(rec["meta"]["clock_levels"], {"5": 8, "none": 4})
        # without the ring's name, a wider table of numbers is not a ring
        self.assertIsNone(xray._ring_timeline("\n".join(f"{job} 7" for job in JOBS), Path("table.txt")))

    def test_a_ring_where_only_some_rows_have_aux_says_the_split_is_missing(self):
        rec = parsed(ring([*JOBS[:6], *(job.rsplit(" ", 1)[0] for job in JOBS[6:])]))
        self.assertEqual((rec["meta"]["rows"], rec["attribution"]), (12, []))
        self.assertTrue(any("6 of 12 rows have no aux column" in f for f in rec["flags"]), rec["flags"])

    def test_jobs_that_took_no_time_do_not_stop_the_run(self):
        rec = parsed(ring(["4 300 300 300 1 0 1 6", "2 200 200 200 1 0 1 6"]))
        self.assertEqual(rec["meta"]["clock_levels"], {"5": 2})
        self.assertNotIn("ane dispatch share of a call", by_label(rec["headroom"]))

    def test_diff_shows_a_changed_clock_mix_and_never_gates_on_it(self):
        d = xray.diff(xray.build_report([parsed(ring(with_aux([6] * 12)))], []), xray.build_report([parsed(RING)], []))
        moved = by_label(d["deltas"])["jobs at clock level 5"]
        self.assertEqual((moved["before"], moved["after"], moved["direction"]), (12, 8, "changed"))
        self.assertEqual([r["label"] for r in d["new"]], ["jobs with no clock level held"])
        self.assertIsNone(xray.diff_gate(d))


class StatsClockAndBoost(unittest.TestCase):
    def test_level_and_boost_are_gauges(self):
        rec = parsed(STATS, "ane_stats")
        rows = by_label(rec["attribution"])
        self.assertEqual((rows["clock level held"]["value"], rows["clock level held"]["component"]), (5, "ane"))
        self.assertEqual(rows["CPU-cluster boost held"]["value"], 1)
        for label in ("clock level held", "CPU-cluster boost held"):
            self.assertNotIn("monotonic", rows[label])
            self.assertIn("when the file was read", rows[label]["note"])
        self.assertEqual(receipt_findings(rec), [])

    def test_minus_one_is_no_level_held_not_a_value(self):
        # ane.ko drops the level at every runtime suspend, so an idle ANE reads -1 whatever its jobs ran at
        rec = parsed(STATS.replace("dvfs_level 5", "dvfs_level -1"), "ane_stats")
        self.assertNotIn("clock level held", by_label(rec["attribution"]))
        self.assertTrue(any("dvfs_level -1" in f and "ane_timeline" in f for f in rec["flags"]), rec["flags"])
        self.assertEqual(rec["meta"]["counters"]["dvfs_level"], -1)

    def test_values_the_driver_cannot_write_are_flagged_and_not_reported(self):
        rec = parsed(STATS.replace("dvfs_level 5", "dvfs_level -2").replace("boost_held 1", "boost_held 2"), "ane_stats")
        self.assertEqual([a["label"] for a in rec["attribution"]], ["cumulative engine busy", "completed jobs"])
        flags = " | ".join(rec["flags"])
        self.assertIn("dvfs_level -2 is not a clock level", flags)
        self.assertIn("boost_held 2 is not 0 or 1", flags)
        self.assertNotIn("idle ANE", flags)

    def test_the_new_keys_name_the_engine(self):
        self.assertEqual(parsed(STATS, "counters.txt")["meta"]["engine"], "ane")
        self.assertEqual(parsed(STATS, "agx_stats")["meta"]["engine"], "gpu")  # the file name still wins

    def test_a_dump_from_an_older_driver_reads_as_before(self):
        rec = parsed("busy_ns 940000\njobs 12\ntask_count 3\n", "ane_stats")
        self.assertEqual([a["label"] for a in rec["attribution"]], ["cumulative engine busy", "completed jobs"])
        self.assertFalse(any("dvfs" in f for f in rec["flags"]))


class Report(unittest.TestCase):
    def test_both_fixtures_make_one_valid_report(self):
        rep = xray.ingest([FIXTURES / "ane-timeline-clock.txt", FIXTURES / "ane_stats-clock.txt"])
        self.assertEqual((rep["tools"], rep["skipped"]),
                         (["omarchy-ane:ring-timeline", "driver-stats:ane-counters"], []))
        self.assertEqual(report_findings(rep), [])
        self.assertIn("exec at clock level 5", xray.markdown(rep))

    def test_the_diff_totals_count_each_job_once(self):
        rep = xray.ingest([FIXTURES / "ane-timeline-clock.txt", FIXTURES / "ane_stats-clock.txt"])
        totals = xray.diff(rep, rep)["value_totals"]
        self.assertEqual((totals["jobs"]["after"], totals["ring-jobs"]["after"]), (12, 12))


if __name__ == "__main__":
    unittest.main()
