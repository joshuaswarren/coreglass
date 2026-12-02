import unittest

from coreglass import sampler


class SysDelta(unittest.TestCase):
    def test_rates_scale_and_combine_over_the_window(self):
        a = {"ctxt": 1000, "procs_running": 1, "procs_blocked": 0, "pgmajfault": 10,
             "pswpin": 4, "pswpout": 6, "rd": 2000, "wr": 4000}
        b = {"ctxt": 1100, "procs_running": 3, "procs_blocked": 1, "pgmajfault": 15,
             "pswpin": 14, "pswpout": 6, "rd": 4000, "wr": 4000}
        d = sampler.sys_delta(a, b, 2.0)
        self.assertEqual(d["ctx_s"], 50.0)
        self.assertEqual((d["run"], d["blocked"]), (3, 1))
        self.assertEqual(d["majflt_s"], 2.5)
        self.assertEqual(d["swap_s"], 5.0)               # pswpin+pswpout over the window
        self.assertEqual(d["rd_mb_s"], 0.5)              # 2000 sectors * 512 B / 2 s
        self.assertEqual(d["wr_mb_s"], 0.0)

    def test_missing_counters_read_as_zero(self):
        d = sampler.sys_delta({}, {"procs_running": 2}, 1.0)
        self.assertEqual((d["ctx_s"], d["swap_s"], d["rd_mb_s"]), (0.0, 0.0, 0.0))
        self.assertEqual(d["run"], 2)


class ProcDelta(unittest.TestCase):
    def snap(self, pid, threads, majflt=0, minflt=0, rss=1.5, name="bench"):
        return {"pid": pid, "name": name, "threads": threads, "majflt": majflt,
                "minflt": minflt, "rss_gb": rss}

    def test_returns_none_without_a_matching_pair(self):
        s = self.snap(7, {"7": ("main", 0, 0)})
        self.assertIsNone(sampler.proc_delta(None, s, 1.0))
        self.assertIsNone(sampler.proc_delta(s, None, 1.0))
        self.assertIsNone(sampler.proc_delta(s, self.snap(8, {}), 1.0))

    def test_threads_merge_with_new_entries_starting_at_their_own_counts(self):
        a = self.snap(7, {"7": ("main", 1_000_000_000, 500_000_000)}, majflt=10, minflt=100)
        b = self.snap(7, {"7": ("main", 2_000_000_000, 500_000_000),
                          "9": ("worker", 200_000_000, 100_000_000)},
                        majflt=15, minflt=160)
        d = sampler.proc_delta(a, b, 2.0)
        self.assertEqual(d["pid"], 7)
        self.assertEqual(d["nthreads"], 2)
        self.assertAlmostEqual(d["cpu"], 0.5)            # only main advanced: 1e9 ns / 2 s
        self.assertEqual(d["threads"][0], [7, "main", 0.5, 0.0])
        self.assertEqual(d["majflt_s"], 2.5)
        self.assertEqual(d["minflt_s"], 30.0)
        self.assertEqual(d["rss_gb"], 1.5)

    def test_the_thread_list_is_sorted_trimmed_and_capped(self):
        threads = {str(i): (f"t{i}", i * 1_000_000_000, 0) for i in range(10)}
        a = self.snap(7, threads)
        b = self.snap(7, {k: (n, run + 40_000_000, 0) for k, (n, run, w) in threads.items()})
        d = sampler.proc_delta(a, b, 2.0)
        runs = [x[2] for x in d["threads"]]
        self.assertTrue(all(r >= 0.01 for r in runs))
        self.assertLessEqual(len(d["threads"]), 8)


class CpuBusy(unittest.TestCase):
    """Every reader indexes `cpu` by CPU id (meta clusters list ids), so the list must be id-indexed."""

    def test_the_list_is_indexed_by_cpu_id_when_a_cpu_is_offline(self):
        prev = {0: (100, 50), 1: (100, 50), 3: (100, 50)}
        cur = {0: (200, 100), 1: (200, 150), 3: (200, 50)}
        self.assertEqual(sampler.cpu_busy(prev, cur), [0.5, 0.0, 0.0, 1.0])  # cpu 2 is offline

    def test_a_backwards_idle_counter_stays_in_range(self):
        self.assertEqual(sampler.cpu_busy({0: (100, 50)}, {0: (200, 160)}), [0.0])

    def test_a_cpu_that_comes_online_mid_run_does_not_crash_the_sampler(self):
        prev = {0: (100, 50)}
        cur = {0: (200, 50), 1: (40, 10)}
        self.assertEqual(sampler.cpu_busy(prev, cur), [1.0, 0.0])

    def test_the_list_keeps_its_width_when_the_last_cpu_goes_offline(self):
        prev = {0: (100, 50), 1: (100, 50)}
        self.assertEqual(sampler.cpu_busy(prev, {0: (200, 50)}, 2), [1.0, 0.0])


class ReadKv(unittest.TestCase):
    def test_only_two_column_digit_rows_parse(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "kv"
            f.write_text("busy_ns 12000\njobs 4\nname gpu0\nneg -3\nextra 1 2\n")
            self.assertEqual(sampler.read_kv(f), {"busy_ns": 12000, "jobs": 4, "neg": -3})


if __name__ == "__main__":
    unittest.main()
