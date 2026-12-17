"""Darwin (macOS) sampler path: mach CPU ticks, vm_stat memory, no /proc assumptions."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import build, ingest, remote, sampler

IOREG_APPLE = """+-o AGXAcceleratorG13X  <class AGXAcceleratorG13X, id 0x100000412, registered, matched, active, busy 0 (12 ms), retain 64>
    {
      "model" = "Apple M1 Ultra"
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=104137818112,"Tiler Utilization %"=12,"recoveryCount"=0,"Renderer Utilization %"=74,"Device Utilization %"=87,"In use system memory"=50573672448}
    }
"""

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                              1000.
Pages active:                            2000.
Pages inactive:                          3000.
Pages speculative:                        500.
Pages purgeable:                          100.
Pages wired down:                        4000.
"""


class CpuTicksTimes(unittest.TestCase):
    def test_four_state_rows_become_total_and_idle(self):
        # two CPUs: (user, system, idle, nice)
        vals = [100, 50, 800, 50,   10, 10, 700, 280]
        got = sampler.cpu_ticks_times(vals, 2)
        self.assertEqual(got[0], (1000, 800))   # nice counts as busy
        self.assertEqual(got[1], (1000, 700))

    def test_short_rows_stop_at_the_last_full_cpu(self):
        self.assertEqual(sampler.cpu_ticks_times([1, 2, 3], 2), {})


class DarwinMem(unittest.TestCase):
    def setUp(self):
        sampler._MEM_CACHE.update(t=0.0, gb=None)
        self.addCleanup(lambda: sampler._MEM_CACHE.update(t=0.0, gb=None))

    def _run(self, pagesize="16384", stat=VM_STAT):
        def fake(cmd, **kw):
            out = pagesize if "hw.pagesize" in cmd else stat
            return mock.Mock(stdout=out + "\n", returncode=0)
        with mock.patch("subprocess.run", side_effect=fake):
            return sampler.darwin_mem_gb()

    def test_free_inactive_speculative_purgeable_pages(self):
        # (1000+3000+500+100) pages * 16384 B = 4608 pages = 0.0703 GiB
        self.assertAlmostEqual(self._run(), 4608 * 16384 / 2**30, places=3)

    def test_refresh_is_cached_for_one_second(self):
        with mock.patch("subprocess.run", side_effect=OSError("no sysctl")):
            self.assertEqual(sampler.darwin_mem_gb(), 0.0)
        sampler._MEM_CACHE.update(t=__import__("time").monotonic(), gb=12.5)
        with mock.patch("subprocess.run") as run:
            self.assertEqual(sampler.darwin_mem_gb(), 12.5)
            run.assert_not_called()


class DarwinShape(unittest.TestCase):
    def test_clusters_is_one_pseudo_cluster_on_darwin(self):
        with mock.patch.object(sampler, "DARWIN", True), \
             mock.patch.object(sampler, "cpu_times", return_value={0: (1, 1), 1: (1, 1), 7: (1, 1)}):
            cl = sampler.clusters()
        self.assertEqual(len(cl), 1)
        self.assertEqual((cl[0]["label"], cl[0]["cpus"]), ("P0", [0, 1, 7]))

    def test_irq_counts_empty_without_proc_interrupts(self):
        real = sampler.os.path.exists
        with mock.patch("os.path.exists", side_effect=lambda p: p != "/proc/interrupts" and real(p)):
            self.assertEqual(sampler.irq_counts({"x"}), {})


class DarwinCaptureBuild(unittest.TestCase):
    def test_darwin_capture_ingests_and_builds_frames(self):
        # The exact shape sampler.main() emits on macOS: one pseudo-cluster with
        # max_khz 0 and empty khz/sys. An unknown clock is not a 0 GHz clock —
        # ingest must drop the clock series and build must not divide by it.
        meta = {"meta": {"host": "studio", "kernel": "Darwin 25.x", "model": "Mac15,14",
                         "hz": 10.0, "ncpu": 2,
                         "clusters": [{"name": "all", "label": "P0", "cpus": [0, 1], "max_khz": 0}],
                         "rails": [], "temps": [], "irq": [], "engines": [], "started": 0.0}}
        samples = [{"t": i / 10, "cpu": [0.4, 0.6], "khz": {"P0": 0}, "w": {}, "c": {},
                    "irq": {}, "psi": {}, "mem_gb": 64.0, "sys": {}} for i in range(1, 11)]
        with tempfile.TemporaryDirectory() as tmp:
            cap = Path(tmp) / "cap.jsonl"
            cap.write_text("\n".join(json.dumps(x) for x in [meta, *samples]))
            bundle = ingest.capture(cap)
            self.assertEqual(bundle["capture"]["clocks"], {})
            self.assertIsNone(bundle["capture"]["max_ghz"])
            out = build.build([str(cap)], Path(tmp) / "out")
        self.assertIn("capture", out["frames"])


class DarwinGpuIoreg(unittest.TestCase):
    def test_parses_device_renderer_tiler_and_memory(self):
        gpus = sampler.parse_darwin_ioreg(IOREG_APPLE, model="Mac13,2")
        self.assertEqual(list(gpus), ["metal:0"])
        g = gpus["metal:0"]
        self.assertEqual((g["driver"], g["name"], g["index"]), ("metal", "Apple M1 Ultra", 0))
        self.assertEqual((g["busy_pct"], g["renderer_pct"], g["tiler_pct"]), (87.0, 74.0, 12.0))
        self.assertEqual(g["vram_used_gb"], round(50573672448 / 2**30, 2))
        self.assertEqual(g["vram_alloc_gb"], round(104137818112 / 2**30, 2))

    def test_missing_ioreg_fields_stay_absent_not_zero(self):
        text = '+-o AGXAccelerator <class AGXAccelerator>\n  "PerformanceStatistics" = {"Device Utilization %"=42}\n'
        g = sampler.parse_darwin_ioreg(text, model="Mac16,6")["metal:0"]
        self.assertEqual((g["name"], g["busy_pct"]), ("Mac16,6", 42.0))
        self.assertNotIn("renderer_pct", g)
        self.assertNotIn("vram_used_gb", g)

    def test_darwin_gpus_noop_off_darwin_and_handles_errors(self):
        with mock.patch.object(sampler, "DARWIN", False):
            self.assertEqual(sampler.darwin_gpus(), {})
        with mock.patch.object(sampler, "DARWIN", True), \
             mock.patch("subprocess.run", side_effect=OSError("no ioreg")):
            self.assertEqual(sampler.darwin_gpus(), {})
        with mock.patch.object(sampler, "DARWIN", True), \
             mock.patch("subprocess.run", return_value=mock.Mock(returncode=0, stdout=IOREG_APPLE)):
            self.assertEqual(sampler.darwin_gpus()["metal:0"]["busy_pct"], 87.0)

    def test_darwin_capture_with_metal_gpu_populates_ingest_and_phases(self):
        meta = {"meta": {"host": "mac-box", "system": "Darwin", "kernel": "25.6.0", "model": "Mac16,6",
                         "hz": 10.0, "ncpu": 2,
                         "clusters": [{"name": "all", "label": "P0", "cpus": [0, 1], "max_khz": 0}],
                         "rails": [], "temps": [], "irq": [], "engines": [], "gpus": ["metal:0"], "started": 0.0}}
        samples = [{"t": i / 10, "cpu": [0.3, 0.5], "khz": {"P0": 0}, "w": {}, "c": {},
                    "irq": {}, "psi": {}, "mem_gb": 48.0, "sys": {},
                    "gpu": {"metal:0": {"driver": "metal", "name": "Apple M5 Pro", "busy_pct": 80.0}}}
                   for i in range(1, 20)]
        with tempfile.TemporaryDirectory() as tmp:
            cap = Path(tmp) / "cap.jsonl"
            cap.write_text("\n".join(json.dumps(x) for x in [meta, *samples]))
            bundle = ingest.capture(cap)
            ph = remote.phases(cap)
            out = build.build([str(cap)], Path(tmp) / "out")
        self.assertAlmostEqual(bundle["capture"]["stats"]["gpu_busy"], 0.8, places=2)
        self.assertTrue(any(r["label"] == "metal:0 busy" for r in bundle["capture"]["rows"]))
        self.assertEqual(ph["gpus"], ["metal:0"])
        self.assertAlmostEqual(ph["phases"][0]["gpu_busy"], 0.8, places=2)
        self.assertIn("capture", out["frames"])


if __name__ == "__main__":
    unittest.main()
