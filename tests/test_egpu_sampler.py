"""eGPU sampler coverage: DRM sysfs cards (amdgpu/xe/i915/nouveau) and nvidia-smi gauges."""

import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import sampler


def card(root, name, driver, files):
    dev = Path(root) / name / "device"
    drvdir = Path(root) / "drivers" / driver
    drvdir.mkdir(parents=True, exist_ok=True)
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "driver").symlink_to(drvdir)
    for rel, text in files.items():
        p = dev / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


class DrmGpus(unittest.TestCase):
    def test_amdgpu_card_reports_busy_and_vram(self):
        with TemporaryDirectory() as tmp:
            card(tmp, "card1", "amdgpu", {
                "uevent": "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n",
                "gpu_busy_percent": "37\n",
                "mem_info_vram_used": str(8 * 2**30), "mem_info_vram_total": str(16 * 2**30)})
            gpus = sampler.drm_gpus(tmp)
        self.assertEqual(list(gpus), ["amdgpu:card1"])
        g = gpus["amdgpu:card1"]
        self.assertEqual((g["driver"], g["pci"]), ("amdgpu", "0000:03:00.0"))
        self.assertEqual((g["busy_pct"], g["vram_used_gb"], g["vram_total_gb"]), (37.0, 8.0, 16.0))

    def test_non_discrete_and_agx_cards_are_skipped(self):
        with TemporaryDirectory() as tmp:
            card(tmp, "card0", "simpledrm", {"gpu_busy_percent": "5\n"})
            card(tmp, "card2", "agx", {"gpu_busy_percent": "9\n"})
            self.assertEqual(sampler.drm_gpus(tmp), {})

    def test_missing_counters_are_absent_not_zero(self):
        with TemporaryDirectory() as tmp:
            card(tmp, "card1", "xe", {"uevent": "PCI_SLOT_NAME=0000:04:00.0\n"})
            g = sampler.drm_gpus(tmp)["xe:card1"]
        self.assertNotIn("busy_pct", g)
        self.assertNotIn("vram_used_gb", g)
        self.assertEqual(g["name"], "0000:04:00.0")


class NvidiaGpus(unittest.TestCase):
    CSV = ("0, NVIDIA GeForce RTX 5060 Ti, 42, 17, 1024, 16303, 61, 88.50, 2100\n"
           "1, NVIDIA GeForce RTX 3090, 3, 0, 512, 24576, 55, 120.25, 1950\n")

    def run_smi(self, out=CSV, rc=0):
        p = mock.Mock(returncode=rc, stdout=out, stderr="")
        with mock.patch("subprocess.run", return_value=p) as run:
            got = sampler.nvidia_gpus()
        return got, run

    def test_parses_one_row_per_gpu(self):
        gpus, run = self.run_smi()
        self.assertEqual(sampler.NVIDIA_SMI[:1], ["nvidia-smi"])
        run.assert_called_once()
        self.assertEqual(sorted(gpus), ["nvidia:0", "nvidia:1"])
        g = gpus["nvidia:0"]
        self.assertEqual(g["name"], "NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual((g["busy_pct"], g["util_mem_pct"], g["temp_c"], g["sm_mhz"]),
                         (42.0, 17.0, 61.0, 2100.0))
        self.assertAlmostEqual(g["power_w"], 88.5)
        self.assertEqual((g["vram_used_gb"], g["vram_total_gb"]), (1.0, 15.92))

    def test_no_driver_or_cli_reads_empty(self):
        gpus, _ = self.run_smi(rc=9, out="")
        self.assertEqual(gpus, {})
        with mock.patch("subprocess.run", side_effect=OSError("no such file")):
            self.assertEqual(sampler.nvidia_gpus(), {})
        with mock.patch("subprocess.run", side_effect=__import__("subprocess").TimeoutExpired("x", 10)):
            self.assertEqual(sampler.nvidia_gpus(), {})

    def test_malformed_rows_are_skipped(self):
        gpus, _ = self.run_smi(out="garbage\n0, Name Only\n")
        self.assertEqual(gpus, {})

    def test_na_fields_are_omitted_not_zero(self):
        out = "0, NVIDIA A100, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]\n"
        gpus, _ = self.run_smi(out=out)
        g = gpus["nvidia:0"]
        self.assertEqual(g["name"], "NVIDIA A100")
        self.assertNotIn("busy_pct", g)
        self.assertNotIn("power_w", g)


class NvidiaRefresher(unittest.TestCase):
    def test_failed_poll_publishes_empty_not_frozen_gpus(self):
        # nvidia-smi answers once, then fails (card fell off the bus): the box
        # must end at {} so samples stop carrying the stale gauges.
        replies = iter([{"nvidia:0": {"busy_pct": 42.0}}, {}])
        with mock.patch.object(sampler, "nvidia_gpus",
                               side_effect=lambda: next(replies, {})):
            box, stop = sampler.nvidia_refresher(period=0.01)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and box.get("gpus") != {}:
                time.sleep(0.005)
            stop.set()
        self.assertEqual(box.get("gpus"), {})


if __name__ == "__main__":
    unittest.main()
