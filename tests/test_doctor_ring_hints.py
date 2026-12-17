"""Doctor ring-hint gating: debugfs timeline capture hints only when the
ring node exists on the running kernel; otherwise the always-works
MLX_OMARCHY_GPU_PROFILE -> `coreglass xray` capture is suggested.

w7C verified coreglass 0.3.0 live on an M5 Max: the ANE doctor row told
users to capture /sys/kernel/debug/accel/*/ane_timeline on a kernel that
has no such node. The hint now requires a positive glob match, and the
fallback line drops the timeline capture and its xray argument.

Run: python3 -m pytest tests/test_doctor_ring_hints.py
"""
import unittest
from unittest import mock

from coreglass import doctor


def _agx_live(stats="drm:asahi agx_stats", matches=()):
    pf = {"mlx_python": "3.12"}
    with mock.patch.object(doctor.glob, "glob", return_value=list(matches)):
        return doctor._agx(pf, stats, mac=False)


def _ane_live(matches=()):
    pf = {"accel": ["ane0"], "modules": ["ane_firmware"],
          "accel_rw": True, "tools": []}
    with mock.patch.object(doctor.glob, "glob", return_value=list(matches)):
        return doctor._ane(pf, "", mac=False)


class RingPresent(unittest.TestCase):
    def test_true_only_on_a_positive_glob_match(self):
        with mock.patch.object(doctor.glob, "glob",
                               return_value=["/sys/kernel/debug/accel/ane0/ane_timeline"]):
            self.assertTrue(doctor._ring_present("/sys/kernel/debug/accel/*/ane_timeline"))

    def test_false_when_the_glob_is_empty(self):
        with mock.patch.object(doctor.glob, "glob", return_value=[]):
            self.assertFalse(doctor._ring_present("/sys/kernel/debug/accel/*/ane_timeline"))


class AgxHints(unittest.TestCase):
    def test_ring_present_suggests_the_debugfs_capture(self):
        cmd = _agx_live(matches=["/sys/kernel/debug/agx/agx0/agx_timeline"])["next"]
        self.assertIn("sudo sh -c 'cat /sys/kernel/debug/*/*/agx_timeline' > agx.timeline", cmd)
        self.assertIn("coreglass xray agx.log gpu.ndjson agx.timeline", cmd)

    def test_ring_absent_falls_back_to_the_mlx_profile_capture(self):
        cmd = _agx_live()["next"]
        self.assertIn("MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>", cmd)
        self.assertIn("coreglass xray agx.log gpu.ndjson", cmd)
        self.assertNotIn("agx.timeline", cmd)
        self.assertNotIn("sudo", cmd)


class AneHints(unittest.TestCase):
    def test_ring_present_suggests_the_debugfs_capture(self):
        cmd = _ane_live(matches=["/sys/kernel/debug/accel/ane0/ane_timeline"])["next"]
        self.assertIn("sudo sh -c 'cat /sys/kernel/debug/accel/*/ane_timeline' > ane.timeline", cmd)
        self.assertIn("coreglass xray ane.log calls.txt timings.tsv ane.timeline", cmd)

    def test_ring_absent_falls_back_to_the_mlx_profile_capture(self):
        cmd = _ane_live()["next"]
        self.assertIn("MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>", cmd)
        self.assertIn("coreglass xray ane.log calls.txt timings.tsv", cmd)
        self.assertNotIn("ane.timeline", cmd)
        self.assertNotIn("sudo", cmd)


if __name__ == "__main__":
    unittest.main()
