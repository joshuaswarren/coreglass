"""Doctor ring-hint gating: the ANE timeline capture hint only when one of
omarchy-ane's real ring nodes exists (/sys/kernel/debug/ane/ane_timeline,
die 0, or /sys/kernel/debug/<device>/ane_timeline), naming the concrete
node; otherwise the always-works MLX_OMARCHY_GPU_PROFILE -> `coreglass
xray` capture. The AGX row never suggests a ring: aurora-linux has no
agx_timeline producer yet (w7C forensic check, Joshua #12832).

Run: python3 -m pytest tests/test_doctor_ring_hints.py
"""
import unittest
from unittest import mock

from coreglass import doctor

ANE_DIE0 = "/sys/kernel/debug/ane/ane_timeline"
ANE_DEVICE = "/sys/kernel/debug/ane_t6021/ane_timeline"


def _agx_live(stats="drm:asahi agx_stats"):
    pf = {"mlx_python": "3.12"}
    return doctor._agx(pf, stats, mac=False)


def _ane_live(rings=None):
    """rings maps a producer glob to its fake matches, keyed by pattern so
    a match can only be found by the path the code actually queries."""
    rings = rings or {}
    pf = {"accel": ["ane0"], "modules": ["ane_firmware"],
          "accel_rw": True, "tools": []}
    with mock.patch.object(doctor.glob, "glob", side_effect=lambda pat: list(rings.get(pat, []))):
        return doctor._ane(pf, "", mac=False)


class AgxHints(unittest.TestCase):
    def test_agx_never_suggests_a_ring_capture(self):
        # no agx_timeline producer exists in aurora-linux: even a stray glob
        # match must not put a sudo capture in front of users
        with mock.patch.object(doctor.glob, "glob",
                               return_value=["/sys/kernel/debug/agx/agx0/agx_timeline"]):
            pf = {"mlx_python": "3.12"}
            row = doctor._agx(pf, "drm:asahi agx_stats", mac=False)
        cmd = row["next"]
        self.assertIn("MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>", cmd)
        self.assertIn("coreglass xray agx.log gpu.ndjson", cmd)
        self.assertNotIn("agx.timeline", cmd)
        self.assertNotIn("sudo", cmd)


class AneHints(unittest.TestCase):
    def test_die0_ring_names_the_concrete_node(self):
        cmd = _ane_live({ANE_DIE0: [ANE_DIE0]})["next"]
        self.assertIn(f"sudo sh -c 'cat {ANE_DIE0}' > ane.timeline", cmd)
        self.assertIn("coreglass xray ane.log calls.txt timings.tsv ane.timeline", cmd)

    def test_device_ring_names_the_concrete_node(self):
        cmd = _ane_live({"/sys/kernel/debug/*/ane_timeline": [ANE_DEVICE]})["next"]
        self.assertIn(f"sudo sh -c 'cat {ANE_DEVICE}' > ane.timeline", cmd)
        self.assertNotIn(ANE_DIE0, cmd)

    def test_ring_absent_falls_back_to_the_mlx_profile_capture(self):
        cmd = _ane_live()["next"]
        self.assertIn("MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>", cmd)
        self.assertIn("coreglass xray ane.log calls.txt timings.tsv", cmd)
        self.assertNotIn("ane.timeline", cmd)
        self.assertNotIn("sudo", cmd)

    def test_the_old_accel_path_is_not_suggested(self):
        # even a node at the retired /sys/kernel/debug/accel/* path must not
        # surface: the code only queries the real producer paths
        cmd = _ane_live({"/sys/kernel/debug/accel/*/ane_timeline":
                         ["/sys/kernel/debug/accel/ane0/ane_timeline"]})["next"]
        self.assertNotIn("accel", cmd)


if __name__ == "__main__":
    unittest.main()
