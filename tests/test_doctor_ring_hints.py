"""Doctor ring-hint contract: the ANE timeline capture decides *on the target, at capture time*.

`coreglass doctor` may describe a remote host (hosts.toml name or ssh alias), and /sys/kernel/debug is mode 0700, so
the doctor process can neither see the target's debugfs nor, even locally, read it as a user. The printed command
therefore carries the decision: a root shell tries omarchy-ane's real ring nodes
(/sys/kernel/debug/ane/ane_timeline, die 0, then /sys/kernel/debug/<device>/ane_timeline) and exits 1 with a message
when the kernel has none, with the always-working MLX_OMARCHY_GPU_PROFILE -> `coreglass xray` capture beside it.
The AGX row never suggests a ring: aurora-linux has no agx_timeline producer yet (w7C forensic check, Joshua #12832).

Run: python3 -m pytest tests/test_doctor_ring_hints.py
"""
import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from coreglass import doctor

DEBUGFS = "/sys/kernel/debug"

REMOTE_PF = {"reachable": True, "hostname": "box", "arch": "aarch64", "model": "Apple M2", "system": "Linux",
    "kernel": "6.17", "stats": ["ane_stats"], "accel": ["ane0"], "modules": ["ane_firmware"],
    "accel_rw": True, "tools": ["ane-run"], "mlx_python": "3.12"}


def _agx_live():
    return doctor._agx({"mlx_python": "3.12"}, "drm:asahi agx_stats", mac=False)


def _ane_live():
    pf = {"accel": ["ane0"], "modules": ["ane_firmware"], "accel_rw": True, "tools": []}
    return doctor._ane(pf, "", mac=False)


def _ring_script(cmd):
    """The exact `sh -c` body doctor printed (what a user pastes), not a copy of the constant."""
    start = cmd.index("sudo sh -c '") + len("sudo sh -c '")
    return cmd[start:cmd.index("' > ane.timeline", start)]


def _capture(cmd, debugfs_root):
    """Run the printed ring script as the root shell would, against a fake debugfs tree standing in for the target."""
    script = _ring_script(cmd).replace(DEBUGFS, str(debugfs_root))
    return subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=False)


def _tree(root, *nodes):
    for rel, text in nodes:
        f = Path(root, rel)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return root


class AgxHints(unittest.TestCase):
    def test_agx_never_suggests_a_ring_capture(self):
        cmd = _agx_live()["next"]
        self.assertIn("MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>", cmd)
        self.assertIn("coreglass xray agx.log gpu.ndjson", cmd)
        self.assertNotIn("agx.timeline", cmd)
        self.assertNotIn("sudo", cmd)


class AneHints(unittest.TestCase):
    def test_printed_command_checks_the_real_ring_paths_in_the_root_shell(self):
        cmd = _ane_live()["next"]
        script = _ring_script(cmd)
        self.assertIn(f"{DEBUGFS}/ane/ane_timeline", script)
        self.assertIn(f"{DEBUGFS}/*/ane_timeline", script)
        self.assertLess(script.index("/ane/ane_timeline"), script.index("/*/ane_timeline"))  # die 0 first
        self.assertNotIn("accel", script)  # the retired /sys/kernel/debug/accel/* path
        # && not ;: a target with no ring must not hand xray an empty ane.timeline
        self.assertIn("' > ane.timeline && coreglass xray ane.log calls.txt timings.tsv ane.timeline", cmd)
        self.assertIn("coreglass xray ane.log calls.txt timings.tsv ane.timeline", cmd)

    def test_mlx_profile_capture_is_printed_beside_the_ring_capture(self):
        cmd = _ane_live()["next"]
        self.assertIn("MLX_OMARCHY_GPU_PROFILE=gpu.ndjson <mlx app>", cmd)
        self.assertIn("coreglass xray ane.log calls.txt timings.tsv)", cmd)

    def test_doctor_never_probes_debugfs_itself(self):
        # a user-level probe in the doctor process is the wrong host (remote target) and blind (0700 root-only)
        real_exists, real_listdir = os.path.exists, os.listdir

        def guard(real):
            def wrapped(path, *a, **k):
                self.assertFalse(str(path).startswith(DEBUGFS), f"doctor touched {path}")
                return real(path, *a, **k)
            return wrapped

        with mock.patch("os.path.exists", guard(real_exists)), mock.patch("os.listdir", guard(real_listdir)):
            self.assertFalse(hasattr(doctor, "glob"))
            self.assertIn("sudo sh -c", _ane_live()["next"])


class RingDecisionFollowsTheTarget(unittest.TestCase):
    """The same printed command gives each target its own answer: the decision is made where the ring lives."""

    def setUp(self):
        self.cmd = _ane_live()["next"]

    def test_die0_target_streams_its_ring(self):
        with tempfile.TemporaryDirectory() as d:
            _tree(d, ("ane/ane_timeline", "die0 ring\n"))
            r = _capture(self.cmd, d)
        self.assertEqual((r.returncode, r.stdout), (0, "die0 ring\n"))

    def test_device_target_streams_its_ring(self):
        with tempfile.TemporaryDirectory() as d:
            _tree(d, ("ane_t6021/ane_timeline", "device ring\n"))
            r = _capture(self.cmd, d)
        self.assertEqual((r.returncode, r.stdout), (0, "device ring\n"))

    def test_die0_wins_when_both_exist(self):
        with tempfile.TemporaryDirectory() as d:
            _tree(d, ("ane/ane_timeline", "die0\n"), ("ane_t6021/ane_timeline", "device\n"))
            self.assertEqual(_capture(self.cmd, d).stdout, "die0\n")

    def test_target_without_a_ring_exits_1_with_a_message_and_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            _tree(d, ("accel/ane0/ane_timeline", "retired path\n"), ("other/not_a_ring", "x\n"))
            r = _capture(self.cmd, d)
        self.assertEqual((r.returncode, r.stdout), (1, ""))
        self.assertIn("no ANE ring on this kernel", r.stderr)

    def test_two_targets_one_command_two_answers(self):
        with tempfile.TemporaryDirectory() as with_ring, tempfile.TemporaryDirectory() as without:
            _tree(with_ring, ("ane/ane_timeline", "ring\n"))
            self.assertEqual(_capture(self.cmd, with_ring).returncode, 0)
            self.assertEqual(_capture(self.cmd, without).returncode, 1)


class DoctorOnARemoteTarget(unittest.TestCase):
    """doctor_cmd against an ssh-alias target: the hint is identical whatever this machine's own debugfs holds."""

    def _run(self, as_json, local_ring):
        host = {"name": "box", "ssh": "user@box"}
        real_exists = os.path.exists
        buf = io.StringIO()
        with mock.patch.object(doctor.remote, "resolve", return_value=host) as res, \
                mock.patch.object(doctor.remote, "preflight", return_value=dict(REMOTE_PF)) as pre, \
                mock.patch("os.path.exists",
                           lambda p: True if str(p).startswith(DEBUGFS) and local_ring else real_exists(p)), \
                contextlib.redirect_stdout(buf):
            doctor.doctor_cmd("box", as_json)
        res.assert_called_once_with("box")
        pre.assert_called_once_with(host)
        return buf.getvalue()

    def _ane_row(self, out):
        return next(r for r in json.loads(out)["backends"] if r["backend"].startswith("ANE"))

    def test_hint_is_the_same_with_or_without_a_local_ring(self):
        with_local = self._ane_row(self._run(True, local_ring=True))["next"]
        without_local = self._ane_row(self._run(True, local_ring=False))["next"]
        self.assertEqual(with_local, without_local)
        self.assertIn(f"{DEBUGFS}/ane/ane_timeline", with_local)

    def test_text_output_prints_the_root_shell_capture(self):
        out = self._run(False, local_ring=False)
        self.assertIn("sudo sh -c 'for f in", out)
        self.assertIn("no ANE ring on this kernel", out)
        self.assertIn("MLX_OMARCHY_GPU_PROFILE=gpu.ndjson", out)
        self.assertNotIn("agx.timeline", out)


if __name__ == "__main__":
    unittest.main()
