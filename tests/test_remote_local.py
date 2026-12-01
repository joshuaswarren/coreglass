import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import remote


class P:  # a CompletedProcess stand-in
    returncode = 0
    stdout = "line1\nline2\nline3\n"
    stderr = ""


class LocalSsh(unittest.TestCase):
    """An on-host ledger run must probe itself without ssh: a machine's self key-auth is
    unavailable, so `local = true` on that host's own hosts.toml entry
    selects a local run instead of an ssh home that can only fail."""

    def setUp(self):
        self.seen = []
        self._real = remote.subprocess.run

    def tearDown(self):
        remote.subprocess.run = self._real

    def fake(self):
        def run(cmd, **kw):
            self.seen.append(cmd)
            return P
        remote.subprocess.run = run

    def test_local_flag_runs_the_command_without_ssh(self):
        self.fake()
        p = remote.ssh({"name": "gpu-host", "ssh": "gpu-host-alias", "local": True}, "echo hi")
        self.assertEqual(self.seen[0][:2], ["bash", "-c"])
        self.assertEqual(p.returncode, 0)

    def test_local_false_or_missing_still_sshes(self):
        self.fake()
        remote.ssh({"name": "gpu-host", "ssh": "gpu-host-alias"}, "echo hi")
        remote.ssh({"name": "gpu-host", "ssh": "gpu-host-alias", "local": False}, "echo hi")
        self.assertEqual([c[0] for c in self.seen], ["ssh", "ssh"])
        self.assertIn("gpu-host-alias", self.seen[0])


if __name__ == "__main__":
    unittest.main()
