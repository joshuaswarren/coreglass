import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import live, remote


class Done:  # a finished process: no output, exit 0
    returncode = 0
    stdout = ""
    stderr = ""

    def __init__(self):
        self.stdin = io.StringIO()

    def kill(self):
        pass

    def wait(self):
        return 0


class LocalTarget(unittest.TestCase):
    """`ssh = "local"` (docs/DESIGN.md: "the target can be `local`") must reach every command a run starts:
    the probes, the gpu_turn ticket, and the sampler. A host whose own key-auth to itself is unavailable
    otherwise passes its probes and then sshes home for the rep."""

    def launched(self, call):
        seen = []

        def spawn(cmd, **kw):
            seen.append(cmd)
            return Done()
        with mock.patch("subprocess.run", spawn), mock.patch("subprocess.Popen", spawn):
            call()
        return seen

    def test_probe_runs_in_place(self):
        seen = self.launched(lambda: remote.ssh({"name": "gpu-host", "ssh": "local"}, "echo hi"))
        self.assertEqual(seen, [["bash", "-c", "echo hi"]])

    def test_gpu_turn_ticket_runs_in_place(self):
        host = {"name": "gpu-host", "ssh": "local", "gpu_turn": "gpu-turn -m 6"}
        seen = self.launched(lambda: remote._turn(host, [], 0, 0, 0, lambda msg: None, None, None))
        self.assertEqual(seen, [["bash", "-c", "exec gpu-turn -m 6 -- bash -s"]])

    def test_sampler_runs_in_place(self):
        seen = self.launched(live.Session("local")._pump)
        self.assertEqual(seen, [["bash", "-c", "python3 -u - --hz 10"]])

    def test_an_alias_still_sshes(self):
        host = {"name": "gpu-host", "ssh": "gpu-host-alias", "gpu_turn": "gpu-turn"}
        seen = self.launched(lambda: (remote.ssh(host, "echo hi"),
                                      remote._turn(host, [], 0, 0, 0, lambda msg: None, None, None),
                                      live.Session("gpu-host-alias")._pump()))
        self.assertEqual([c[0] for c in seen], ["ssh"] * 3)
        self.assertTrue(all("gpu-host-alias" in c for c in seen))


if __name__ == "__main__":
    unittest.main()
