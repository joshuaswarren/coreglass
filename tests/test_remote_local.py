import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import ingest, live, remote, sampler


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


class LocalInUse(unittest.TestCase):
    """The machine a person works on never reads load1 < 0.5 (measured on an M5 Max daily driver: 0.63 to 1.74),
    so the quiet gate refused every probe there. On a `local` target load is a caution the manifest records."""

    PF = {"reachable": True, "gpu_lock_held": False, "load1": 1.01, "busy": []}
    LOCAL = {"name": "m5", "ssh": "local"}

    def test_load_does_not_block_a_local_target(self):
        self.assertEqual(remote.blockers(self.PF, self.LOCAL), [])
        self.assertEqual(remote.cautions(self.PF, self.LOCAL),
                         ["in use: load1 1.01 (numbers include this machine's other work)"])

    def test_load_still_blocks_a_remote_target_and_a_quiet_local_one(self):
        for host in ({"name": "lab", "ssh": "lab-alias"}, {**self.LOCAL, "quiet": True}, None):
            self.assertEqual(remote.blockers(self.PF, host), ["not quiet: load1 1.01 >= 0.5"])
            self.assertEqual(remote.cautions(self.PF, host), [])

    def test_a_held_gpu_lock_and_a_running_benchmark_still_block_a_local_target(self):
        pf = {**self.PF, "gpu_lock_held": True, "busy": ["my-benchmark --all"]}
        self.assertEqual(remote.blockers(pf, self.LOCAL),
                         ["GPU lock held by another job", "lab job running: my-benchmark --all"])

    def test_a_quiet_or_unreachable_local_target_has_no_caution(self):
        self.assertEqual(remote.cautions({**self.PF, "load1": 0.2}, self.LOCAL), [])
        self.assertEqual(remote.cautions({"reachable": False, "error": "timeout"}, self.LOCAL), [])

    def test_hosts_lists_the_caution_and_keeps_the_gpu_turn_note(self):
        import contextlib
        host = {**self.LOCAL, "gpu_turn": "gpu-turn -m 6"}
        pf = {**self.PF, "gpu_lock_held": True, "arch": "aarch64", "model": "M5 Max", "mlx_python": True, "stats": []}
        out = io.StringIO()
        with mock.patch.object(remote, "load_hosts", lambda: ({"m5": host}, Path("/nonexistent"))), \
                mock.patch.object(remote, "preflight", lambda h: pf), contextlib.redirect_stdout(out):
            remote.hosts_cmd([])
        self.assertIn("ready (queues for a GPU turn); in use: load1 1.01", out.getvalue())

    def test_the_ledger_keeps_the_quiet_gate_on_a_local_target(self):
        from coreglass import ledger
        seen = {}

        def run_cmd(name, *args, overrides=None, **kw):
            seen.update(overrides)
            raise SystemExit("stop after the first rep")
        with mock.patch.object(remote, "resolve", lambda n: dict(self.LOCAL)), \
                mock.patch.object(ledger, "stack_info", lambda *a: {"mlx": "x"}), \
                mock.patch.object(remote, "run_cmd", run_cmd):
            ledger.measure_linux({"base": "/b", "reps": 1, "models": [], "engines": []},
                                 {"host": "m5"}, {"label": "s", "venv": "v", "driver": "d"}, lambda msg: None)
        self.assertIs(seen["quiet"], True)
        self.assertEqual(remote.blockers(self.PF, {**self.LOCAL, **seen}), ["not quiet: load1 1.01 >= 0.5"])

    def test_a_run_over_load_starts_and_records_the_caution(self):
        class FakeSession:
            def __init__(self, *a, **kw):
                self.hub = mock.Mock(count=3, t=1.5)
                self.meta = {"clusters": [], "started": 0.0}

            start = lambda self: self
            mark = stop = lambda self, *a: None
        logs = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(remote, "preflight", lambda h: dict(self.PF)), \
                mock.patch.object(remote, "Session", FakeSession), \
                mock.patch.object(remote, "kernel_log", lambda h, since: []), \
                mock.patch.object(remote, "ssh", lambda h, cmd, stdin="", timeout=0: mock.Mock(
                    returncode=0, stdout="ok", stderr="")):
            record = str(Path(d) / "m5.jsonl")
            remote._run(dict(self.LOCAL), [["hello", "true"]], [], False, 10, None, False, False, 0, 0, 1, record,
                        None, logs.append, None)
            manifest = json.loads(Path(record).with_suffix(".run.json").read_text())
        self.assertEqual(manifest["cautions"], remote.cautions(self.PF, self.LOCAL))
        self.assertEqual(manifest["forced_over"], [])
        self.assertEqual([s["label"] for s in manifest["steps"]], ["hello"])
        self.assertIn(manifest["cautions"][0], logs)


class SeveralSlowClusters(unittest.TestCase):
    """An M5 Max has three cpufreq policies: cpus 0-5 and 6-11 at 4.38 GHz, cpus 12-17 at 4.608 GHz. Both slow
    clusters used to get the label "E", so the `khz` map and every label-keyed reader kept one and dropped six cores."""

    def m5max(self):
        return sampler.label_clusters([
            {"name": "policy0", "cpus": list(range(0, 6)), "max_khz": 4380000},
            {"name": "policy6", "cpus": list(range(6, 12)), "max_khz": 4380000},
            {"name": "policy12", "cpus": list(range(12, 18)), "max_khz": 4608000}])

    def test_labels_are_unique(self):
        self.assertEqual([c["label"] for c in self.m5max()], ["E0", "E1", "P0"])

    def test_one_slow_cluster_keeps_the_label_old_captures_use(self):
        got = sampler.label_clusters([{"cpus": [0, 1], "max_khz": 2064000}, {"cpus": [2, 3], "max_khz": 3204000},
                                      {"cpus": [4, 5], "max_khz": 3204000}])
        self.assertEqual([c["label"] for c in got], ["E", "P0", "P1"])

    def test_uniform_and_many_cluster_machines_stay_c_labelled(self):
        same = sampler.label_clusters([{"cpus": [0], "max_khz": 3000000}, {"cpus": [1], "max_khz": 3000000}])
        self.assertEqual([c["label"] for c in same], ["C0", "C1"])
        many = sampler.label_clusters([{"cpus": [i], "max_khz": 1000000 + i} for i in range(5)])
        self.assertEqual([c["label"] for c in many], [f"C{i}" for i in range(5)])

    def test_slow_cluster_matches_only_e_labels(self):
        self.assertEqual([lab for lab in ("E", "E0", "E11", "P0", "C0", "Ex", "", "P") if sampler.slow_cluster(lab)],
                         ["E", "E0", "E11"])

    def test_the_probe_spins_every_core_once(self):
        meta = {"clusters": self.m5max()}
        self.assertEqual(remote.cpu_split(meta), (list(range(12, 18)), list(range(0, 12))))
        steps = {label: cmd for label, cmd, _ in remote.probe_steps({}, meta, 5)}
        self.assertEqual(list(steps), ["P spin", "E spin"])
        self.assertIn("for c in 12 13 14 15 16 17;", steps["P spin"])
        self.assertIn("for c in 0 1 2 3 4 5 6 7 8 9 10 11;", steps["E spin"])

    def test_phases_and_frames_average_all_twelve_slow_cores(self):
        clusters = [{k: c[k] for k in ("name", "label", "cpus", "max_khz")} for c in self.m5max()]
        meta = {"host": "m5", "kernel": "k", "model": "M5 Max", "hz": 10, "ncpu": 18, "clusters": clusters,
                "rails": [], "temps": [], "irq": [], "engines": [], "started": 0.0}
        busy = [1.0] * 6 + [0.0] * 6 + [0.5] * 6  # only the first slow cluster works
        khz = {"E0": 4380000, "E1": 1000000, "P0": 4608000}
        lines = [{"meta": meta}] + [{"t": i / 10, "cpu": busy, "khz": khz, "w": {}, "c": {}, "irq": {}, "psi": {},
                                     "mem_gb": 1.0, "sys": {}} for i in range(40)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m5.jsonl"
            path.write_text("\n".join(json.dumps(ln) for ln in lines))
            idle = remote.phases(path)["phases"][0]
            cap = ingest.capture(path)["capture"]
        self.assertEqual((idle["e_busy"], idle["p_busy"]), (0.5, 0.5))
        self.assertEqual((cap["stats"]["e_busy"], cap["stats"]["p_busy"]), (0.5, 0.5))
        self.assertEqual(sorted(cap["clocks"]), ["E0", "E1", "P0"])
        self.assertEqual(round(max(cap["clocks"]["E1"]), 2), 1.0)


class InsideGpuTurn(unittest.TestCase):
    """A run started inside a guard-admitted gpu-turn ticket already holds the device: a nested
    gpu-turn call can only wait behind the ticket that holds it (or be refused for lacking a
    fresh guard nonce), so the payload goes straight to bash."""

    def launched(self, call):
        seen = []

        def spawn(cmd, **kw):
            seen.append(cmd)
            return Done()
        with mock.patch("subprocess.run", spawn), mock.patch("subprocess.Popen", spawn):
            call()
        return seen

    def test_in_gpu_turn_needs_a_live_wrapper_pid(self):
        import os
        self.assertFalse(remote.in_gpu_turn())
        with mock.patch.dict(os.environ, {"GPU_TURN_PID": str(os.getpid())}):
            self.assertTrue(remote.in_gpu_turn())
        with mock.patch.dict(os.environ, {"GPU_TURN_PID": "99999999"}):
            self.assertFalse(remote.in_gpu_turn())
        with mock.patch.dict(os.environ, {"GPU_TURN_PID": "not-a-pid"}):
            self.assertFalse(remote.in_gpu_turn())

    def test_in_gpu_turn_covers_only_the_ticket_host(self):
        import os
        ids = {"local": "mid-a", "self-alias": "mid-a", "other-host": "mid-b"}
        with mock.patch.dict(os.environ, {"GPU_TURN_PID": str(os.getpid())}), \
                mock.patch.dict(remote._MACHINE_IDS, ids):
            self.assertTrue(remote.in_gpu_turn("local"))
            self.assertTrue(remote.in_gpu_turn("self-alias"))
            self.assertFalse(remote.in_gpu_turn("other-host"))
            seen = self.launched(lambda: self.assertFalse(remote.in_gpu_turn("unreadable")))
            self.assertTrue(any("unreadable" in " ".join(c) for c in seen))

    def test_the_plan_runs_directly_inside_a_turn(self):
        import os
        host = {"name": "gpu-host", "ssh": "gpu-host-alias", "gpu_turn": "gpu-turn -m 6"}
        ids = {"local": "mid-a", "gpu-host-alias": "mid-a"}
        with mock.patch.dict(os.environ, {"GPU_TURN_PID": str(os.getpid())}), \
                mock.patch.dict(remote._MACHINE_IDS, ids):
            seen = self.launched(lambda: remote._turn(host, [], 0, 0, 0, lambda msg: None, None, None))
        self.assertEqual(seen, [[*live.SSH, "gpu-host-alias", "exec bash -s"]])

    def test_a_turn_here_never_covers_a_remote_target(self):
        import os
        host = {"name": "gpu-host", "ssh": "gpu-host-alias", "gpu_turn": "gpu-turn -m 6"}
        ids = {"local": "mid-a", "gpu-host-alias": "mid-b"}
        with mock.patch.dict(os.environ, {"GPU_TURN_PID": str(os.getpid())}), \
                mock.patch.dict(remote._MACHINE_IDS, ids):
            seen = self.launched(lambda: remote._turn(host, [], 0, 0, 0, lambda msg: None, None, None))
        self.assertEqual(seen, [[*live.SSH, "gpu-host-alias", "exec gpu-turn -m 6 -- bash -s"]])

    def test_outside_a_turn_the_plan_still_queues(self):
        host = {"name": "gpu-host", "ssh": "gpu-host-alias", "gpu_turn": "gpu-turn -m 6"}
        seen = self.launched(lambda: remote._turn(host, [], 0, 0, 0, lambda msg: None, None, None))
        self.assertEqual(seen, [[*live.SSH, "gpu-host-alias", "exec gpu-turn -m 6 -- bash -s"]])

    def test_a_held_lock_does_not_block_inside_a_turn(self):
        pf = {"reachable": True, "gpu_lock_held": True, "load1": 0.1, "busy": []}
        flock_host = {"name": "lab", "ssh": "lab-alias", "gpu_lock": "/tmp/lab-gpu.lock"}
        self.assertEqual(remote.blockers(pf, flock_host, in_turn=True), [])
        self.assertEqual(remote.blockers(pf, flock_host), ["GPU lock held by another job"])


if __name__ == "__main__":
    unittest.main()
