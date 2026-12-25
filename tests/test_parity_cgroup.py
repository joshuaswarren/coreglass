"""Workbook #217: ArtRL GDN logprob parity + cgroup two-rung profiler
and headroom sizer.

The incident class: a rollout engine and a trainer compute per-token
logprobs through different paths (fused GDN gate vs eager recurrence,
Inductor RoPE vs the reference kernel); a drift of a few nats leaves
loss curves readable but poisons the RL ratio. The cgroup half pins
the memory.current/memory.peak two-rung profile and the 1.3x
memory.max headroom sizing. (#218's staging-slot reset and #219's
SYCL queue-profiling lint landed in #102 — this suite deliberately
does not duplicate them.)
"""
import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import cgroup, parity
from coreglass import __main__ as cli


def write(tmp, name, text):
    p = Path(tmp) / name
    p.write_text(text if isinstance(text, str) else json.dumps(text))
    return p


class LogprobParity(unittest.TestCase):
    def test_identical_passes(self):
        r = parity.logprob_parity([-1.5, -2.0, -0.3],
                                  [-1.5, -2.0, -0.3])
        self.assertTrue(r["ok"])
        self.assertEqual(r["n"], 3)
        self.assertEqual(r["n_over"], 0)
        self.assertEqual(r["frac_over"], 0.0)
        self.assertEqual(r["max_abs_delta_nats"], 0.0)

    def test_drift_past_five_nats_fails_with_worst(self):
        gen = [-1.0, -1.0, -1.0, -1.0]
        ref = [-1.0, -1.05, -7.2, -1.0]  # one fused-GDN drift step
        r = parity.logprob_parity(gen, ref)
        self.assertFalse(r["ok"])
        self.assertEqual(r["n_over"], 1)
        self.assertAlmostEqual(r["frac_over"], 0.25)
        self.assertAlmostEqual(r["max_abs_delta_nats"], 6.2)
        self.assertEqual(r["worst"][0]["step"], 2)
        self.assertAlmostEqual(r["worst"][0]["delta"], 6.2)

    def test_sub_tolerance_drift_passes(self):
        r = parity.logprob_parity([-1.0] * 4,
                                  [-1.0 - 4.9 * i / 10 for i in range(4)])
        self.assertTrue(r["ok"])  # <= 5 nats everywhere

    def test_nan_counts_as_over(self):
        r = parity.logprob_parity([float("nan"), -1.0], [-1.0, -1.0])
        self.assertFalse(r["ok"])
        self.assertEqual(r["n_over"], 1)
        self.assertEqual(r["max_abs_delta_nats"], math.inf)

    def test_length_mismatch_is_a_finding(self):
        r = parity.logprob_parity([-1.0, -2.0, -3.0], [-1.0, -2.0])
        self.assertFalse(r["ok"])
        self.assertTrue(any("count differs" in f for f in r["findings"]))
        self.assertEqual(r["n"], 2)

    def test_record_shapes(self):
        gen = [{"step": 0, "logp": -1.0}, {"i": 1, "logprob": -2.0}]
        ref = [{"token": 0, "log_p": -1.0}, {"position": 1, "logp": -2.0}]
        r = parity.logprob_parity(gen, ref)
        self.assertTrue(r["ok"])
        self.assertEqual(r["n"], 2)

    def test_load_json_and_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            pj = write(tmp, "a.json", [{"logp": -1.0}, {"logp": -2.0}])
            pl = write(tmp, "b.jsonl",
                       '{"logp": -1.0}\n{"logp": -2.0}\n')
            self.assertEqual(len(parity.load_logprob_records(pj)), 2)
            self.assertEqual(len(parity.load_logprob_records(pl)), 2)
            wrapped = write(tmp, "c.json",
                            {"records": [{"logp": -0.5}]})
            self.assertEqual(len(parity.load_logprob_records(wrapped)), 1)

    def test_a_logprob_past_the_float_range_is_a_finding_not_a_crash(self):
        # a whole JSON number too large for a float, like "1e400" as an integer literal
        for logp, sign in ((10 ** 400, math.inf), (-(10 ** 400), -math.inf)):
            r = parity.logprob_parity([{"step": 0, "logp": logp}, -1.0], [-1.0, -1.0])
            self.assertFalse(r["ok"])
            self.assertEqual(r["n_over"], 1)
            self.assertEqual(r["worst"][0]["gen"], sign)
            self.assertTrue(any("not finite" in f for f in r["findings"]))

    def test_a_step_that_is_not_a_whole_number_refuses(self):
        for bad in ({"step": 2.5, "logp": -1.0}, {"step": 1e400, "logp": -1.0},
                    {"step": float("nan"), "logp": -1.0}, {"step": True, "logp": -1.0},
                    {"step": None, "logp": -1.0}, {"step": [1], "logp": -1.0}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parity.logprob_parity([bad], [-1.0])

    def test_a_logprob_that_is_not_a_number_refuses(self):
        with self.assertRaises(TypeError):
            parity.logprob_parity([{"logp": True}], [-1.0])
        with self.assertRaises(KeyError):
            parity.logprob_parity([True], [-1.0])


class CgroupTwoRung(unittest.TestCase):
    def _cg(self, tmp, current="1048576", peak="2097152", max_="max"):
        root = Path(tmp) / "cg"
        root.mkdir()
        (root / "memory.current").write_text(current)
        (root / "memory.peak").write_text(peak)
        (root / "memory.max").write_text(max_)
        return root

    def test_two_rung_reads_both_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = cgroup.read_two_rung(self._cg(tmp))
            self.assertEqual(r["current_bytes"], 1048576)
            self.assertEqual(r["peak_bytes"], 2097152)
            self.assertIsNone(r["limit_bytes"])  # "max" -> unset

    def test_profile_samples_then_reads_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._cg(tmp)
            now = [0.0]

            def clock():
                return now[0]

            def sleep(period):
                now[0] += period

            r = cgroup.profile(root, seconds=3.0, hz=1.0,
                               sleep=sleep, clock=clock)
            self.assertGreaterEqual(r["samples"], 3)
            self.assertEqual(r["peak_bytes"], 2097152)
            self.assertEqual(r["current_max_bytes"], 1048576)

    def test_peak_falls_back_to_sample_max(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._cg(tmp, peak="not-a-number")
            now = [0.0]

            def clock():
                v = now[0]
                now[0] += 0.05
                return v

            r = cgroup.profile(root, seconds=0.12, hz=100,
                               sleep=lambda p: None, clock=clock)
            self.assertEqual(r["peak_bytes"], 1048576)

    def test_sizer_1_3x_and_refusals(self):
        s = cgroup.size_with_headroom(1_000_000)
        self.assertTrue(s["ok"])
        self.assertEqual(s["recommended_max_bytes"], 1_300_000)
        self.assertFalse(cgroup.size_with_headroom(0)["ok"])
        self.assertFalse(cgroup.size_with_headroom(None)["ok"])
        self.assertFalse(cgroup.size_with_headroom(10, headroom=1.0)["ok"])


class CliWiring(unittest.TestCase):
    def test_parity_logprob_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = write(tmp, "gen.jsonl",
                      "\n".join(json.dumps({"step": i, "logp": -1.0})
                                for i in range(3)))
            r = write(tmp, "ref.jsonl",
                      "\n".join(json.dumps({"step": i, "logp": -1.0})
                                for i in range(3)))
            r2 = write(tmp, "ref2.jsonl",
                       '\n'.join(json.dumps({"step": i, "logp": -1.0})
                                 for i in range(2)) +
                       '\n{"step": 2, "logp": -9.5}')
            with self.assertRaises(SystemExit) as e:
                cli.main(["parity", "logprob", str(g), str(r)])
            self.assertEqual(e.exception.code, 0)
            with self.assertRaises(SystemExit) as e:
                cli.main(["parity", "logprob", str(g), str(r2)])
            self.assertEqual(e.exception.code, 1)

    def test_cgroup_cli_sizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cg"
            root.mkdir()
            (root / "memory.current").write_text("1000")
            (root / "memory.peak").write_text("2000")
            (root / "memory.max").write_text("max")
            with self.assertRaises(SystemExit) as e:
                cli.main(["cgroup", str(root), "--size"])
            self.assertEqual(e.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
