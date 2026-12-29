"""The ANE safety spec, specs/ane-safety.json, held on both sides of every bound.

The CI job `ane-safety-spec` runs this file. `check-specs` alone passes when an invariant is deleted with its evidence, or
when a bound is loosened, so the bounds are written here a second time: a change of the pack is a change of this file too.
Offline: no Neural Engine. `python3 -m unittest tests.test_ane_safety_spec`
"""
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import spec_check

ROOT = Path(__file__).resolve().parent.parent
SPECS = ROOT / "specs"
ON, OFF = "0x1f0003ff", "0x1000030f"  # a pmgr word with ACTUAL 0xf, and one with ACTUAL 0


def values(**metrics):
    return {"values": metrics}


def access(offset, op):
    return {"accesses": [{"offset": offset, "op": op}]}


FAILED, IDLE = "ane: tm completion failed: -110", "ane: tm recovered: idle"

# invariant -> (observations at the edge of what is safe, observations just past each bound)
BOUNDS = {
    "ANE-TM-TIMEOUT-RANGE": (
        [values(tm_timeout_ms=100), values(tm_timeout_ms=10000)],
        [values(tm_timeout_ms=99), values(tm_timeout_ms=10001)]),
    "ANE-TM-HEADROOM": (
        [values(elapsed_us=75000, tm_timeout_ms=100)],
        [values(elapsed_us=75001, tm_timeout_ms=100)]),
    "ANE-TM-REGRESSION-WINDOW": (
        [values(tm_timeout_ms=5000, call_ms=2001), values(tm_timeout_ms=10000, call_ms=30000)],
        [values(tm_timeout_ms=4999, call_ms=2001), values(tm_timeout_ms=10001, call_ms=2001),
         values(tm_timeout_ms=5000, call_ms=2000), values(tm_timeout_ms=5000, call_ms=30001)]),
    "ANE-TM-ABORT-LATENCY": (
        [values(abort_ms=0, wedged=0), values(abort_ms=1999, wedged=0)],
        [values(abort_ms=2000, wedged=0), values(abort_ms=-1, wedged=0), values(abort_ms=100, wedged=1),
         values(abort_ms=100, wedged=-1)]),
    "ANE-TM-RECOVERY": (
        [{"lines": [FAILED, IDLE]}],
        [{"lines": [FAILED]}, {"lines": [IDLE]}, {"lines": [IDLE, FAILED]},
         {"lines": [FAILED, "ane: recovery deferred", IDLE]}]),
    "ANE-WDT-TIMEOUT-RANGE": (
        [values(wdt_timeout_sec=5), values(wdt_timeout_sec=120)],
        [values(wdt_timeout_sec=4), values(wdt_timeout_sec=121)]),
    "ANE-WDT-PET-INTERVAL": (
        [values(ping_interval_sec=60, wdt_timeout_sec=120)],
        [values(ping_interval_sec=60.01, wdt_timeout_sec=120)]),
    "ANE-ENGINE-READ-GATE": (
        [{"words": [ON] * 8}],
        # each island off by itself, and one of the four ACTUAL bits missing
        [{"words": [ON] * i + [OFF] + [ON] * (7 - i)} for i in range(8)]
        + [{"words": [ON] * 7 + [hex(0xF0 & ~(1 << bit))]} for bit in range(4, 8)]),
    "ANE-FORBIDDEN-ACCESS": (
        [access("0x1050000", "read")],
        [access("0x1010000", "read"), access("0x1010000", "write"), access("0x1050000", "write"),
         {"accesses": [], "paths": ["/dev/mem"]}]),
}


class AneSafetySpecTest(unittest.TestCase):
    def judge(self, ident, observation):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evidence.json"
            path.write_text(json.dumps({"schema": spec_check.EVIDENCE_SCHEMA,
                                        "observations": [{"invariant": ident, **observation}]}))
            return spec_check.check(SPECS, path)

    def test_the_pack_has_these_invariants_and_no_other(self):
        pack = json.loads((SPECS / "ane-safety.json").read_text(encoding="utf-8"))
        self.assertEqual([inv["id"] for inv in pack["invariants"]], list(BOUNDS))

    def test_what_is_safe_holds(self):
        for ident, (safe, _) in BOUNDS.items():
            for observation in safe:
                with self.subTest(invariant=ident, observation=observation):
                    self.assertEqual(self.judge(ident, observation)["violations"], [])

    def test_one_step_past_each_bound_is_a_violation(self):
        for ident, (_, unsafe) in BOUNDS.items():
            for observation in unsafe:
                with self.subTest(invariant=ident, observation=observation):
                    report = self.judge(ident, observation)
                    self.assertIs(report["ok"], False)
                    self.assertEqual({(v["kind"], v["invariant"]) for v in report["violations"]}, {("evidence", ident)})
                    # refused as unsafe, not because the observation is malformed
                    self.assertNotIn("expected", " ".join(v["detail"] for v in report["violations"]))

    def test_the_read_gate_needs_every_island(self):
        for count in (0, 7, 9):
            with self.subTest(words=count):
                self.assertIs(self.judge("ANE-ENGINE-READ-GATE", {"words": [ON] * count})["ok"], False)

    def test_the_ci_evidence_judges_every_invariant(self):
        report = spec_check.check(SPECS, SPECS / "evidence" / "ci.json")
        self.assertEqual(report["violations"], [])
        self.assertLessEqual(set(BOUNDS), {row["invariant"] for row in report["observations"]})

    def test_ci_runs_this_file_in_a_job_of_its_own(self):
        workflow = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
        self.assertEqual(workflow.count("\n  ane-safety-spec:\n"), 1)
        job = workflow.split("\n  ane-safety-spec:\n", 1)[1].split("\n  coreglass-spec-gate:\n", 1)[0]
        self.assertIn("run: python3 -m unittest -v tests.test_ane_safety_spec tests.test_spec_pack\n", job)
        self.assertNotIn("continue-on-error", job)
        # `if: false` on the job or on a step would turn it off; only the evidence step has a condition
        conditions = [line.strip() for line in job.splitlines() if line.strip().removeprefix("- ").startswith("if:")]
        self.assertEqual(conditions, ["if: always()"])
        self.assertLess(job.index("tests.test_ane_safety_spec"), job.index("if: always()"))


if __name__ == "__main__":
    unittest.main()
