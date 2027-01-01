"""ANE kernel spill and occupancy ceilings in the spec v1 pack.

The CI job `coreglass-spec-gate` judges these observations with `check-specs`. The ceilings are
per-program reviewed values carried by the evidence, so a zero spill ceiling is meaningful and a
missing value is never read as zero. Offline: no Neural Engine.
`python3 -m unittest tests.test_ane_kernel_ceiling_spec`
"""
import json
import tempfile
import unittest
from pathlib import Path

from coreglass import spec_check

ROOT = Path(__file__).resolve().parent.parent
SPECS = ROOT / "specs"
SPILL = "ANE-SPILL-CEILING"
OCCUPANCY = "ANE-OCCUPANCY-CEILING"


def values(**metrics):
    return {"values": metrics}


class AneKernelCeilingSpecTest(unittest.TestCase):
    def judge(self, ident, observation):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evidence.json"
            path.write_text(json.dumps({"schema": spec_check.EVIDENCE_SCHEMA,
                                        "observations": [{"invariant": ident, **observation}]}))
            return spec_check.check(SPECS, path)

    def test_the_pack_has_the_ane_kernel_ceiling_invariants(self):
        pack = json.loads((SPECS / "gpu-registers.json").read_text(encoding="utf-8"))
        rows = {inv["id"]: inv for inv in pack["invariants"]}
        self.assertEqual(rows[SPILL]["kind"], "ceiling")
        self.assertEqual((rows[SPILL]["left"], rows[SPILL]["right"]), ("spill_tiles", "spill_ceiling_tiles"))
        self.assertEqual(rows[OCCUPANCY]["kind"], "ceiling")
        self.assertEqual((rows[OCCUPANCY]["left"], rows[OCCUPANCY]["right"]),
                         ("occupied_tiles", "occupied_ceiling_tiles"))

    def test_the_edge_of_each_ceiling_holds(self):
        safe = (
            (SPILL, values(spill_tiles=0, spill_ceiling_tiles=0)),
            (SPILL, values(spill_tiles=2, spill_ceiling_tiles=2)),
            (OCCUPANCY, values(occupied_tiles=4, occupied_ceiling_tiles=6)),
            (OCCUPANCY, values(occupied_tiles=6, occupied_ceiling_tiles=6)),
        )
        for ident, observation in safe:
            with self.subTest(invariant=ident, observation=observation):
                self.assertEqual(self.judge(ident, observation)["violations"], [])

    def test_one_tile_over_each_ceiling_is_a_violation(self):
        excessive = (
            (SPILL, values(spill_tiles=3, spill_ceiling_tiles=2), "spill_tiles is 3"),
            (SPILL, values(spill_tiles=1, spill_ceiling_tiles=0), "spill_tiles is 1"),
            (OCCUPANCY, values(occupied_tiles=7, occupied_ceiling_tiles=6), "occupied_tiles is 7"),
        )
        for ident, observation, detail in excessive:
            with self.subTest(invariant=ident, observation=observation):
                report = self.judge(ident, observation)
                self.assertIs(report["ok"], False)
                self.assertEqual({(v["kind"], v["invariant"]) for v in report["violations"]}, {("evidence", ident)})
                self.assertIn(detail, report["violations"][0]["detail"])
                self.assertIn("over its ceiling", report["violations"][0]["detail"])

    def test_missing_or_negative_measurements_fail_closed(self):
        cases = (
            (SPILL, values(spill_tiles=0), "spill_ceiling_tiles: not measured"),
            (SPILL, values(spill_ceiling_tiles=0), "spill_tiles: not measured"),
            (SPILL, values(spill_tiles=-1, spill_ceiling_tiles=0), "a measured count must be a whole number"),
            (SPILL, values(spill_tiles=1.5, spill_ceiling_tiles=2), "a measured count must be a whole number"),
            (SPILL, values(spill_tiles=0, spill_ceiling_tiles=-1), "a ceiling must be a whole number"),
            (OCCUPANCY, values(occupied_tiles=4), "occupied_ceiling_tiles: not measured"),
        )
        for ident, observation, detail in cases:
            with self.subTest(invariant=ident, observation=observation):
                report = self.judge(ident, observation)
                self.assertIs(report["ok"], False)
                self.assertIn(detail, report["violations"][0]["detail"])

    def test_the_ci_evidence_judges_both_ceiling_invariants(self):
        report = spec_check.check(SPECS, SPECS / "evidence" / "ci.json")
        self.assertEqual(report["violations"], [])
        observations = {row["invariant"] for row in report["observations"]}
        self.assertLessEqual({SPILL, OCCUPANCY}, observations)

    def test_the_spec_gate_has_a_planted_excessive_spill_control(self):
        workflow = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
        self.assertEqual(workflow.count("\n  coreglass-spec-gate:\n"), 1)
        job = workflow.split("\n  coreglass-spec-gate:\n", 1)[1].split("\n  coreglass-numeric-spec:\n", 1)[0]
        control = 'negative control: an ANE kernel over its spill ceiling must fail'
        self.assertIn(control, job)
        self.assertIn("run: python3 -m tools.ci.check_spec_evidence\n", job)
        self.assertIn('"invariant": "ANE-SPILL-CEILING"', job)
        self.assertIn('"spill_tiles": 3, "spill_ceiling_tiles": 2', job)
        self.assertIn("grep -q 'ANE-SPILL-CEILING'", job)
        self.assertIn("grep -q 'spill_tiles is 3'", job)
        self.assertLess(job.index("check-specs (pack + CI evidence)"), job.index(control))


if __name__ == "__main__":
    unittest.main()
