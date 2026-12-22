import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import prefix_cache_probe as pcp


def telemetry(**extra):
    doc = {"schema": pcp.TELEMETRY_SCHEMA}
    doc.update(extra)
    return doc


def snapshot(snap_id="s1", generation=3, engine_id="engine-a", tokens=8192,
             reused_by=(), **extra):
    doc = {"id": snap_id, "generation": generation, "engine_id": engine_id,
           "tokens": tokens, "reused_by": list(reused_by)}
    doc.update(extra)
    return doc


def reuse(call=5, generation=3, engine_id="engine-a", hit_tokens=4096):
    return {"call": call, "generation": generation,
            "engine_id": engine_id, "hit_tokens": hit_tokens}


class Exactness(unittest.TestCase):
    def test_exact_within_tolerance_passes(self):
        report = pcp.probe(telemetry(exactness=[
            {"check": "delta-vs-uncached", "scope": "layer-3",
             "max_abs_diff": 0.0004}]))
        self.assertTrue(report["ok"])
        self.assertTrue(report["exactness"][0]["exact"])
        self.assertEqual(report["findings"], [])

    def test_zero_tolerance_requires_bit_exact(self):
        report = pcp.probe(telemetry(tolerance=0.0, exactness=[
            {"check": "delta-vs-uncached", "max_abs_diff": 1e-9}]))
        self.assertFalse(report["ok"])
        self.assertEqual(report["findings"][0]["rule"], pcp.RULE_DELTA_DRIFT)

    def test_drift_finding_names_check_scope_and_bars(self):
        report = pcp.probe(telemetry(tolerance=1e-4, exactness=[
            {"check": "state-snapshot", "scope": "step-12",
             "max_abs_diff": 0.01}]))
        f = report["findings"][0]
        self.assertEqual(f["rule"], pcp.RULE_DELTA_DRIFT)
        self.assertEqual(f["check"], "state-snapshot")
        self.assertEqual(f["scope"], "step-12")

    def test_missing_max_abs_diff_rejected(self):
        with self.assertRaises(pcp.ProbeError):
            pcp.probe(telemetry(exactness=[{"check": "x"}]))


class Snapshots(unittest.TestCase):
    def test_clean_reuse_passes(self):
        report = pcp.probe(telemetry(snapshots=[
            snapshot(reused_by=[reuse(call=5), reuse(call=7, hit_tokens=100)])]))
        self.assertTrue(report["ok"])
        snap = report["snapshots"][0]
        self.assertEqual(snap["total_hit_tokens"], 4196)
        self.assertTrue(snap["clean"])

    def test_stale_generation_flagged(self):
        report = pcp.probe(telemetry(snapshots=[
            snapshot(generation=3, reused_by=[reuse(generation=4)])]))
        self.assertFalse(report["ok"])
        f = report["findings"][0]
        self.assertEqual(f["rule"], pcp.RULE_STALE_GENERATION)
        self.assertEqual(f["snapshot"], "s1")

    def test_cross_engine_reuse_flagged(self):
        report = pcp.probe(telemetry(snapshots=[
            snapshot(engine_id="q4-engine",
                     reused_by=[reuse(engine_id="bf16-engine")])]))
        rules = [f["rule"] for f in report["findings"]]
        self.assertIn(pcp.RULE_CROSS_ENGINE, rules)

    def test_post_mutation_reuse_flagged(self):
        report = pcp.probe(telemetry(snapshots=[
            snapshot(mutated_after_call=5, reused_by=[
                reuse(call=5), reuse(call=9)])]))
        self.assertFalse(report["ok"])
        f = report["findings"][0]
        self.assertEqual(f["rule"], pcp.RULE_POST_MUTATION)
        self.assertEqual(f["call"], 9)

    def test_hit_exceeds_snapshot_flagged(self):
        report = pcp.probe(telemetry(snapshots=[
            snapshot(tokens=1024, reused_by=[reuse(hit_tokens=2048)])]))
        self.assertEqual(report["findings"][0]["rule"],
                         pcp.RULE_HIT_EXCEEDS_SNAPSHOT)

    def test_hit_out_of_context_flagged(self):
        report = pcp.probe(telemetry(context_tokens=4096, snapshots=[
            snapshot(tokens=8192, reused_by=[reuse(hit_tokens=6000)])]))
        self.assertEqual(report["findings"][0]["rule"],
                         pcp.RULE_HIT_OUT_OF_CONTEXT)

    def test_duplicate_snapshot_id_rejected(self):
        with self.assertRaises(pcp.ProbeError):
            pcp.probe(telemetry(snapshots=[snapshot(), snapshot()]))

    def test_multiple_bad_rules_on_one_reuse(self):
        report = pcp.probe(telemetry(snapshots=[
            snapshot(generation=1, engine_id="a", tokens=100,
                     reused_by=[reuse(generation=2, engine_id="b",
                                      hit_tokens=500)])]))
        rules = {f["rule"] for f in report["findings"]}
        self.assertEqual(rules, {pcp.RULE_STALE_GENERATION,
                                 pcp.RULE_CROSS_ENGINE,
                                 pcp.RULE_HIT_EXCEEDS_SNAPSHOT})


class TelemetryValidation(unittest.TestCase):
    def test_missing_sections_rejected(self):
        with self.assertRaises(pcp.ProbeError):
            pcp.probe(telemetry())

    def test_wrong_schema_rejected(self):
        with self.assertRaises(pcp.ProbeError):
            pcp.probe({"schema": "other/v9", "exactness": []})

    def test_schema_none_accepted(self):
        report = pcp.probe({"exactness": []})
        self.assertTrue(report["ok"])

    def test_non_object_telemetry_rejected(self):
        with self.assertRaises(pcp.ProbeError):
            pcp.probe([1, 2, 3])

    def test_bad_types_rejected(self):
        for bad in (
                {"exactness": "no"},
                {"snapshots": {"id": "x"}},
                {"snapshots": [{"id": "x", "generation": 1.5,
                                "engine_id": "a", "tokens": 4}]},
                {"snapshots": [{"id": "x", "generation": 1,
                                "engine_id": "a", "tokens": 4,
                                "reused_by": [{"call": 1, "generation": 1,
                                               "engine_id": "a",
                                               "hit_tokens": True}]}]}):
            with self.assertRaises(pcp.ProbeError, msg=bad):
                pcp.probe(bad)


class Cli(unittest.TestCase):
    def _run(self, doc):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.json"
            path.write_text(json.dumps(doc))
            out = io.StringIO()
            with redirect_stdout(out):
                try:
                    cli.main(["prefix-cache-probe", str(path)])
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else 0
                else:
                    code = 0
            return code, out.getvalue()

    def test_clean_exit_0(self):
        code, out = self._run(telemetry(exactness=[
            {"check": "c", "max_abs_diff": 0.0}]))
        self.assertEqual(code, 0)
        self.assertIn("exactness c", out)

    def test_findings_exit_1_and_describe(self):
        code, out = self._run(telemetry(snapshots=[
            snapshot(generation=1, reused_by=[reuse(generation=9)])]))
        self.assertEqual(code, 1)
        self.assertIn(pcp.RULE_STALE_GENERATION, out)


if __name__ == "__main__":
    unittest.main()
