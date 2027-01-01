"""Lean 4 proof-coding benchmark runner: evidence shape, failure propagation and CI wiring."""

import json
import tempfile
import unittest
from pathlib import Path

from coreglass import spec_check
from tools import lean_proof_bench as bench

ROOT = Path(__file__).resolve().parent.parent
SPECS = ROOT / "specs"


class LeanProofBenchTest(unittest.TestCase):
    def tmp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def fake_lean(self, folder):
        path = folder / "lean"
        path.write_text("""#!/usr/bin/env python3
import pathlib
import sys

if sys.argv[1] == "--version":
    print("Lean (version 4.5.0, test)")
    raise SystemExit(0)
text = pathlib.Path(sys.argv[1]).read_text()
if "LEAN_FAIL" in text:
    print("type mismatch", file=sys.stderr)
    raise SystemExit(1)
print("'proof' does not depend on any axioms")
""", encoding="utf-8")
        path.chmod(path.stat().st_mode | 0o111)
        return path

    def suite(self, folder, bad=False, shortcut=False):
        path = folder / "suite"
        path.mkdir()
        for name in ("01_one.lean", "02_two.lean", "03_three.lean"):
            text = "theorem proof : True := True.intro\n#print axioms proof\n"
            if bad and name == "02_two.lean":
                text += "-- LEAN_FAIL\n"
            if shortcut and name == "03_three.lean":
                text += "theorem hole : True := by sorry\n"
            (path / name).write_text(text, encoding="utf-8")
        return path

    def run_bench(self, folder, **kwargs):
        return bench.run_suite(self.suite(folder, **kwargs), str(self.fake_lean(folder)), 5)

    def test_passing_suite_emits_valid_spec_evidence(self):
        folder = self.tmp()
        evidence = self.run_bench(folder)
        assert evidence["ok"] is True
        values = evidence["observations"][0]["values"]
        assert values == {"proofs_total": 3, "proofs_passed": 3, "proofs_failed": 0,
                          "proof_shortcuts": 0, "pass_rate": 1.0}
        out = folder / "evidence.json"
        assert bench.write_evidence(evidence, out) == out
        report = spec_check.check(SPECS, out)
        assert report["ok"] is True, spec_check.describe(report)
        assert json.loads(out.read_text(encoding="utf-8"))["schema"] == spec_check.EVIDENCE_SCHEMA

    def test_lean_failure_is_a_failing_spec_observation(self):
        folder = self.tmp()
        evidence = self.run_bench(folder, bad=True)
        assert evidence["ok"] is False
        values = evidence["observations"][0]["values"]
        assert values["proofs_failed"] == 1 and values["pass_rate"] < 1
        out = folder / "evidence.json"
        bench.write_evidence(evidence, out)
        report = spec_check.check(SPECS, out)
        assert report["ok"] is False
        assert any(v["invariant"] == "PROOF-LEAN4-KERNEL-PASS" for v in report["violations"])

    def test_sorry_is_rejected_even_when_the_binary_exits_zero(self):
        folder = self.tmp()
        evidence = self.run_bench(folder, shortcut=True)
        case = next(row for row in evidence["cases"] if row["file"].endswith("03_three.lean"))
        assert case["ok"] is False
        assert case["forbidden_tokens"] == [{"token": "sorry", "line": 3}]
        assert evidence["observations"][0]["values"]["proof_shortcuts"] == 1

    def test_comment_scanner_does_not_hide_shortcuts_behind_comment_markers_in_strings(self):
        source = 'def text := "a /- comment marker"\ntheorem hole : True := by sorry\n'
        assert bench.forbidden_tokens(source) == [{"token": "sorry", "line": 2}]
        assert bench.forbidden_tokens('def text := "sorry"\n#print axioms proof\n') == []

    def test_char_literals_do_not_hide_shortcuts_or_strings(self):
        source = 'def quote : Char := \'"\'\ntheorem hole : True := by sorry\n'
        assert bench.forbidden_tokens(source) == [{"token": "sorry", "line": 2}]
        source = 'def backslash : Char := \'\\\\\'\ndef text := "sorry"\n#print axioms proof\n'
        assert bench.forbidden_tokens(source) == []

    def test_a_theorem_without_a_print_axioms_command_fails(self):
        folder = self.tmp()
        suite = self.suite(folder)
        path = suite / "01_one.lean"
        path.write_text(path.read_text(encoding="utf-8").replace("#print axioms proof\n", ""), encoding="utf-8")
        evidence = bench.run_suite(suite, str(self.fake_lean(folder)), 5)
        case = next(row for row in evidence["cases"] if row["file"] == "01_one.lean")
        assert case["ok"] is False
        assert "missing #print axioms command for proof" in case["failures"]

    def test_exit_zero_without_a_matching_axiom_report_fails(self):
        folder = self.tmp()
        silent = folder / "lean"
        silent.write_text("#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'Lean (version 4.5.0, test)'; fi\nexit 0\n",
                          encoding="utf-8")
        silent.chmod(silent.stat().st_mode | 0o111)
        evidence = bench.run_suite(self.suite(folder), str(silent), 5)
        assert all(not case["ok"] for case in evidence["cases"])
        assert all("missing kernel axiom report for proof" in case["failures"] for case in evidence["cases"])

    def test_a_suite_below_three_files_does_not_count_as_a_passed_benchmark(self):
        folder = self.tmp()
        suite = self.suite(folder)
        (suite / "03_three.lean").unlink()
        with self.assertRaisesRegex(bench.BenchmarkError, "at least 3"):
            bench.run_suite(suite, str(self.fake_lean(folder)), 5)

    def test_a_committed_manifest_accepts_the_current_suite(self):
        folder = self.tmp()
        suite = self.suite(folder)
        manifest = bench.write_manifest(suite, folder / "manifest.json")
        assert bench.manifest_problems(suite, manifest) == []

    def test_a_missing_kernel_spec_proof_is_reported(self):
        folder = self.tmp()
        suite = self.suite(folder)
        manifest = bench.write_manifest(suite, folder / "manifest.json")
        (suite / "03_three.lean").unlink()
        assert bench.manifest_problems(suite, manifest) == ["missing kernel spec proof: 03_three.lean"]

    def test_a_stale_kernel_spec_proof_is_reported(self):
        folder = self.tmp()
        suite = self.suite(folder)
        manifest = bench.write_manifest(suite, folder / "manifest.json")
        path = suite / "01_one.lean"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        assert bench.manifest_problems(suite, manifest) == ["stale kernel spec proof: 01_one.lean"]

    def test_the_runner_exits_nonzero_on_a_stale_proof_before_it_looks_for_lean(self):
        folder = self.tmp()
        suite = self.suite(folder)
        manifest = bench.write_manifest(suite, folder / "manifest.json")
        (suite / "02_two.lean").unlink()
        assert bench.main(["--suite", str(suite), "--manifest", str(manifest),
                           "--lean", str(folder / "no-such-lean"), "--out", str(folder / "evidence.json")]) == 1

    def test_the_committed_manifest_matches_the_checked_in_proofs(self):
        assert bench.manifest_problems(ROOT / "proofs" / "lean", ROOT / "proofs" / "lean" / "manifest.json") == []

    def test_an_incomplete_manifest_missing_a_suite_proof_is_reported(self):
        folder = self.tmp()
        suite = self.suite(folder)
        manifest = bench.write_manifest(suite, folder / "manifest.json")
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        doc["proofs"].pop("03_three.lean")
        manifest.write_text(json.dumps(doc), encoding="utf-8")
        problems = bench.manifest_problems(suite, manifest)
        assert any("incomplete proof manifest" in p and "03_three.lean" in p for p in problems), problems

    def test_an_empty_or_malformed_or_missing_manifest_is_reported_cleanly(self):
        folder = self.tmp()
        suite = self.suite(folder)
        missing = folder / "no-such-manifest.json"
        assert any("missing proof manifest" in p for p in bench.manifest_problems(suite, missing))
        empty = folder / "empty.json"
        empty.write_text('{"proofs": {}}', encoding="utf-8")
        problems = bench.manifest_problems(suite, empty)
        assert any("incomplete proof manifest" in p for p in problems), problems
        malformed = folder / "malformed.json"
        malformed.write_text("{}", encoding="utf-8")
        assert bench.main(["--suite", str(suite), "--manifest", str(malformed),
                           "--lean", str(folder / "no-such-lean"), "--out", str(folder / "out.json")]) == 1
        traversal = folder / "traversal.json"
        traversal.write_text(json.dumps({"proofs": {"../escape.lean": "0" * 64}}), encoding="utf-8")
        assert any("invalid proof manifest entry" in p for p in bench.manifest_problems(suite, traversal))

    def test_verify_receipt_accepts_a_fresh_complete_receipt(self):
        folder = self.tmp()
        suite = self.suite(folder)
        manifest = bench.write_manifest(suite, folder / "manifest.json")
        out = folder / "evidence.json"
        assert bench.main(["--suite", str(suite), "--manifest", str(manifest),
                           "--lean", str(self.fake_lean(folder)), "--out", str(out)]) == 0
        assert bench.receipt_problems(out, suite, manifest) == []
        assert bench.main(["--suite", str(suite), "--manifest", str(manifest),
                           "--verify-receipt", str(out)]) == 0

    def test_verify_receipt_fails_when_receipt_is_missing_stale_or_incomplete(self):
        folder = self.tmp()
        suite = self.suite(folder)
        manifest = bench.write_manifest(suite, folder / "manifest.json")
        out = folder / "evidence.json"
        evidence = bench.run_suite(suite, str(self.fake_lean(folder)), 5)
        bench.write_evidence(evidence, out)

        # Missing receipt
        missing = folder / "missing.json"
        assert any("missing proof receipt" in p for p in bench.receipt_problems(missing, suite, manifest))
        assert bench.main(["--suite", str(suite), "--manifest", str(manifest),
                           "--verify-receipt", str(missing)]) == 1

        # Stale suite digest
        stale_suite = folder / "stale_suite.json"
        doc = json.loads(out.read_text(encoding="utf-8"))
        doc["suite"]["sha256"] = "0" * 64
        stale_suite.write_text(json.dumps(doc), encoding="utf-8")
        assert any("stale proof receipt" in p for p in bench.receipt_problems(stale_suite, suite, manifest))

        # Stale case digest
        stale_case = folder / "stale_case.json"
        doc = json.loads(out.read_text(encoding="utf-8"))
        doc["cases"][0]["sha256"] = "f" * 64
        stale_case.write_text(json.dumps(doc), encoding="utf-8")
        assert any("stale proof receipt" in p for p in bench.receipt_problems(stale_case, suite, manifest))

        # Incomplete: dropped proof case even with forged summary counts
        dropped_case = folder / "dropped_case.json"
        doc = json.loads(out.read_text(encoding="utf-8"))
        doc["cases"] = doc["cases"][:-1]
        dropped_case.write_text(json.dumps(doc), encoding="utf-8")
        assert any("incomplete proof receipt" in p for p in bench.receipt_problems(dropped_case, suite, manifest))

        # Incomplete: missing or forged or sorryAx axiom report for a declared theorem
        for bad_report in ([], ["'proof' not an axiom report"], ["'proof' depends on axioms: [sorryAx]"]):
            bad_axioms = folder / "bad_axioms.json"
            doc = json.loads(out.read_text(encoding="utf-8"))
            doc["cases"][0]["axiom_report"] = bad_report
            bad_axioms.write_text(json.dumps(doc), encoding="utf-8")
            assert any("incomplete proof receipt" in p for p in bench.receipt_problems(bad_axioms, suite, manifest))

        # Incomplete: missing PROOF-LEAN4-KERNEL-PASS observation
        no_obs = folder / "no_obs.json"
        doc = json.loads(out.read_text(encoding="utf-8"))
        doc["observations"] = [{"invariant": "NUM-KL-TOP-K", "values": {"kl_nats": 0.01, "top_k": 20}}]
        no_obs.write_text(json.dumps(doc), encoding="utf-8")
        assert any("incomplete proof receipt" in p for p in bench.receipt_problems(no_obs, suite, manifest))

        # Incomplete: non-measured prov
        demo_prov = folder / "demo_prov.json"
        doc = json.loads(out.read_text(encoding="utf-8"))
        doc["prov"] = "demo"
        demo_prov.write_text(json.dumps(doc), encoding="utf-8")
        assert any("incomplete proof receipt" in p for p in bench.receipt_problems(demo_prov, suite, manifest))

    def test_the_spec_gate_job_runs_the_bench_and_fails_on_a_missing_or_stale_proof(self):
        workflow = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
        gate = workflow.split("  coreglass-spec-gate:", 1)[1].split("\n  coreglass-numeric-spec:", 1)[0]
        run = ("python3 tools/lean_proof_bench.py --manifest proofs/lean/manifest.json "
               "--out out/lean-proof-evidence.json")
        judge = "python3 -m coreglass check-specs --specs specs out/lean-proof-evidence.json"
        verify = ("python3 tools/lean_proof_bench.py --verify-receipt out/lean-proof-evidence.json "
                  "--manifest proofs/lean/manifest.json")
        assert "lean-4.5.0-linux.tar.zst" in gate
        assert "54d43593431452809096b24d3588b222feb20c1f77367fb69a7ed3a34569affb" in gate
        assert run in gate
        assert judge in gate
        assert verify in gate
        assert gate.index(run) < gate.index(judge) < gate.index(verify)
        assert "missing proof receipt" in gate
        assert "stale proof receipt" in gate
        assert "incomplete proof receipt" in gate
        assert "incomplete proof manifest" in gate
        assert "if-no-files-found: error" in gate

    def test_ci_installs_the_pinned_lean_and_judges_the_generated_evidence(self):
        workflow = (ROOT / ".github" / "workflows" / "lean-proof-bench.yml").read_text(encoding="utf-8")
        archive = "lean-4.5.0-linux.tar.zst"
        assert archive in workflow
        assert "54d43593431452809096b24d3588b222feb20c1f77367fb69a7ed3a34569affb" in workflow
        run = "python3 tools/lean_proof_bench.py --out out/lean-proof-evidence.json"
        judge = "python3 -m coreglass check-specs --specs specs out/lean-proof-evidence.json"
        assert workflow.index(run) < workflow.index(judge)


if __name__ == "__main__":
    unittest.main()
