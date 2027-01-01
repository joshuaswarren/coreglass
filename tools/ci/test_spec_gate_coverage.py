import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

from tools.ci import check_spec_gate_coverage as checker

SHA = "0123456789abcdef0123456789abcdef01234567"
REPO = "joshuaswarren/omarchy-mlx"
PATH = ".github/workflows/spec.yml"
WORKFLOW = f"""\
on:
  pull_request:
jobs:
  gate:
    name: Spec gate
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          repository: joshuaswarren/coreglass
          ref: {SHA}
      - run: python3 check-specs.py
      - uses: actions/upload-artifact@v4
        if: always()
        continue-on-error: true
"""


class SpecGateCoverageTest(unittest.TestCase):
    def setUp(self):
        self.gate = {
            "workflow": PATH, "job": "gate", "coreglass_sha": SHA,
            "pin_source": "checkout", "families": ["numerics"],
        }
        self.manifest = {"schema": checker.SCHEMA, "repos": {repo: [] for repo in checker.REPOS}}
        self.manifest["repos"][REPO].append(self.gate)

    def cli(self, workflow=WORKFLOW, error=None):
        def load(repo, path):
            self.assertEqual((repo, path), (REPO, PATH))
            if error is not None:
                raise error
            return workflow

        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "manifest.json"
            manifest.write_text(json.dumps(self.manifest), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                status = checker.main(["--manifest", str(manifest)], load_workflow=load,
                                      validate_self_sha=lambda sha: True)
        return status, out.getvalue(), err.getvalue()

    def assert_rejected(self, problem, **kwargs):
        status, out, err = self.cli(**kwargs)
        self.assertEqual(status, 1)
        self.assertIn("Enforced: 0/5 repos", out)
        self.assertIn(f"{REPO}: not enforced", out)
        self.assertIn(problem, err)

    def test_noop_gate_is_rejected(self):
        self.assert_rejected("no run step exercises a spec check",
                             workflow=WORKFLOW.replace("python3 check-specs.py", "echo hi"))

    def test_self_pin_must_be_an_ancestor(self):
        gate = dict(self.gate, workflow=".github/workflows/python-tests.yml", pin_source="self")
        self.manifest["repos"] = {repo: [] for repo in checker.REPOS}
        self.manifest["repos"][checker.COREGLASS].append(gate)
        workflow = """\
on: [pull_request]
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: python3 -m coreglass check-specs --specs specs specs/evidence/ci.json
"""
        calls = []
        coverage, errors = checker.check(
            self.manifest,
            load_workflow=lambda repo, path: workflow,
            validate_self_sha=lambda sha: calls.append(sha) or False)
        self.assertEqual(calls, [SHA])
        self.assertEqual(len(errors), 1)
        self.assertIn(f"self pin {SHA} is not an ancestor", errors[0])

    def test_valid_and_no_gate(self):
        status, out, err = self.cli()
        self.assertEqual((status, err), (0, ""))
        self.assertIn("Enforced: 1/5 repos", out)
        self.assertIn(f"{REPO}: enforced; missing spec families: ane-hardware, ane-safety, gpu-registers, proof-coding", out)
        self.assertIn("joshuaswarren/omarchy-ane: not enforced; missing spec families: "
                      "ane-hardware, ane-safety, gpu-registers, numerics, proof-coding", out)

    def test_missing_workflow(self):
        for error in (FileNotFoundError(PATH), HTTPError(PATH, 404, "Not Found", {}, None)):
            with self.subTest(error=error):
                self.assert_rejected(f"{PATH}::gate: workflow is absent", error=error)

    def test_missing_job(self):
        self.gate["job"] = "not-a-job"
        self.assert_rejected("not-a-job: job is absent")

    def test_skipped_job(self):
        for condition in ("false", "${{ false }}", "github.event_name == 'push'"):
            with self.subTest(condition=condition):
                self.assert_rejected("job may be skipped", workflow=WORKFLOW.replace(
                    "    runs-on:", f"    if: {condition}\n    runs-on:"))

    def test_job_allowed_to_fail(self):
        for value in ("true", "${{ matrix.experimental }}"):
            with self.subTest(value=value):
                self.assert_rejected("job may be allowed to fail", workflow=WORKFLOW.replace(
                    "    runs-on:", f"    continue-on-error: {value}\n    runs-on:"))

    def test_skipped_or_nonblocking_run_step(self):
        for flag, problem in (("if: false", "skipped"), ("continue-on-error: true", "allowed to fail")):
            with self.subTest(flag=flag):
                self.assert_rejected(f"run step may be {problem}", workflow=WORKFLOW.replace(
                    "      - run: python3 check-specs.py", f"      - run: python3 check-specs.py\n        {flag}"))

    def test_filtered_pull_request(self):
        self.assert_rejected("unfiltered pull_request", workflow=WORKFLOW.replace(
            "  pull_request:", "  pull_request:\n    paths: ['src/**']"))

    def test_malformed_sha(self):
        for bad in (SHA[:8], "g" * 40, "main", None):
            with self.subTest(sha=bad):
                self.gate["coreglass_sha"] = bad
                self.assert_rejected("malformed Coreglass SHA")

    def test_pin_drift(self):
        self.assert_rejected("Coreglass checkout with ref", workflow=WORKFLOW.replace(SHA, "a" * 40))

    def test_env_pin_and_step_override(self):
        self.gate["pin_source"] = "COREGLASS_PIN_SHA"
        workflow = f"""\
on: [pull_request]
env:
  COREGLASS_PIN_SHA: {SHA}
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - run: git fetch https://github.com/joshuaswarren/coreglass.git "$COREGLASS_PIN_SHA"
      - run: python3 check-specs.py
"""
        self.assertEqual(self.cli(workflow=workflow)[0], 0)
        self.assert_rejected("expected COREGLASS_PIN_SHA=", workflow=workflow.replace(
            "      - run: git fetch", "      - env: {COREGLASS_PIN_SHA: main}\n        run: git fetch"))

    def test_workflow_duplicate_key_is_rejected(self):
        self.assert_rejected("duplicate key", workflow=WORKFLOW.replace(
            "    runs-on:", "    if: false\n    if: true\n    runs-on:"))

    def test_exact_roster(self):
        del self.manifest["repos"][checker.COREGLASS]
        status, _, err = self.cli()
        self.assertEqual(status, 1)
        self.assertIn("manifest must name exactly", err)
