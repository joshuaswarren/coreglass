"""The stack-wide egress receipt: a project that is missing, uncounted or reached out fails the job."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools.ci import airgap_stack_receipt as stack

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/python-tests.yml"
CALL = "tcp 192.0.2.77:443"


def run_receipt():
    """What SelfForge's airgap_stack_smoke.py writes after a clean run of all five."""
    return {
        "schema": "selfforge-stack-airgap-receipt/1",
        "verdict": "PASS",
        "outbound_cloud_calls": 0,
        "not_run": [],
        "isolation": {"network_namespace": "net:[4026533000]", "interfaces": ["lo"], "counter_self_check": "passed"},
        "components": {name: {"commit": "0" * 40, "modified": False, "verdict": "PASS", "outbound_cloud_calls": 0,
                              "calls": [], "detail": "", "evidence": {}} for name in stack.COMPONENTS},
        "other_steps": [{"step": "shutdown", "verdict": "PASS", "detail": "", "outbound": []}],
        "error": None,
    }


def audit_receipt():
    return {"schema": "coreglass/airgap-audit-receipt/v1", "verdict": "pass", "external_calls": 0,
            "external_call_list": [], "failures": []}


DEFAULT = object()


class Judged(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.stack_run, self.audit = run_receipt(), audit_receipt()

    def judge(self, run_content=DEFAULT, audit_content=DEFAULT):
        """Run the command on the two receipts (None: no file). Returns exit code, receipt, output."""
        run = self.stack_run if run_content is DEFAULT else run_content
        audit = self.audit if audit_content is DEFAULT else audit_content
        for name, receipt in (("run.json", run), ("audit.json", audit)):
            if receipt is not None:
                (self.dir / name).write_text(receipt if isinstance(receipt, str) else json.dumps(receipt))
        out, printed = self.dir / "out" / "stack.json", io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = stack.main([str(self.dir / "run.json"), "--coreglass-audit", str(self.dir / "audit.json"),
                               "--out", str(out)])
        return code, json.loads(out.read_text()), printed.getvalue()


class Verdict(Judged):
    def test_five_clean_receipts_pass(self):
        code, receipt, _ = self.judge()
        self.assertEqual(code, 0)
        self.assertEqual(receipt["schema"], "coreglass/airgap-stack-receipt/v1")
        self.assertEqual((receipt["verdict"], receipt["external_calls"], receipt["failures"]), ("pass", 0, []))
        self.assertEqual(set(receipt["components"]), {"selfforge", "remnic", "darkhorse", "coreglass", "neuralsplice"})
        self.assertEqual({c["external_calls"] for c in receipt["components"].values()}, {0})

    def test_each_missing_project_fails_and_is_named(self):
        for name in stack.COMPONENTS:
            for row in (None, {"verdict": "NOT RUN", "outbound_cloud_calls": None}):
                with self.subTest(project=name, row=row):
                    self.stack_run = run_receipt()
                    if row is None:
                        del self.stack_run["components"][name]
                    else:
                        self.stack_run["components"][name] = row
                    code, receipt, _ = self.judge()
                    self.assertEqual(code, 2)
                    self.assertEqual(receipt["not_run"], [name])
                    self.assertIsNone(receipt["external_calls"])
                    self.assertEqual(receipt["failures"], [f"{name}: the egress receipt is missing: it did not run"])

    def test_one_call_in_any_project_fails_even_if_the_run_says_pass(self):
        for name in stack.COMPONENTS:
            with self.subTest(project=name):
                self.stack_run = run_receipt()
                self.stack_run["components"][name] |= {"outbound_cloud_calls": 1, "calls": [CALL]}
                code, receipt, _ = self.judge()
                self.assertEqual((code, receipt["verdict"]), (1, "fail"))
                self.assertEqual(receipt["components"][name]["external_call_list"], [CALL])
                self.assertEqual(receipt["failures"], [f"{name}: 1 outbound call(s)"])

    def test_a_listed_call_is_egress_even_when_the_count_is_zero(self):
        self.stack_run["components"]["remnic"]["calls"] = [CALL]
        code, receipt, _ = self.judge()
        self.assertEqual((code, receipt["verdict"]), (1, "fail"))
        self.assertEqual(receipt["failures"], ["remnic: 1 outbound call(s)"])

    def test_what_is_not_a_count_is_not_zero(self):
        for value in (None, True, False, 0.0, "0", -1):
            with self.subTest(value=value):
                self.stack_run = run_receipt()
                self.stack_run["components"]["remnic"]["outbound_cloud_calls"] = value
                code, receipt, _ = self.judge()
                self.assertEqual(code, 2)
                self.assertIsNone(receipt["external_calls"])

    def test_a_project_that_failed_without_a_call_fails(self):
        self.stack_run["components"]["neuralsplice"] |= {"verdict": "FAIL", "detail": "the door did not start"}
        code, receipt, _ = self.judge()
        self.assertEqual(code, 2)
        self.assertEqual(receipt["failures"], ["neuralsplice: the smoke did not pass: the door did not start"])

    def test_a_call_outside_a_project_fails(self):
        self.stack_run |= {"verdict": "FAIL", "outbound_cloud_calls": 1}
        self.stack_run["other_steps"].append({"step": "planted attempt", "verdict": "FAIL", "outbound": [CALL]})
        code, receipt, _ = self.judge()
        self.assertEqual((code, receipt["external_calls"]), (1, 1))
        self.assertEqual(receipt["other_steps"][1]["external_call_list"], [CALL])

    def test_a_run_without_an_isolated_counted_namespace_fails(self):
        for change in ({"interfaces": ["lo", "eth0"]}, {"network_namespace": None}, {"counter_self_check": None}):
            with self.subTest(change=change):
                self.stack_run = run_receipt()
                self.stack_run["isolation"] |= change
                self.assertEqual(self.judge()[0], 2)
        self.stack_run = run_receipt()
        self.stack_run["isolation"] = None
        self.assertEqual(self.judge()[0], 2)

    def test_a_missing_or_broken_run_receipt_fails_and_a_receipt_is_still_written(self):
        for content in (None, "", "[]", "{}", '{"schema": "other/1"}'):
            with self.subTest(content=content):
                code, receipt, _ = self.judge(run_content=content)
                self.assertEqual((code, receipt["verdict"]), (2, "fail"))
                self.assertEqual(receipt["not_run"], list(stack.COMPONENTS))
                self.assertTrue(receipt["failures"][0].startswith("stack: the receipt "))


class CoreglassAudit(Judged):
    def test_a_missing_audit_fails(self):
        code, receipt, _ = self.judge(audit_content=None)
        self.assertEqual(code, 2)
        self.assertIsNone(receipt["external_calls"])
        self.assertEqual(receipt["failures"], ["coreglass: its own egress audit: the receipt is missing"])

    def test_a_call_in_the_audit_counts(self):
        self.audit |= {"verdict": "fail", "external_calls": 2, "external_call_list": [CALL, CALL]}
        code, receipt, _ = self.judge()
        self.assertEqual((code, receipt["external_calls"]), (1, 2))
        self.assertEqual(receipt["components"]["coreglass"]["external_calls"], 2)

    def test_a_call_in_the_audit_still_counts_when_the_shared_run_is_missing(self):
        self.audit |= {"verdict": "fail", "external_calls": 1, "external_call_list": [CALL]}
        self.assertEqual(self.judge(run_content=None)[0], 1)


class Public(Judged):
    def test_the_output_of_a_failed_darkhorse_step_is_not_published(self):
        self.stack_run["components"]["darkhorse"] |= {"verdict": "FAIL", "detail": "exit 1: File secret_module.py"}
        code, receipt, printed = self.judge()
        self.assertEqual(code, 2)
        self.assertNotIn("secret_module", json.dumps(receipt) + printed)
        self.assertIn("darkhorse: the smoke did not pass: output withheld", printed)

    def test_a_failure_is_one_annotation(self):
        self.stack_run["components"]["remnic"] |= {"verdict": "FAIL", "detail": "exit 1\n::set-env name=A::b"}
        printed = self.judge()[2]
        self.assertFalse([line for line in printed.splitlines() if line.startswith("::set-env")])


class Job(unittest.TestCase):
    def setUp(self):
        text = WORKFLOW.read_text()
        self.job = text.split("\n  airgap_audit_coreglass:\n")[1].split("\n  local-inference:\n")[0]

    def test_the_audit_job_runs_all_five_and_judges_them(self):
        self.assertIn("tools/airgap_stack_smoke.py", self.job)
        for repo in ("remnic", "darkhorse", "neuralsplice", "coreglass"):
            self.assertIn(f"--repo {repo}=", self.job)
        self.assertIn("-m tools.ci.airgap_stack_receipt", self.job)
        self.assertIn("--out out/airgap-stack-receipt.json", self.job)
        self.assertIn('if [ "$receipt_code" -ne 0 ]; then exit "$receipt_code"; fi', self.job)
        self.assertNotIn("continue-on-error", self.job)

    def test_the_job_proves_that_it_can_fail(self):
        control = self.job.split("--plant-outbound")[1]
        self.assertIn('if [ "$code" -ne 1 ]', control)
        self.assertIn("set -o pipefail", control.split("-m tools.ci.airgap_stack_receipt")[0])

    def test_the_raw_run_is_not_printed_or_uploaded(self):
        # It can quote Darkhorse, which is private.
        self.assertIn('> "$RUNNER_TEMP/airgap-stack.log" 2>&1', self.job)
        self.assertIn('"$pip" install -q ./stack/darkhorse > "$RUNNER_TEMP/darkhorse-pip.log" 2>&1', self.job)
        self.assertNotIn("cat ", self.job)
        for upload in self.job.split("actions/upload-artifact@")[1:]:
            self.assertNotIn("RUNNER_TEMP", upload.split("- name:")[0])
            self.assertNotIn("runner.temp", upload.split("- name:")[0])

    def test_the_other_projects_are_pinned(self):
        checkouts = self.job.split("repository: joshuaswarren/")[1:]
        self.assertEqual(len(checkouts), 4)
        for checkout in checkouts:
            self.assertRegex(checkout, r"\A[\w-]+\n\s+ref: [0-9a-f]{40}\n")


if __name__ == "__main__":
    unittest.main()
