"""The G16 smoke step fails by name unless the receipt counts zero calls for the tested commit."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools.ci import airgap_smoke as smoke

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/python-tests.yml"
COMMIT = "a" * 40


class Smoke(unittest.TestCase):
    def main(self, path):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = smoke.main([str(path), "--commit", COMMIT])
        return code, out.getvalue()

    def run_smoke(self, content=None, **changes):
        """Exit code and output for a passing receipt with `changes`, or for a file with `content`."""
        receipt = {"schema": "coreglass/airgap-audit-receipt/v1", "commit": COMMIT, "modified": False,
                   "external_calls": 0, "external_call_list": [], "verdict": "pass", "failures": []} | changes
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            path.write_text(json.dumps(receipt) if content is None else content)
            return self.main(path)

    def assert_fails(self, result, reason):
        code, printed = result
        self.assertEqual(code, 1)
        self.assertIn("::error title=G16 smoke::G16 smoke: ", printed)
        self.assertIn(reason, printed)

    def test_zero_calls_for_this_commit_pass(self):
        code, printed = self.run_smoke()
        self.assertEqual(code, 0)
        self.assertIn(f"G16 smoke: commit={COMMIT} external_calls=0", printed)

    def test_a_missing_receipt_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_fails(self.main(Path(tmp) / "receipt.json"), "the receipt is missing")

    def test_an_unreadable_receipt_fails(self):
        self.assert_fails(self.run_smoke(content="{"), "cannot be read")
        self.assert_fails(self.run_smoke(content="{}"), "is not a coreglass/airgap-audit-receipt/v1")

    def test_a_counted_call_fails_whatever_the_verdict_says(self):
        self.assert_fails(self.run_smoke(external_calls=1), "1 outbound call(s)")
        self.assert_fails(self.run_smoke(external_call_list=[{"target": "huggingface.co"}]), "1 outbound call(s)")

    def test_a_receipt_without_a_count_fails(self):
        for value in (None, "0", False, -1):
            with self.subTest(value=value):
                self.assert_fails(self.run_smoke(external_calls=value), "no count of outbound calls")

    def test_a_failed_audit_fails_on_one_line(self):
        result = self.run_smoke(verdict="fail", failures=["not refused\n::set-env name=A::b"])
        self.assert_fails(result, "did not pass: not refused")
        self.assertEqual(len(result[1].splitlines()), 1)

    def test_a_receipt_of_another_commit_or_a_modified_checkout_fails(self):
        self.assert_fails(self.run_smoke(commit="b" * 40), f"is for commit {'b' * 40}, not {COMMIT}")
        self.assert_fails(self.run_smoke(commit=None), "names no commit")
        for value in (True, None):
            with self.subTest(modified=value):
                self.assert_fails(self.run_smoke(modified=value), "unmodified checkout")


class Job(unittest.TestCase):
    def test_the_step_runs_after_a_failed_audit_and_checks_the_tested_commit(self):
        job = WORKFLOW.read_text().split("\n  airgap_audit_coreglass:\n")[1].split("\n  local-inference:\n")[0]
        audit, rest = job.split("      - name: G16 smoke ")
        step = rest.split("      - name: ")[0]
        self.assertIn("--require-isolated-network --out out/airgap-audit-receipt.json", audit)
        lines = [line.strip() for line in step.splitlines()]
        self.assertIn("if: ${{ !cancelled() }}", lines)
        # The whole line: a trailing `|| true` would keep the step from failing.
        self.assertIn('run: python3 -m tools.ci.airgap_smoke out/airgap-audit-receipt.json --commit "$GITHUB_SHA"',
                      lines)
        # The live negative control: the guard-off receipt and a missing one are both refused.
        loop = rest.split("for receipt in out/airgap-audit-guard-off.json out/no-such-receipt.json; do\n")[1]
        self.assertIn("exit 1", [line.strip() for line in loop.split("          done\n")[0].splitlines()])


if __name__ == "__main__":
    unittest.main()
