"""G12: the pytest and parity CI jobs fail on undeclared or strict-suite skips."""

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.ci import skip_gate

DECLARED = {"tests.test_a.A::test_gpu": {"reason": "needs a GPU", "why": "the GPU job runs it"}}
OK = '<testcase classname="tests.test_a.A" name="test_ok"/>'


def skip(name="tests.test_a.A::test_gpu", reason="needs a GPU", kind="pytest.skip"):
    classname, test = name.split("::")
    return f'<testcase classname="{classname}" name="{test}"><skipped type="{kind}" message="{reason}"/></testcase>'


def suite(*cases, skipped=None):
    count = sum(case.count("<skipped") for case in cases) if skipped is None else skipped
    return f'<testsuites><testsuite name="pytest" skipped="{count}">{"".join(cases)}</testsuite></testsuites>'


def job_block(workflow: str, job_id: str) -> str:
    """Slice one top-level job block from a GitHub Actions workflow."""
    marker = f"\n  {job_id}:\n"
    if marker not in workflow:
        raise AssertionError(f"job {job_id!r} missing from workflow")
    rest = workflow.split(marker, 1)[1]
    nxt = re.search(r"\n  [A-Za-z_][A-Za-z0-9_-]*:\n", rest)
    return rest[:nxt.start()] if nxt else rest


class SkipGate(unittest.TestCase):
    def found(self, *cases, declared=DECLARED, **kw):
        return skip_gate.findings(ET.fromstring(suite(*cases, **kw)), declared)[0]

    def test_a_declared_skip_passes(self):
        self.assertEqual(self.found(OK, skip()), [])

    def test_everything_else_is_a_finding(self):
        for cases, want in (
            ((OK, skip(), skip("a::new", "later")), "undeclared skip: a::new: later"),
            ((OK, skip(), skip("a::new", "")), "undeclared skip: a::new: no reason given"),
            ((OK, skip(reason="broken")), "skip for another reason than declared: tests.test_a.A::test_gpu: broken"),
            ((OK, skip(), skip("a::x", "", "pytest.xfail")), "pytest.xfail: a::x: "),
            ((OK,), "declared, but not skipped: tests.test_a.A::test_gpu"),
            ((OK, skip(), '<testcase classname="a" name="b"><failure/></testcase>'), "failure: a::b"),
            ((OK, skip(), '<testcase classname="a" name="b"><error/></testcase>'), "error: a::b"),
        ):
            with self.subTest(want=want):
                self.assertEqual(self.found(*cases), [want])

    def test_a_count_that_the_cases_do_not_explain_is_a_finding(self):
        self.assertEqual(self.found(OK, skip(), skipped=2), ["the suite counts 2 skipped and its test cases list 1"])

    def test_an_empty_run_is_a_finding(self):
        self.assertIn("no test ran", self.found())

    def test_strict_suites_cannot_be_declared(self):
        for prefix in ("tests.xray", "tests.roofline", "tests.receipt"):
            name = f"{prefix}.test_sample.S::test_one"
            declared = {name: {"reason": "slow", "why": "never allowed"}}
            with self.subTest(prefix=prefix):
                self.assertIn(f"strict suite skip may not be declared: {name}",
                              self.found(OK, skip(name, "slow"), declared=declared))
        live = json.loads(skip_gate.DECLARED.read_text(encoding="utf-8"))
        for name in live:
            self.assertFalse(name.startswith(skip_gate.STRICT_PREFIXES), name)

    def test_zero_skips_rejects_every_skip_including_subtests_and_declared(self):
        declared = json.loads(skip_gate.DECLARED.read_text(encoding="utf-8"))
        real = [skip(name, entry["reason"]) for name, entry in declared.items()]
        subtest_skips = (
            '<testcase classname="tests.xray.T" name="test_sub">'
            '<skipped type="pytest.skip" message="s1"/>'
            '<skipped type="pytest.skip" message="s2"/>'
            '</testcase>'
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g12.xml"
            for label, text, code in (
                ("clean", suite(OK), 0),
                ("declared skip still fails", suite(OK, *real), 1),
                ("subtest skips fail", suite(OK, subtest_skips), 1),
                ("xfail fails", suite(OK, skip("tests.xray.T::test_x", "", "pytest.xfail")), 1),
                ("empty run fails", suite(), 1),
                ("missing file", None, 2),
            ):
                with self.subTest(label=label), contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    if text is not None:
                        path.write_text(text, encoding="utf-8")
                    elif path.exists():
                        path.unlink()
                    self.assertEqual(skip_gate.main(["--zero-skips", str(path)]), code)

    def test_exit_status(self):
        declared = json.loads(skip_gate.DECLARED.read_text(encoding="utf-8"))
        real = [skip(name, entry["reason"]) for name, entry in declared.items()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pytest.xml"
            for text, code in ((None, 2), ("<testsuites>", 2), (suite(OK, *real), 0), (suite(OK, *real, skip()), 1)):
                with self.subTest(code=code, text=text), contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    if text is not None:
                        path.write_text(text, encoding="utf-8")
                    self.assertEqual(skip_gate.main([str(path)]), code)

    def test_the_pytest_job_uses_the_gate(self):
        workflow = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
        job = job_block(workflow, "pytest")
        for needed in ("--junitxml=out/pytest.xml", "python3 -m tools.ci.skip_gate out/pytest.xml",
                       "-o xfail_strict=true",
                       "error::pytest.PytestUnhandledThreadExceptionWarning",
                       "error::pytest.PytestUnraisableExceptionWarning"):
            self.assertIn(needed, job)
        for silencer in ("continue-on-error", "|| true"):
            self.assertNotIn(silencer, job)

    def test_the_g12_parity_jobs_enforce_zero_skips_and_cli_app_parity(self):
        workflow = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
        linux = job_block(workflow, "g12-parity-zero-skips")
        macos = job_block(workflow, "xray-macos")
        shared = (
            "--strict-markers",
            "--strict",
            "-o xfail_strict=true",
            "error::pytest.PytestUnhandledThreadExceptionWarning",
            "error::pytest.PytestUnraisableExceptionWarning",
            "tests/xray/",
            "tests/roofline/",
            "tests/receipt/",
            "tests/test_app_cli_runs.py",
            "tests/test_suite_is_unittest.py",
            "python3 -m tools.ci.skip_gate --zero-skips",
        )
        for name, job in (("g12-parity-zero-skips", linux), ("xray-macos", macos)):
            with self.subTest(job=name):
                for needed in shared:
                    self.assertIn(needed, job)
                for silencer in ("continue-on-error", "|| true"):
                    self.assertNotIn(silencer, job)
        for extra in ("tests/test_app_xray_cost.py", "tests/test_xray_diff_json_parity.py",
                      "tests/test_xray_kind_parity_gate.py", "tests/test_skip_gate.py"):
            self.assertIn(extra, linux)
        # Negative controls prove the gate fails on both a silent skip and a CLI/app exit-code divergence.
        self.assertIn("negative control", linux.lower())
        self.assertIn("skip_gate --zero-skips", linux)
        self.assertIn("test_roofline_exit_parity.py", linux)

    def test_the_required_checks_keep_their_names_and_always_run(self):
        # The ruleset "main: G12 checks must pass" requires these three names. A renamed check never
        # reports, which blocks every merge: change the ruleset together with the name here. GitHub
        # counts a skipped job as a pass, so a job-level `if:` or `needs:` would turn the gate off.
        workflow = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
        for job, check in (("pytest", "pytest"), ("g12-parity-zero-skips", "g12/skip-and-exit-parity"),
                           ("xray-macos", "g12/xray-macos-no-skips")):
            with self.subTest(job=job):
                block = job_block(workflow, job)
                name = re.search(r"^    name: (.+)$", block, re.M)
                self.assertEqual(name.group(1) if name else job, check)
                self.assertNotRegex(block, r"(?m)^    (if|needs|strategy):")


if __name__ == "__main__":
    unittest.main()
