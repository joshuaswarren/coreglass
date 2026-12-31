"""G12: the pytest job fails on a skip that tests/declared_skips.json does not name."""

import contextlib
import io
import json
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
    count = sum("<skipped" in case for case in cases) if skipped is None else skipped
    return f'<testsuites><testsuite name="pytest" skipped="{count}">{"".join(cases)}</testsuite></testsuites>'


class SkipGate(unittest.TestCase):
    def found(self, *cases, **kw):
        return skip_gate.findings(ET.fromstring(suite(*cases, **kw)), DECLARED)[0]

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
        job = workflow.split("\n  pytest:\n", 1)[1].split("\n  xray-macos:\n", 1)[0]
        for needed in ("--junitxml=out/pytest.xml", "python3 -m tools.ci.skip_gate out/pytest.xml",
                       "error::pytest.PytestUnhandledThreadExceptionWarning",
                       "error::pytest.PytestUnraisableExceptionWarning"):
            self.assertIn(needed, job)
        for silencer in ("continue-on-error", "|| true"):
            self.assertNotIn(silencer, job)


if __name__ == "__main__":
    unittest.main()
