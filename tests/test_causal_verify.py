"""Offline causal-gate tests: real Git commits, real subprocess exits, no mocks."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from coreglass import app_tools, causal_verify
from coreglass.__main__ import build_parser

MARKER = "planted fault: expected saturation at zero"
SUCCESS = "clamp holds zero: saturation proved by a run"
REGRESSION = f"""\
from pathlib import Path
from runpy import run_path

# A file written during RED must not reach the pristine HEAD worktree.
assert not Path('test-run-output').exists()
Path('test-run-output').write_text('generated')
if run_path('clamp.py')['clamp'](-3) != 0:
    print({MARKER!r})
    raise SystemExit(1)
print({SUCCESS!r})
"""
# A real unittest skip on HEAD: exit 0 with a skip count and no runtime marker.
SKIPPED_REGRESSION = f"""\
import unittest
from pathlib import Path
from runpy import run_path

class Regression(unittest.TestCase):
    @unittest.skipIf(Path('skip-flag').exists(), 'the fix commit also skips this regression on HEAD')
    def test_clamp(self):
        if run_path('clamp.py')['clamp'](-3) != 0:
            print({MARKER!r})
            self.fail('clamp did not saturate at zero')
        print({SUCCESS!r})

unittest.main()
"""
ROOT = Path(__file__).resolve().parents[1]


class CausalVerification(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        self.git("init", "-q", "--initial-branch=main")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("config", "user.name", "test fixture")
        self.git("config", "commit.gpgsign", "false")
        self.git("config", "core.hooksPath", "/dev/null")
        self.write("clamp.py", "def clamp(x):\n    return x\n")
        self.base = self.commit("Plant a signed-clamp fault")
        self.addCleanup(self.assert_only_original_worktree)

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, text=True, check=True,
                              capture_output=True, timeout=15).stdout.strip()

    def assert_only_original_worktree(self):
        self.assertEqual(self.git("worktree", "list", "--porcelain").count("worktree "), 1)

    def write(self, path, content):
        file = self.repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "--allow-empty", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def candidate(self, *, tests=REGRESSION, message="Repair clamp", source="return max(0, x)"):
        self.write("clamp.py", f"def clamp(x):\n    {source}\n")
        self.write("tests/check file.py", tests)
        return self.commit(message)

    def gate(self, **kwargs):
        options = {"test_paths": ["tests"], "command": shlex.join([sys.executable, "tests/check file.py"]),
                   "red_contains": MARKER, "green_contains": SUCCESS, "timeout": 5}
        return causal_verify.verify(self.repo, self.base, **(options | kwargs))

    def cli(self, **overrides):
        values = {"base": self.base, "--repo": str(self.repo), "--test-path": ["tests/check file.py"],
                  "--cmd": shlex.join([sys.executable, "tests/check file.py"]), "--red-contains": MARKER,
                  "--green-contains": SUCCESS, "--timeout": "5", "--json": True} | overrides
        argv = app_tools.argv(build_parser(), "causal-verify", values)
        return subprocess.run([sys.executable, "-m", "coreglass", *argv], cwd=ROOT,
                              text=True, capture_output=True, timeout=15)

    def test_real_red_to_green_and_exact_cli_receipt(self):
        head = self.candidate(message="Repair clamp\n\nCausal-Mode: strict")
        self.write("clamp.py", "raise RuntimeError('dirty caller checkout')\n")
        self.git("add", "clamp.py")
        self.write("tests/check file.py", "raise RuntimeError('unstaged caller checkout')\n")
        self.write("test-run-output", "already here in original checkout")
        before = self.git("status", "--porcelain=v1")
        report_file = self.repo / "receipt.json"
        proc = self.cli(**{"--head": head, "--emit": str(report_file)})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report, json.loads(report_file.read_text()))
        report_file.unlink()
        self.assertEqual((report["status"], report["base"], report["head"]), ("verified", self.base, head))
        self.assertEqual(report["test_diff"], ["tests/check file.py"])
        self.assertEqual(report["code_diff"], ["clamp.py"])
        self.assertEqual((report["red"]["exit_code"], report["green"]["exit_code"]), (1, 0))
        self.assertIn(MARKER, report["red"]["output"])
        self.assertEqual(self.git("status", "--porcelain=v1"), before)

    def test_vacuous_test_fails_default_strict(self):
        self.candidate(tests="assert True\n")
        proc = self.cli()
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual((report["mode"], report["status"], report["ok"]), ("strict", "failed", False))
        self.assertIn("no RED", report["findings"][0])
        self.assertEqual((report["red"]["exit_code"], report["green"]["exit_code"]), (0, 0))

    def test_setup_failure_with_same_exit_code_is_not_red(self):
        self.candidate(tests=REGRESSION.replace(f"print({MARKER!r})", "print('setup failed')"))
        result = self.gate()
        self.assertFalse(result["ok"])
        self.assertEqual((result["red"]["exit_code"], result["green"]["exit_code"]), (1, 0))
        self.assertIn("expected failure exit code and marker", result["findings"][0])

    def test_real_red_does_not_excuse_head_failure(self):
        self.candidate(source="return x - 1")
        result = self.gate()
        self.assertFalse(result["ok"])
        self.assertEqual((result["red"]["exit_code"], result["green"]["exit_code"]), (1, 1))
        self.assertIn("no GREEN", result["findings"][0])

    def test_custom_cargo_style_exit_still_requires_a_failure_marker(self):
        self.candidate(tests=REGRESSION.replace("SystemExit(1)", "SystemExit(101)"))
        self.assertFalse(self.gate()["ok"])
        self.assertTrue(self.gate(red_exit_code=101)["ok"])
        self.assertFalse(self.gate(red_exit_code=101, red_contains="some other test")["ok"])

    def test_exit_zero_skip_on_head_is_not_a_verified_fix(self):
        self.write("clamp.py", "def clamp(x):\n    return max(0, x)\n")
        self.write("tests/check file.py", SKIPPED_REGRESSION)
        self.write("skip-flag", "a file the fix commit adds outside the selected test paths")
        self.commit("Repair clamp but skip its regression on HEAD")
        result = self.gate(green_contains=SUCCESS)
        self.assertFalse(result["ok"])
        self.assertEqual((result["red"]["exit_code"], result["green"]["exit_code"]), (1, 0))
        self.assertIn("skipped=1", result["green"]["output"])
        self.assertIn("without the green success marker", result["findings"][0])

    def test_a_markerless_head_pass_is_also_not_verified(self):
        self.candidate()
        result = self.gate(green_contains="1 passed")
        self.assertFalse(result["ok"])
        self.assertEqual(result["green"]["exit_code"], 0)
        self.assertIn("without the green success marker", result["findings"][0])

    def test_blank_markers_are_refused_before_any_run(self):
        self.candidate()
        for key in ("red_contains", "green_contains"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "--green-contains"):
                    self.gate(**{key: "   "})
        self.assert_only_original_worktree()

    def test_prose_starting_with_causal_mode_is_not_a_trailer(self):
        self.candidate(message="Repair clamp\n\nCausal mode and its trailers are described in the README, "
                               "with a Causal-Justification example.")
        proc = self.cli()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["status"], "verified")

    def test_a_space_before_the_trailer_colon_is_git_valid_not_malformed(self):
        # git's trailer parser trims the token, so "Causal-mode : strict" is a
        # real declaration %(trailers:only,unfold) normalizes to
        # "Causal-mode: strict"; the raw-message scan must agree instead of
        # refusing a declaration git itself accepted.
        head = self.candidate(message="Repair clamp\n\nCausal-mode : strict")
        proc = self.cli()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["trailers"][-1]["mode"], "strict")
        self.assertEqual(report["trailers"][-1]["commit"], head)


    def test_strict_then_exempt_downgrade_fails_before_running(self):
        self.commit("Declare strict\n\nCausal-Mode: strict")
        self.commit("Ordinary intervening commit")
        bad = self.candidate(message="Try to bypass\n\nCausal-Mode: exempt\nCausal-Justification: because")
        proc = self.cli(**{"--cmd": "not-a-real-test-program"})
        self.assertEqual(proc.returncode, 2)
        self.assertIn(f"{bad}: Causal-Mode downgrade to exempt", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_malformed_unrecognized_and_unjustified_trailers_fail_closed(self):
        for text, diagnostic in (
            ("Subject\n\nCausal-Mode = exempt", "malformed causal trailer"),
            ("Subject\n\nCausal-Mode exempt", "malformed causal trailer"),
            ("Subject\n\nCausal-Mode: strict\n\nnot a final trailer", "misplaced causal trailer"),
            ("Subject\n\nCausal-Mode: bogus", "unknown Causal-Mode"),
            ("Subject\n\nCausal-Mode: strict\nCausal-Mode: advisory", "duplicate causal-mode"),
            ("Subject\n\nCausal-Mode: exempt\nCausal-Justification:  ", "requires a non-empty Causal-Justification"),
        ):
            with self.subTest(text=text):
                self.git("reset", "--hard", self.base)
                bad = self.candidate(message=text)
                proc = self.cli()
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn(bad, proc.stderr)
                self.assertIn(diagnostic, proc.stderr)

    def test_advisory_reports_failure_but_escalation_to_strict_blocks(self):
        self.candidate(tests="assert True\n", message="Try with advice\n\nCausal-Mode: advisory")
        advisory = self.gate()
        self.assertEqual((advisory["mode"], advisory["status"], advisory["ok"]), ("advisory", "failed", True))
        self.commit("Require causal evidence\n\nCausal-Mode: strict")
        self.commit("An unmarked commit does not erase an earlier mode")
        strict = self.gate()
        self.assertEqual((strict["mode"], strict["status"], strict["ok"]), ("strict", "failed", False))

    def test_independent_merge_branches_choose_strictest_without_order_dependence(self):
        self.git("switch", "-qc", "advisory-branch")
        advisory = self.candidate(message="Advisory branch\n\nCausal-Mode: advisory")
        self.git("switch", "-q", "main")
        strict = self.commit("Strict sibling\n\nCausal-Mode: strict")
        self.git("merge", "--no-ff", "-qm", "Merge independently authored branch", "advisory-branch")
        result = self.gate()
        self.assertEqual((result["mode"], result["status"]), ("strict", "verified"))
        self.assertEqual({t["commit"] for t in result["trailers"]}, {advisory, strict})
        self.commit("Try advisory after the merge\n\nCausal-Mode: advisory")
        with self.assertRaisesRegex(ValueError, "downgrade to advisory"):
            self.gate()

    def test_justified_exemption_is_not_reported_as_verified(self):
        head = self.commit("Docs only\n\nCausal-Mode: exempt\nCausal-Justification: Charts only, no runtime edits")
        result = causal_verify.verify(self.repo, self.base)
        self.assertEqual((result["mode"], result["status"], result["red"], result["green"]), ("exempt", "exempt", None, None))
        self.assertEqual(result["trailers"], [{"commit": head, "mode": "exempt", "justification": "Charts only, no runtime edits"}])

    def test_missing_sides_and_invalid_test_path_do_not_run(self):
        with self.assertRaisesRegex(ValueError, "strict ancestor"):
            self.gate()
        self.candidate()
        for paths in (["somewhere-else"], ["tests", "clamp.py"]):
            with self.subTest(paths=paths):
                report = self.gate(test_paths=paths, command="not-a-real-test-program")
                self.assertFalse(report["ok"])
                self.assertIsNone(report["red"])
                self.assertIn("must be nonempty", report["findings"][0])
        with self.assertRaisesRegex(ValueError, "invalid --test-path"):
            self.gate(test_paths=["../"])
        # Parentheses/pathspec directives in a user path are treated literally.
        self.assertFalse(self.gate(test_paths=[":(glob)**"])["ok"])

    def test_shallow_history_is_not_a_complete_trailer_range(self):
        self.candidate()
        with tempfile.TemporaryDirectory() as tmp:
            self.git("clone", "-q", "--depth", "2", self.repo.as_uri(), tmp)
            with self.assertRaisesRegex(ValueError, "shallow history"):
                causal_verify.verify(tmp, self.base)

    def test_timeout_signal_and_launch_error_are_not_red_and_remove_worktrees(self):
        self.candidate()
        interpreter = [sys.executable, "-c"]
        for argv, reason, timeout in (
            (["no-such-executable-causal-test"], "could not start", 5),
            ([*interpreter, "import time; time.sleep(15)"], "timed out", 0.15),
            ([*interpreter, "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"], "crashed", 5),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, f"BASE\\+test_diff: .*{reason}"):
                self.gate(command=shlex.join(argv), timeout=timeout)
            self.assert_only_original_worktree()
