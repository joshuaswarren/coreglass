"""`python3 -m unittest discover -s tests` is the documented test command and needs the standard library only.
CI runs pytest, which would not notice any of the ways a test file can drop out of it.

The xray, roofline and receipt suites (G12) also have no test that may skip or xfail."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

TESTS = Path(__file__).parent
STRICT = ("xray", "roofline", "receipt")
SKIPS = {"skip", "skipIf", "skipUnless", "skipTest", "SkipTest", "expectedFailure", "xfail", "importorskip"}


def skips(tree):
    """The names in a test file that skip a test or expect it to fail. A guard such as `needs_node` of another file is one."""
    names = {node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else node.name
             for node in ast.walk(tree) if isinstance(node, (ast.Attribute, ast.Name, ast.alias))}
    return sorted(name for name in names if name in SKIPS or name.startswith("needs_"))


class SuiteIsUnittestTest(unittest.TestCase):
    def test_every_test_is_one_unittest_collects(self):
        bare, pytest_imports = [], []
        for path in sorted(TESTS.rglob("test_*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            # unittest skips a module-level `def test_*` without a word
            bare += [f"{path.name}::{node.name}" for node in tree.body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")]
            imported = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            imported += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            if any(name.split(".")[0] == "pytest" for name in imported):
                pytest_imports.append(path.name)
        self.assertEqual((bare, pytest_imports), ([], []))

    def test_every_folder_with_tests_is_a_package(self):
        # unittest does not enter a folder without __init__.py, and says nothing
        folders = {path.parent for path in TESTS.rglob("test_*.py")} - {TESTS}
        self.assertLessEqual({TESTS / name for name in STRICT}, folders)
        self.assertEqual([str(f) for f in sorted(folders) if not (f / "__init__.py").is_file()], [])

    def test_the_strict_suites_have_no_skip_and_no_xfail(self):
        for guard in ("@unittest.skipUnless(x, 'y')\ndef f(): pass", "@pytest.mark.xfail\ndef f(): pass", "self.skipTest('x')",
                      "from unittest import skipIf as when", "@forms.needs_node\ndef f(): pass"):
            self.assertTrue(skips(ast.parse(guard)), guard)
        found = {str(path.relative_to(TESTS)): names for name in STRICT for path in sorted((TESTS / name).rglob("*.py"))
                 if (names := skips(ast.parse(path.read_text(encoding="utf-8"))))}
        self.assertEqual(found, {})

    def test_roofline_and_receipt_tests_are_in_their_folders(self):
        # the macOS job runs tests/roofline/, tests/receipt/, and tests/test_*xray*.py; files without
        # "xray" in their name beside those folders would drop out of the macOS job
        self.assertEqual([p.name for p in sorted(TESTS.glob("test_*.py"))
                          if ("roofline" in p.name or "receipt" in p.name) and "xray" not in p.name], [])


if __name__ == "__main__":
    unittest.main()
