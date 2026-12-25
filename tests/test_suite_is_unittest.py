"""`python3 -m unittest discover -s tests` is the documented test command and needs the standard library only.
CI runs pytest, which would not notice either of the two ways a test file can drop out of it."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path


class SuiteIsUnittestTest(unittest.TestCase):
    def test_every_test_is_one_unittest_collects(self):
        bare, pytest_imports = [], []
        for path in sorted(Path(__file__).parent.glob("test_*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            # unittest skips a module-level `def test_*` without a word
            bare += [f"{path.name}::{node.name}" for node in tree.body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")]
            imported = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            imported += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            if any(name.split(".")[0] == "pytest" for name in imported):
                pytest_imports.append(path.name)
        self.assertEqual((bare, pytest_imports), ([], []))


if __name__ == "__main__":
    unittest.main()
