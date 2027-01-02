"""Fail unless every skip of a pytest run is declared, by test and by reason.

`pytest -q` exits 0 with skipped tests and prints only their number. This reads the JUnit file of the run and compares
it with tests/declared_skips.json (or requires zero skips with `--zero-skips`). Standard library only.

    python3 -m pytest tests --junitxml=out/pytest.xml && python3 -m tools.ci.skip_gate out/pytest.xml
    python3 -m tools.ci.skip_gate --zero-skips out/g12-parity.xml

Exit 0: the run passed and its skips are allowed. Exit 1: a finding. Exit 2: usage or unreadable file.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

DECLARED = Path(__file__).resolve().parents[2] / "tests" / "declared_skips.json"
# Tests in the G12 strict parity suites may never be declared as skips.
STRICT_PREFIXES = ("tests.xray.", "tests.roofline.", "tests.receipt.", "tests.test_xray_sass_l2_roofline.")


def findings(root: ET.Element, declared: dict) -> tuple[list[str], str]:
    """What is wrong with the run, and one line that counts it."""
    cases = list(root.iter("testcase"))
    found, seen, skipped, bad = [], set(), 0, 0
    for name in sorted(declared):
        if name.startswith(STRICT_PREFIXES):
            found.append(f"strict suite skip may not be declared: {name}")
    for case in cases:
        name = f"{case.get('classname')}::{case.get('name')}"
        for tag in ("failure", "error"):
            for _ in case.iter(tag):
                bad += 1
                found.append(f"{tag}: {name}")
        for skip in case.iter("skipped"):
            skipped += 1
            reason = skip.get("message") or ""
            if skip.get("type") != "pytest.skip":
                found.append(f"{skip.get('type')}: {name}: {reason}")
            elif name not in declared:
                found.append(f"undeclared skip: {name}: {reason or 'no reason given'}")
            elif reason != declared[name]["reason"]:
                found.append(f"skip for another reason than declared: {name}: {reason or 'no reason given'}")
            seen.add(name)
    # A declaration outlives its skip when the test runs again, or is renamed or deleted.
    found += [f"declared, but not skipped: {name}" for name in sorted(set(declared) - seen)]
    counted = sum(int(suite.get("skipped", 0)) for suite in root.iter("testsuite"))
    if counted != skipped:
        found.append(f"the suite counts {counted} skipped and its test cases list {skipped}")
    if not cases:
        found.append("no test ran")
    return found, f"{len(cases)} test cases, {bad} failed, {skipped} skipped, {len(declared)} declared"


def main(argv: list[str]) -> int:
    zero_skips = False
    if len(argv) == 2 and argv[0] == "--zero-skips":
        zero_skips, junit_path = True, argv[1]
    elif len(argv) == 1 and not argv[0].startswith("-"):
        junit_path = argv[0]
    else:
        print("usage: python3 -m tools.ci.skip_gate [--zero-skips] JUNIT.xml", file=sys.stderr)
        return 2
    try:
        root = ET.parse(junit_path).getroot()
        declared = {} if zero_skips else json.loads(DECLARED.read_text(encoding="utf-8"))
        found, counts = findings(root, declared)
    except (OSError, ET.ParseError, ValueError, KeyError, TypeError) as error:
        print(f"skip-gate: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    for line in found:
        print(f"::error::{line}")
    for name, entry in declared.items():
        print(f"declared skip: {name}: {entry['reason']} ({entry['why']})")
    print(f"skip-gate: {'FAIL' if found else 'ok'}: {counts}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
