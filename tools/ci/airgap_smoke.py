"""The G16 smoke: Coreglass's egress receipt is there, names the tested commit, and counts zero calls.

    python3 -m tools.ci.airgap_smoke out/airgap-audit-receipt.json --commit "$GITHUB_SHA"

The receipt is the one that `tools.ci.airgap_audit` writes. This check is a step of its own, apart
from the audit that writes the receipt, so an audit that never ran or left no file fails here too.
It fails when the receipt is missing or unreadable, has no count of outbound cloud calls
(`external_calls`), counts one, did not pass, or comes from another commit or from a checkout whose
tracked files were changed.

Exit codes: 0 zero calls counted for this commit; 1 the receipt does not prove that; 2 a usage error.
"""

from __future__ import annotations

import argparse
import sys

from tools.ci.airgap_stack_receipt import AUDIT_SCHEMA, _count, _judge, _list, _load

NAME = "G16 smoke"


def check(path, commit):
    """Every reason why the receipt at `path` does not prove zero outbound calls for `commit`."""
    receipt, problem = _load(path, AUDIT_SCHEMA)
    if receipt is None:
        return [f"{problem} ({path})"]
    problems = []
    if problem := _judge(_count(receipt.get("external_calls")), receipt.get("verdict") == "pass",
                         "; ".join(map(str, _list(receipt.get("failures")))),
                         _list(receipt.get("external_call_list"))):
        problems.append(problem)
    if not receipt.get("commit"):
        problems.append("the receipt names no commit")
    elif receipt["commit"] != commit:
        problems.append(f"the receipt is for commit {receipt['commit']}, not {commit}")
    if receipt.get("modified") is not False:
        problems.append("the receipt does not show an unmodified checkout of its commit")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("receipt", metavar="RECEIPT.json", help="receipt of tools.ci.airgap_audit")
    parser.add_argument("--commit", required=True, metavar="SHA", help="the full hash of the commit under test")
    args = parser.parse_args(argv)
    problems = check(args.receipt, args.commit)
    for problem in problems:
        # One line each: a line break would end the annotation, and could start a workflow command.
        print(f"::error title={NAME}::{NAME}: {' '.join(problem.split())}")
    if not problems:
        print(f"{NAME}: commit={args.commit} external_calls=0 receipt={args.receipt}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
