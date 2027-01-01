"""One egress receipt for the whole stack, and the verdict that fails the CI job (goal G16).

    python3 -m tools.ci.airgap_stack_receipt STACK.json --coreglass-audit AUDIT.json --out OUT.json

STACK.json is written by SelfForge's `tools/airgap_stack_smoke.py`, which runs SelfForge,
NeuralSplice, Remnic, Darkhorse and Coreglass together in one network namespace and has the kernel
count the packets that try to leave it. Each project's row in it is that project's egress receipt.
AUDIT.json is Coreglass's own receipt (`tools.ci.airgap_audit`), counted with Coreglass's row.

A project fails when its receipt is missing, has no count (null means nobody counted, which is not
zero), counts a call, or did not pass. The run as a whole fails when STACK.json is missing or does
not show an isolated namespace and a counter that caught its planted attempts. Every project is
judged, so one failure hides no other, and OUT.json is written also when the verdict is fail.

Darkhorse is private and this receipt is public: the output of a failed Darkhorse step can quote
its source, so the receipt says that the step failed and leaves the output out.

Exit codes: 0 all five passed with zero outbound calls; 1 an outbound call was counted; 2 no call
was counted, but the receipts do not prove that there was none.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA = "coreglass/airgap-stack-receipt/v1"
JOB = "airgap_audit_coreglass"
STACK_SCHEMA = "selfforge-stack-airgap-receipt/1"
AUDIT_SCHEMA = "coreglass/airgap-audit-receipt/v1"
COMPONENTS = ("selfforge", "remnic", "darkhorse", "coreglass", "neuralsplice")
PRIVATE = frozenset({"darkhorse"})
DEFAULT_OUT = Path("out/airgap-stack-receipt.json")


def _load(path, schema):
    """The receipt at `path` and None, or None and why it cannot be used."""
    try:
        receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "the receipt is missing"
    except (OSError, ValueError) as error:
        return None, f"the receipt cannot be read: {error}"
    if not isinstance(receipt, dict) or receipt.get("schema") != schema:
        return None, f"the receipt is not a {schema}"
    return receipt, None


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _count(value):
    """A number of calls, or None when `value` is not one. True and 0.0 are not counts."""
    return value if type(value) is int and value >= 0 else None


def _judge(calls, passed, detail="", entries=()):
    """Why a receipt with this count and verdict fails, or None."""
    if entries and not calls:
        return f"{len(entries)} outbound call(s)"
    if calls is None:
        return "the receipt has no count of outbound calls"
    if calls:
        return f"{calls} outbound call(s)"
    if not passed:
        return "the smoke did not pass" + (f": {detail}" if detail else "")
    return None


def _component(name, row):
    if not isinstance(row, dict) or row.get("verdict") == "NOT RUN":
        return {"verdict": "fail", "external_calls": None, "external_call_list": [], "commit": None,
                "modified": None, "evidence": {}, "problems": ["the egress receipt is missing: it did not run"]}
    calls = _count(row.get("outbound_cloud_calls"))
    detail = str(row.get("detail") or "")
    if detail and name in PRIVATE:
        detail = "output withheld, the project is private"
    entries = _list(row.get("calls"))
    problem = _judge(calls, row.get("verdict") == "PASS", detail, entries)
    return {"verdict": "fail" if problem else "pass", "external_calls": calls,
            "external_call_list": entries, "commit": row.get("commit"),
            "modified": row.get("modified"), "evidence": _dict(row.get("evidence")),
            "problems": [problem] if problem else []}


def _add_audit(component, path):
    """Count Coreglass's own audit with its row. No count in either one leaves no count."""
    audit, problem = _load(path, AUDIT_SCHEMA)
    calls = None
    if audit is not None:
        calls = _count(audit.get("external_calls"))
        entries = _list(audit.get("external_call_list"))
        problem = _judge(calls, audit.get("verdict") == "pass", "; ".join(map(str, _list(audit.get("failures")))), entries)
        component["external_call_list"] += entries
    component["egress_audit"] = {"verdict": "fail" if problem else "pass", "external_calls": calls}
    before = component["external_calls"]
    # A counted call stays visible even when the other half has no count.
    component["external_calls"] = (before or calls or None) if None in (before, calls) else before + calls
    if problem:
        component["verdict"] = "fail"
        component["problems"].append(f"its own egress audit: {problem}")


def build(stack_path, audit_path):
    """Judge the two receipts and return the stack-wide one."""
    stack, problem = _load(stack_path, STACK_SCHEMA)
    failures = [f"stack: {problem}"] if problem else []
    stack = stack or {}
    rows = _dict(stack.get("components"))
    components = {name: _component(name, rows.get(name)) for name in COMPONENTS}
    _add_audit(components["coreglass"], audit_path)

    isolation = _dict(stack.get("isolation"))
    # Calls outside a project's row, such as one made while the services stop.
    other = [{"step": step.get("step"), "verdict": step.get("verdict"), "external_call_list": _list(step.get("outbound"))}
             for step in _list(stack.get("other_steps")) if isinstance(step, dict)]
    total = _count(stack.get("outbound_cloud_calls"))
    if stack:
        if not isolation.get("network_namespace") or isolation.get("interfaces") != ["lo"]:
            failures.append("stack: the run does not show one network namespace with loopback only")
        if isolation.get("counter_self_check") != "passed":
            failures.append("stack: the counter did not catch its planted attempts")
        if problem := _judge(total, stack.get("verdict") == "PASS", str(stack.get("error") or "")):
            failures.append(f"stack: {problem}")
    for name, component in components.items():
        failures += [f"{name}: {problem}" for problem in component["problems"]]

    audit_calls = components["coreglass"]["egress_audit"]["external_calls"]
    counts = [total, audit_calls, *(component["external_calls"] for component in components.values())]
    return {
        "schema": SCHEMA,
        "job": JOB,
        "verdict": "fail" if failures else "pass",
        # null, never 0, when a part of the stack was not counted
        "external_calls": None if None in counts else total + audit_calls,
        "egress_detected": (any(counts) or any(step["external_call_list"] for step in other)
                            or any(component["external_call_list"] for component in components.values())),
        "not_run": [name for name in COMPONENTS
                    if _dict(rows.get(name)).get("verdict", "NOT RUN") == "NOT RUN"],
        "isolation": isolation,
        "components": components,
        "other_steps": other,
        "failures": failures,
    }


def exit_code(receipt):
    if receipt["egress_detected"]:
        return 1
    return 0 if receipt["verdict"] == "pass" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("stack", metavar="STACK.json", help="receipt of SelfForge's airgap_stack_smoke.py")
    parser.add_argument("--coreglass-audit", required=True, metavar="AUDIT.json",
                        help="receipt of tools.ci.airgap_audit")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, metavar="OUT.json",
                        help="where to write the stack-wide receipt (default: %(default)s)")
    args = parser.parse_args(argv)
    args.out.unlink(missing_ok=True)  # an interrupted run must not leave an earlier pass behind

    receipt = build(args.stack, args.coreglass_audit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    for name, component in receipt["components"].items():
        calls = component["external_calls"]
        print(f"{name}: {component['verdict']} external_calls={'uncounted' if calls is None else calls}")
    total = receipt["external_calls"]
    print(f"{JOB}: stack external_calls={'uncounted' if total is None else total} "
          f"verdict={receipt['verdict']} receipt={args.out}")
    for failure in receipt["failures"]:
        # One line each: a line break would end the annotation, and could start a workflow command.
        print(f"::error::{' '.join(failure.split())}")
    return exit_code(receipt)


if __name__ == "__main__":
    sys.exit(main())
