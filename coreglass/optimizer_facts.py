"""FTLC-style optimizer refusal receipts from kernel compiler passes.

Producers report decisions, Coreglass does not infer them from lowered code.
A producer's (kernel, pass, site) identifies an opportunity across runs;
reason and detail say why it was refused, and are not part of that identity.
"""

import json
from pathlib import Path

SCHEMA = "coreglass/optimizer-facts/v1"
PROVENANCE = ("measured", "replay", "modeled", "demo")
IDENTITY = ("kernel", "pass", "site")
_FIELDS = (*IDENTITY, "reason", "detail")
_MISSING = object()


def _text(obj, key, where):
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}.{key}: expected nonempty text")
    return value


def _identity(row):
    return tuple(row[key] for key in IDENTITY)


def _snapshot(doc, where):
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"{where}: expected a {SCHEMA} object")
    producer = _text(doc, "producer", where)
    prov = doc.get("prov")
    if prov not in PROVENANCE:
        raise ValueError(f"{where}.prov: expected one of {', '.join(PROVENANCE)}")
    rows = doc.get("refusals")
    if not isinstance(rows, list):
        raise ValueError(f"{where}.refusals: expected a list (empty if no refusals were recorded)")
    indexed = {}
    for i, row in enumerate(rows):
        at = f"{where}.refusals[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{at}: expected a refusal object")
        refusal = {key: _text(row, key, at) for key in _FIELDS}
        identity = _identity(refusal)
        if identity in indexed:
            raise ValueError(f"{at}: duplicate kernel/pass/site {identity!r}")
        indexed[identity] = refusal
    return {"schema": SCHEMA, "producer": producer, "prov": prov,
            "refusals": [indexed[key] for key in sorted(indexed)]}


def _changes(before, after):
    left = {_identity(row): row for row in before}
    right = {_identity(row): row for row in after}
    changes = []
    for key in sorted(left.keys() | right.keys()):
        old, new = left.get(key), right.get(key)
        if old == new:
            continue
        kind = "added" if old is None else "removed" if new is None else "changed"
        changes.append({"kind": kind, "before": old, "after": new})
    return changes


def analyze(doc, *, baseline=_MISSING):
    """Canonicalize a snapshot, optionally comparing it to a second snapshot.

    Reports embed the baseline so the diff can be reproduced from the receipt.
    A removed refusal only says it was not reported in the new capture.
    """
    report = {**_snapshot(doc, "facts"), "ok": True}
    if baseline is _MISSING:
        baseline = doc.get("baseline", _MISSING)
    if baseline is not _MISSING:
        previous = _snapshot(baseline, "baseline")
        if previous["producer"] != report["producer"]:
            raise ValueError("baseline.producer: compare captures from the same producer (site IDs are producer-scoped)")
        report["baseline"] = previous
        report["changes"] = _changes(previous["refusals"], report["refusals"])
    return report


def inspect(facts, baseline=None):
    doc = json.loads(Path(facts).read_text(encoding="utf-8"))
    if baseline is None:
        return analyze(doc)
    return analyze(doc, baseline=json.loads(Path(baseline).read_text(encoding="utf-8")))


def describe(report):
    def label(row):
        return f"{row['kernel']} / {row['pass']} / {row['site']}"

    def why(row):
        return f"{row['reason']}: {row['detail']}"

    rows = report["refusals"]
    lines = [f"{report['producer']} optimizer facts ({report['prov']}): {len(rows)} refusal(s) recorded"]
    lines.extend(f"  {label(row)} — {why(row)}" for row in rows)
    if "changes" in report:
        changes = report["changes"]
        lines.append(f"vs baseline ({report['baseline']['prov']}): {len(changes)} changed site(s)")
        for change in changes:
            old, new = change["before"], change["after"]
            if old is None:
                lines.append(f"  added {label(new)} — {why(new)}")
            elif new is None:
                lines.append(f"  no longer reported {label(old)} — was {why(old)}")
            else:
                lines.append(f"  changed {label(new)} — {why(old)} → {why(new)}")
    return "\n".join(lines)
