"""Prefix-cache delta-exactness and snapshot-staleness probe.

Clean-room transfer (2026-12-22 audit, justrach/nanoattention#36): that PR's
d1 prefix cache earns its decode win only while a snapshot-plus-delta decode
is *exactly* the uncached forward — the contract is checked per generation
and per engine identity, and a snapshot becomes invalid the moment the
prefix mutates.  The Metal kernels do not transfer; the exactness contract
does, so this probe audits a ``coreglass/prefix-cache-telemetry/v1`` receipt
exported by any engine's prefix-cache path (attention state-cache,
recurrent-state cache, or logit-prefix cache).

Checks:

1. ``prefix-delta-drift`` — an exactness row whose measured
   ``max_abs_diff`` (cached snapshot+delta vs uncached recompute) exceeds
   ``tolerance`` means the "exact" claim is broken; the decode is silently
   approximating.
2. ``stale-generation`` — a snapshot reused under a different cache
   generation than the one it was taken at.  Generations advance on cache
   invalidation, so reuse across a generation boundary serves stale state.
3. ``cross-engine-reuse`` — a snapshot taken under one ``engine_id``
   (weights, quantization and graph identity) replayed under another.
4. ``post-mutation-reuse`` — a snapshot reused by a call after the call the
   engine marked it mutated at (``mutated_after_call``).
5. ``hit-exceeds-snapshot`` / ``hit-out-of-context`` — a reuse reporting
   more hit tokens than the snapshot holds, or more than ``context_tokens``
   when the receipt declares a context bound.

Both sections are optional; the receipt must carry at least one.  Output
schema ``coreglass/prefix-cache-probe/v1``; exit 1 on findings, like
``kv-cert-probe``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "coreglass/prefix-cache-probe/v1"
TELEMETRY_SCHEMA = "coreglass/prefix-cache-telemetry/v1"

DEFAULT_TOLERANCE = 1e-3

RULE_DELTA_DRIFT = "prefix-delta-drift"
RULE_STALE_GENERATION = "stale-generation"
RULE_CROSS_ENGINE = "cross-engine-reuse"
RULE_POST_MUTATION = "post-mutation-reuse"
RULE_HIT_EXCEEDS_SNAPSHOT = "hit-exceeds-snapshot"
RULE_HIT_OUT_OF_CONTEXT = "hit-out-of-context"


class ProbeError(ValueError):
    """Malformed prefix-cache telemetry."""


def _int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            isinstance(value, float) and not value.is_integer()):
        raise ProbeError(f"{name} must be a whole number, got {value!r}")
    n = int(value)
    if n < minimum:
        raise ProbeError(f"{name} must be >= {minimum}, got {n}")
    return n


def _float(value: Any, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProbeError(f"{name} must be a number, got {value!r}")
    x = float(value)
    if not math.isfinite(x):
        raise ProbeError(f"{name} must be finite, got {value!r}")
    if x < minimum:
        raise ProbeError(f"{name} must be >= {minimum}, got {x}")
    return x


def _str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProbeError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _exactness_row(index: int, raw: Any, tolerance: float,
                   findings: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ProbeError(f"exactness[{index}] must be an object")
    check = _str(raw.get("check"), f"exactness[{index}].check")
    scope = raw.get("scope", "model")
    if not isinstance(scope, (str, int)) or isinstance(scope, bool) or scope == "":
        raise ProbeError(f"exactness[{index}].scope must be a string or integer, got {scope!r}")
    diff = _float(raw.get("max_abs_diff"), f"exactness[{index}].max_abs_diff")
    exact = diff <= tolerance
    if not exact:
        findings.append({
            "rule": RULE_DELTA_DRIFT, "check": check, "scope": scope,
            "detail": f"cached delta vs uncached max_abs_diff {diff:g} exceeds "
                      f"tolerance {tolerance:g}: the prefix-cache path is "
                      "approximating, not exact"})
    return {"check": check, "scope": scope, "max_abs_diff": diff, "exact": exact}


def _snapshot_row(index: int, raw: Any, context_tokens: int | None,
                  findings: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ProbeError(f"snapshots[{index}] must be an object")
    snap_id = _str(raw.get("id"), f"snapshots[{index}].id")
    where = f"snapshot {snap_id!r}"
    generation = _int(raw.get("generation"), f"{where}.generation")
    engine_id = _str(raw.get("engine_id"), f"{where}.engine_id")
    tokens = _int(raw.get("tokens"), f"{where}.tokens", minimum=1)
    mutated_after = None
    if raw.get("mutated_after_call") is not None:
        mutated_after = _int(raw["mutated_after_call"], f"{where}.mutated_after_call")

    reuses_raw = raw.get("reused_by", [])
    if not isinstance(reuses_raw, list):
        raise ProbeError(f"{where}.reused_by must be a list")
    reuses: list[dict[str, Any]] = []
    total_hits = 0
    for rindex, reuse in enumerate(reuses_raw):
        rname = f"{where}.reused_by[{rindex}]"
        if not isinstance(reuse, dict):
            raise ProbeError(f"{rname} must be an object")
        call = _int(reuse.get("call"), f"{rname}.call")
        rgen = _int(reuse.get("generation"), f"{rname}.generation")
        rengine = _str(reuse.get("engine_id"), f"{rname}.engine_id")
        hit = _int(reuse.get("hit_tokens"), f"{rname}.hit_tokens")
        rules: list[str] = []
        if rgen != generation:
            rules.append(RULE_STALE_GENERATION)
            findings.append({
                "rule": RULE_STALE_GENERATION, "snapshot": snap_id, "call": call,
                "detail": f"call {call} reused snapshot taken at generation "
                          f"{generation} under generation {rgen}: the prefix "
                          "mutated between snapshot and reuse"})
        if rengine != engine_id:
            rules.append(RULE_CROSS_ENGINE)
            findings.append({
                "rule": RULE_CROSS_ENGINE, "snapshot": snap_id, "call": call,
                "detail": f"call {call} replayed a snapshot from engine "
                          f"{engine_id!r} under engine {rengine!r}: cached "
                          "state from different weights is wrong state"})
        if mutated_after is not None and call > mutated_after:
            rules.append(RULE_POST_MUTATION)
            findings.append({
                "rule": RULE_POST_MUTATION, "snapshot": snap_id, "call": call,
                "detail": f"call {call} reused a snapshot invalidated by "
                          f"mutation at call {mutated_after}"})
        if hit > tokens:
            rules.append(RULE_HIT_EXCEEDS_SNAPSHOT)
            findings.append({
                "rule": RULE_HIT_EXCEEDS_SNAPSHOT, "snapshot": snap_id, "call": call,
                "detail": f"call {call} reports {hit} hit tokens against a "
                          f"{tokens}-token snapshot"})
        if context_tokens is not None and hit > context_tokens:
            rules.append(RULE_HIT_OUT_OF_CONTEXT)
            findings.append({
                "rule": RULE_HIT_OUT_OF_CONTEXT, "snapshot": snap_id, "call": call,
                "detail": f"call {call} reports {hit} hit tokens beyond the "
                          f"{context_tokens}-token context bound"})
        total_hits += hit
        reuses.append({"call": call, "generation": rgen, "engine_id": rengine,
                       "hit_tokens": hit, "clean": not rules, "rules": rules})
    return {"id": snap_id, "generation": generation, "engine_id": engine_id,
            "tokens": tokens, "mutated_after_call": mutated_after,
            "reused_by": reuses, "total_hit_tokens": total_hits,
            "clean": all(r["clean"] for r in reuses)}


def probe(telemetry: dict[str, Any]) -> dict[str, Any]:
    """``coreglass/prefix-cache-probe/v1`` for one prefix-cache telemetry receipt."""
    if not isinstance(telemetry, dict):
        raise ProbeError("telemetry must be a JSON object")
    schema = telemetry.get("schema")
    if schema is not None and schema != TELEMETRY_SCHEMA:
        raise ProbeError(f"unsupported telemetry schema {schema!r}; expected {TELEMETRY_SCHEMA!r}")
    if "exactness" not in telemetry and "snapshots" not in telemetry:
        raise ProbeError("telemetry must carry an 'exactness' or 'snapshots' section")
    tolerance = _float(telemetry.get("tolerance", DEFAULT_TOLERANCE), "tolerance")
    context_tokens = None
    if telemetry.get("context_tokens") is not None:
        context_tokens = _int(telemetry["context_tokens"], "context_tokens", minimum=1)

    findings: list[dict[str, Any]] = []
    exactness = None
    if "exactness" in telemetry:
        raw_rows = telemetry["exactness"]
        if not isinstance(raw_rows, list):
            raise ProbeError("'exactness' must be a list")
        exactness = [_exactness_row(i, r, tolerance, findings)
                     for i, r in enumerate(raw_rows)]

    snapshots = None
    if "snapshots" in telemetry:
        raw_snaps = telemetry["snapshots"]
        if not isinstance(raw_snaps, list):
            raise ProbeError("'snapshots' must be a list")
        seen: set[str] = set()
        snapshots = []
        for i, r in enumerate(raw_snaps):
            row = _snapshot_row(i, r, context_tokens, findings)
            if row["id"] in seen:
                raise ProbeError(f"duplicate snapshot id {row['id']!r}")
            seen.add(row["id"])
            snapshots.append(row)

    return {
        "schema": SCHEMA,
        "tolerance": tolerance,
        "context_tokens": context_tokens,
        "exactness": exactness,
        "snapshots": snapshots,
        "findings": findings,
        "ok": not findings,
    }


def inspect(path: str | Path) -> dict[str, Any]:
    """Read a telemetry JSON file and run :func:`probe` on it."""
    path = Path(path)
    try:
        telemetry = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ProbeError(f"{path}: invalid JSON ({exc})") from exc
    report = probe(telemetry)
    report["file"] = str(path)
    return report


def describe(report: dict[str, Any]) -> str:
    """One line per exactness check and snapshot for the terminal."""
    lines: list[str] = []
    for row in report.get("exactness") or []:
        verdict = "exact" if row["exact"] else "DRIFT"
        lines.append(f"exactness {row['check']} ({row['scope']}): "
                     f"max_abs_diff {row['max_abs_diff']:g} vs tol "
                     f"{report['tolerance']:g} -> {verdict}")
    for snap in report.get("snapshots") or []:
        dirty = [r for r in snap["reused_by"] if not r["clean"]]
        verdict = "clean" if snap["clean"] else f"{len(dirty)} bad reuse(s)"
        mut = (f", invalid after call {snap['mutated_after_call']}"
               if snap["mutated_after_call"] is not None else "")
        lines.append(f"snapshot {snap['id']!r}: gen {snap['generation']} "
                     f"engine {snap['engine_id']!r}, {snap['tokens']} tokens, "
                     f"{len(snap['reused_by'])} reuse(s) / "
                     f"{snap['total_hit_tokens']} hit tokens{mut} -> {verdict}")
    for f in report["findings"]:
        lines.append(f"  {f['rule']}: {f['detail']}")
    if not lines:
        lines.append("prefix-cache-probe: clean")
    return "\n".join(lines)
