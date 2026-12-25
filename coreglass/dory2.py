"""Dory 2.0 checks: 128K single-vs-chunked GDP drift and prefix-cache salt isolation.

Dory 2.0 context (WB #361 pre-work; Joshua #17609): at 128K context the
generative-drift-parity (GDP) metric must not depend on how the recomputation
was scheduled — one full-sequence recompute and a chunked recompute over the
same snapshot must yield the same per-token drift picture, or the "drift" a
receipt reports is an artifact of chunking, not of the snapshot.  The
prefix-cache salt isolation check extends the probe family
(``coreglass/prefix_cache_probe``) with the depth axis: a cache entry salted
for prefix depth d must be unforgeable at any other depth d', both by
construction (keyed derivation) and by audit (a receipt replaying an entry
across depths is a finding).

Schema ``coreglass/dory2-gdp-drift/v1`` for the drift check and
``coreglass/dory2-prefix-salt/v1`` for the salt audit; exit 1 on findings,
like ``prefix_cache_probe``.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import sys
from pathlib import Path
from typing import Any

GDP_SCHEMA = "coreglass/dory2-gdp-drift/v1"
SALT_SCHEMA = "coreglass/dory2-prefix-salt/v1"

RULE_CHUNKED_MISMATCH = "gdp-chunked-mismatch"
RULE_TOKEN_MISMATCH = "gdp-token-drift-mismatch"
RULE_PARTIAL_COVERAGE = "gdp-partial-coverage"
RULE_CONTEXT_UNDER_RUN = "gdp-context-under-run"
RULE_CROSS_DEPTH_REUSE = "prefix-cross-depth-reuse"
RULE_SALT_COLLISION = "prefix-salt-collision"
RULE_DEPTH_UNSALTED = "prefix-depth-unsalted"
RULE_RECEIPT_EMPTY = "prefix-salt-receipt-empty"
RULE_BASE_SALT_MISSING = "prefix-base-salt-missing"
RULE_UNDECLARED_SALT = "prefix-salt-undeclared"

DEFAULT_GDP_TOLERANCE = 1e-3
DEFAULT_CONTEXT_TOKENS = 128 * 1024


class DoryError(ValueError):
    """Malformed Dory 2.0 receipt."""


def _float(value: Any, name: str, *, minimum: float = 0.0) -> float:
    """A finite number a float can hold. A JSON whole number one past the
    float range reads fine but `math.isfinite` skips ints, so it passed here
    and OverflowErrored later at the first float conversion — the CLI then
    reported an unreadable receipt instead of a malformed row."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            isinstance(value, float) and not math.isfinite(value)):
        raise DoryError(f"row {name} must be a finite number, got {value!r}")
    try:
        value = float(value)
    except OverflowError:
        raise DoryError(f"row {name} must be a finite number, got {value!r}") from None
    if value < minimum:
        raise DoryError(f"row {name} must be >= {minimum}, got {value!r}")
    return value


def _int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            isinstance(value, float) and not value.is_integer()):
        raise DoryError(f"row {name} must be an integer, got {value!r}")
    value = int(value)
    if value < minimum:
        raise DoryError(f"row {name} must be >= {minimum}, got {value!r}")
    return value


def _str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise DoryError(f"row {name} must be a non-empty string")
    return value


# --- GDP drift: single full-sequence recompute vs chunked recompute --------


def gdp_drift_single(diffs: list[float]) -> dict[str, Any]:
    """Full-sequence drift picture: one recompute, per-token max-abs diffs."""
    if not diffs:
        raise DoryError("gdp_drift_single needs at least one diff")
    checked = [_float(d, "diff") for d in diffs]
    return {
        "tokens": len(checked),
        "max_abs_diff": max(checked),
        "mean_abs_diff": sum(checked) / len(checked),
        "diffs": checked,
        "schedule": "single",
    }


def gdp_drift_chunked(diffs: list[float], chunk: int) -> dict[str, Any]:
    """Chunked drift picture: same per-token diffs, recomputed chunk by chunk."""
    chunk = _int(chunk, "chunk")
    if not diffs:
        raise DoryError("gdp_drift_chunked needs at least one diff")
    if len(diffs) % chunk != 0:
        raise DoryError(f"chunked schedule needs len(diffs) divisible by chunk "
                        f"({len(diffs)} % {chunk} != 0)")
    checked = [_float(d, "diff") for d in diffs]
    return {
        "tokens": len(checked),
        "max_abs_diff": max(checked),
        "mean_abs_diff": sum(checked) / len(checked),
        "diffs": checked,
        "schedule": "chunked",
        "chunks": len(diffs) // chunk,
    }


def _field(obj: dict[str, Any], key: str, where: str) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        raise DoryError(f"{where} missing required key {key!r}")
    return obj[key]


def check_gdp_drift(single: dict[str, Any], chunked: dict[str, Any],
                    tolerance: float = DEFAULT_GDP_TOLERANCE,
                    required_tokens: int | None = DEFAULT_CONTEXT_TOKENS) -> dict[str, Any]:
    """The 128K single-vs-chunked GDP drift check.

    Both schedules must cover the same token span and agree on max and mean
    drift within ``tolerance``; a receipt covering fewer than
    ``required_tokens`` (default the 128K context this check exists for) is
    itself a finding - a 3-token receipt cannot certify a 128K snapshot.
    Pass ``required_tokens=None`` to audit small-scale fixtures explicitly.
    """
    # Every comparison is abs(diff) > tolerance: a NaN or infinite tolerance
    # makes each one False, so the check would pass a drifting receipt.
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) \
            or not math.isfinite(tolerance) or tolerance < 0:
        raise DoryError(f"tolerance must be a finite number >= 0, got {tolerance!r}")
    report: dict[str, Any] = {"schema": GDP_SCHEMA, "findings": []}
    for picture, name in ((single, "single"), (chunked, "chunked")):
        if not isinstance(picture, dict) or picture.get("schedule") != name:
            raise DoryError(f"check_gdp_drift: {name} picture must carry "
                            f"schedule={name!r}")
    single, chunked = dict(single), dict(chunked)
    single["schedule"] = "single"
    chunked["schedule"] = "chunked"
    # the agreement comparison is abs(a - b) > tolerance: a NaN or infinite
    # tolerance makes it always False and every disagreement audits clean,
    # so the bound is validated like every receipt field, not trusted.
    tolerance = _float(tolerance, "tolerance")
    if required_tokens is not None:
        # an int check, not int(): "129000.5" and False must not quietly
        # pass, and only None disables the coverage requirement.
        required_tokens = _int(required_tokens, "required_tokens")
    for picture, name in ((single, "single"), (chunked, "chunked")):
        for key in ("tokens", "max_abs_diff", "mean_abs_diff"):
            _field(picture, key, f"gdp {name} picture")
        picture["tokens"] = _int(picture["tokens"], f"{name} tokens",
                                 minimum=0)
    if single["tokens"] != chunked["tokens"]:
        report["findings"].append({
            "rule": RULE_PARTIAL_COVERAGE,
            "detail": f"single covers {single['tokens']} tokens, chunked covers "
                      f"{chunked['tokens']} - the chunked recompute cannot "
                      f"certify the same snapshot",
        })
    for metric in ("max_abs_diff", "mean_abs_diff"):
        a = _float(single[metric], metric)
        b = _float(chunked[metric], metric)
        if abs(a - b) > tolerance:
            report["findings"].append({
                "rule": RULE_CHUNKED_MISMATCH,
                "detail": f"{metric} disagrees between schedules: "
                          f"single={a:.6g} chunked={b:.6g} "
                          f"(tolerance {tolerance:.3g}) - the reported drift "
                          f"is a chunking artifact",
                "single": a,
                "chunked": b,
            })
    # Scalar max/mean alone cannot see a reordering: a swapped-drift vector
    # has the same multiset, so the same max and mean.  When both schedules
    # carry their per-token diffs, compare elementwise.
    single_diffs, chunked_diffs = single.get("diffs"), chunked.get("diffs")
    if single_diffs is not None and chunked_diffs is not None and \
            single["tokens"] == chunked["tokens"]:
        # The vectors are consumed raw by zip/abs - validate them first so a
        # malformed entry is a DoryError, never a TypeError traceback.  A
        # diffs vector shorter than the declared token span would also let
        # zip silently under-cover the comparison.
        for name, diffs, declared in (("single", single_diffs, single["tokens"]),
                                      ("chunked", chunked_diffs, chunked["tokens"])):
            if not isinstance(diffs, list):
                raise DoryError(f"gdp {name} picture 'diffs' must be a list")
            for index, value in enumerate(diffs):
                _float(value, f"{name} diffs[{index}]")
            if len(diffs) != declared:
                raise DoryError(f"gdp {name} picture 'diffs' covers "
                                f"{len(diffs)} tokens but declares {declared}")
        for index, (a, b) in enumerate(zip(single_diffs, chunked_diffs)):
            if abs(a - b) > tolerance:
                report["findings"].append({
                    "rule": RULE_TOKEN_MISMATCH,
                    "detail": f"per-token drift diverges at token {index}: "
                              f"single={a:.6g} chunked={b:.6g} "
                              f"(tolerance {tolerance:.3g}) - the schedules "
                              f"disagree on which tokens drifted, even "
                              f"though max and mean agree",
                    "token": index,
                    "single": a,
                    "chunked": b,
                })
                break
    if required_tokens is not None and \
            max(int(single["tokens"]), int(chunked["tokens"])) < required_tokens:
        report["findings"].append({
            "rule": RULE_CONTEXT_UNDER_RUN,
            "detail": f"the receipt covers "
                      f"{max(int(single['tokens']), int(chunked['tokens']))} "
                      f"tokens, below the required context of "
                      f"{required_tokens} - the drift check did not run at "
                      f"the context length it certifies",
            "tokens": max(int(single["tokens"]), int(chunked["tokens"])),
            "required_tokens": required_tokens,
        })
    report["tolerance"] = tolerance
    report["tokens"] = max(int(single["tokens"]), int(chunked["tokens"]))
    return report


# --- Prefix-cache salt isolation across depths ------------------------------


def salt_for_depth(base_salt: str, depth: int) -> str:
    """Keyed per-depth salt: HMAC-SHA256(base, depth), hex.

    The base salt alone must never key a depth - the derivation is what makes
    cross-depth replay unforgeable.
    """
    base_salt = _str(base_salt, "base_salt")
    depth = _int(depth, "depth")
    return hmac.new(base_salt.encode("utf-8"), str(depth).encode("ascii"),
                    hashlib.sha256).hexdigest()


def validate_prefix_salts(receipt: dict[str, Any]) -> dict[str, Any]:
    """Audit a ``coreglass/dory2-prefix-salt/v1`` receipt.

    The receipt carries ``depths`` (declared prefix depths), ``salts`` (the
    derived per-depth salts) and ``replays`` (observed reuse events, each with
    the depth the entry was taken at and the depth it was served at).
    Findings:
      * ``prefix-salt-collision`` - two declared depths derived the same salt.
      * ``prefix-depth-unsalted`` - a declared depth has no derived salt.
      * ``prefix-base-salt-missing`` - depths and salts are present but
        ``base_salt`` is not, so the keyed derivation cannot be checked and
        the salts are unverified.
      * ``prefix-salt-undeclared`` - the ``salts`` map carries a depth the
        receipt never declares, so nothing audits it: a forged entry hides
        beside the declared ones, or a salts-only receipt passes with no
        findings at all.
      * ``prefix-cross-depth-reuse`` - a replay served an entry at a depth
        other than the one it was taken at (salt isolation broken in practice).
    """
    report: dict[str, Any] = {"schema": SALT_SCHEMA, "findings": []}
    depths = [_int(d, "depth") for d in receipt.get("depths", [])]
    salts = receipt.get("salts", {})
    if not isinstance(salts, dict):
        raise DoryError("salts must map depth -> salt string")
    if not depths and not salts and not receipt.get("replays"):
        report["findings"].append({
            "rule": RULE_RECEIPT_EMPTY,
            "detail": "the salt receipt carries no depths, no salts and no "
                      "replays - there is nothing audited, so the check "
                      "fails closed rather than passing an empty receipt",
        })
        return report
    seen: dict[str, int] = {}
    base_salt = receipt.get("base_salt")
    if depths and salts and base_salt is None:
        report["findings"].append({
            "rule": RULE_BASE_SALT_MISSING,
            "detail": "the receipt carries depths and salts but no base_salt "
                      "- the keyed derivation cannot be checked, so these "
                      "salts are unverified: a forged salt map would pass "
                      "this audit silently",
        })
    for depth in depths:
        derived = salt_for_depth(base_salt, depth) if base_salt is not None else None
        salt = salts.get(str(depth))
        if salt is None:
            report["findings"].append({
                "rule": RULE_DEPTH_UNSALTED,
                "detail": f"depth {depth} is declared but has no derived salt",
            })
            continue
        _str(salt, f"salts[{depth}]")
        if salt in seen:
            report["findings"].append({
                "rule": RULE_SALT_COLLISION,
                "detail": f"depths {seen[salt]} and {depth} derived the same "
                          f"prefix salt - isolation broken by construction",
                "depths": [seen[salt], depth],
            })
        seen[salt] = depth
        if derived is not None and salt != derived:
            report["findings"].append({
                "rule": RULE_DEPTH_UNSALTED,
                "detail": f"depth {depth}'s salt does not match the keyed "
                          f"derivation from base_salt - the entry could be "
                          f"re-forged at another depth",
            })
    declared = {str(depth) for depth in depths}
    for key in salts:
        if key not in declared:
            report["findings"].append({
                "rule": RULE_UNDECLARED_SALT,
                "detail": f"the salts map carries depth {key!r}, which the "
                          f"receipt never declares - nothing audits that "
                          f"entry, so the map smuggles an unverified salt",
            })
    for replay in receipt.get("replays", []):
        if not isinstance(replay, dict):
            raise DoryError("each replay must be an object")
        taken = _int(replay.get("taken_at_depth"), "taken_at_depth")
        served = _int(replay.get("served_at_depth"), "served_at_depth")
        if taken != served:
            report["findings"].append({
                "rule": RULE_CROSS_DEPTH_REUSE,
                "detail": f"entry taken at depth {taken} was served at depth "
                          f"{served} - the salt did not stop cross-depth "
                          f"prefix replay",
                "taken_at_depth": taken,
                "served_at_depth": served,
            })
    return report


# --- CLI ---------------------------------------------------------------------


def describe(report: dict[str, Any]) -> str:
    findings = report.get("findings", [])
    if not findings:
        return f"{report.get('schema', 'dory2')}: clean"
    lines = [f"{report.get('schema', 'dory2')}: {len(findings)} finding(s)"]
    for finding in findings:
        lines.append(f"  [{finding['rule']}] {finding['detail']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dory 2.0 GDP drift and prefix-salt isolation checks")
    parser.add_argument("receipt", help="JSON receipt (GDP or salt)")
    parser.add_argument("--kind", choices=("gdp", "salt"), required=True,
                        help="which check the receipt carries")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_GDP_TOLERANCE,
                        help="GDP agreement tolerance (default 1e-3)")
    args = parser.parse_args(argv)
    try:
        receipt = json.loads(Path(args.receipt).read_text())
        if not isinstance(receipt, dict):
            raise DoryError("receipt must be a JSON object")
        if args.kind == "gdp":
            for key in ("single", "chunked"):
                _field(receipt, key, f"{args.kind} receipt")
            report = check_gdp_drift(receipt["single"], receipt["chunked"],
                                     tolerance=args.tolerance)
        else:
            report = validate_prefix_salts(receipt)
    except (OSError, ValueError) as error:  # DoryError, unreadable or non-JSON input
        print(json.dumps({"schema": GDP_SCHEMA if args.kind == "gdp" else SALT_SCHEMA,
                          "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    print(describe(report), file=sys.stderr)
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
