"""Build and check the Coreglass numerics and rounding spec bundle, ``specs/bundles/numerics.json``.

The bundle is a self-contained, dated copy of ``specs/numerics.json``: every numerics (``NUM-*``) and
rounding (``RND-*``) invariant verbatim, the SHA-256 of the spec file, the UTC day it was last
refreshed and the number of days that it stays current. It is stale when the spec has changed since,
and also when nobody has refreshed it for longer than ``REFRESH_DAYS``. A refresh is more than a new
date: ``--write`` stops when the invariants do not hold against themselves or the constants of the code.

    python3 -m tools.ci.numeric_spec_bundle --check   # present, current and inside its window (default)
    python3 -m tools.ci.numeric_spec_bundle --write   # check the spec again and date the bundle today

Exit 0: the bundle is current. Exit 1: it is missing, corrupt, stale or edited by hand; each finding
names it. Exit 2: ``specs/numerics.json`` itself is missing or does not hold. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

from coreglass import spec_check

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "specs" / "numerics.json"
BUNDLE = ROOT / "specs" / "bundles" / "numerics.json"
SCHEMA = "coreglass/numerics-bundle/v1"
PACK = "numerics"
REFRESH_DAYS = 90
WARN_DAYS = 14
REFRESH = "python3 -m tools.ci.numeric_spec_bundle --write"
WHAT = "the numerics and rounding spec bundle"


class SourceError(Exception):
    """The spec file cannot be read, is not the numerics pack, or does not hold."""


def _rel(path):
    """How the path reads in the repository, or as given when it is outside."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def utc_today():
    return datetime.datetime.now(datetime.timezone.utc).date()


def build(source, refreshed):
    """The bundle of the spec file `source`, dated `refreshed`. Raises SourceError when the spec does not hold."""
    source = Path(source)
    where = _rel(source)
    try:
        raw = source.read_bytes()
        doc = json.loads(raw)
        violations = spec_check.load_pack(source.parent)[1]
    except (OSError, ValueError) as exc:
        raise SourceError(f"{where}: cannot read the numerics and rounding spec: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("pack") != PACK:
        raise SourceError(f"{where}: expected the {PACK} pack")
    broken = [f"{v['where']}: {v['detail']}" for v in violations if v["where"].split(":")[0] == source.name]
    if broken:
        raise SourceError(f"{where}: the numerics and rounding spec does not hold: {'; '.join(broken)}")
    return {"schema": SCHEMA, "pack": PACK, "title": doc.get("title"), "source": where,
            "source_sha256": hashlib.sha256(raw).hexdigest(), "refreshed": refreshed.isoformat(),
            "refresh_days": REFRESH_DAYS, "invariants": doc["invariants"]}


def text_of(bundle):
    return json.dumps(bundle, indent=2, ensure_ascii=False) + "\n"


def check(bundle, source, today):
    """What is wrong with the bundle on the day `today`, and the days left in its window (None when unknown)."""
    where = _rel(bundle)
    try:
        raw = Path(bundle).read_bytes()
    except FileNotFoundError:
        return [f"{where}: {WHAT} is missing; write it with {REFRESH}"], None
    except OSError as exc:
        return [f"{where}: {WHAT} cannot be read: {exc}"], None
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        return [f"{where}: {WHAT} is corrupt: not JSON: {exc}"], None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"{where}: {WHAT} is corrupt: expected an object with schema {SCHEMA}"], None
    try:
        refreshed = datetime.date.fromisoformat(doc.get("refreshed"))
    except (TypeError, ValueError):
        return [f"{where}: {WHAT} is corrupt: refreshed is {doc.get('refreshed')!r}, not a day such as 2026-12-31"], None

    findings = []
    age = (today - refreshed).days
    if age < 0:
        findings.append(f"{where}: {WHAT} is dated in the future: refreshed {refreshed}, and today is {today} (UTC); "
                        f"refresh it with {REFRESH}")
    elif age > REFRESH_DAYS:  # the window of the code, so that a bundle cannot give itself a longer one
        findings.append(f"{where}: {WHAT} is stale: refreshed {refreshed}, {age} days ago, and its refresh window is "
                        f"{REFRESH_DAYS} days; check the spec and refresh it with {REFRESH}")
    fresh = build(source, refreshed)
    if doc.get("source_sha256") != fresh["source_sha256"]:
        findings.append(f"{where}: {WHAT} is stale: it was made from {_rel(source)} at sha256 "
                        f"{doc.get('source_sha256')}, and the spec is now sha256 {fresh['source_sha256']}; "
                        f"refresh it with {REFRESH}")
    elif raw != text_of(fresh).encode("utf-8"):
        differ = sorted(key for key in set(doc) | set(fresh) if doc.get(key) != fresh.get(key))
        findings.append(f"{where}: {WHAT} was edited by hand ({', '.join(differ) or 'only its format'}); "
                        f"refresh it with {REFRESH}")
    return findings, REFRESH_DAYS - age


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="fail unless the bundle is present and current (default)")
    action.add_argument("--write", action="store_true", help="check the spec and write the bundle, dated today (UTC)")
    parser.add_argument("--source", type=Path, default=SOURCE, help=f"the spec file (default: {_rel(SOURCE)})")
    parser.add_argument("--bundle", type=Path, default=BUNDLE, help=f"the bundle (default: {_rel(BUNDLE)})")
    args = parser.parse_args(argv)
    today = utc_today()
    try:
        if args.write:
            text = text_of(build(args.source, today))
            args.bundle.parent.mkdir(parents=True, exist_ok=True)
            args.bundle.write_text(text, encoding="utf-8")
            print(f"{_rel(args.bundle)}: refreshed {today}, current for {REFRESH_DAYS} days")
            return 0
        findings, left = check(args.bundle, args.source, today)
    except SourceError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 2
    for finding in findings:
        print(f"::error::{finding}", file=sys.stderr)
    if findings:
        return 1
    if left <= WARN_DAYS:
        print(f"::warning::{_rel(args.bundle)}: {left} days left before {WHAT} is stale; refresh it with {REFRESH}")
    print(f"{_rel(args.bundle)}: current, {left} of {REFRESH_DAYS} days left")
    return 0


if __name__ == "__main__":
    sys.exit(main())
