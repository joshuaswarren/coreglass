"""Build and check the ANE safety spec bundle that omarchy-mlx vendors.

The bundle, ``specs/bundles/ane-safety.json``, is a self-contained, digest-pinned copy of the
ANE safety spec (``specs/ane-safety.json``): the schema ``coreglass/ane-safety-bundle/v1``, the
pack name and title, every invariant verbatim, and the SHA-256 of the spec file the bundle was
generated from. Another repository holds the same bounds with it, without a checkout of
Coreglass, and pins that digest. ``--check`` fails a pull request that deletes the bundle,
corrupts it, edits it by hand, or changes the spec without regenerating it.

``--check`` also holds the bundle's own SHA-256 to the Coreglass spec v1 receipt,
``specs/receipts/spec-v1.json``. ``--write`` never touches the receipt, so a pull request that
loosens a bound and regenerates the bundle still fails: revising spec v1 takes a separate edit of
the pinned digest, which the diff shows. Standard library only, nothing installed.

    python3 -m tools.ci.ane_safety_bundle --check   # the committed bundle is the current spec (default)
    python3 -m tools.ci.ane_safety_bundle --write   # regenerate the bundle after a spec change

Exit 0: the bundle is present, fresh and the one the receipt pins. Exit 1: a finding — the bundle
is missing, corrupt, stale, hand-edited or not the pinned one, or the receipt is missing or
corrupt; every finding names the file. Exit 2: the spec file itself cannot be
read or is not the ane-safety pack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "specs" / "ane-safety.json"
DEFAULT_BUNDLE = ROOT / "specs" / "bundles" / "ane-safety.json"
DEFAULT_RECEIPT = ROOT / "specs" / "receipts" / "spec-v1.json"
BUNDLE_KEY = "specs/bundles/ane-safety.json"
BUNDLE_SCHEMA = "coreglass/ane-safety-bundle/v1"
RECEIPT_SCHEMA = "coreglass/spec-receipt/v1"
PACK_SCHEMA = "coreglass/spec-pack/v1"
PACK = "ane-safety"
REGENT = "python3 -m tools.ci.ane_safety_bundle --write"


class SourceError(Exception):
    """The spec file cannot be read, or is not the ANE safety pack."""


def _rel(path: Path) -> str:
    """How the path reads in the repository, or as given when it is outside."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def build(source: Path) -> tuple[dict, str, str]:
    """The bundle document, its exact file text, and the digest of the spec file it pins.

    Raises SourceError when the spec cannot be read or is not a spec-pack/v1 ane-safety file.
    """
    try:
        raw = Path(source).read_bytes()
    except OSError as exc:
        raise SourceError(f"cannot read the ANE safety spec {_rel(source)}: {exc}") from exc
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise SourceError(f"{_rel(source)}: the ANE safety spec is not JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != PACK_SCHEMA:
        raise SourceError(f"{_rel(source)}: expected schema {PACK_SCHEMA}, got {doc.get('schema')!r}"
                          if isinstance(doc, dict) else
                          f"{_rel(source)}: expected an object with schema {PACK_SCHEMA}")
    if doc.get("pack") != PACK:
        raise SourceError(f"{_rel(source)}: expected the {PACK} pack, got {doc.get('pack')!r}")
    if not isinstance(doc.get("invariants"), list) or not doc["invariants"]:
        raise SourceError(f"{_rel(source)}: expected a non-empty list of invariants")
    bundle = {"schema": BUNDLE_SCHEMA,
              "pack": doc["pack"],
              "title": doc["title"],
              "source": _rel(source),
              "source_sha256": hashlib.sha256(raw).hexdigest(),
              "invariants": doc["invariants"]}
    return bundle, json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", bundle["source_sha256"]


def check(bundle: Path, source: Path) -> tuple[list[str], str]:
    """What is wrong with the bundle (each finding names it), and the line a fresh bundle prints."""
    where = _rel(bundle)
    if not Path(bundle).exists():
        return [f"{where}: the ANE safety spec bundle is missing; write it with {REGENT}"], ""
    try:
        raw = Path(bundle).read_bytes()
    except OSError as exc:
        return [f"{where}: the ANE safety spec bundle cannot be read: {exc}"], ""
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        return [f"{where}: the ANE safety spec bundle is corrupt: not JSON: {exc}"], ""
    if not isinstance(doc, dict):
        return [f"{where}: the ANE safety spec bundle is corrupt: expected an object"], ""
    if doc.get("schema") != BUNDLE_SCHEMA:
        return [(f"{where}: the ANE safety spec bundle is corrupt: expected schema "
                 f"{BUNDLE_SCHEMA}, got {doc.get('schema')!r}")], ""
    fresh, text, digest = build(source)  # SourceError propagates: the caller exits 2
    if doc.get("source_sha256") != digest:
        return [(f"{where}: the ANE safety spec bundle is stale: it pins {_rel(source)} at "
                 f"sha256 {doc.get('source_sha256')}, but the spec is sha256 {digest}; "
                 f"regenerate it with {REGENT}")], ""
    if doc != fresh:
        differing = sorted({key for key in set(doc) | set(fresh) if doc.get(key) != fresh.get(key)})
        return [(f"{where}: the ANE safety spec bundle does not match {_rel(source)}: "
                 f"{', '.join(differing)} differ; regenerate it with {REGENT}")], ""
    if raw != text.encode("utf-8"):
        return [(f"{where}: the ANE safety spec bundle holds the current spec but its bytes were "
                 f"edited by hand; regenerate it with {REGENT}")], ""
    return [], f"{where}: fresh: pins {_rel(source)} at sha256 {digest} ({len(fresh['invariants'])} invariants)"


def check_receipt(bundle: Path, receipt: Path) -> tuple[list[str], str]:
    """Whether the bundle's bytes are the ones the spec v1 receipt pins, and the line if they are."""
    where = _rel(receipt)
    try:
        doc = json.loads(Path(receipt).read_bytes())
    except FileNotFoundError:
        return [f"{where}: the Coreglass spec v1 receipt is missing"], ""
    except (OSError, ValueError) as exc:
        return [f"{where}: the Coreglass spec v1 receipt cannot be read: {exc}"], ""
    if not isinstance(doc, dict) or doc.get("schema") != RECEIPT_SCHEMA:
        return [f"{where}: the Coreglass spec v1 receipt is corrupt: expected schema {RECEIPT_SCHEMA}"], ""
    bundles = doc.get("bundles")
    entry = bundles.get(BUNDLE_KEY) if isinstance(bundles, dict) else None
    pinned = entry.get("sha256") if isinstance(entry, dict) else None
    if not isinstance(pinned, str):
        return [f"{where}: the Coreglass spec v1 receipt pins no sha256 for {BUNDLE_KEY}"], ""
    actual = hashlib.sha256(Path(bundle).read_bytes()).hexdigest()
    if actual != pinned:
        return [(f"{_rel(bundle)}: the ANE safety spec bundle does not match the pinned Coreglass "
                 f"spec v1 receipt: {where} pins sha256 {pinned}, but the bundle is sha256 {actual}; "
                 f"if spec v1 is revised on purpose, change the pinned sha256 by hand")], ""
    return [], f"{_rel(bundle)}: matches {where} at sha256 {actual}"


def write(bundle: Path, source: Path) -> str:
    """Regenerate the bundle from the spec; return the digest it pins."""
    _, text, digest = build(source)
    path = Path(bundle)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true",
                        help="fail unless the bundle is present and pins the current spec (default)")
    action.add_argument("--write", action="store_true", help="regenerate the bundle from the spec")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help=f"the ANE safety spec file (default: {_rel(DEFAULT_SOURCE)})")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE,
                        help=f"the bundle to check or write (default: {_rel(DEFAULT_BUNDLE)})")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT,
                        help=f"the spec v1 receipt that pins the bundle (default: {_rel(DEFAULT_RECEIPT)})")
    args = parser.parse_args(argv)
    if args.write:
        try:
            digest = write(args.bundle, args.source)
        except SourceError as exc:
            print(f"ane-safety-bundle: {exc}", file=sys.stderr)
            return 2
        print(f"{_rel(args.bundle)}: wrote the bundle; pins {_rel(args.source)} at sha256 {digest}")
        return 0
    try:
        findings, fresh = check(args.bundle, args.source)
        pinned = ""
        if not findings:
            findings, pinned = check_receipt(args.bundle, args.receipt)
    except SourceError as exc:
        print(f"ane-safety-bundle: {exc}", file=sys.stderr)
        return 2
    for finding in findings:
        print(f"::error::{finding}", file=sys.stderr)
    if findings:
        return 1
    print(fresh)
    print(pinned)
    return 0


if __name__ == "__main__":
    sys.exit(main())
