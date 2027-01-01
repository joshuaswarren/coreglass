"""Check that all five repos pin the current Coreglass spec bundle (goal G14, currency half).

The spec-gate coverage checker (``tools.ci.check_spec_gate_coverage``) proves that each repo runs
a Coreglass spec gate and that its recorded pin still matches the live workflow. It does not ask
whether the pinned bundle is the current one. This checker does. Coreglass computes the identity
of the spec bundle — every ``*.json`` under ``specs/`` except the audit receipts in
``specs/receipts/``, identified by git blob SHA-1 — and then reads each repo's pin from its live
``main`` workflow files and resolves the bundle at the pinned commit through the GitHub trees API.
A pin whose bundle differs from the current one is *stale*, a repo that declares no pin is
*missing*, gates that pin different commits are *divergent*, and a pin that cannot be resolved is
*unknown*. Any repo that is not current fails the job, and the JSON receipt is written even then.

The five repos are the ones goal G14 names:

===========================  ==================================================
joshuaswarren/coreglass      ``self``: this repository defines the current bundle
joshuaswarren/omarchy-ane    ``COREGLASS_PIN`` in its three spec-gate workflows
joshuaswarren/omarchy-mlx    checkout ``ref:`` in ``kernel-numerics.yml``
joshuaswarren/neuralsplice   ``COREGLASS_PIN_SHA`` in ``coreglass-specs.yaml``
joshuaswarren/spark-pubmed-… ``COREGLASS_PIN`` in ``ci.yml`` (to be declared)
===========================  ==================================================

A repo declares its pin the way the coverage manifest already records it: a ``COREGLASS_PIN`` or
``COREGLASS_PIN_SHA`` environment variable, or a ``ref:`` on the ``actions/checkout`` step of
``joshuaswarren/coreglass``. Every gate of a repo must agree on one commit, and the bundle at that
commit must equal the current bundle byte for byte. Two repos may pin different commits and still
pass, as long as both commits carry the same bundle: the goal binds the bundle, not the commit.

The current bundle comes from ``--specs`` (default ``specs/``). The CI live job
(``spec-pin-currency.yml``) feeds it a checkout of ``main`` and never runs on a pull request:
its result does not depend on the pull request, and a failing pin would red every PR here
without the PR being able to fix it. After a bundle change lands on ``main``, the job stays red
until every repo's pin carries the new bundle again — the ratchet the goal asks for — and the
daily schedule or a ``workflow_dispatch`` run re-checks once the bumps have landed.

    python3 -m tools.ci.check_spec_pin_currency --specs main-checkout/specs --out out/spec-pin-currency.json

Exit codes: 0 every repo is current; 1 at least one repo is stale, missing, divergent or unknown;
2 the current bundle cannot be computed (no specs directory, or no JSON under it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError

import yaml

from tools.ci.check_spec_gate_coverage import WorkflowLoader, read_workflow

ROOT = Path(__file__).resolve().parents[2]
COREGLASS = "joshuaswarren/coreglass"
REPOS = (COREGLASS, "joshuaswarren/omarchy-ane", "joshuaswarren/omarchy-mlx",
         "joshuaswarren/neuralsplice", "joshuaswarren/spark-pubmed-navigator")
SCHEMA = "coreglass/spec-pin-currency/v1"
DEFAULT_OUT = Path("out/spec-pin-currency.json")
SKIP = "receipts/"  # specs-relative prefix that is audit history, not the bundle
SHA = re.compile(r"[0-9a-f]{40}")

# Where each repo of the goal declares its pin. Coreglass is absent: it pins itself.
GATES = {
    "joshuaswarren/omarchy-ane": (
        (".github/workflows/coreglass-hw-spec.yml", "COREGLASS_PIN"),
        (".github/workflows/coreglass-ane-safety-spec.yml", "COREGLASS_PIN"),
        (".github/workflows/coreglass-numerics-spec.yml", "COREGLASS_PIN"),
    ),
    "joshuaswarren/omarchy-mlx": ((".github/workflows/kernel-numerics.yml", "checkout"),),
    "joshuaswarren/neuralsplice": ((".github/workflows/coreglass-specs.yaml", "COREGLASS_PIN_SHA"),),
    "joshuaswarren/spark-pubmed-navigator": ((".github/workflows/ci.yml", "COREGLASS_PIN"),),
}


def blob_sha1(data: bytes) -> str:
    """The git blob SHA-1 of file bytes: how the trees API names exact content."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def bundle_files(specs: Path) -> dict[str, str]:
    """The bundle identity: every specs-relative ``*.json`` outside receipts/, to its blob SHA-1."""
    files = {}
    for path in sorted(specs.rglob("*.json")):
        relative = path.relative_to(specs).as_posix()
        if not relative.startswith(SKIP):
            files[relative] = blob_sha1(path.read_bytes())
    if not files:
        raise ValueError(f"no spec JSON under {specs}")
    return files


def bundle_digest(files: dict[str, str]) -> str:
    """One SHA-256 for the whole bundle: equal bundles hash equal, different bundles differ."""
    return hashlib.sha256(json.dumps(sorted(files.items()), separators=(",", ":")).encode()).hexdigest()


def is_bundle_path(repo_relative: str) -> bool:
    """Whether a repo-relative tree path is a bundle file of ``specs/``."""
    if not repo_relative.startswith("specs/") or not repo_relative.endswith(".json"):
        return False
    return not repo_relative.removeprefix("specs/").startswith(SKIP)


class TreeTruncated(ValueError):
    """The GitHub tree of a pinned commit was too large to list completely."""


def tree_request(repo: str, reference: str) -> dict:
    """One GitHub trees API listing, with a bearer token when the environment has one."""
    request = urllib.request.Request(f"https://api.github.com/repos/{repo}/git/trees/{reference}")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        request.add_header("Authorization", "Bearer " + token)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError:
            raise
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def read_tree(repo: str, sha: str) -> dict[str, str]:
    """The bundle at a pinned commit: {specs-relative path: git blob SHA-1} via the trees API.

    The trees API refuses one recursive listing of a whole repository tree (HTTP 422), so this
    walks the pinned commit's root tree, then `specs/`, then the spec subdirectories it holds,
    leaving `specs/receipts/` out. A handful of small listings per pin.
    """
    root = tree_request(repo, sha)
    if root.get("truncated"):
        raise TreeTruncated(f"{repo} at {sha[:12]}: GitHub truncated the tree listing")
    specs = next((entry for entry in root.get("tree", [])
                  if entry.get("path") == "specs" and entry.get("type") == "tree"), None)
    if specs is None:
        return {}
    files = {}
    pending = [(specs["sha"], "")]
    while pending:
        reference, prefix = pending.pop()
        listing = tree_request(repo, reference)
        if listing.get("truncated"):
            raise TreeTruncated(f"{repo} at {sha[:12]}: GitHub truncated the tree listing")
        for entry in listing.get("tree", []):
            name = prefix + entry.get("path", "")
            if entry.get("type") == "tree":
                if not (name == SKIP[:-1] or name.startswith(SKIP)):
                    pending.append((entry["sha"], f"{name}/"))
            elif entry.get("type") == "blob" and name.endswith(".json") and not name.startswith(SKIP):
                files[name] = entry["sha"]
    return files


def _scopes(workflow) -> list:
    """The workflow, its jobs and their steps: everywhere a pin or an env may sit."""
    scopes = [workflow] if isinstance(workflow, dict) else []
    for scope in scopes[:]:
        jobs = scope.get("jobs")
        if isinstance(jobs, dict):
            scopes.extend(job for job in jobs.values() if isinstance(job, dict))
    for scope in scopes[:]:
        steps = scope.get("steps")
        if isinstance(steps, list):
            scopes.extend(step for step in steps if isinstance(step, dict))
    return scopes


def extract_pins(workflow, source: str) -> list[str]:
    """Every Coreglass commit ``source`` pins anywhere in the workflow, duplicates kept."""
    pins = []
    for scope in _scopes(workflow):
        if source == "checkout":
            for step in [scope] if "uses" in scope else []:
                uses = step.get("uses")
                inputs = step.get("with")
                repository = inputs.get("repository", "") if isinstance(inputs, dict) else ""
                ref = inputs.get("ref") if isinstance(inputs, dict) else None
                if (isinstance(uses, str) and uses.lower().startswith("actions/checkout@")
                        and isinstance(repository, str) and repository.lower() == COREGLASS
                        and isinstance(ref, str) and SHA.fullmatch(ref)):
                    pins.append(ref)
        else:
            env = scope.get("env")
            if isinstance(env, dict) and isinstance(env.get(source), str) and env[source].strip():
                pins.append(env[source].strip())
    return pins


def describe_diff(current: dict[str, str], pinned: dict[str, str]) -> str:
    """What moved between the bundle a pin carries and the current one."""
    changed = sorted(path for path in set(current) & set(pinned) if current[path] != pinned[path])
    newer = sorted(set(current) - set(pinned))
    dropped = sorted(set(pinned) - set(current))
    parts = []
    if changed:
        parts.append("changed: " + ", ".join(changed))
    if newer:
        parts.append("new since the pin: " + ", ".join(newer))
    if dropped:
        parts.append("dropped since the pin: " + ", ".join(dropped))
    return "; ".join(parts)


def judge(repo: str, gates, current: dict[str, str], load_workflow, load_tree) -> dict:
    """One repo's row: current, stale, missing, divergent or unknown, with a human detail."""
    if repo == COREGLASS:
        return {"verdict": "current", "pins": [], "bundle_digest": bundle_digest(current),
                "detail": "this repository defines the current bundle"}
    sources = sorted({source for _, source in gates})
    paths = sorted({path for path, _ in gates})
    found, problems = [], []
    for path, source in gates:
        try:
            workflow = yaml.load(load_workflow(repo, path), Loader=WorkflowLoader)
        except FileNotFoundError:
            problems.append(f"{path}: the workflow is absent")
            continue
        except HTTPError as error:
            problems.append(f"{path}: GitHub returned HTTP {error.code}")
            continue
        except (OSError, yaml.YAMLError) as error:
            problems.append(f"{path}: {error}")
            continue
        found.extend(extract_pins(workflow, source))
    if problems:
        return {"verdict": "unknown", "pins": [], "bundle_digest": None,
                "detail": "; ".join(problems)}
    valid = {pin for pin in found if SHA.fullmatch(pin)}
    invalid = set(found) - valid
    if invalid:
        return {"verdict": "unknown", "pins": sorted(invalid), "bundle_digest": None,
                "detail": f"declares a pin that is not a 40-hex commit: {', '.join(sorted(invalid))}"}
    if not valid:
        return {"verdict": "missing", "pins": [], "bundle_digest": None,
                "detail": f"no Coreglass pin declared: expected {' or '.join(sources) or 'a pin'} in {', '.join(paths)}"}
    if len(valid) > 1:
        return {"verdict": "divergent", "pins": sorted(valid), "bundle_digest": None,
                "detail": f"gates pin different commits: {', '.join(sorted(valid))}"}
    sha = next(iter(valid))
    try:
        # The pin names a Coreglass commit: the trees API must look in Coreglass, not in `repo`.
        pinned = load_tree(COREGLASS, sha)
    except TreeTruncated as error:
        return {"verdict": "unknown", "pins": [sha], "bundle_digest": None, "detail": str(error)}
    except HTTPError as error:
        why = ("the pinned commit is not on GitHub" if error.code == 404 else
               "GitHub refused the trees request (rate limit? set GITHUB_TOKEN)" if error.code == 403
               else f"GitHub returned HTTP {error.code}")
        return {"verdict": "unknown", "pins": [sha], "bundle_digest": None, "detail": f"pin {sha[:12]}: {why}"}
    except OSError as error:
        return {"verdict": "unknown", "pins": [sha], "bundle_digest": None,
                "detail": f"pin {sha[:12]}: the tree cannot be fetched: {error}"}
    if set(pinned) == set(current) and all(pinned[path] == current[path] for path in pinned):
        return {"verdict": "current", "pins": [sha], "bundle_digest": bundle_digest(current),
                "detail": f"pin {sha[:12]} carries the current bundle"}
    return {"verdict": "stale", "pins": [sha], "bundle_digest": bundle_digest(pinned),
            "detail": f"the bundle moved after pin {sha[:12]}: {describe_diff(current, pinned)}"}


def main(argv=None, *, load_workflow=read_workflow, load_tree=read_tree) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", type=Path, default=ROOT / "specs",
                        help="the current bundle: the specs directory of a Coreglass main checkout")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="receipt path, written on failure too")
    args = parser.parse_args(argv)
    try:
        current = bundle_files(args.specs)
    except (OSError, ValueError) as error:
        print(f"the current bundle cannot be computed: {error}", file=sys.stderr)
        return 2
    rows = {repo: judge(repo, GATES.get(repo, ()), current, load_workflow, load_tree) for repo in REPOS}
    failed = [repo for repo, row in rows.items() if row["verdict"] != "current"]
    receipt = {
        "schema": SCHEMA,
        "verdict": "pass" if not failed else "fail",
        "current_bundle": {"digest": bundle_digest(current), "files": len(current),
                           "specs_dir": str(args.specs)},
        "repos": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(f"current bundle {receipt['current_bundle']['digest'][:12]} "
          f"({len(current)} file(s)) from {args.specs}")
    for repo, row in rows.items():
        print(f"{repo}: {row['verdict']} — {row['detail']}")
    if failed:
        for repo in failed:
            print(f"{repo}: {rows[repo]['verdict']}: {rows[repo]['detail']}", file=sys.stderr)
        print(f"spec-pin-currency: FAIL — {len(failed)} repo(s) not on the current bundle; "
              f"receipt {args.out}", file=sys.stderr)
        return 1
    print(f"spec-pin-currency: all five repos pin the current bundle; receipt {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
