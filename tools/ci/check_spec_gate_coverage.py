"""Check the G14 spec-gate inventory against the actual GitHub Actions workflows."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import yaml

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "specs/receipts/spec-gate-coverage.json"
SCHEMA = "coreglass/spec-gate-coverage/v1"
COREGLASS = "joshuaswarren/coreglass"
REPOS = (COREGLASS, "joshuaswarren/omarchy-ane", "joshuaswarren/omarchy-mlx",
         "joshuaswarren/neuralsplice", "joshuaswarren/SelfForge-Toolkit")
FAMILIES = {"ane-hardware", "ane-safety", "gpu-registers", "numerics", "proof-coding"}
PIN_VARS = {"COREGLASS_PIN", "COREGLASS_PIN_SHA"}


def unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError(f"invalid or duplicate key: {key!r}")
        result[key] = value
    return result


class WorkflowLoader(yaml.BaseLoader):
    # BaseLoader keeps Actions' unquoted `on` as a string (not YAML 1.1 `true`).
    def construct_mapping(self, node, deep=False):
        return unique_mapping(self.construct_pairs(node, deep=deep))


def read_workflow(repo, path):
    if repo == COREGLASS:
        return (ROOT / path).read_text(encoding="utf-8")
    url = f"https://raw.githubusercontent.com/{repo}/main/{path}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=15) as response:
                return response.read().decode("utf-8")
        except HTTPError:
            raise
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def verify_self_sha(sha):
    """The `self` pin records the Coreglass revision under audit: it must be an
    ancestor of the commit being tested, so a stale or invented pin fails."""
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "HEAD"],
        cwd=ROOT, capture_output=True).returncode == 0


def read_gate(gate, repo):
    fields = {"workflow", "job", "coreglass_sha", "pin_source", "families"}
    if not isinstance(gate, dict) or gate.keys() != fields:
        raise ValueError(f"gate must contain {', '.join(sorted(fields))}")
    path, job, sha, source, families = (gate[key] for key in (
        "workflow", "job", "coreglass_sha", "pin_source", "families"))
    if not isinstance(path, str) or not re.fullmatch(r"\.github/workflows/[\w.-]+\.ya?ml", path, re.ASCII):
        raise ValueError("expected a .github/workflows/*.yml or *.yaml path")
    if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", job):
        raise ValueError("expected a GitHub Actions job ID")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"{job}: malformed Coreglass SHA; expected 40 lowercase hex digits")
    if not isinstance(source, str) or source not in ({"self"} if repo == COREGLASS else PIN_VARS | {"checkout"}):
        raise ValueError(f"{job}: invalid pin_source for {repo}")
    if (not isinstance(families, list) or not families
            or any(not isinstance(f, str) or f not in FAMILIES for f in families)
            or len(families) != len(set(families))):
        raise ValueError(f"{job}: expected a non-empty list of distinct, known spec families")
    return path, job, sha, source, families


def unrestricted_pr(triggers):
    if isinstance(triggers, dict):
        return "pull_request" in triggers and triggers["pull_request"] in ({}, "", "null", "~")
    if isinstance(triggers, list):
        return "pull_request" in triggers
    return triggers == "pull_request"


def condition(value):
    if not isinstance(value, str):
        return None
    return re.sub(r"^\$\{\{\s*(.*?)\s*\}\}$", r"\1", value.strip()).lower()


def check_job(workflow, job_id, sha, source):
    if not isinstance(workflow, dict) or not unrestricted_pr(workflow.get("on")):
        raise ValueError("workflow does not run on unfiltered pull_request events")
    jobs = workflow.get("jobs")
    job = jobs.get(job_id) if isinstance(jobs, dict) else None
    if not isinstance(job, dict):
        raise ValueError("job is absent")
    if "if" in job and condition(job["if"]) != "true":
        raise ValueError("job may be skipped (if condition)")
    if "continue-on-error" in job and condition(job["continue-on-error"]) != "false":
        raise ValueError("job may be allowed to fail (continue-on-error)")
    if job.get("needs") or "strategy" in job:
        raise ValueError("cannot verify an unconditional job with dependencies or a strategy")
    steps = job.get("steps")
    if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
        raise ValueError("expected a job with inline steps")
    scripts = [step for step in steps if "run" in step]
    if not scripts or any(not isinstance(step["run"], str) or not step["run"].strip() for step in scripts):
        raise ValueError("job has no valid run steps")
    body = "\n".join(step["run"] for step in scripts)
    if not re.search(r"spec", body, re.IGNORECASE):
        raise ValueError("no run step exercises a spec check; the pin alone is not a gate")
    for step in scripts:
        if "if" in step and condition(step["if"]) not in {"true", "always()"}:
            raise ValueError(f"run step may be skipped: {step.get('name', '(unnamed)')}")
        if "continue-on-error" in step and condition(step["continue-on-error"]) != "false":
            raise ValueError(f"run step may be allowed to fail: {step.get('name', '(unnamed)')}")

    if source in PIN_VARS:
        for scope in (workflow, job, *scripts):
            if not isinstance(scope.get("env", {}), dict):
                raise ValueError("expected a mapping for env")
        env = workflow.get("env", {}) | job.get("env", {})
        reference = re.compile(r"\$(?:" + source + r"\b|\{" + source + r"\})")
        pins = [(env | step.get("env", {})).get(source)
                for step in scripts if reference.search(step["run"])]
        if not pins or any(pin != sha for pin in pins):
            raise ValueError(f"expected {source}={sha} in the steps that use it, found {pins}")
        return

    checkouts = []
    for step in steps:
        uses = step.get("uses", "")
        if not isinstance(uses, str) or not uses.lower().startswith("actions/checkout@"):
            continue
        inputs = step.get("with", {})
        if not isinstance(inputs, dict):
            raise ValueError("expected a mapping for checkout inputs")
        repository = inputs.get("repository", COREGLASS if source == "self" else "")
        if isinstance(repository, str) and repository.lower() == COREGLASS:
            if "if" in step or "continue-on-error" in step:
                raise ValueError("Coreglass checkout must be unconditional and fail on error")
            checkouts.append(inputs)
    if source == "self":
        if len(checkouts) != 1 or "ref" in checkouts[0] or "repository" in checkouts[0]:
            raise ValueError("expected a checkout of the revision under test, without a repository or ref override")
    elif len(checkouts) != 1 or checkouts[0].get("ref") != sha:
        raise ValueError(f"expected one Coreglass checkout with ref {sha}")


def check(manifest, load_workflow=read_workflow, validate_self_sha=verify_self_sha):
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError(f"expected manifest schema {SCHEMA}")
    repos = manifest.get("repos")
    if not isinstance(repos, dict) or set(repos) != set(REPOS):
        raise ValueError(f"manifest must name exactly: {', '.join(REPOS)}")

    @lru_cache(maxsize=None)
    def workflow(repo, path):
        return yaml.load(load_workflow(repo, path), Loader=WorkflowLoader)

    coverage = {repo: set() for repo in REPOS}
    errors = []
    for repo in REPOS:
        if not isinstance(repos[repo], list):
            errors.append(f"{repo}: expected a list of gates (empty if not enforced)")
            continue
        seen = set()
        for index, gate in enumerate(repos[repo], 1):
            label = f"{repo}: gate {index}"
            try:
                path, job, sha, source, families = read_gate(gate, repo)
                label = f"{repo}: {path}::{job}"
                if (path, job) in seen:
                    raise ValueError("duplicate gate")
                seen.add((path, job))
                check_job(workflow(repo, path), job, sha, source)
                if source == "self" and validate_self_sha is not None and not validate_self_sha(sha):
                    raise ValueError(f"self pin {sha} is not an ancestor of the tested revision")
            except (OSError, ValueError, yaml.YAMLError) as exc:
                absent = isinstance(exc, FileNotFoundError) or isinstance(exc, HTTPError) and exc.code == 404
                errors.append(f"{label}: {'workflow is absent' if absent else exc}")
            else:
                coverage[repo].update(families)
    return coverage, errors


def main(argv=None, *, load_workflow=read_workflow, validate_self_sha=verify_self_sha):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"), object_pairs_hook=unique_mapping)
        coverage, errors = check(manifest, load_workflow, validate_self_sha)
    except (OSError, ValueError) as exc:
        print(f"{args.manifest}: {exc}", file=sys.stderr)
        return 1
    print(f"Enforced: {sum(bool(families) for families in coverage.values())}/{len(REPOS)} repos")
    for repo, families in coverage.items():
        status = "enforced" if families else "not enforced"
        missing = ", ".join(sorted(FAMILIES - families)) or "none"
        print(f"{repo}: {status}; missing spec families: {missing}")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
