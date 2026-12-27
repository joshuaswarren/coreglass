"""Check submitted v1 evidence and require measured numerics for kernel sources.

Run from the checkout root after `git add`. The only unmeasured sources we
ship are the original Hawkeye examples. Pin their snapshot, not the PR base:
removing a receipt in a later PR must not turn a kernel back into an example.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from coreglass import spec_check

MATRIX = Path("coreglass/hawkeye/matrix")
EXAMPLES = "dca40cf3389881c2cde7e52ed51062fc21e47752"  # Hawkeye #63
KERNELS = {".cu", ".cuh", ".hip", ".comp", ".metal", ".cl", ".wgsl", ".glsl", ".sycl"}
SIDECAR = ".spec-evidence.json"
NUMERICS = {"NUM-ULP-ACCURACY", "NUM-BIT-DETERMINISM"}


def git_paths(*args):
    raw = subprocess.check_output(["git", *args])
    return {Path(os.fsdecode(name)) for name in raw.split(b"\0") if name}


def verified_sources(path, doc):
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a Hawkeye cell object")
    if doc.get("verification") != "run-verified":
        return
    for side in ("naive", "optimized"):
        entry = doc.get(side)
        name = entry.get("file") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError(f"{path}: expected a local filename in {side}.file")
        yield path.parent / name


def check(files, changed_examples):
    kernels = set()
    evidence = {}
    for path in sorted(files):
        in_matrix = MATRIX in path.parents
        kernel = path.suffix.lower() in KERNELS or (in_matrix and path.suffix.lower() == ".cpp")
        # Unchanged examples may omit a receipt, not submit a stale one.
        if kernel and (not in_matrix or path in changed_examples or Path(str(path) + SIDECAR) in files):
            kernels.add(path)
        if path.suffix.lower() != ".json":
            continue
        required = Path("specs/evidence") in path.parents or path.name.endswith(SIDECAR)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            if required or (in_matrix and path.name == "config.json"):
                raise ValueError(f"{path}: {exc}") from exc
            continue  # unrelated JSON, including intentionally malformed test inputs
        if in_matrix and path.name == "config.json":
            kernels.update(verified_sources(path, doc))
        if required or (isinstance(doc, dict) and doc.get("schema") == spec_check.EVIDENCE_SCHEMA):
            report = spec_check.check(evidence=path)
            if not report["ok"]:
                raise ValueError(spec_check.describe(report))
            evidence[path] = doc

    for source in sorted(kernels):
        path = Path(str(source) + SIDECAR)
        if path not in evidence:
            raise ValueError(f"{source}: unverified kernel numerics; provide {path}")
        doc = evidence[path]
        if doc.get("prov") != "measured" or doc.get("source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"{path}: need measured evidence with source_sha256 matching {source}")
        missing = NUMERICS - {obs["invariant"] for obs in doc["observations"]}
        if missing:
            raise ValueError(f"{path}: unverified kernel numerics: missing {', '.join(sorted(missing))}")
    print(f"Checked {len(evidence)} spec evidence file(s), {len(kernels)} kernel source(s) requiring numerics")


if __name__ == "__main__":
    try:
        changes = git_paths("diff", "--name-only", "--no-renames", "-z", EXAMPLES, "--", MATRIX)
        check(git_paths("ls-files", "-z"), changes)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"spec evidence: {exc}")
