#!/usr/bin/env python3
"""Run the local Lean 4 kernel proof-coding suite and emit spec evidence.

The suite is the checkout's ``proofs/lean/*.lean``. Each file must type-check,
must print at least one kernel axiom report, and must not use a proof shortcut
(``sorry``, ``admit``, ``opaque`` or a project-local ``axiom`` declaration). Standard Lean
axioms reported by the kernel, such as propext, are recorded but are not proof
holes. The JSON output is ``coreglass/spec-evidence/v1`` and can be judged with
``python3 -m coreglass check-specs --specs specs OUT.json``.

``--manifest`` pins the suite: a proof manifest that is missing, stale, or
incomplete (omitting any ``.lean`` file in the suite) fails the run.
``--verify-receipt`` checks an emitted receipt JSON against the suite and
manifest so a missing, stale, or incomplete receipt fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUITE = ROOT / "proofs" / "lean"
DEFAULT_OUT = ROOT / "out" / "lean-proof-evidence.json"
INVARIANT = "PROOF-LEAN4-KERNEL-PASS"
FORBIDDEN = re.compile(r"(?<![A-Za-z0-9_])(sorry|admit|axiom|opaque)(?![A-Za-z0-9_])")
PRINT_AXIOMS = re.compile(r"(?m)^\s*#print\s+axioms\s+([^\s]+)")
PROOF_DECLARATION = re.compile(r"(?m)^\s*(?:(?:private|protected)\s+)?(?:theorem|lemma)\s+([^\s(:]+)")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
EVIDENCE_SCHEMA = "coreglass/spec-evidence/v1"
MIN_PROOFS = 3


class BenchmarkError(Exception):
    """An operational error that means the benchmark did not execute."""


def char_literal_width(text, start):
    """Width of a Lean char literal at `start`, or zero when this is not one."""
    if start >= len(text) or text[start] != "'":
        return 0
    i = start + 1
    if i >= len(text) or text[i] == "\n":
        return 0
    if text[i] == "\\":
        i += 2
        while i < len(text) and text[i] not in "'\n" and i - start <= 10:
            i += 1
    else:
        i += 1
    return i + 1 - start if i < len(text) and text[i] == "'" else 0


def strip_lean_comments(text):
    """Remove comments and string contents, keeping newlines for line numbers."""
    out = []
    i = 0
    depth = 0
    line_comment = False
    in_string = False
    escaped = False
    while i < len(text):
        two = text[i:i + 2]
        char = text[i]
        if in_string:
            if char == "\n":
                out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            i += 1
            continue
        if line_comment:
            if char == "\n":
                line_comment = False
                out.append(char)
            i += 1
            continue
        if depth:
            if two == "/-":
                depth += 1
                i += 2
            elif two == "-/":
                depth -= 1
                i += 2
            else:
                if char == "\n":
                    out.append(char)
                i += 1
            continue
        if char == '"' or char == "'":
            if char == '"':
                in_string = True
                escaped = False
                i += 1
            else:
                width = char_literal_width(text, i)
                if width:
                    i += width
                else:
                    out.append(char)
                    i += 1
        elif two == "--":
            line_comment = True
            i += 2
        elif two == "/-":
            depth = 1
            i += 2
        else:
            out.append(char)
            i += 1
    return "".join(out)


def forbidden_tokens(text):
    """Forbidden proof shortcuts in non-comment Lean source, with line numbers."""
    code = strip_lean_comments(text)
    return [{"token": match.group(1), "line": code.count("\n", 0, match.start()) + 1}
            for match in FORBIDDEN.finditer(code)]


def _is_axiom_report_line(line):
    return "depends on axioms:" in line or "does not depend on any axioms" in line


def axiom_report(output):
    """The kernel axiom-report lines printed by one Lean run."""
    return [line.strip() for line in output.splitlines() if _is_axiom_report_line(line)]


def axiom_declarations(text):
    """Targets of source-level ``#print axioms`` commands."""
    return PRINT_AXIOMS.findall(strip_lean_comments(text))


def proof_declarations(text):
    """Theorem and lemma names declared in the Lean source."""
    return PROOF_DECLARATION.findall(strip_lean_comments(text))


def suite_files(suite):
    suite = Path(suite).resolve()
    if not suite.is_dir():
        raise BenchmarkError(f"{suite}: no such Lean proof-suite directory")
    files = sorted(path for path in suite.rglob("*.lean") if path.is_file())
    if not files:
        raise BenchmarkError(f"{suite}: no .lean proof files")
    if len(files) < MIN_PROOFS:
        raise BenchmarkError(f"{suite}: need at least {MIN_PROOFS} .lean proof files, found {len(files)}")
    return files


def _safe_proof_path(suite, name):
    """Resolve `name` inside `suite`, or return None when `name` is invalid or escapes `suite`."""
    if not isinstance(name, str) or not name or not name.endswith(".lean"):
        return None
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    resolved = (suite / rel).resolve()
    return resolved if resolved.is_relative_to(suite) else None


def manifest_problems(suite, manifest):
    """Check that `manifest` exists, is well formed, and pins every proof in `suite` at its current sha256."""
    suite = Path(suite).resolve()
    manifest_path = Path(manifest)
    try:
        raw = manifest_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return [f"missing proof manifest: {manifest_path}"]
    except (OSError, UnicodeDecodeError) as exc:
        return [f"invalid proof manifest: {manifest_path}: {exc}"]
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        return [f"invalid proof manifest: {manifest_path}: {exc}"]
    proofs = doc.get("proofs") if isinstance(doc, dict) else None
    if not isinstance(proofs, dict):
        return ["incomplete proof manifest: expected a JSON object with a 'proofs' mapping"]

    problems = []
    for name, digest in sorted(proofs.items()):
        path = _safe_proof_path(suite, name)
        if path is None:
            problems.append(f"invalid proof manifest entry: {name!r}")
        elif not path.is_file():
            problems.append(f"missing kernel spec proof: {name}")
        elif not isinstance(digest, str) or not SHA256_HEX.fullmatch(digest):
            problems.append(f"invalid proof manifest digest: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"stale kernel spec proof: {name}")

    if suite.is_dir():
        for path in sorted(p for p in suite.rglob("*.lean") if p.is_file()):
            rel = path.relative_to(suite).as_posix()
            if rel not in proofs:
                problems.append(f"incomplete proof manifest: unpinned kernel spec proof: {rel}")
    if len(proofs) < MIN_PROOFS:
        problems.append(f"incomplete proof manifest: need at least {MIN_PROOFS} proofs, found {len(proofs)}")
    return problems


def _is_int(value):
    return type(value) is int


def _verify_case(case, rel, path):
    problems = []
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    got_sha = case.get("sha256")
    if not isinstance(got_sha, str) or not SHA256_HEX.fullmatch(got_sha):
        problems.append(f"incomplete proof receipt: {rel} missing valid sha256")
    elif got_sha != actual_sha:
        problems.append(f"stale proof receipt: {rel} sha256 mismatch")
    if case.get("ok") is not True or not _is_int(case.get("exit_code")) or case["exit_code"] != 0 or case.get("timed_out") is not False:
        problems.append(f"incomplete proof receipt: {rel} did not pass")
    if (not _is_int(case.get("shortcut_count")) or case["shortcut_count"] != 0
            or case.get("forbidden_tokens") != [] or case.get("failures") != []):
        problems.append(f"incomplete proof receipt: {rel} has shortcuts or failures")
    report = case.get("axiom_report")
    if not isinstance(report, list) or not report or not all(isinstance(line, str) for line in report):
        problems.append(f"incomplete proof receipt: {rel} missing kernel axiom report")
    else:
        if any("sorryAx" in line for line in report):
            problems.append(f"incomplete proof receipt: {rel} axiom report contains sorryAx")
        for theorem in proof_declarations(path.read_text(encoding="utf-8")):
            if not any(line.startswith(f"'{theorem}'") and _is_axiom_report_line(line) for line in report):
                problems.append(f"incomplete proof receipt: {rel} missing kernel axiom report for {theorem}")
    return problems


def _verify_receipt_header(doc, expected_suite_sha):
    problems = []
    if doc.get("schema") != EVIDENCE_SCHEMA:
        problems.append(f"incomplete proof receipt: expected schema {EVIDENCE_SCHEMA}")
    if doc.get("prov") != "measured":
        problems.append(f"incomplete proof receipt: expected prov 'measured', got {doc.get('prov')!r}")
    if doc.get("ok") is not True:
        problems.append("incomplete proof receipt: ok is not true")
    runner = doc.get("runner")
    if (not isinstance(runner, dict) or runner.get("tool") != "tools/lean_proof_bench.py"
            or runner.get("benchmark") != "lean4-kernel-proof-coding"):
        problems.append("incomplete proof receipt: missing or unexpected runner metadata")
    lean_info = doc.get("lean")
    if (not isinstance(lean_info, dict) or not isinstance(lean_info.get("version"), str)
            or not re.search(r"\bversion 4\.", lean_info["version"])):
        problems.append("incomplete proof receipt: missing Lean 4 version metadata")
    suite_info = doc.get("suite")
    got_suite_sha = suite_info.get("sha256") if isinstance(suite_info, dict) else None
    if not isinstance(got_suite_sha, str) or not SHA256_HEX.fullmatch(got_suite_sha):
        problems.append("incomplete proof receipt: missing suite.sha256")
    elif got_suite_sha != expected_suite_sha:
        problems.append(f"stale proof receipt: suite sha256 {got_suite_sha} does not match current suite {expected_suite_sha}")
    return problems


def _verify_receipt_cases(cases, expected_files):
    if not isinstance(cases, list):
        return ["incomplete proof receipt: missing cases list"]
    problems = []
    seen = {}
    for idx, case in enumerate(cases):
        name = case.get("file") if isinstance(case, dict) else None
        if not isinstance(name, str) or not name:
            problems.append(f"incomplete proof receipt: cases[{idx}] missing file name")
        elif name in seen:
            problems.append(f"incomplete proof receipt: duplicate case for {name}")
        else:
            seen[name] = case
    for rel, path in sorted(expected_files.items()):
        if rel not in seen:
            problems.append(f"incomplete proof receipt: missing case for {rel}")
        else:
            problems.extend(_verify_case(seen[rel], rel, path))
    for name in sorted(set(seen) - set(expected_files)):
        problems.append(f"stale proof receipt: unexpected case for {name}")
    return problems


def _verify_receipt_observation(observations, total):
    matching = ([obs for obs in observations if isinstance(obs, dict) and obs.get("invariant") == INVARIANT]
                if isinstance(observations, list) else [])
    if len(matching) != 1:
        return [f"incomplete proof receipt: expected one {INVARIANT} observation"]
    values = matching[0].get("values")
    pass_rate = values.get("pass_rate") if isinstance(values, dict) else None
    if (not isinstance(values, dict)
            or not _is_int(values.get("proofs_total")) or values["proofs_total"] != total
            or not _is_int(values.get("proofs_passed")) or values["proofs_passed"] != total
            or not _is_int(values.get("proofs_failed")) or values["proofs_failed"] != 0
            or not _is_int(values.get("proof_shortcuts")) or values["proof_shortcuts"] != 0
            or isinstance(pass_rate, bool) or pass_rate != 1):
        return [f"incomplete proof receipt: {INVARIANT} values do not match verified suite"]
    return []


def receipt_problems(receipt_path, suite, manifest=None):
    """Check that an emitted proof receipt is present, fresh for `suite`, and complete."""
    suite = Path(suite).resolve()
    problems = manifest_problems(suite, manifest) if manifest is not None else []
    try:
        files = suite_files(suite)
    except BenchmarkError as exc:
        return problems + [f"incomplete proof suite: {exc}"]

    receipt = Path(receipt_path)
    try:
        raw = receipt.read_text(encoding="utf-8")
    except FileNotFoundError:
        return problems + [f"missing proof receipt: {receipt}"]
    except (OSError, UnicodeDecodeError) as exc:
        return problems + [f"incomplete proof receipt: {receipt}: {exc}"]
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        return problems + [f"incomplete proof receipt: {receipt}: {exc}"]
    if not isinstance(doc, dict):
        return problems + ["incomplete proof receipt: expected a JSON object"]

    expected_files = {path.relative_to(suite).as_posix(): path for path in files}
    problems.extend(_verify_receipt_header(doc, suite_digest(files, suite)))
    problems.extend(_verify_receipt_cases(doc.get("cases"), expected_files))
    problems.extend(_verify_receipt_observation(doc.get("observations"), len(files)))
    return problems


def write_manifest(suite, out):
    """Pin the current suite: every proof file with the sha256 of its source."""
    suite = Path(suite).resolve()
    proofs = {path.relative_to(suite).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(suite.rglob("*.lean")) if path.is_file()}
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"proofs": proofs}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def find_lean(explicit=None):
    candidate, origin = explicit, "--lean"
    if not candidate:
        candidate, origin = os.environ.get("COREGLASS_LEAN"), "COREGLASS_LEAN"
    if not candidate:
        candidate, origin = os.environ.get("LEAN"), "LEAN"
    if not candidate:
        candidate, origin = shutil.which("lean"), "PATH"
    if not candidate:
        raise BenchmarkError("Lean 4 not found; pass --lean PATH or set COREGLASS_LEAN")
    path = Path(candidate).expanduser()
    if path.is_file() and os.access(path, os.X_OK):
        return str(path)
    raise BenchmarkError(f"{candidate} ({origin}): not an executable Lean 4 binary")


def lean_version(lean):
    try:
        proc = subprocess.run([lean, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BenchmarkError(f"{lean}: cannot query the Lean version: {exc}") from exc
    version = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    if proc.returncode != 0 or not re.search(r"\bversion 4\.", version):
        raise BenchmarkError(f"{lean}: expected a Lean 4 binary, got {version or 'no version output'}")
    return version


def run_case(lean, path, timeout, suite):
    rel = path.relative_to(suite).as_posix()
    source = path.read_text(encoding="utf-8")
    shortcuts = forbidden_tokens(source)
    declarations = axiom_declarations(source)
    proofs = proof_declarations(source)
    started = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run([lean, str(path)], cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=timeout, check=False)
        exit_code = proc.returncode
        output = proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = None
        output = exc.stdout if isinstance(exc.stdout, str) else ""
    elapsed_ms = round((time.monotonic() - started) * 1000)

    report = axiom_report(output)
    failures = []
    if timed_out:
        failures.append(f"timed out after {timeout} seconds")
    if exit_code:
        failures.append(f"lean exited {exit_code}")
    if shortcuts:
        locations = ", ".join(f"{row['token']} at line {row['line']}" for row in shortcuts)
        failures.append(f"forbidden proof shortcut: {locations}")
    if "sorryAx" in output:
        failures.append("the kernel axiom report contains sorryAx")
    if not declarations:
        failures.append("no #print axioms command in source")
    else:
        missing = [name for name in declarations
                   if not any(line.startswith(f"'{name}'") for line in report)]
        if missing:
            failures.append("missing kernel axiom report for " + ", ".join(missing))
    unprinted = [name for name in proofs if name not in declarations]
    if unprinted:
        failures.append("missing #print axioms command for " + ", ".join(unprinted))

    shortcut_count = len(shortcuts)
    if "sorryAx" in output and not shortcuts:
        shortcut_count += 1
    return {
        "file": rel,
        "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "ok": not failures,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "elapsed_ms": elapsed_ms,
        "axiom_report": report,
        "forbidden_tokens": shortcuts,
        "shortcut_count": shortcut_count,
        "failures": failures,
    }


def suite_digest(files, suite):
    digest = hashlib.sha256()
    for path in files:
        rel = path.relative_to(suite).as_posix()
        digest.update(rel.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def build_evidence(cases, lean, version, suite, files):
    total = len(cases)
    passed = sum(1 for case in cases if case["ok"])
    failed = total - passed
    shortcuts = sum(case["shortcut_count"] for case in cases)
    pass_rate = passed / total if total else 0
    suite_path = Path(suite)
    suite_name = suite_path.relative_to(ROOT).as_posix() if suite_path.is_relative_to(ROOT) else "<external>"
    return {
        "schema": "coreglass/spec-evidence/v1",
        "prov": "measured",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "runner": {"tool": "tools/lean_proof_bench.py", "benchmark": "lean4-kernel-proof-coding"},
        "lean": {"binary": Path(lean).name, "version": version},
        "suite": {"root": suite_name, "sha256": suite_digest(files, suite_path)},
        "ok": failed == 0 and shortcuts == 0,
        "cases": cases,
        "observations": [{
            "invariant": INVARIANT,
            "values": {
                "proofs_total": total,
                "proofs_passed": passed,
                "proofs_failed": failed,
                "proof_shortcuts": shortcuts,
                "pass_rate": pass_rate,
            },
        }],
    }


def run_suite(suite, lean, timeout):
    suite = Path(suite).resolve()
    files = suite_files(suite)
    version = lean_version(lean)
    cases = [run_case(lean, path, timeout, suite) for path in files]
    return build_evidence(cases, lean, version, suite, files)


def write_evidence(evidence, out):
    text = json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    if str(out) == "-":
        sys.stdout.write(text)
        return None
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE,
                        help=f"Lean proof-suite directory (default: {DEFAULT_SUITE})")
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help=f"spec-evidence output path, or - for stdout (default: {DEFAULT_OUT})")
    parser.add_argument("--lean", help="Lean 4 executable (or set COREGLASS_LEAN)")
    parser.add_argument("--timeout", type=float, default=20.0,
                        help="per-file Lean timeout in seconds (default: 20)")
    parser.add_argument("--manifest", type=Path,
                        help="committed proof manifest; a missing, stale, or incomplete manifest fails the run")
    parser.add_argument("--write-manifest", type=Path,
                        help="write the current suite's proof digests to PATH and exit")
    parser.add_argument("--verify-receipt", type=Path,
                        help="verify an emitted proof receipt JSON against the suite and manifest and exit")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be above 0")
    if args.write_manifest and args.verify_receipt:
        parser.error("--write-manifest and --verify-receipt cannot be used together")

    try:
        if args.write_manifest:
            print(f"lean-proof-bench: manifest: {write_manifest(args.suite, args.write_manifest)}", file=sys.stderr)
            return 0
        if args.verify_receipt:
            problems = receipt_problems(args.verify_receipt, args.suite, args.manifest)
            for problem in problems:
                print(f"lean-proof-bench: {problem}", file=sys.stderr)
            if problems:
                return 1
            print(f"lean-proof-bench: verified proof receipt: {args.verify_receipt}", file=sys.stderr)
            return 0
        if args.manifest:
            problems = manifest_problems(args.suite, args.manifest)
            for problem in problems:
                print(f"lean-proof-bench: {problem}", file=sys.stderr)
            if problems:
                return 1
        lean = find_lean(args.lean)
        evidence = run_suite(args.suite, lean, args.timeout)
    except (BenchmarkError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"lean-proof-bench: {exc}", file=sys.stderr)
        return 2

    path = write_evidence(evidence, args.out)
    total = evidence["observations"][0]["values"]["proofs_total"]
    passed = evidence["observations"][0]["values"]["proofs_passed"]
    where = "stdout" if path is None else str(path)
    print(f"lean-proof-bench: {passed}/{total} proof files passed; spec evidence: {where}", file=sys.stderr)
    for case in evidence["cases"]:
        if not case["ok"]:
            print(f"  {case['file']}: {'; '.join(case['failures'])}", file=sys.stderr)
    return 0 if evidence["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
