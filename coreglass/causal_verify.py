"""Workbook #351: a regression test must fail on BASE plus only the test patch.

The test paths and command are trusted verifier inputs, not settings read from
HEAD. A detached worktree isolates files, not privileges: run only trusted code
or put the verifier inside an external sandbox.
"""

from collections import Counter
from contextlib import contextmanager
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tempfile

SCHEMA = "coreglass/causal-verify/v1"
DEFAULT_TIMEOUT = 120.0
_OUTPUT_LIMIT = 32_768
_MODES = {"exempt": 0, "advisory": 1, "strict": 2}
_TRAILER_KEYS = {"causal-mode", "causal-justification"}
# Hyphenated keys are reserved. Spaced variants count only with a separator,
# so prose starting with "Causal mode ..." is not mistaken for a trailer.
_CAUSAL_LINE = re.compile(
    r"^[ \t]*causal(?:-(?:mode|justification)(?![\w-])|[_ \t]+(?:mode|justification)[ \t]*[:=])", re.I,
)


def _git(cwd, *args, data=None, allowed=(0,)):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0")
    try:
        proc = subprocess.run(
            ["git", "-c", f"core.hooksPath={os.devnull}", "-c", "core.fsmonitor=false", *args],
            cwd=cwd, env=env, input=b"" if data is None else data,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=DEFAULT_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"git {args[0]}: {exc}") from exc
    if proc.returncode not in allowed:
        detail = proc.stderr.decode(errors="replace").strip()
        raise ValueError(f"git {args[0]} failed (exit {proc.returncode}): {detail}")
    return proc


def _commit(cwd, ref):
    return _git(cwd, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").stdout.decode().strip()


def _commit_policy(sha, message, git_trailers):
    # Git finds and unfolds the actual trailer block. Count declarations in
    # the raw message too, so malformed keys or misplaced attempts cannot be
    # dropped silently by Git's trailer heuristics.
    declared = Counter()
    for line in message.splitlines():
        if _CAUSAL_LINE.match(line):
            # git's trailer parser trims the token, so "Causal-mode : strict"
            # is a real trailer %(trailers:only,unfold) already normalizes:
            # the raw scan must strip the token the same way or it rejects a
            # declaration git itself accepted.
            key = line.partition(":")[0].strip().lower()
            if key not in _TRAILER_KEYS or ":" not in line:
                raise ValueError(f"{sha}: malformed causal trailer: {line!r}")
            declared[key] += 1
    fields = {}
    for line in git_trailers.splitlines():
        key, _, value = line.partition(":")
        key = key.lower()
        if key in _TRAILER_KEYS:
            if key in fields:
                raise ValueError(f"{sha}: duplicate {key} trailer")
            fields[key] = value.strip()
    if declared != Counter(fields.keys()):
        raise ValueError(f"{sha}: malformed or misplaced causal trailer; use a final Git trailer block")
    mode, reason = fields.get("causal-mode"), fields.get("causal-justification")
    if mode is None:
        if reason is not None:
            raise ValueError(f"{sha}: Causal-Justification requires a Causal-Mode trailer")
        return None, None
    if mode not in _MODES:
        raise ValueError(f"{sha}: unknown Causal-Mode {mode!r}; expected strict, advisory or exempt")
    if mode == "exempt" and not reason:
        raise ValueError(f"{sha}: exempt requires a non-empty Causal-Justification trailer in the same commit")
    return mode, reason


def _range_policy(cwd, base, head):
    raw = _git(cwd, "log", "--no-notes", "--no-show-signature", "--encoding=UTF-8", "--topo-order", "--reverse", "-z",
               "--format=%H%x00%P%x00%B%x00%(trailers:only,unfold)", f"{base}..{head}").stdout
    fields = raw.decode(errors="replace").split("\0")
    if not fields or fields.pop() != "" or len(fields) % 4:
        raise ValueError("could not read causal policy for the complete commit range")
    inherited, directives = {}, []
    for offset in range(0, len(fields), 4):
        sha, parents, message, trailers = fields[offset:offset + 4]
        floor = max((inherited.get(p, -1) for p in parents.split()), default=-1)
        mode, reason = _commit_policy(sha, message, trailers)
        if mode is not None:
            level = _MODES[mode]
            if level < floor:
                raise ValueError(f"{sha}: Causal-Mode downgrade to {mode} is not allowed")
            floor = level
            directives.append({"commit": sha, "mode": mode, "justification": reason})
        inherited[sha] = floor
    effective = max((d["mode"] for d in directives), key=_MODES.__getitem__, default="strict")
    return effective, directives


def _test_pathspecs(paths):
    specs = []
    for path in paths:
        if not isinstance(path, str) or not path or "\0" in path or "\\" in path:
            raise ValueError("--test-path must be a literal repository-relative file or directory")
        name = path.rstrip("/")
        if any(part in ("", ".", "..", ".git") for part in name.split("/")):
            raise ValueError(f"invalid --test-path {path!r}: use a literal repository-relative file or directory")
        specs.append(f":(top,literal){name}")
    return specs


@contextmanager
def _worktree(repo, parent, name, commit):
    path = parent / name
    _git(repo, "worktree", "add", "--quiet", "--detach", str(path), commit)
    try:
        yield path
    finally:
        _git(repo, "worktree", "remove", "--force", str(path))


def _run(path, argv, timeout, phase):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    with tempfile.TemporaryFile() as log:
        try:
            proc = subprocess.Popen(argv, cwd=path, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            raise ValueError(f"{phase}: could not start the test command: {exc}") from exc
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"{phase}: test command timed out after {timeout:g}s") from exc
        finally:
            # Stop background workers too, on timeout, cancellation, or normal exit.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        if code < 0 or code >= 126:
            raise ValueError(f"{phase}: test command crashed or could not execute (exit {code})")
        size = log.tell()
        log.seek(max(0, size - _OUTPUT_LIMIT))
        text = log.read().decode(errors="replace")
    return {"exit_code": code, "output": text, "truncated": size > _OUTPUT_LIMIT}


def verify(repo, base, head="HEAD", *, test_paths=(), command=None, red_contains=None,
           green_contains=None, red_exit_code=1, timeout=DEFAULT_TIMEOUT):
    """Run a caller-specified command on detached BASE+test_diff, then detached HEAD.

    A RED needs both the chosen normal exit code and a literal failure marker
    emitted by the targeted test. Use a marker specific to that regression,
    not boilerplate that compilation or setup errors also print; pytest echoes
    the failing source line, so text copied from the assert itself can match
    that echo without a real exception.

    A GREEN needs exit 0 plus a literal success marker proving the test ran:
    a skipped test also exits 0.
    """
    root = _git(repo, "rev-parse", "--show-toplevel").stdout
    repo = Path(os.fsdecode(root.removesuffix(b"\n")))
    if _git(repo, "rev-parse", "--is-shallow-repository").stdout.strip() == b"true":
        raise ValueError("causal verification requires complete Git history; shallow history cannot prove range policy")
    base, head = _commit(repo, base), _commit(repo, head)
    if base == head or _git(repo, "merge-base", "--is-ancestor", base, head, allowed=(0, 1)).returncode:
        raise ValueError("BASE must be a strict ancestor of HEAD (use the merge base for a diverged branch)")
    mode, directives = _range_policy(repo, base, head)
    result = {"schema": SCHEMA, "base": base, "head": head, "mode": mode, "trailers": directives,
              "status": "exempt", "ok": True, "test_diff": [], "code_diff": [],
              "red": None, "green": None, "findings": []}
    if mode == "exempt":
        return result

    if not test_paths or not command or not red_contains or not red_contains.strip() \
            or not green_contains or not green_contains.strip():
        raise ValueError("--test-path, --cmd and nonblank --red-contains and --green-contains "
                         "are required outside exempt mode")
    argv = shlex.split(command)
    if not argv or any("\0" in arg for arg in argv):
        raise ValueError("--cmd must be a nonempty executable and its arguments")
    if type(red_exit_code) is not int or not 1 <= red_exit_code <= 125:
        raise ValueError("--red-exit-code must be between 1 and 125")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("--timeout must be positive and finite")
    diff = ("diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=none", base, head)
    specs = _test_pathspecs(test_paths)
    all_paths = _git(repo, *diff, "--name-only", "-z", "--").stdout.split(b"\0")[:-1]
    tests = set(_git(repo, *diff, "--name-only", "-z", "--", *specs).stdout.split(b"\0")[:-1])
    result["test_diff"] = [os.fsdecode(p) for p in all_paths if p in tests]
    result["code_diff"] = [os.fsdecode(p) for p in all_paths if p not in tests]
    findings = result["findings"]
    if not result["test_diff"] or not result["code_diff"]:
        findings.append("both test_diff and code_diff must be nonempty to establish causality")
    else:
        patch = _git(repo, *diff, "--binary", "--full-index", "--no-color",
                     "--src-prefix=a/", "--dst-prefix=b/", "--", *specs).stdout
        with tempfile.TemporaryDirectory(prefix="coreglass-causal-") as temp:
            parent = Path(temp)
            with _worktree(repo, parent, "base-plus-tests", base) as work:
                _git(work, "apply", "--index", "--whitespace=nowarn", "-", data=patch)
                result["red"] = _run(work, argv, timeout, "BASE+test_diff")
            with _worktree(repo, parent, "head", head) as work:
                result["green"] = _run(work, argv, timeout, "HEAD")
        red, green = result["red"], result["green"]
        if red["exit_code"] == 0:
            findings.append("BASE+test_diff passed: no RED; the test did not detect the missing change")
        elif red["exit_code"] != red_exit_code or red_contains not in red["output"]:
            findings.append("BASE+test_diff did not produce the expected failure exit code and marker")
        if green["exit_code"] != 0:
            findings.append(f"HEAD failed (exit {green['exit_code']}): no GREEN")
        elif green_contains not in green["output"]:
            findings.append("HEAD exited 0 without the green success marker: a skipped test is not a verified fix")
    result["status"] = "failed" if findings else "verified"
    result["ok"] = not findings or mode == "advisory"
    return result


def describe(report):
    lines = [f"Causal gate ({report['mode']}): {report['status']}",
             f"BASE {report['base']} / HEAD {report['head']}",
             f"{len(report['test_diff'])} test path(s), {len(report['code_diff'])} other changed path(s)"]
    for trailer in report["trailers"]:
        if trailer["justification"]:
            lines.append(f"{trailer['commit']}: {trailer['mode']} — {trailer['justification']}")
    for key, name in (("red", "BASE+test_diff"), ("green", "HEAD")):
        if phase := report[key]:
            lines.append(f"{name}: exit {phase['exit_code']}")
            if phase["truncated"]:
                lines.append("(earlier test output truncated)")
            if phase["output"].strip():
                lines.append(phase["output"].rstrip())
    lines.extend(report["findings"])
    return "\n".join(lines)
