"""jitter-race: find a missing barrier by delaying threads at random (Workbook #312).

A kernel with a race can pass every test, because its threads usually arrive in the same order.
Random delays before the shared accesses change that order. If the output then changes, the kernel
depends on timing. A KernelBench-Mega submission found a race in its own barrier-free exchange
this way.

The command under test must read two environment variables and pass them to its kernel:

* ``COREGLASS_JITTER_SEED``: seed of the delays, a new one for each run
* ``COREGLASS_JITTER_NS``: longest delay in nanoseconds, 0 for the reference runs

A clean result alone proves nothing: the delays may be in the wrong place or never reach the
kernel. So a pass needs a control, the same kernel with a barrier removed, that gives the right
output without delays and a wrong one with them. Without it the verdict stays "unproven".
"""

import hashlib
import json
import os
import re
import signal
import subprocess
from pathlib import Path

SCHEMA = "coreglass/jitter-race/v1"
DEFAULT_RUNS = 30
DEFAULT_DELAY_NS = 2000
REFERENCE_RUNS = 3


def _digests(doc, key, minimum):
    values = doc.get(key)
    if not isinstance(values, list) or len(values) < minimum or not all(isinstance(v, str) and v for v in values):
        raise ValueError(f'"{key}" needs {minimum} or more output digests')
    return values


def analyze(doc, prov="replay"):
    """`coreglass/jitter-race/v1` from digests ``{"reference", "jitter", "control_reference", "control"}``."""
    if not isinstance(doc, dict):
        raise ValueError('expected {"reference": [...], "jitter": [...], "control": [...]}')
    reference = _digests(doc, "reference", 2)
    jitter = _digests(doc, "jitter", 1)
    control = _digests(doc, "control", 1) if doc.get("control") is not None else None
    expected = reference[0]
    control_reference = doc.get("control_reference")
    if control is not None and (not isinstance(control_reference, str) or not control_reference):
        raise ValueError('"control_reference" needs the output digest of the control without delays')
    changed = sum(d != expected for d in jitter)
    caught = None if control is None else sum(d != expected for d in control)
    n = len(jitter)
    findings = []
    if len(set(reference)) > 1:
        verdict = "unstable-reference"
        findings.append({"kind": verdict, "detail": "the output changes without delays: the kernel already depends on "
                                                    "timing, or the digest covers something that is not a result"})
    elif changed:
        verdict = "race"
        findings.append({"kind": verdict, "detail": f"{changed} of {n} delayed runs changed the output"})
    elif control is not None and control_reference != expected:
        verdict = "unproven"
        findings.append({"kind": verdict, "detail": "the control gives another output without delays too, so it does not "
                                                    "show that the delays expose a race"})
    elif not caught:
        verdict = "unproven"
        findings.append({"kind": verdict, "detail": (
            "no control: run the same kernel with a barrier removed to show that these delays can expose a race"
            if control is None else
            f"the control passed all {len(control)} runs: these delays do not expose a known race")})
    else:
        verdict = "no-race-seen"
    return {"schema": SCHEMA, "prov": prov, "runs": n, "changed": changed,
            "control_runs": None if control is None else len(control), "control_changed": caught,
            "max_delay_ns": doc.get("max_delay_ns"), "seeds": doc.get("seeds"), "commands": doc.get("commands"),
            # with no change in n runs, a race that shows in more than this share of runs is ruled out at 95%
            "undetected_rate_max95": None if changed else 1 - 0.05 ** (1 / n),
            "verdict": verdict, "findings": findings, "ok": verdict == "no-race-seen"}


def _run(cmd, seed, delay, pattern, timeout):
    env = {**os.environ, "COREGLASS_JITTER_SEED": str(seed), "COREGLASS_JITTER_NS": str(delay)}
    with subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                          start_new_session=True) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except BaseException as exc:
            os.killpg(proc.pid, signal.SIGKILL)
            if isinstance(exc, subprocess.TimeoutExpired):
                return "timeout"  # a lost signal between threads hangs instead of giving a wrong result
            raise
    if proc.returncode:
        if not delay:
            raise ValueError(f"exit code {proc.returncode} without delays: {cmd}\n"
                             f"{err.decode(errors='replace').strip()[-400:]}")
        return f"exit-{proc.returncode}"
    if pattern is not None:
        found = pattern.findall(out.decode(errors="replace"))
        if not found:
            raise ValueError(f"no match for {pattern.pattern!r} in the output of: {cmd}")
        out = "\n".join(found).encode()
    if not out.strip():
        raise ValueError(f"no output to compare: {cmd}")
    return hashlib.sha256(out).hexdigest()


def verify(cmd, control=None, *, runs=DEFAULT_RUNS, delay_ns=DEFAULT_DELAY_NS, first_seed=1, regex=None, timeout=600.0):
    """Run ``cmd`` without and with random delays and compare the outputs."""
    if runs < 1 or delay_ns < 1:
        raise ValueError("runs and the delay must be above 0")
    try:
        pattern = re.compile(regex) if regex is not None else None
    except re.error as exc:
        raise ValueError(f"bad output regex: {exc}") from None
    if pattern is not None and pattern.groups > 1:
        raise ValueError("the output regex takes at most one capture group")
    seeds = list(range(first_seed, first_seed + runs))
    reference = [_run(cmd, 0, 0, pattern, timeout) for _ in range(REFERENCE_RUNS)]
    if "timeout" in reference:
        raise ValueError(f"timed out after {timeout:g} s without delays: {cmd}")
    return analyze({"reference": reference, "jitter": [_run(cmd, s, delay_ns, pattern, timeout) for s in seeds],
                    "control_reference": _run(control, 0, 0, pattern, timeout) if control else None,
                    "control": [_run(control, s, delay_ns, pattern, timeout) for s in seeds] if control else None,
                    "max_delay_ns": delay_ns, "seeds": [seeds[0], seeds[-1]],
                    "commands": {"test": cmd, "control": control}}, prov="measured")


def inspect(path):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")))


def describe(report):
    lines = [f"{report['verdict']}: {report['changed']} of {report['runs']} delayed runs changed the output"]
    if report["control_runs"]:
        lines.append(f"  control: {report['control_changed']} of {report['control_runs']} runs changed")
    if report["verdict"] == "no-race-seen":
        lines.append(f"  a race that shows in more than {100 * report['undetected_rate_max95']:.1f}% of runs is ruled out "
                     "at 95%; a rarer one is not")
    lines.extend(f"  {f['detail']}" for f in report["findings"])
    return "\n".join(lines)
