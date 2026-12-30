"""Verify the ANE vision-decode receipt offline (G26) and write the verdict receipt.

Run with the network namespace removed, as the CI job does:

    sudo unshare --net --setgid="$(id -g)" --setuid="$(id -u)" \
        "$(command -v python3)" -m tools.ci.ane_vision_decode_receipt \
        --require-isolated-network --out out/ane-vision-decode

What the verdict (`coreglass/ane-vision-verify/v1`) proves:

* the CLI `coreglass ane-vision-decode RECEIPT.json --budget-ms 200 --json` exited 0 and its
  report is a `coreglass/ane-vision-decode-report/v1` with `ok`;
* the gates the goal asks for: ANE path, zero CPU fallbacks, mean latency under 200 ms, and the
  machine is the Apple M1 8 GiB VM;
* no outbound call: the child runs inside a network namespace whose interface list is exactly
  ["lo"], and under a tracer that records every non-loopback socket call it makes and aborts it:
  strace's syscall trace of socket/connect/sendto/sendmsg with ENETUNREACH injected (the same
  technique as tools.ci.local_inference_smoke) when strace is installed, otherwise a Python audit
  hook on the child's socket events.

Exit status: 0 when every check holds; 1 when a gate failed or an outbound call was attempted;
2 when the network namespace is not isolated (`--require-isolated-network`) or the receipt is
missing — a receipt that proves nothing must not read as a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "coreglass/ane-vision-verify/v1"
REPORT_SCHEMA = "coreglass/ane-vision-decode-report/v1"
DEFAULT_RECEIPT = REPO / "tests" / "fixtures" / "ane" / "vision-decode-m1-vm.json"
DEFAULT_OUT = Path("out/ane-vision-decode")
DEFAULT_BUDGET_MS = 200.0
OUT_NAME = "ane-vision-decode-verify.json"
CALLS = "socket,connect,sendto,sendmsg"
LOOPBACK_INTERFACES = ["lo"]


def interfaces():
    """Names of the network interfaces this process can see (sorted)."""
    return sorted(name for _, name in socket.if_nameindex())


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _attempts(log):
    """Outbound (IP-family) socket calls the child tried: strace lines of CALLS on AF_INET/AF_INET6.
    AF_UNIX and AF_NETLINK calls are local and not counted."""
    starts = tuple(f"{call}(" for call in CALLS.split(","))
    return [line for line in log.splitlines()
            if ("AF_INET" in line or "AF_INET6" in line) and any(start in line for start in starts)]


# Runs as the traced child: `python -c HOOK_TRACER TRACE.json -- coreglass args...`. The audit hook
# records every socket event on a non-loopback address (or an IP-family socket) and aborts it in
# place, then writes the list to TRACE.json. Standard library only; no C-level tracing needed.
HOOK_TRACER = r'''
import json, socket, sys
out, action = sys.argv[1], sys.argv[2:]
calls = []
def hook(event, args):
    if event == "socket.__new__":
        family = args[1] if len(args) > 1 else None
        if family in (socket.AF_INET, socket.AF_INET6):
            calls.append(f"socket.__new__ family={family}")
            raise OSError("outbound socket blocked by the audit hook")
    elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        addr = args[1] if len(args) > 1 else None
        host = addr[0] if isinstance(addr, tuple) and addr else None
        if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost", ""):
            calls.append(f"{event} {host}")
            raise OSError("outbound call blocked by the audit hook")
    elif event == "socket.getaddrinfo":
        host = args[0]
        if host not in (None, "localhost", "127.0.0.1", "::1"):
            calls.append(f"getaddrinfo {host}")
            raise OSError("name lookup blocked by the audit hook")
sys.addaudithook(hook)
code = 0
try:
    from coreglass.__main__ import main
    main(action)
except SystemExit as exc:
    code = exc.code if isinstance(exc.code, int) else 1
finally:
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"attempts": calls}, handle)
raise SystemExit(code)
'''


def _hook_attempts(text):
    """The aborted outbound events the audit hook recorded, from its TRACE.json."""
    return list(json.loads(text).get("attempts", []))


def child_plain(python, receipt, budget_ms):
    """Run the checker with no tracer: only the namespace can say whether egress was possible."""
    return _child(python, receipt, budget_ms, mode="plain")


def child_traced(python, receipt, budget_ms, trace_path):
    """Run the checker under strace, injecting ENETUNREACH into every socket call of CALLS."""
    return _child(python, receipt, budget_ms, mode="strace", trace_path=Path(trace_path))


def child_hooked(python, receipt, budget_ms, trace_path):
    """Run the checker under a Python audit hook that records and aborts outbound socket events."""
    return _child(python, receipt, budget_ms, mode="hook", trace_path=Path(trace_path))


def _child(python, receipt, budget_ms, *, mode, trace_path=None):
    leaf = ["ane-vision-decode", str(receipt), "--budget-ms", f"{budget_ms:g}", "--json"]
    argv = [python, "-m", "coreglass", *leaf]
    env = dict(os.environ, COREGLASS_AIR_GAPPED="1")
    command = argv
    if mode == "strace":
        command = ["strace", "-f", "--seccomp-bpf", "-q", "-s", "0", "-o", str(trace_path),
                   "-e", "signal=none", "-e", f"trace={CALLS}", "-e", f"inject={CALLS}:error=ENETUNREACH",
                   *argv]
    elif mode == "hook":
        command = [python, "-c", HOOK_TRACER, str(trace_path), *leaf]
    proc = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=120, check=False)
    attempts = None
    if trace_path is not None and trace_path.exists():
        text = trace_path.read_text(encoding="utf-8", errors="replace")
        attempts = _attempts(text) if mode == "strace" else _hook_attempts(text)
    return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr, "attempts": attempts}


def default_child():
    """The real child: strace when it is on PATH (syscall-level), else the Python audit hook."""
    if shutil.which("strace"):
        def run(python, receipt, budget_ms):
            with tempfile.TemporaryDirectory() as tmp:
                return child_traced(python, receipt, budget_ms, Path(tmp) / "trace.log")
        return run, "strace: trace=socket,connect,sendto,sendmsg; inject=ENETUNREACH"
    def run(python, receipt, budget_ms):
        with tempfile.TemporaryDirectory() as tmp:
            return child_hooked(python, receipt, budget_ms, Path(tmp) / "trace.json")
    return run, "python audit hook: socket/connect/sendto/sendmsg/getaddrinfo events"


def verify(receipt=DEFAULT_RECEIPT, *, budget_ms=DEFAULT_BUDGET_MS, seen=None, run=None, trace=None,
           python=None):
    """Check one receipt and return the verdict dict. `seen` is the interface list, `run` a child
    runner (for tests); the defaults probe the live namespace and run the CLI."""
    receipt = Path(receipt)
    if not receipt.is_file():
        raise FileNotFoundError(f"receipt not found: {receipt}")
    if run is None:
        run, trace_text = default_child()
    else:
        trace_text = trace or "injected runner"
    seen = interfaces() if seen is None else list(seen)
    python = python or sys.executable
    result = run(python, receipt, budget_ms)
    attempts = result.get("attempts")
    report = None
    try:
        report = json.loads(result["stdout"])
    except (json.JSONDecodeError, KeyError):
        report = None
    report_ok = isinstance(report, dict) and report.get("schema") == REPORT_SCHEMA and report.get("ok") is True
    checks_map = report.get("checks") if isinstance(report, dict) and isinstance(report.get("checks"), dict) else {}
    isolated = seen == LOOPBACK_INTERFACES
    checks = {
        "exit_zero": result["returncode"] == 0,
        "report_schema": isinstance(report, dict) and report.get("schema") == REPORT_SCHEMA,
        "report_ok": report_ok,
        "ane_path": checks_map.get("ane_path") is True,
        "zero_cpu_fallback": checks_map.get("zero_cpu_fallback") is True,
        "latency_under_budget": checks_map.get("latency_under_budget") is True,
        "m1_8gib_vm": all(checks_map.get(k) is True for k in ("m1", "vm", "memory_8gib")),
        "offline_namespace": isolated,
        "no_outbound_calls": attempts == [],
        "traced": attempts is not None,
    }
    ok = all(checks.values())
    return {
        "schema": SCHEMA,
        "prov": "measured",
        "verified_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ci": {"workflow": os.environ.get("GITHUB_WORKFLOW"), "job": os.environ.get("GITHUB_JOB"),
               "run_id": os.environ.get("GITHUB_RUN_ID")},
        "receipt": {"path": _display_path(receipt), "sha256": _sha256(receipt)},
        "budget_ms": budget_ms,
        "offline": {"isolated_network": isolated, "interfaces": seen, "external_calls": None if attempts is None
                    else len(attempts), "trace": trace_text},
        "checks": checks,
        "report": report,
        "child_stderr_tail": result["stderr"].splitlines()[-5:],
        "ok": ok,
    }


def _display_path(path):
    """The path as the repository sees it when it is inside the checkout, else its name."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return Path(path).name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, metavar="DIR",
                        help="directory for the verdict receipt (default: %(default)s)")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT, metavar="RECEIPT.json",
                        help="the coreglass/ane-vision-decode/v1 receipt to verify")
    parser.add_argument("--budget-ms", type=float, default=DEFAULT_BUDGET_MS, metavar="MS",
                        help="mean latency budget passed to the checker (default: %(default)s)")
    parser.add_argument("--require-isolated-network", action="store_true",
                        help="exit 2 unless the only network interface is lo (run under unshare --net)")
    args = parser.parse_args(argv)

    seen = interfaces()
    if args.require_isolated_network and seen != LOOPBACK_INTERFACES:
        print(f"network isolation required: interfaces are {seen}, expected only {LOOPBACK_INTERFACES} "
              "(run under sudo unshare --net)", file=sys.stderr)
        return 2
    try:
        verdict = verify(args.receipt, budget_ms=args.budget_ms, seen=seen)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / OUT_NAME
    out.write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf-8")
    failed = [name for name, passed in verdict["checks"].items() if not passed]
    print(f"{out}: {'PASS' if verdict['ok'] else 'FAIL'} - receipt {verdict['receipt']['path']} "
          f"({verdict['receipt']['sha256'][:12]}), interfaces {seen}, "
          f"external_calls {verdict['offline']['external_calls']}")
    if failed:
        print("failed checks: " + ", ".join(failed))
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
