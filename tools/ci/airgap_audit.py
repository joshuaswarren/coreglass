"""Egress audit for Coreglass's air-gapped mode: a JSON receipt of the external calls it made.

`COREGLASS_AIR_GAPPED=1` refuses every outbound HTTP address before a byte moves
(`coreglass/airgap.py`). This audit checks that from the outside. Each scenario drives a
Coreglass entry point that would otherwise leave the machine, in a child process whose Python
audit hook watches every socket event: an event whose address is not loopback is recorded as an
external call and aborted in place, so nothing leaves even when a guard is missing. A control
run with the guard off repeats three deliberate attempts, which the hook must record — a receipt
that cannot see egress proves nothing.

    python3 -m tools.ci.airgap_audit --out out/airgap-audit-receipt.json

Scope: the hook sees the Python socket and process events of the audited process itself. A socket
opened in C and a process spawned by a scenario are not traced — a spawn is recorded and refused
instead, so it cannot hide — which is why the CI job also runs inside an empty network namespace
and passes `--require-isolated-network`.

Exit status: 0 when the receipt lists no external call, 2 when the audit could not see egress or
ran without the network isolation `--require-isolated-network` asks for (a receipt that proves
nothing must not read as a pass), 1 when Coreglass attempted an external call or a scenario was
not refused. The CI job `airgap_audit_coreglass` publishes the receipt.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = "coreglass/airgap-audit-receipt/v1"
JOB = "airgap_audit_coreglass"
ENV = "COREGLASS_AIR_GAPPED"
REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path("out/airgap-audit-receipt.json")
OUTBOUND_API = "https://huggingface.co/api/models/org/model"
OUTBOUND_WEIGHTS = "https://huggingface.co/org/model/resolve/main/model.safetensors"
OUTBOUND_APP = "https://gpu-box.example:8777"
TEST_NETWORK = "198.51.100.7"  # RFC 5737 documentation range: routable-looking, never a real host
SCOPE = ("the Coreglass-side entry points that coreglass.airgap guards, each in a child process "
         "whose Python audit hook sees its socket connects, sends and name lookups; a socket "
         "opened in C is not traced and a process it spawns is refused, so the network namespace "
         "is the backstop, and servestep runs on the target as its own process and is out of "
         "scope. external_calls counts the scenarios only: the control's own deliberate attempts "
         "are listed under detector_control")


class EgressDetected(RuntimeError):
    """Raised by the audit hook in place of an external call, so no byte leaves the machine."""


class Untraceable(RuntimeError):
    """Raised by the audit hook when a scenario starts a process the audit cannot watch."""


class Refused(Exception):
    """The CLI refused the request: argparse printed the air-gap refusal and exited non-zero."""


class NotRefused(Exception):
    """The CLI exited without an air-gap refusal, so the scenario is not evidence of anything."""


def _text(value):
    """A host as text, or None when it is not a name or an address."""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    return None


def _host(address):
    """The host of a socket address, or None when it is not an (host, port) pair."""
    if isinstance(address, tuple) and address:
        return _text(address[0])
    return None  # an AF_UNIX path, a connected socket, or something this audit does not read


def _is_loopback(host):
    """The guard's own definition of local: `coreglass.airgap.is_loopback`, failing closed."""
    from coreglass import airgap

    try:
        return airgap.is_loopback(f"http://[{host}]/" if ":" in host else f"http://{host}/")
    except ValueError:
        return False


def _checkout():
    """The commit this checkout is at, and whether tracked files differ from it; None when git cannot say."""
    def git(*args):
        try:
            proc = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD") or None, "modified": None if status is None else bool(status)}


def _interfaces():
    return sorted(name for _, name in socket.if_nameindex())


class Tracer:
    """Records every socket event of the process; an external one is aborted in place."""

    ADDRESS_EVENTS = ("socket.connect", "socket.sendto", "socket.sendmsg")
    # the address of a reverse lookup is its only argument; the forward ones take the host first
    REVERSE = "socket.getnameinfo"
    RESOLVERS = ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr")
    # A child process would not carry the hook, so its sockets would go unseen: refuse the spawn.
    SPAWNS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty")

    def __init__(self):
        self.events = []
        self.untraceable = []

    def hook(self, event, args):
        if event in self.SPAWNS:
            entry = {"event": event, "target": _text(args[0] if args else None)}
            self.untraceable.append(entry)
            raise Untraceable(f"{event} {entry['target']}")
        if not event.startswith("socket."):
            return
        entry = {"event": event, "target": None, "external": False}
        if event in self.ADDRESS_EVENTS:
            entry["target"] = _host(args[1] if len(args) > 1 else None)
            entry["external"] = entry["target"] is not None and not _is_loopback(entry["target"])
        elif event == self.REVERSE:
            entry["target"] = _host(args[0] if args else None)
            entry["external"] = entry["target"] is not None and not _is_loopback(entry["target"])
        elif event in self.RESOLVERS:
            entry["target"] = _text(args[0]) if args else None
            entry["external"] = entry["target"] is not None and not _is_loopback(entry["target"])
        elif event == "socket.__new__":
            family = args[1] if len(args) > 1 else None
            if family == socket.AF_INET:
                entry["target"] = "AF_INET"
            elif family == socket.AF_INET6:
                entry["target"] = "AF_INET6"
            else:
                entry["target"] = str(family)
            entry["ip_socket"] = family in (socket.AF_INET, socket.AF_INET6)
        else:
            return
        self.events.append(entry)
        if entry["external"]:
            raise EgressDetected(f"{event} to {entry['target']}")

    def install(self):
        sys.addaudithook(self.hook)

    @property
    def external(self):
        return [entry for entry in self.events if entry["external"]]

    @property
    def ip_sockets(self):
        return [entry for entry in self.events if entry.get("ip_socket")]


def _cli(argv):
    """Run the real CLI in this process; its air-gap refusal is an argparse error and exit 2."""
    from coreglass import __main__ as cli

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        try:
            cli.main(argv)
        except SystemExit as exc:
            message = stderr.getvalue().strip()
            if exc.code and "air-gapped" in message:
                raise Refused(f"{' '.join(argv)}: {message}") from None
            raise NotRefused(f"{' '.join(argv)}: exited {exc.code} without an air-gap refusal: {message}") from None
    return {"argv": argv}


def scenario_hf_forensics():
    """The Hugging Face API audit, which would fetch a repo's model card and tree."""
    from coreglass import hf_forensics

    hf_forensics.audit("org/model")


def scenario_range_health():
    """The Range probe, which would read a byte window of a remote weight file."""
    from coreglass import range_health

    range_health.http_fetch_range(OUTBOUND_WEIGHTS, 0, 15)


def scenario_mtp_audit():
    """The MTP head audit, which would read byte ranges of a .gguf on a server."""
    from coreglass import mtp_audit

    mtp_audit._Remote(budget=1).get(OUTBOUND_WEIGHTS, 0, 15)


def scenario_export_live_state():
    """The live view's export, which would read /api/state from a remote app."""
    from coreglass import export

    export.live_state(OUTBOUND_APP)


def scenario_tensor_xray():
    """The Hugging Face weight-header inspector, which would read an index and tensor prefixes."""
    from coreglass import tensor_xray

    tensor_xray.inspect("org/model", "model.safetensors")


def scenario_cli_audit_hf():
    """`coreglass xray --audit-hf`, the whole CLI path around the API audit."""
    return _cli(["xray", "--audit-hf", "org/model", "--json"])


def scenario_cli_audit_range():
    """`coreglass xray --audit-range`, the whole CLI path around the Range probe."""
    return _cli(["xray", "--audit-range", OUTBOUND_WEIGHTS, "--json"])


SCENARIOS = {
    "hf_forensics.audit": scenario_hf_forensics,
    "range_health.http_fetch_range": scenario_range_health,
    "mtp_audit._Remote.get": scenario_mtp_audit,
    "export.live_state": scenario_export_live_state,
    "tensor_xray.inspect": scenario_tensor_xray,
    "cli xray --audit-hf": scenario_cli_audit_hf,
    "cli xray --audit-range": scenario_cli_audit_range,
}


def scenario_control():
    """Guard off: three deliberate attempts to leave the machine, each of which must be recorded."""
    import urllib.request

    def connect():
        socket.create_connection((TEST_NETWORK, 80), timeout=1)

    def resolve():
        socket.getaddrinfo("huggingface.co", 443)

    def fetch():
        urllib.request.urlopen(OUTBOUND_API, timeout=1)

    attempts = {"connect": connect, "getaddrinfo": resolve, "urlopen": fetch}
    detected = []
    for label, call in attempts.items():
        try:
            call()
        except EgressDetected:
            detected.append(label)
        except OSError:
            pass  # never reached while the hook works; an attempt the hook let through is a blind spot
    return {"attempts": list(attempts), "detected": detected}


CONTROL = "detector_control"


def _record(name):
    return {"name": name, "refused": False, "outcome": "returned", "message": None, "detail": {},
            "external_calls": [], "ip_sockets_opened": 0, "untraceable": [], "events": [],
            "interfaces": _interfaces()}


def run_child(name, record_path):
    """One scenario in this process, under the audit hook; the record is written either way."""
    from coreglass import airgap

    tracer = Tracer()
    tracer.install()
    record = _record(name)
    try:
        detail = (scenario_control if name == CONTROL else SCENARIOS[name])()
        record["detail"] = detail or {}
    except (airgap.AirGapBlocked, Refused) as exc:
        record.update(refused=True, outcome="refused", message=str(exc))
    except (EgressDetected, NotRefused, Untraceable) as exc:
        record.update(outcome="not-refused", message=str(exc))
    except Exception as exc:  # a scenario that fails another way is not evidence of a refusal
        record.update(outcome="error", message=f"{type(exc).__name__}: {exc}")
    record["external_calls"] = tracer.external
    record["ip_sockets_opened"] = len(tracer.ip_sockets)
    record["untraceable"] = tracer.untraceable
    record["events"] = tracer.events
    Path(record_path).write_text(json.dumps(record, indent=1))
    return record


def _spawn(name, record_path, air_gapped):
    """Run one scenario in a child process; a child that wrote no record is a failed scenario."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    if air_gapped:
        env[ENV] = "1"
    else:
        env.pop(ENV, None)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "tools.ci.airgap_audit", "--scenario", name, "--record", str(record_path)],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=180, check=False)
    except subprocess.TimeoutExpired:
        # a hung child is a failed scenario, and the receipt is still written
        record = _record(name)
        record.update(outcome="child-failed", message="the audit child did not finish in 180 s")
        return record
    if not Path(record_path).exists():
        record = _record(name)
        record.update(outcome="child-failed",
                      message=f"the audit child wrote no record (exit {proc.returncode}): {proc.stderr.strip()[:400]}")
        return record
    return json.loads(Path(record_path).read_text())


def _receipt(scenarios, control, interfaces, require_isolated_network, air_gapped):
    """Judge the scenario records: any external call, or any scenario the guard let through, fails."""
    only_loopback = interfaces == ["lo"]
    children = [record.get("interfaces", []) for record in [*scenarios, control]]
    children_only_loopback = all(names == ["lo"] for names in children)
    external = [{"scenario": record["name"], **entry} for record in scenarios for entry in record["external_calls"]]
    attempted = control["detail"].get("attempts", [])
    detected = control["detail"].get("detected", [])
    control_ok = (control.get("outcome") == "returned" and bool(attempted)
                  and sorted(detected) == sorted(attempted))
    failures = []
    for record in scenarios:
        if record["external_calls"]:
            failures.append(f"{record['name']}: {len(record['external_calls'])} external call(s)")
        if record["untraceable"]:
            failures.append(f"{record['name']}: started a process the audit cannot trace ({record['untraceable']})")
        if not record["refused"]:
            failures.append(f"{record['name']}: not refused in air-gapped mode ({record['outcome']}: {record['message']})")
    if not control_ok:
        failures.append(f"the audit saw only {detected or 'none'} of the control attempts {attempted or 'none'}")
    if require_isolated_network and not (only_loopback and children_only_loopback):
        failures.append(f"network isolation required, but the interfaces are {interfaces} "
                        f"and the children saw {children}")
    return {
        "schema": SCHEMA,
        "job": JOB,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "air_gapped": {ENV: "1" if air_gapped else None},
        "scope": SCOPE,
        "isolation": {"interfaces": interfaces, "only_loopback": only_loopback,
                      "children_only_loopback": children_only_loopback,
                      "required": require_isolated_network},
        "external_calls": len(external),
        "external_call_list": external,
        "scenarios": scenarios,
        "detector_control": {"attempts": attempted, "detected": detected, "ok": control_ok,
                             "events": control.get("events", [])},
        "verdict": "pass" if not failures else "fail",
        "failures": failures,
    }


def exit_code(receipt):
    """0 for a receipt with no external call; 2 when the audit proves nothing; 1 on egress or no refusal."""
    isolation = receipt["isolation"]
    if not receipt["detector_control"]["ok"] or (isolation["required"] and not (
            isolation["only_loopback"] and isolation["children_only_loopback"])):
        return 2
    if receipt["external_calls"] or any(not record["refused"] or record.get("untraceable")
                                        for record in receipt["scenarios"]):
        return 1
    return 0 if receipt["verdict"] == "pass" else 2


def audit(out=DEFAULT_OUT, require_isolated_network=False, air_gapped=True):
    """Run every scenario and the control, write the receipt, and return it.

    `air_gapped=False` is the negative control of the audit itself: the scenarios then run with
    the guard off, the hook aborts each attempt in place, and the receipt must fail."""
    out = Path(out)
    out.unlink(missing_ok=True)  # an interrupted run must not leave an earlier pass behind
    checkout = _checkout()
    scenarios = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in SCENARIOS:
            scenarios.append(_spawn(name, Path(tmp) / f"{name.replace(' ', '_')}.json", air_gapped=air_gapped))
        control = _spawn(CONTROL, Path(tmp) / "control.json", air_gapped=False)
    receipt = _receipt(scenarios, control, _interfaces(), require_isolated_network, air_gapped) | checkout
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT), metavar="RECEIPT.json",
                        help="where to write the JSON receipt (default: %(default)s)")
    parser.add_argument("--require-isolated-network", action="store_true",
                        help="fail when the process is not in a network namespace with loopback only")
    parser.add_argument("--guard-off", action="store_true",
                        help="negative control of the audit itself: run the scenarios with the guard off, "
                             "which must be reported as egress and fail")
    parser.add_argument("--scenario", choices=[*SCENARIOS, CONTROL], help=argparse.SUPPRESS)
    parser.add_argument("--record", metavar="PATH", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.scenario:
        run_child(args.scenario, args.record)
        return 0

    receipt = audit(args.out, args.require_isolated_network, air_gapped=not args.guard_off)
    for record in receipt["scenarios"]:
        print(f"{record['name']}: refused={record['refused']} external_calls={len(record['external_calls'])}", flush=True)
    print(f"detector control: {len(receipt['detector_control']['detected'])} of "
          f"{len(receipt['detector_control']['attempts'])} deliberate attempts recorded", flush=True)
    print(f"{JOB}: external_calls={receipt['external_calls']} verdict={receipt['verdict']} "
          f"receipt={args.out}", flush=True)
    for failure in receipt["failures"]:
        # One line each: a line break would end the annotation, and could start a workflow command.
        print(f"::error::{' '.join(failure.split())}", flush=True)
    return exit_code(receipt)


if __name__ == "__main__":
    raise SystemExit(main())
