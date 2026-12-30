#!/usr/bin/env python3
"""G26: gate the desktop Apply receipt on the offline M1 8 GiB VM.

`tools.ci.action_loop_budget` measures and gates a run of the desktop action loop
(`coreglass.action_loop.measure`: the p95 of the turns, the peak RAM of the process tree,
and a click that landed where OCR pointed). This runs that harness on the target VM and
adds the two gates a hosted container cannot make:

  the machine  Apple M1 CPU IDs on every vCPU and exactly 8 GiB of guest RAM, read from the
               device tree of the QEMU virt guest (-cpu host -m 8G) — never MemTotal, which
               is smaller than the configured memory and proves nothing
  the network  zero outbound connect or send attempts by the display and every desktop child:
               `strace -f` watches socket, connect, sendto, sendmsg and sendmmsg of the whole
               tree (glibc `send()` is the `sendto` syscall on Linux) and joins strace's
               `<unfinished ...>`/`<... resumed>` halves so an address on either half is read;
               the tool also refuses to run with any interface but loopback, so the run itself
               is offline and the trace proves the desktop tried nothing else. Socket opens are
               recorded, not gated: xdpyinfo opens AF_INET sockets for glibc's address-family
               probe without connecting, and an unconnected socket cannot leave a namespace

Exit codes follow the budget harness: 0 under every gate, 1 when a gate is broken, 2 when the
run could not happen or the audit proves nothing. `--control` is the audit's negative control:
one deliberate connect to an RFC 5737 address that the trace must record and that the network
namespace must refuse — an audit that cannot see the attempt must not read as a pass.
"""

from __future__ import annotations

import argparse
import fnmatch
import ipaddress
import json
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coreglass import action_loop  # the run gate (analyze_run) lives in the package

REPO = Path(__file__).resolve().parents[2]
RUN_SCHEMA = "coreglass/action-loop-run/v1"
CONTROL_SCHEMA = "coreglass/action-loop-m1-control/v1"
RECEIPT_NAME = "m1-desktop-action-loop.json"
CONTROL_NAME = "egress-control.json"
TRACE_NAME = "network.trace"
DEFAULT_TURNS = 30
# The hosted smoke is not the machine the budget is about: its host is bigger, so its own
# machine budget is relaxed and the receipt says target "smoke". The p95 and RAM gates hold.
SMOKE_BUDGETS = {"cpus": 64.0, "memory_bytes": 64 * 1024**3}
# The desktop tree of a run: the harness and its tkinter target, the display, and the
# capture, OCR and click children. "python*" matches python3, python3.12 and friends.
DESKTOP_PROGRAMS = ("python*", "Xvfb", "xdotool", "scrot", "tesseract", "xdpyinfo")
TRACE_SYSCALLS = "trace=socket,connect,sendto,sendmsg,sendmmsg,execve"
# The harness's own gate the wrapper passes on: on the smoke the host is bigger, so the
# machine budget is relaxed there exactly as in the wrapper's re-gate.
SMOKE_CHILD_BUDGETS = ["--cpus", "64", "--memory-bytes", str(64 * 1024**3)]
# The control connect goes to the RFC 5737 documentation range: routable-looking, never a
# real host, so even without a namespace nothing is reached and nothing answers.
CONTROL_TARGET = "198.51.100.7"
CONTROL_CHILD = """\
import socket
try:
    socket.create_connection(("198.51.100.7", 443), timeout=5).close()
except OSError:
    raise SystemExit(0)  # the namespace refused the connect, as it must
raise SystemExit(3)      # the connect succeeded: nothing here is isolated
"""


def m1_vm(cpuinfo=Path("/proc/cpuinfo"), tree=Path("/sys/firmware/devicetree/base")):
    """Require guest-visible M1 cores and configured RAM, not a label or rounded MemTotal."""
    arch = platform.machine()
    cpus = cpuinfo.read_text().strip().split("\n\n")
    # Linux arch/arm64/include/asm/cputype.h: Apple M1 Icestorm and Firestorm.
    parts = set()
    for cpu in cpus:
        fields = dict(re.findall(r"^(CPU implementer|CPU part)\s*:\s*(\S+)", cpu, re.M))
        if (
            arch != "aarch64"
            or fields.get("CPU implementer") != "0x61"
            or fields.get("CPU part") not in {"0x022", "0x023"}
        ):
            raise ValueError("expected Apple M1 CPU IDs on every vCPU")
        parts.add(fields["CPU part"])

    if b"linux,dummy-virt" not in (tree / "compatible").read_bytes().split(b"\0"):
        raise ValueError("expected a QEMU virt guest")
    # virt uses two 32-bit cells each for base and size, in device-tree byte order.
    for key in ("#address-cells", "#size-cells"):
        if int.from_bytes((tree / key).read_bytes(), "big") != 2:
            raise ValueError("unexpected guest memory layout")
    ram = sum(
        size for reg in tree.glob("memory@*/reg") for _, size in struct.iter_unpack(">QQ", reg.read_bytes())
    )
    if ram != 8 * 1024**3:
        raise ValueError(f"expected exactly 8 GiB guest RAM, got {ram} bytes")
    return {
        "arch": arch,
        "cpu": "Apple M1",
        "cpu_parts": sorted(parts),
        "vm": "linux,dummy-virt",
        "configured_ram_bytes": ram,
        "ram_source": "device-tree memory@*/reg",
    }


EXECV = re.compile(r"^(\d+)\s+execve\(\"([^\"]+)\"", re.M)
SOCKET = re.compile(r"^(\d+)\s+socket\(", re.M)
FAMILY = re.compile(r"\bsocket\(([^,\s]+)")
# strace splits a syscall into `<unfinished ...>` and `<... resumed>` lines when it is
# interrupted, and the address may land on either half: join the two halves first.
UNFINISHED = re.compile(r"^(\d+)\s+([a-z_0-9]+)\((.*)<unfinished \.\.\.>$")
RESUMED = re.compile(r"^(\d+)\s+<\.\.\. ([a-z_0-9]+) resumed>(.*)$")
# A helper that exits cleanly can still be missing from a truncated trace: every PID that
# did work must also be seen finishing, by exit status or by the signal that killed it.
DONE = re.compile(r"^(\d+)\s+(?:\+\+\+ exited with \d+ \+\+\+|\+\+\+ killed by SIG\w+ \+\+\+)", re.M)
CALL = re.compile(r"^(\d+)\s+(connect|sendto|sendmsg|sendmmsg)\(")
# Where a wire address can hide in the arguments: inet_addr("1.2.3.4") and inet_pton(AF_INET6, "addr").
TARGET = re.compile(r'inet_addr\("([^"]+)"\)|inet_pton\(AF_INET6?,\s*"([^"]+)"\)')
# Socket families that never leave the machine: the X display and kernel IPC.
LOCAL_FAMILIES = ("AF_UNIX", "AF_NETLINK")


def _loopback(host):
    """True for a loopback literal; an address that will not parse counts as outbound."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _logical_lines(trace):
    """One line per syscall, with strace's `<unfinished ...>`/`<... resumed>` halves joined."""
    pending = {}
    for line in trace.splitlines():
        started = UNFINISHED.match(line)
        if started:
            pending[started.group(1)] = (started.group(2), started.group(3))
            continue
        resumed = RESUMED.match(line)
        if resumed:
            held = pending.pop(resumed.group(1), None)
            if held and held[0] == resumed.group(2):
                yield f"{resumed.group(1)} {held[0]}({held[1]}{resumed.group(3)}"
                continue
        yield line
    for pid, (name, first) in pending.items():
        yield f"{pid} {name}({first}"


def analyze_trace(trace, required=DESKTOP_PROGRAMS, display_socket=True):
    """Programs, socket activity and outbound connect/send attempts in the strace of the tree."""
    lines = list(_logical_lines(trace))
    joined = "\n".join(lines) + "\n"
    execs = EXECV.findall(joined)
    programs = {Path(path).name for _, path in execs}
    missing = [pattern for pattern in required
               if not any(fnmatch.fnmatch(name, pattern) for name in programs)]
    started = {pid for pid, _ in execs} | set(SOCKET.findall(joined))
    finished = set(DONE.findall(joined))
    if missing or not started or not started <= finished:
        raise ValueError(f"missing desktop process trace or completion: {', '.join(missing)}")
    opens = FAMILY.findall(joined)
    if display_socket and not any("AF_UNIX" in family for family in opens):
        raise ValueError("no display socket in trace")
    external = []
    for line in lines:
        call = CALL.match(line)
        if not call:
            continue
        targets = [host for pair in TARGET.findall(line) for host in pair if host]
        if targets and any(not _loopback(host) for host in targets):
            external.append({"pid": int(call.group(1)), "syscall": call.group(2), "targets": targets})
    # Socket opens are evidence only: xdpyinfo's libc address-family probe opens AF_INET
    # sockets without ever connecting, and a socket that is never connected or sent on cannot
    # carry anything out of a loopback-only namespace. An attempt to connect or send does gate.
    return {
        "programs": sorted(programs),
        "socket_opens": len(opens),
        "nonlocal_socket_opens": sum(family not in LOCAL_FAMILIES for family in opens),
        "inet_socket_opens": sum(family.startswith("AF_INET") for family in opens),
        "external_calls": external,
    }


def network_audit(analysis, interfaces):
    """The receipt's evidence of what the trace watched and what it counted."""
    return {
        "method": f"strace -f {TRACE_SYSCALLS.removeprefix('trace=')}",
        "scope": "the display and every desktop child",
        "interfaces": sorted(interfaces),
        "socket_calls": analysis["socket_opens"],
        "nonlocal_socket_opens": analysis["nonlocal_socket_opens"],
        "inet_socket_opens": analysis["inet_socket_opens"],
        "execve": analysis["programs"],
    }


def loopback_only():
    """The names of the live interfaces; anything but loopback refuses the run."""
    live = sorted(name for _, name in socket.if_nameindex())
    if live != ["lo"]:
        raise ValueError("expected only loopback; run under unshare --net")
    return live


def _trace_cmd(trace, child):
    # --seccomp-bpf keeps the traced syscalls from costing a round trip each; the -e filters
    # keep the trace to the network evidence and the programs. Signals are NOT suppressed:
    # a process the harness terminates (its window, Xvfb) only shows `+++ killed by SIGTERM +++`
    # in the trace, and that line is how the completion check sees it finish.
    return ["strace", "-f", "--seccomp-bpf", "-q", "-e", TRACE_SYSCALLS, "-s", "200",
            "-o", str(trace), *child]


def _keep(out, trace):
    """Keep the trace for diagnosis even when the run failed before a receipt existed."""
    if trace.exists():
        Path(out).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(trace, Path(out) / TRACE_NAME)


def _run_traced(trace, child, timeout):
    return subprocess.run(_trace_cmd(trace, child), cwd=REPO,
                          env={**os.environ, "COREGLASS_AIR_GAPPED": "1"},
                          stdin=subprocess.DEVNULL, check=False, timeout=timeout)


def budget_child(turns, run_json, image, smoke=False):
    """The measured run: the budget harness on its own display, receipt to a file."""
    budgets = SMOKE_CHILD_BUDGETS if smoke else []
    return [sys.executable, "-m", "tools.ci.action_loop_budget", "--text", "Apply",
            "--turns", str(turns), "--warmup", "2", "--image", str(image), "--out", str(run_json),
            *budgets]


def run(out, turns=DEFAULT_TURNS, smoke=False, control=False):
    """Measure on this machine, audit the trace, write the receipt; exit 0 only when it gates."""
    live = loopback_only()
    out = Path(out)
    if control:
        return control_run(out, live)
    machine = {"arch": platform.machine()} if smoke else m1_vm()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        run_json, trace = Path(tmp) / "run.json", Path(tmp) / TRACE_NAME
        try:
            proc = _run_traced(trace, budget_child(turns, run_json, out.resolve() / "screen.png", smoke),
                               timeout=120 + 30 * turns)
        except subprocess.SubprocessError:
            _keep(out, trace)
            raise
        if proc.returncode == 2:
            _keep(out, trace)
            print("action-loop-m1: the run could not happen, no receipt", file=sys.stderr)
            return 2
        if proc.returncode not in (0, 1):
            _keep(out, trace)
            raise ValueError(f"the measured run exited {proc.returncode}")
        try:
            receipt = json.loads(run_json.read_text())
            receipt["screen"] = Path(receipt["screen"]).name  # no private paths in the receipt
            analysis = analyze_trace(trace.read_text())
        except Exception:
            _keep(out, trace)  # a blind trace is diagnosed from the trace, not from nothing
            raise
        receipt["external_network_calls"] = len(analysis["external_calls"])
        receipt["network_audit"] = network_audit(analysis, live)
        receipt["vm"] = machine
        receipt["target"] = "smoke" if smoke else "m1-8g-vm"
        report = action_loop.analyze_run(receipt, **(SMOKE_BUDGETS if smoke else {}))
        receipt["gate"] = {key: report[key] for key in ("turns", "p50_ms", "p95_ms", "max_ms",
                                                        "peak_rss_bytes", "lost_clicks", "failed_turns",
                                                        "findings", "budgets", "ok")}
        receipt["ok"] = report["ok"] and not analysis["external_calls"]
        (out / TRACE_NAME).write_text(trace.read_text())
        (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1) + "\n")
    print(action_loop.markdown_run(report))
    print(f"outbound network calls: {receipt['external_network_calls']} "
          f"(strace of the whole desktop tree, interfaces {', '.join(live)}, "
          f"{receipt['network_audit']['inet_socket_opens']} IP sockets opened)")
    return 0 if receipt["ok"] else 1


def control_run(out, live):
    """One deliberate outbound connect: the namespace must refuse it, the trace must record it."""
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / TRACE_NAME
        try:
            proc = _run_traced(trace, [sys.executable, "-c", CONTROL_CHILD], timeout=60)
        except subprocess.SubprocessError:
            _keep(out, trace)
            raise
        _keep(out, trace)
        if proc.returncode == 3:
            raise ValueError("the control connect succeeded: the network is not isolated")
        if proc.returncode != 0:
            raise ValueError(f"the control child exited {proc.returncode}")
        analysis = analyze_trace(trace.read_text(), required=("python*",), display_socket=False)
        detected = bool(analysis["external_calls"])
        receipt = {
            "schema": CONTROL_SCHEMA, "prov": "measured",
            "control": {"target": f"{CONTROL_TARGET}:443", "connect_refused": True,
                        "detected": detected, "calls": analysis["external_calls"]},
            "external_network_calls": len(analysis["external_calls"]),
            "network_audit": network_audit(analysis, live),
            "ok": detected,
        }
        (out / CONTROL_NAME).write_text(json.dumps(receipt, indent=1) + "\n")
        if not detected:
            print("the egress audit saw no attempt: a receipt like that proves nothing", file=sys.stderr)
            return 2
        print(f"control: the deliberate connect to {CONTROL_TARGET}:443 was counted "
              f"({receipt['external_network_calls']} call) and refused by the namespace")
        return 1  # the control's expected verdict, like the airgap audit's negative control


def main(argv=None):
    parser = argparse.ArgumentParser(prog="action-loop-m1", description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True,
                        help="new directory for the receipt, the trace and the last screen")
    parser.add_argument("--turns", type=int, default=DEFAULT_TURNS, metavar="N",
                        help=f"turns the p95 is taken over (default: {DEFAULT_TURNS})")
    parser.add_argument("--smoke", action="store_true",
                        help="hosted exercise of the same gates; the receipt says target=smoke, never M1")
    parser.add_argument("--control", action="store_true",
                        help="negative control: one deliberate outbound connect the trace must record (exits 1)")
    args = parser.parse_args(argv)
    if not args.control and args.turns < action_loop.MIN_TURNS:
        parser.error(f"--turns must be {action_loop.MIN_TURNS} or more: one fast turn is not a p95")
    try:
        sys.exit(run(args.out, args.turns, args.smoke, args.control))
    except (OSError, ValueError, subprocess.SubprocessError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
