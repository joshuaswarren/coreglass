"""ane-energy: the energy of the Neural Engine, CPU, GPU and DRAM of a Mac, read from IOReport without root
(Workbook #334)

macOS keeps energy counters in the "Energy Model" group of IOReport, which a normal user can read. `powermetrics` shows
the same engines and needs root. The probe takes one sample before and one after a wait or a command. It writes nothing.

* Channels nest: cores add up to clusters, and clusters to "CPU Energy". Only the summary channel of each engine is
  used, so nothing is counted twice. The GPU can be there twice, in mJ and in nJ; one of the two is used.
* A chip with two dies has one channel for each die (ANE0_0 and ANE0_1). They are added.
* An engine without a channel is not captured. It is never 0.

An ANE that used no energy is a finding only with `expect_ane`: a model that was meant for the ANE ran somewhere else,
or the counter of this chip does not move. Standard library only.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path

from . import remote
from .bench_receipt import _keys, _text
from .repeatability import _number

SCHEMA = "coreglass/ane-energy/v1"
REPORT_SCHEMA = "coreglass/ane-energy-report/v1"
UNITS = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}
# engine -> names of its summary channels; the first pattern with a match is used, so a total is never added to its parts
ENGINES = {
    "ane": (r"ANE", r"ANE\d+(_\d+)?"),
    "cpu": (r"CPU Energy", r"DIE_\d+_CPU Energy"),
    "gpu": (r"GPU Energy", r"GPU\d+(_\d+)?"),
    "dram": (r"DRAM", r"DRAM\d+(_\d+)?"),
}
LABELS = {"ane": "ANE", "cpu": "CPU", "gpu": "GPU", "dram": "DRAM"}

# Runs on the Mac as `python3 - SECONDS [COMMAND]`.
PROBE = r'''
import ctypes, json, os, platform, subprocess, sys, time
P, U64 = ctypes.c_void_p, ctypes.c_uint64
try:
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")
except OSError:
    sys.exit("no IOReport on this machine: ane-energy reads a Mac that runs macOS")
def sig(lib, name, res, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = res, list(args)
    return fn
UTF8 = 0x08000100
new = sig(cf, "CFStringCreateWithCString", P, P, ctypes.c_char_p, ctypes.c_uint32)
get = sig(cf, "CFStringGetCString", ctypes.c_bool, P, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32)
item = sig(cf, "CFDictionaryGetValue", P, P, P)
count = sig(cf, "CFArrayGetCount", ctypes.c_long, P)
at = sig(cf, "CFArrayGetValueAtIndex", P, P, ctypes.c_long)
group = sig(ior, "IOReportCopyChannelsInGroup", P, P, P, U64, U64, U64)
subscribe = sig(ior, "IOReportCreateSubscription", P, P, P, ctypes.POINTER(P), U64, P)
sample = sig(ior, "IOReportCreateSamples", P, P, P, P)
delta = sig(ior, "IOReportCreateSamplesDelta", P, P, P, P)
name = sig(ior, "IOReportChannelGetChannelName", P, P)
unit = sig(ior, "IOReportChannelGetUnitLabel", P, P)
value = sig(ior, "IOReportSimpleGetIntegerValue", ctypes.c_int64, P, ctypes.c_int32)
def text(ref):
    buf = ctypes.create_string_buffer(256)
    return buf.value.decode("utf-8", "replace").strip() if ref and get(ref, buf, 256, UTF8) else ""
channels, used = group(new(None, b"Energy Model", UTF8), None, 0, 0, 0), P()
sub = subscribe(None, channels, ctypes.byref(used), 0, None) if channels else None
first = sample(sub, used, None) if sub else None
if not first:
    sys.exit("IOReport gave no Energy Model channels")
start, run = time.monotonic(), None
if len(sys.argv) > 2:
    done = subprocess.run(sys.argv[2], shell=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    run = {"command": sys.argv[2], "status": done.returncode}
time.sleep(max(0.0, float(sys.argv[1]) - (time.monotonic() - start)))
last, end = sample(sub, used, None), time.monotonic()
change = delta(first, last, None) if last else None
rows = item(change, new(None, b"IOReportChannels", UTF8)) if change else None
if not rows:
    sys.exit("IOReport gave no second sample")
chip = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
print(json.dumps({"schema": "coreglass/ane-energy/v1", "chip": chip or "unknown", "macos": platform.mac_ver()[0] or "unknown",
    "euid": os.geteuid(), "seconds": end - start, "run": run,
    "channels": [{"name": text(name(r)), "unit": text(unit(r)), "change": value(r, 0)} for r in (at(rows, i) for i in range(count(rows)))]}))
'''


def capture(name, seconds, run=None):
    """One receipt from a Mac: a hosts.toml name, an ssh alias or `local`."""
    if not 0.1 <= seconds <= 3600:
        raise ValueError("--seconds: expected 0.1 to 3600")
    args = [f"{seconds:g}", *([run] if run else [])]
    limit = None if run else seconds + 60  # a command takes as long as it takes
    try:
        done = remote.ssh(remote.resolve(name), "python3 - " + shlex.join(args), PROBE, timeout=limit)
    except subprocess.TimeoutExpired:
        raise ValueError(f"{name}: no answer in {limit:g} s") from None
    if done.returncode or not done.stdout.strip():
        lines = done.stderr.strip().splitlines()
        raise ValueError(f"{name}: " + (lines[-1] if lines else f"the probe ended with status {done.returncode}"))
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        raise ValueError(f"{name}: the answer is not a receipt: {done.stdout.strip()[:80]!r}") from None


def _channels(doc):
    if not isinstance(doc["channels"], list) or not doc["channels"]:
        raise ValueError("channels: expected a non-empty list")
    rows = []
    for i, row in enumerate(doc["channels"]):
        _keys(row, f"channels[{i}]", ("name", "unit", "change"))
        if type(row["change"]) is not int:
            raise ValueError(f"channels[{i}].change: expected a whole number")
        if not isinstance(row["unit"], str):
            raise ValueError(f"channels[{i}].unit: expected a string")  # noqa: TRY004 - the CLI reports ValueError as bad input
        rows.append((_text(row["name"], f"channels[{i}].name"), row["unit"], row["change"]))
    return rows


def _engine(rows, patterns, seconds):
    for pattern in patterns:
        found = [row for row in rows if re.fullmatch(pattern, row[0])]
        if found:
            break
    else:
        return {"joules": None, "watts": None, "step_joules": None, "channels": []}
    for name, unit, _ in found:
        if unit not in UNITS:
            raise ValueError(f"channel {name}: unknown unit {unit!r}, expected {', '.join(UNITS)}")
    joules = sum(change * UNITS[unit] for _, unit, change in found)
    return {"joules": joules, "watts": joules / seconds, "step_joules": max(UNITS[unit] for _, unit, _ in found),
            "channels": [{"name": name, "joules": change * UNITS[unit]} for name, unit, change in found]}


def check(doc, *, expect_ane=False):
    _keys(doc, "receipt", ("schema", "chip", "macos", "euid", "seconds", "channels"), ("run",))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    seconds, run, findings = _number(doc["seconds"], "seconds"), doc.get("run"), []
    if seconds <= 0:
        raise ValueError("seconds: expected more than 0")
    if type(doc["euid"]) is not int:
        raise ValueError("euid: expected a whole number")
    if run is not None:
        _keys(run, "run", ("command", "status"))
        _text(run["command"], "run.command")
        if type(run["status"]) is not int:
            raise ValueError("run.status: expected a whole number")
        if run["status"]:
            findings.append({"kind": "run-failed", "detail": f"the command ended with status {run['status']}: the energy "
                                                             "is not that of a finished run"})
    rows = _channels(doc)
    engines = {key: _engine(rows, patterns, seconds) for key, patterns in ENGINES.items()}
    for key, engine in engines.items():
        back = [c["name"] for c in engine["channels"] if c["joules"] < 0]
        if back:
            findings.append({"kind": "counter-went-back", "detail": f"{', '.join(back)} went back during the window: the "
                                                                    f"{LABELS[key]} energy is not known"})
            engine["joules"] = engine["watts"] = None
    ane = engines["ane"]
    if not ane["channels"]:
        findings.append({"kind": "ane-not-captured", "detail": "no ANE channel in the Energy Model group: the ANE energy is "
                                                               "not known, and it is not 0"})
    elif expect_ane and ane["joules"] == 0:
        findings.append({"kind": "ane-idle", "detail": f"the ANE counter did not move in {seconds:.3g} s: the work ran on "
                                                       "another engine, or the counter of this chip does not count"})
    return {"schema": REPORT_SCHEMA, "prov": "measured", "chip": _text(doc["chip"], "chip"),
            "macos": _text(doc["macos"], "macos"), "root": doc["euid"] == 0, "seconds": seconds, "run": run,
            "expect_ane": expect_ane, "engines": engines, "findings": findings, "ok": not findings}


def inspect(path, *, expect_ane=False):
    return check(json.loads(Path(path).read_text()), expect_ane=expect_ane)


def describe(report):
    lines = [f"{report['chip']}, macOS {report['macos']}: {report['seconds']:.3g} s, read "
             + ("as root" if report["root"] else "without root")]
    if report["run"]:
        first, *rest = report["run"]["command"].strip().splitlines()
        lines.append(f"  command: {first}" + (" …" if rest else ""))
    for key, engine in report["engines"].items():
        label = f"  {LABELS[key]:<5}"
        if engine["joules"] is None:
            lines.append(label + "not captured")
        elif engine["joules"] == 0:
            lines.append(label + f"below one step of the counter ({engine['step_joules']:g} J)")
        else:
            lines.append(label + f"{engine['joules']:.4g} J  {engine['watts']:.4g} W")
    return "\n".join(lines + [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]])
