"""macOS silent-throttle evidence for ABBA/reference runs (Workbook #224).

`thermal = nominal` is not proof of full clocks: Apple CLPC can pull GPU
clocks and PMU speed limits while the OS still reports a nominal thermal
state, so a rep measured mid-sag looks clean in the ledger. The probe below
is a read-only shell fragment run on the Mac (over ``remote.ssh``, or on the
local host); it emits a CGT_BEGIN/CGT_END key=value block covering the pmset
speed limits and thermlog tail, the power source and AC adapter wattage, and
whatever unprivileged ioreg exposes for GPU activity. ``analyze`` turns the
samples into findings; anything unreadable stays an explicit unknown — never
a fabricated zero, per the anti-fabrication rule.
"""

import re

from . import remote

# Read-only, unprivileged probes only (AGENTS.md: the sampler needs no root —
# powermetrics is deliberately absent and reads as "not captured"; the IOReport
# energy counters need no root and have their own command, `ane-energy`).
PROBE = r"""echo CGT_BEGIN
sysctl -n kern.thermalPressureLevel 2>/dev/null | sed 's/^/thermal_pressure=/'
pmset -g therm 2>/dev/null | grep -oE '(CPU_Scheduler_Limit|CPU_Available_CPUs|CPU_Speed_Limit)[ =]+[0-9]+' | sed -E 's/[ =]+/=/'
pmset -g thermlog 2>/dev/null | tail -40 | grep -E '^[0-9]{2}/' | sed 's/^/thermlog: /'
pmset -g ps 2>/dev/null | sed -n "s/^Now drawing from '\(.*\)'/power_source=\1/p"
pmset -g adapter 2>/dev/null | grep -oE '[0-9]+ ?W' | head -1 | sed -E 's/ ?W//; s/^/ac_watts=/'
ioreg -rc AppleSmartBattery -d1 2>/dev/null | grep -oE '"Watts"=[0-9]+' | head -1 | sed 's/.*=//; s/^/battery_watts=/'
ioreg -r -d 1 -c IOAccelerator 2>/dev/null | grep -oE '"Device Utilization %"=[0-9]+' | head -1 | sed 's/.*=//; s/^/gpu_util=/'
ioreg -l -w0 -c IOAccelerator 2>/dev/null | grep -ioE '"[a-z_ ]*(clock|mhz|hz)[a-z_ ]*"=[0-9.]+' | head -4 | sed 's/^/clock:/'
echo CGT_END"""

SPEED_LIMIT_FULL = 100
# kern.thermalPressureLevel is 0-100; NSProcessInfo calls < ~30 "nominal".
NOMINAL_PRESSURE_MAX = 30
GPU_CLOCK_DROP_RATIO = 0.85   # a >15% clock sag at nominal thermal is the silent-CLPC signature
AC_SAG_RATIO = 0.80           # >20% adapter-wattage sag between samples
_KEY = {"cpu_scheduler_limit": "cpu_scheduler_limit",
        "cpuscheduler_limit": "cpu_scheduler_limit",
        "cpu_available_cpus": "cpu_available",
        "cpu_speed_limit": "cpu_speed_limit",
        "thermal_pressure": "thermal_pressure",
        "power_source": "power_source",
        "ac_watts": "ac_watts",
        "battery_watts": "battery_watts",
        "gpu_util": "gpu_util"}
# What `analyze` judges. A thermal state alone says nothing about a throttle that hides behind it.
EVIDENCE = ("cpu_speed_limit", "cpu_scheduler_limit", "thermlog", "power_source", "ac_watts", "gpu_mhz")
_CLOCK_KEY = re.compile(r'"?([a-z_ ]*(?:clock|mhz|hz)[a-z_ ]*)"?=([0-9.]+)', re.I)
_THERMLOG_ROW = re.compile(
    r"^(\d{2}/\d{2}/\d{2,4})\s+(\d{1,2}:\d{2}:\d{2})\s+(\d+)\s+(\d+)\s+(\d+)")


def parse_thermlog(text) -> list[dict]:
    """pmset -g thermlog rows -> {stamp, cpu_scheduler_limit, cpu_available, cpu_speed_limit}."""
    rows = []
    for ln in str(text).splitlines():
        m = _THERMLOG_ROW.search(ln.strip())
        if m:
            rows.append({"stamp": f"{m[1]} {m[2]}",
                         "cpu_scheduler_limit": int(m[3]),
                         "cpu_available": int(m[4]),
                         "cpu_speed_limit": int(m[5])})
    return rows


def parse_probe(text) -> dict:
    """One probe block -> a sample dict. A non-probe payload parses to {} —
    an unreadable probe is unknown evidence, never a clean sample."""
    text = str(text)
    if "CGT_BEGIN" in text:
        text = text.split("CGT_BEGIN")[-1].split("CGT_END")[0]
    elif "=" not in text:
        return {}
    out = {"thermlog": []}
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith("thermlog:"):
            out["thermlog"] += parse_thermlog(ln[len("thermlog:"):])
            continue
        if ln.startswith("clock:"):
            m = _CLOCK_KEY.search(ln[len("clock:"):])
            if m:
                key = m[1].strip().lower().replace(" ", "_")
                if "gpu" in key:
                    out["gpu_mhz"] = float(m[2])
                elif "nominal" in key or "clpc" in key:
                    out["clpc_nominal_mhz"] = float(m[2])
                else:
                    out.setdefault("clocks", {})[key] = float(m[2])
            continue
        if "=" not in ln:
            continue
        k, _, v = ln.partition("=")
        field = _KEY.get(k.strip().lower().replace(" ", "_"))
        if field is None:
            continue
        v = v.strip()
        try:
            out[field] = float(v)
        except ValueError:
            out[field] = v
    return out


def _nominal(sample) -> bool:
    """The OS calls the thermal state nominal: explicit text, or pressure in
    the nominal band. Absent state is NOT nominal — it is unknown."""
    state = sample.get("thermal_state")
    if isinstance(state, str):
        return state.strip().lower() in ("nominal", "normal", "0")
    p = sample.get("thermal_pressure")
    return isinstance(p, (int, float)) and not isinstance(p, bool) and p <= NOMINAL_PRESSURE_MAX


def analyze(samples, *, speed_full=SPEED_LIMIT_FULL, clock_drop=GPU_CLOCK_DROP_RATIO,
            ac_sag=AC_SAG_RATIO) -> list[str]:
    """Findings over a list of samples (before/during/after a rep, or a JSON
    receipt's `samples` list). Every finding ties the throttle evidence to the
    thermal state it hid behind."""
    findings = []
    for i, s in enumerate(samples):
        if not isinstance(s, dict):
            continue
        limits = [(k, s[k]) for k in ("cpu_speed_limit", "cpu_scheduler_limit")
                  if isinstance(s.get(k), (int, float)) and s[k] < speed_full]
        if limits:
            k, v = limits[0]
            if _nominal(s):
                findings.append(
                    f"silent PMU throttle [{i}]: {k}={v:g}% under a nominal "
                    "thermal state — CLPC pulled the limit without telling "
                    "the thermal level")
            else:
                p = s.get("thermal_pressure")
                state = (f"pressure {p:g}" if isinstance(p, (int, float))
                         else "thermal state not captured")
                findings.append(f"PMU throttle [{i}]: {k}={v:g}% ({state})")
        for row in s.get("thermlog") or []:
            hit = next(
                ((k, row[k]) for k in ("cpu_speed_limit", "cpu_scheduler_limit")
                 if isinstance(row.get(k), (int, float)) and row[k] < speed_full),
                None)
            if hit:
                findings.append(
                    f"thermlog [{i}]: {hit[0]} dropped to {hit[1]:g}% at "
                    f"{row.get('stamp', '?')} — a mid-run throttle the "
                    "current reading alone would miss")
                break  # one line per sample is enough evidence
        src = s.get("power_source")
        if isinstance(src, str) and "battery" in src.lower():
            findings.append(
                f"power [{i}]: on '{src}' — battery runs cap sustained "
                "wattage; a rep off AC is not comparable to AC numbers")
    watts = [s["ac_watts"] for s in samples
             if isinstance(s, dict) and isinstance(s.get("ac_watts"), (int, float))]
    if len(watts) >= 2 and watts[0] > 0 and watts[-1] < ac_sag * watts[0]:
        findings.append(
            f"AC wattage sag: adapter input fell {watts[0]:g} W -> {watts[-1]:g} W "
            f"across the rep (>{round(100 * (1 - ac_sag))}% drop) — the budget "
            "shrank under the run")
    clocks = [s["gpu_mhz"] for s in samples
              if isinstance(s, dict) and isinstance(s.get("gpu_mhz"), (int, float))]
    if len(clocks) >= 2 and clocks[0] > 0 and clocks[-1] < clock_drop * clocks[0]:
        nominal = all(_nominal(s) for s in samples if isinstance(s, dict))
        tag = "silent CLPC GPU clock throttle" if nominal else "GPU clock drop"
        findings.append(
            f"{tag}: {clocks[0]:g} -> {clocks[-1]:g} MHz"
            + (" under a nominal thermal state" if nominal else ""))
    return findings


def probe_host(host, timeout=30):
    """One probe sample from the reference Mac over remote.ssh; {} when the
    probe is unreadable — a failed probe is unknown evidence, not a clean run."""
    try:
        p = remote.ssh(host, "bash -s", PROBE, timeout=timeout)
    except Exception:
        return {}
    if p.returncode or not p.stdout:
        return {}
    return parse_probe(p.stdout)


def probe_local(timeout=30):
    """The same probe on the local host (itself a Mac run)."""
    import subprocess
    try:
        p = subprocess.run(["bash", "-c", PROBE], capture_output=True, text=True,
                           timeout=timeout)
    except Exception:
        return {}
    return parse_probe(p.stdout) if p.returncode == 0 and p.stdout else {}
