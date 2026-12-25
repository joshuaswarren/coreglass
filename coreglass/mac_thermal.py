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

import datetime
import math
import re

from . import remote

# Read-only, unprivileged probes only (AGENTS.md: the sampler needs no root —
# powermetrics is deliberately absent and reads as "not captured"; the IOReport
# energy counters need no root and have their own command, `ane-energy`).
PROBE = r"""echo CGT_BEGIN
date '+%m/%d/%Y %H:%M:%S' 2>/dev/null | sed 's/^/probe_time=/'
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
        "gpu_util": "gpu_util",
        "probe_time": "probe_time"}
# What `analyze` judges. A thermal state alone says nothing about a throttle that hides behind it.
EVIDENCE = ("cpu_speed_limit", "cpu_scheduler_limit", "thermlog", "power_source", "ac_watts", "gpu_mhz")
_CLOCK_KEY = re.compile(r'"?([a-z_ ]*(?:clock|mhz|hz)[a-z_ ]*)"?=([0-9.]+)', re.I)
_THERMLOG_ROW = re.compile(
    r"^(\d{2}/\d{2}/\d{2,4})\s+(\d{1,2}:\d{2}:\d{2})\s+(\d+)\s+(\d+)\s+(\d+)\s*(.*)")

# Workbook #359 (DeeStiz/quench): NSProcessInfo.thermalState's own scale, so an
# abort verdict can name the state instead of guessing from a percentage.
THERMAL_STATES = ("nominal", "fair", "serious", "critical")
STATE_NOMINAL, STATE_FAIR, STATE_SERIOUS, STATE_CRITICAL = range(4)
_STATE_ALIASES = {"nominal": STATE_NOMINAL, "normal": STATE_NOMINAL,
                  "fair": STATE_FAIR, "elevated": STATE_FAIR,
                  "serious": STATE_SERIOUS,
                  "critical": STATE_CRITICAL}
# A thermlog state row only counts when it belongs to the active run window:
# pmset's history reaches back days, and a long-recovered "Serious" must
# neither stop a fresh rep nor hide a newer one (post-#257 w71 finding).
THERMLOG_WINDOW_S = 3600.0
_STAMP_FMTS = ("%m/%d/%y %H:%M:%S", "%m/%d/%Y %H:%M:%S")


def _state_from_text(text):
    if isinstance(text, str):
        return _STATE_ALIASES.get(text.strip().lower())
    return None


def _stamp_time(stamp):
    """pmset's local 'MM/DD/YY(YY) HH:MM:SS' -> datetime, or None when the
    stamp cannot be dated — undated evidence is never fresh evidence."""
    if not isinstance(stamp, str):
        return None
    for fmt in _STAMP_FMTS:
        try:
            return datetime.datetime.strptime(stamp.strip(), fmt)
        except ValueError:
            pass
    return None


def _row_state(row):
    if not isinstance(row, dict):
        return None
    state = row.get("thermal_state")
    idx = _state_from_text(state) if isinstance(state, str) else state
    return idx if type(idx) is int and 0 <= idx <= 3 else None


def _anchor(sample, now):
    """The clock the run window ends at: an explicit `now` wins, then the
    sample's own `probe_time` — the date the Mac printed while it was being
    probed, in the thermlog stamps' local time — then this machine's wall
    clock. Anchoring to probe_time keeps a capture honest no matter how far
    the reviewing machine's clock is from the Mac's (post-#257 w71)."""
    if now is not None:
        return now
    if isinstance(sample, dict):
        stamp = _stamp_time(sample.get("probe_time"))
        if stamp is not None:
            return stamp
    return datetime.datetime.now()


def _thermlog_states(rows, *, now=None, window_s=THERMLOG_WINDOW_S):
    """State-named tail rows split into (fresh, dropped): a row is fresh when
    its stamp is within `window_s` before `now` (wall clock by default;
    slightly future stamps count, clock skew is not a reason to lose them).
    Everything else drops as (state, "stale") or, when the stamp cannot be
    parsed, (state, "undated") — neither is fresh evidence."""
    if now is None:
        now = datetime.datetime.now()
    elif not isinstance(now, datetime.datetime):
        try:
            now = datetime.datetime.fromtimestamp(now)
        except (OverflowError, OSError, ValueError, TypeError):
            raise ValueError(f"now must be a datetime or a timestamp the clock can hold, got {now!r}") from None
    try:
        cutoff = now - datetime.timedelta(seconds=window_s)
    except (OverflowError, ValueError, TypeError):
        raise ValueError(f"window_s must be a finite window a clock can subtract, got {window_s!r}") from None
    fresh, dropped = [], []
    for row in rows or []:
        idx = _row_state(row)
        if idx is None:
            continue
        stamp = _stamp_time(row.get("stamp"))
        if stamp is None:
            dropped.append((idx, "undated"))
        elif stamp >= cutoff:
            fresh.append(idx)
        else:
            dropped.append((idx, "stale"))
    return fresh, dropped


def parse_thermlog(text) -> list[dict]:
    """pmset -g thermlog rows -> {stamp, cpu_scheduler_limit, cpu_available,
    cpu_speed_limit, thermal_state?}. The trailing state text ("Normal CPU
    load", "Serious", ...) is kept when it names a state on the
    NSProcessInfo scale — a mid-run state change is exactly what an
    instant reading misses."""
    rows = []
    for ln in str(text).splitlines():
        m = _THERMLOG_ROW.search(ln.strip())
        if m:
            row = {"stamp": f"{m[1]} {m[2]}",
                   "cpu_scheduler_limit": int(m[3]),
                   "cpu_available": int(m[4]),
                   "cpu_speed_limit": int(m[5])}
            state = _state_from_text(m[6])
            if state is not None:
                row["thermal_state"] = THERMAL_STATES[state]
            rows.append(row)
    return rows


def _g(v) -> str:
    """v for a finding line. int.__format__('g') converts through float, so
    a whole number past the float range raises OverflowError — its digits
    still say what was measured."""
    try:
        return f"{v:g}"
    except OverflowError:
        return str(v)


def _state0_3(v):
    """v as a 0-3 state on the NSProcessInfo scale, else None: an int or
    integral float inside the range. The range check runs before float() —
    a JSON whole number past the float range compares fine but crashes the
    conversion; such a state is unmeasured, not fatal."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if 0 <= v <= 3 and float(v).is_integer():
        return int(v)
    return None


def state_index(sample, *, now=None, thermlog_window_s=THERMLOG_WINDOW_S):
    """The sample's thermal state as 0-3 on the NSProcessInfo scale, or None
    when unknown. An explicit state (text or 0-3 integer) wins; of the
    thermlog tail only rows inside the run window count, and the worst fresh
    state is the sample's state — an earlier nominal/fair entry must not
    mask a later serious one. The numeric kern.thermalPressureLevel maps
    only its nominal band (<= 30) — above the band the state is genuinely
    elevated-but-ungraded, and a guessed grade would be a fabricated number."""
    if not isinstance(sample, dict):
        return None
    st = sample.get("thermal_state")
    named = _state_from_text(st)
    if named is None:
        named = _state0_3(st)
    if named is not None:
        return named
    fresh, _ = _thermlog_states(sample.get("thermlog"), now=_anchor(sample, now),
                                window_s=thermlog_window_s)
    if fresh:
        return max(fresh)
    p = sample.get("thermal_pressure")
    if isinstance(p, (int, float)) and not isinstance(p, bool):
        return STATE_NOMINAL if p <= NOMINAL_PRESSURE_MAX else None
    return None


def thermal_guard(samples, *, abort_at=STATE_SERIOUS,
                  thermlog_window_s=THERMLOG_WINDOW_S, now=None):
    """The pre-rep abort guard for benchmark runs (Workbook #359): a rep that
    starts under a serious/critical thermal state is already throttled, so it
    must be aborted, never recorded — the quench `thermal >= 2` rule.

    Returns {ok, abort, verdict, reasons, flags, max_state, abort_at}. Any
    state >= `abort_at` aborts (ok=False, verdict="abort"); a fair/elevated
    state or an above-nominal-band pressure of unknown grade flags without
    aborting (verdict="flagged"); an unknown state neither aborts nor passes
    clean — it is unknown evidence, not a clean run. Thermlog history rows
    count too — a mid-run "Serious" in the tail aborts the next rep even
    when the instant reading already recovered — but only rows stamped
    inside the last `thermlog_window_s` seconds before `now` — an explicit
    `now`, else the sample's `probe_time` (the Mac's own date), else wall
    clock: an ancient "Serious" is history and only flags, as does a
    serious/critical row whose stamp cannot be dated. Dropped nominal/fair
    rows stay quiet — pmset keeps days of them, and flagging routine history
    would mark nearly every clean run noisy."""
    if isinstance(abort_at, bool) or not isinstance(abort_at, int) or not 0 <= abort_at <= 3:
        raise ValueError("abort_at must be 0-3 on the NSProcessInfo thermal scale")
    if not isinstance(thermlog_window_s, (int, float)) or isinstance(thermlog_window_s, bool) \
            or thermlog_window_s <= 0:
        raise ValueError("thermlog_window_s must be a positive number of seconds")
    try:
        datetime.timedelta(seconds=thermlog_window_s)
    except (OverflowError, ValueError):
        raise ValueError("thermlog_window_s is past the range of a clock window") from None
    if now is not None and not isinstance(now, datetime.datetime):
        try:
            datetime.datetime.fromtimestamp(now)
        except (OverflowError, OSError, ValueError, TypeError):
            raise ValueError("now must be a datetime or a timestamp the clock can hold") from None
    reasons: list[str] = []
    flags: list[str] = []
    max_state = None
    for i, s in enumerate(samples):
        if not isinstance(s, dict):
            continue
        anchor = _anchor(s, now)
        _, dropped = _thermlog_states(s.get("thermlog"), now=anchor,
                                      window_s=thermlog_window_s)
        stale = sum(1 for idx, kind in dropped if kind == "stale" and idx >= STATE_SERIOUS)
        undated = sum(1 for idx, kind in dropped if kind == "undated" and idx >= STATE_SERIOUS)
        if stale:
            flags.append(
                f"thermal [{i}]: {stale} serious/critical thermlog state row"
                f"{'s' if stale != 1 else ''} older than the {thermlog_window_s:g}s "
                "run window — history, not fresh evidence")
        if undated:
            flags.append(
                f"thermal [{i}]: {undated} serious/critical thermlog state row"
                f"{'s' if undated != 1 else ''} with an undatable stamp — "
                "undated evidence is never fresh")
        st = state_index(s, now=anchor, thermlog_window_s=thermlog_window_s)
        if st is None:
            p = s.get("thermal_pressure")
            if isinstance(p, (int, float)) and not isinstance(p, bool) and p > NOMINAL_PRESSURE_MAX:
                flags.append(
                    f"thermal [{i}]: pressure {_g(p)} is above the nominal band "
                    f"(> {NOMINAL_PRESSURE_MAX}) but ungraded — the state is not "
                    "captured; treat the rep as elevated, not clean")
            continue
        max_state = st if max_state is None else max(max_state, st)
        if st >= abort_at:
            reasons.append(
                f"thermal abort [{i}]: {THERMAL_STATES[st]} (state {st} >= {abort_at} "
                f"{THERMAL_STATES[abort_at]}) — a benchmark in this state is "
                "throttled and never a receipt")
        elif STATE_FAIR <= st < abort_at:
            flags.append(
                f"thermal flag [{i}]: {THERMAL_STATES[st]}/elevated — inside the abort "
                f"threshold ({THERMAL_STATES[abort_at]}) but record it with the rep")
    abort = bool(reasons)
    return {"ok": not abort, "abort": abort,
            "verdict": "abort" if abort else ("flagged" if flags else "clear"),
            "reasons": reasons, "flags": flags,
            "max_state": max_state, "abort_at": abort_at}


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
                try:
                    clock_mhz = float(m[2])
                except ValueError:
                    # _CLOCK_KEY admits text float() refuses ("1.2.3", "..").
                    # The raw text is unreadable, never evidence — a bad clock
                    # line must not land where the guard counts it as a clean
                    # sample.
                    out.setdefault("unreadable", {})[key] = m[2]
                else:
                    if "gpu" in key:
                        out["gpu_mhz"] = clock_mhz
                    elif "nominal" in key or "clpc" in key:
                        out["clpc_nominal_mhz"] = clock_mhz
                    else:
                        out.setdefault("clocks", {})[key] = clock_mhz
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
            if field in ("power_source", "probe_time"):
                out[field] = v
            else:
                out.setdefault("unreadable", {})[field] = v
    return out


def _nominal(sample) -> bool:
    """The OS calls the thermal state nominal: explicit text or the 0-3
    integer form `state_index` accepts, or pressure in the nominal band.
    Absent state is NOT nominal — it is unknown."""
    state = sample.get("thermal_state")
    if isinstance(state, str):
        return state.strip().lower() in ("nominal", "normal", "0")
    named = _state0_3(state)
    if named is not None:
        return named == STATE_NOMINAL
    p = sample.get("thermal_pressure")
    return isinstance(p, (int, float)) and not isinstance(p, bool) and p <= NOMINAL_PRESSURE_MAX


def _state_label(sample) -> str:
    """What a throttle finding names as the thermal evidence: a captured
    thermal_state first (text or the 0-3 integer form `state_index`
    accepts — a captured non-nominal state is never "not captured"), then
    the raw pressure band, else an explicit not-captured."""
    state = sample.get("thermal_state")
    if isinstance(state, str) and state.strip():
        return state.strip().lower()
    named = _state0_3(state)
    if named is not None:
        return THERMAL_STATES[named]
    p = sample.get("thermal_pressure")
    if isinstance(p, (int, float)) and not isinstance(p, bool):
        return f"pressure {_g(p)}"
    return "thermal state not captured"


def _fits_float(v) -> bool:
    """True for a number a float ratio can hold. A JSON whole number one past
    the float range reads fine but overflows at the first multiply, which the
    CLI would report as "not what this guard reads" — the receipt IS readable,
    one sample just carries an impossible wattage, so that sample is judged
    unmeasured instead of taking the whole run down."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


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
                  if isinstance(s.get(k), (int, float)) and not isinstance(s.get(k), bool)
                  and s[k] < speed_full]
        if limits:
            k, v = limits[0]
            if _nominal(s):
                findings.append(
                    f"silent PMU throttle [{i}]: {k}={_g(v)}% under a nominal "
                    "thermal state — CLPC pulled the limit without telling "
                    "the thermal level")
            else:
                findings.append(
                    f"PMU throttle [{i}]: {k}={_g(v)}% ({_state_label(s)})")
        for row in s.get("thermlog") or []:
            hit = next(
                ((k, row[k]) for k in ("cpu_speed_limit", "cpu_scheduler_limit")
                 if isinstance(row.get(k), (int, float)) and not isinstance(row.get(k), bool)
                 and row[k] < speed_full),
                None)
            if hit:
                findings.append(
                    f"thermlog [{i}]: {hit[0]} dropped to {_g(hit[1])}% at "
                    f"{row.get('stamp', '?')} — a mid-run throttle the "
                    "current reading alone would miss")
                break  # one line per sample is enough evidence
        src = s.get("power_source")
        if isinstance(src, str) and "battery" in src.lower():
            findings.append(
                f"power [{i}]: on '{src}' — battery runs cap sustained "
                "wattage; a rep off AC is not comparable to AC numbers")
    watts = [s["ac_watts"] for s in samples
             if isinstance(s, dict) and _fits_float(s.get("ac_watts"))]
    if len(watts) >= 2 and watts[0] > 0 and watts[-1] < ac_sag * watts[0]:
        findings.append(
            f"AC wattage sag: adapter input fell {watts[0]:g} W -> {watts[-1]:g} W "
            f"across the rep (>{round(100 * (1 - ac_sag))}% drop) — the budget "
            "shrank under the run")
    clocks = [s["gpu_mhz"] for s in samples
              if isinstance(s, dict) and _fits_float(s.get("gpu_mhz"))]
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
