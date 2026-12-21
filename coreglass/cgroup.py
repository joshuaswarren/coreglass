"""Cgroup v2 memory profiler — Workbook #219 (two-rung, 1 Hz, headroom sizer).

Two rungs per sample: `memory.current` (live usage this tick) and
`memory.peak` (the cgroup's high-water mark since boot/reset). A workload
that spikes between samples still lands on rung two, so sizing from the
peak — not a sampled p95 — is what survives a 1 Hz poll.

`size_with_headroom` turns a measured peak into a cgroup memory.max:
peak * 1.3, the headroom factor the fleet settled on (a limit set at
1.0-1.2x peak trips OOM on allocator slack; past ~1.5x the limit stops
catching leaks early enough to matter).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

CGROUP_ROOT = Path("/sys/fs/cgroup")
DEFAULT_HZ = 1.0
DEFAULT_HEADROOM = 1.3


def _read_int(path: Path):
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def read_two_rung(root=CGROUP_ROOT) -> dict:
    """One two-rung read of a cgroup v2 directory: current usage, the
    high-water peak, and the configured limit (None when `max`)."""
    root = Path(root)
    return {
        "current_bytes": _read_int(root / "memory.current"),
        "peak_bytes": _read_int(root / "memory.peak"),
        "limit_bytes": _read_int(root / "memory.max"),
        "source": str(root),
    }


def profile(root=CGROUP_ROOT, seconds: float = 10.0, hz: float = DEFAULT_HZ,
            sleep=time.sleep, clock=time.monotonic) -> dict:
    """1 Hz two-rung profile: `memory.current` each tick plus the running
    `memory.peak` watermark. `sleep`/`clock` are injectable for tests."""
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError(f"hz must be a positive finite number, got {hz!r}")
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"seconds must be a finite non-negative number, got {seconds!r}")
    root = Path(root)
    current = []
    t0 = clock()
    period = 1.0 / hz
    while clock() - t0 < seconds:
        cur = _read_int(root / "memory.current")
        if cur is not None:
            current.append(cur)
        sleep(period)
    peak = _read_int(root / "memory.peak")
    obs_peak = max(current, default=None)
    hi = peak if peak is not None else obs_peak
    return {
        "schema": "coreglass/cgroup-two-rung/v1",
        "hz": hz,
        "seconds": seconds,
        "samples": len(current),
        "current_max_bytes": obs_peak,
        "peak_bytes": hi,
        "current_series": current,
        "source": str(root),
    }


def size_with_headroom(peak_bytes: int,
                       headroom: float = DEFAULT_HEADROOM) -> dict:
    """Recommended memory.max from a measured peak: ceil(peak * headroom).
    peak 0 or unknown refuses — a limit sized on no measurement is worse
    than none."""
    if (not isinstance(peak_bytes, (int, float))
            or not math.isfinite(peak_bytes) or peak_bytes <= 0
            or not isinstance(headroom, (int, float))
            or not math.isfinite(headroom) or headroom <= 1.0):
        return {"schema": "coreglass/cgroup-size/v1",
                "ok": False,
                "peak_bytes": peak_bytes,
                "headroom": headroom,
                "recommended_max_bytes": None,
                "findings": [
                    "no usable peak"
                    if not isinstance(peak_bytes, (int, float))
                    or not math.isfinite(peak_bytes) or peak_bytes <= 0
                    else "headroom must be a finite value greater than 1.0"]}
    return {"schema": "coreglass/cgroup-size/v1",
            "ok": True,
            "peak_bytes": peak_bytes,
            "headroom": headroom,
            "recommended_max_bytes": math.ceil(peak_bytes * headroom),
            "findings": []}
