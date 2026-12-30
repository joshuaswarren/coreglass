"""Linux footprint of one action, including the browser and short-lived OCR children.

Start the runner alone in a fresh cgroup v2 scope. No counter resets or privileged
writes: a lifetime memory.peak only belongs to this action if it rose during it.
CPU is wall-time normalized, with 100% representing one logical CPU.
"""

import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from . import cgroup

INTERVAL_MS = 100


def own_scope(proc=Path("/proc"), base=cgroup.CGROUP_ROOT):
    """Check isolation before spawning Chrome, not after it has forked workers."""
    membership = (proc / "self/cgroup").read_text().splitlines()
    path = next((row[3:] for row in membership if row.startswith("0::/")), None)
    if path is None:
        raise ValueError("footprint needs Linux cgroup v2")
    root = base / path.lstrip("/")
    if (root / "cgroup.procs").read_text().split() != [str(os.getpid())] or any(
        p.is_dir() for p in root.iterdir()
    ):
        raise ValueError("footprint needs a dedicated cgroup; run via systemd-run --user --scope")
    return root


def machine(proc=Path("/proc")):
    match = re.search(r"^MemTotal:\s+(\d+) kB$", (proc / "meminfo").read_text(), re.MULTILINE)
    if not match or not int(match[1]):
        raise ValueError("missing Linux MemTotal")
    cpus = os.cpu_count()
    if not cpus:
        raise ValueError("missing logical CPU count")
    info = {"mem_total_bytes": int(match[1]) * 1024, "logical_cpus": cpus}
    # MemTotal excludes kernel reservations. UML also exposes its actual VM size
    # at boot. Never infer installed RAM by rounding, or from a container limit.
    if re.search(r"^vendor_id\s*:\s*User Mode Linux$", (proc / "cpuinfo").read_text(), re.MULTILINE):
        info["vm"] = "User Mode Linux"
        size = re.search(r"(?<!\S)mem=(\d+)([MG])(?!\S)", (proc / "cmdline").read_text())
        if size:
            info["configured_ram_bytes"] = int(size[1]) << (30 if size[2] == "G" else 20)
            info["ram_source"] = size[0]
    return info


class Sample(NamedTuple):
    wall_ns: int
    cpu_us: int
    ram_bytes: int
    high_water: int | None


def _read(root):
    ram = cgroup.read_two_rung(root)
    cpu = dict(row.split() for row in (root / "cpu.stat").read_text().splitlines())
    if ram["current_bytes"] is None or "usage_usec" not in cpu:
        raise ValueError("footprint needs cgroup memory.current and cpu.stat usage_usec")
    return Sample(time.monotonic_ns(), int(cpu["usage_usec"]), ram["current_bytes"], ram["peak_bytes"])


def _summary(samples, cpus):
    first, last = samples[0], samples[-1]
    peak = max(s.ram_bytes for s in samples)
    source = "memory.current (sampled)"
    if (
        first.high_water is not None
        and last.high_water is not None
        and last.high_water > first.high_water
        and last.high_water >= peak
    ):
        peak, source = last.high_water, "memory.peak"

    def percent(a, b):
        if b.wall_ns <= a.wall_ns or b.cpu_us < a.cpu_us:
            raise ValueError("non-monotonic footprint counters")
        return 100_000 * (b.cpu_us - a.cpu_us) / (b.wall_ns - a.wall_ns)

    # Merge a short final sliver with its neighbour rather than magnify tick noise.
    windows = samples.copy()
    if len(windows) > 2 and last.wall_ns - windows[-2].wall_ns < INTERVAL_MS * 500_000:
        del windows[-2]
    a, b = max(pairwise(windows), key=lambda pair: percent(*pair))

    def utilization(start, end):
        # A kernel accounting tick can straddle the wall-clock boundary. Retain
        # both raw deltas, but report at most 100% per online logical CPU.
        return round(min(100 * cpus, percent(start, end)), 2)
    return {
        "scope": "cgroup v2: runner, browser and OCR",
        "window": "capture to confirmed Apply",
        "samples": len(samples),
        "interval_ms": INTERVAL_MS,
        "peak_ram_bytes": peak,
        "ram_source": source,
        "prior_high_water_bytes": first.high_water,
        "wall_ms": (last.wall_ns - first.wall_ns) / 1e6,
        "cpu_ms": (last.cpu_us - first.cpu_us) / 1000,
        "cpu_source": "cpu.stat usage_usec / wall time; capped at 100% per logical CPU",
        "cpu_pct": utilization(first, last),
        "peak_cpu_pct": utilization(a, b),
        "peak_cpu_ms": (b.cpu_us - a.cpu_us) / 1000,
        "peak_cpu_window_ms": (b.wall_ns - a.wall_ns) / 1e6,
    }


@contextmanager
def measure(root):
    """Bracket only capture through acknowledgement; propagate sampler errors."""
    result = {"machine": machine()}
    stop = threading.Event()

    def poll():
        samples = []
        while not stop.wait(INTERVAL_MS / 1000):
            samples.append(_read(root))
        return samples

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(poll)
        try:
            first = _read(root)
            yield result
            last = _read(root)
        finally:
            stop.set()
        middle = [s for s in worker.result() if first.wall_ns < s.wall_ns < last.wall_ns]
    result.update(_summary([first, *middle, last], result["machine"]["logical_cpus"]))
