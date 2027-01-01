"""G26: the RAM and the CPU of the screen-seeing loop, stage by stage, in one receipt.

`coreglass.action_loop` turns a screen into a click in four stages: `capture` (scrot writes the
screen), `ocr` (tesseract reads it), `decide` (the runner picks the label) and `click` (xdotool
moves the pointer and reads it back). A fifth, `verify`, captures and reads the screen again to
check that the expected result is on it. `tools/bench_action_profile.py` runs the ten desktop
tasks of `coreglass.action_tasks` through all five and writes a `coreglass/action-profile/v1`
receipt; `receipts/action-loop-footprint/receipt.json` is the one of the mid-range machine.

    {"schema": "coreglass/action-profile/v1", "prov": "measured",
     "machine": {"cpus": 4, "memory_bytes": 8589934592, "cpu": "AMD FX-8370 ...", ...},
     "tools": {"tesseract": "tesseract 5.3.0", ...},
     "turns": [{"task": "d01", "round": 1, "passed": true, "latency_ms": 445.2, "cycle_ms": 1512.0,
                "stages": {"capture": {"wall_ms": 39.2, "cpu_ms": 21.0, "rss": [[0, 31200000], ...]},
                           "ocr": {...}, "decide": {...}, "click": {...}, "verify": {...}}}, ...],
     "stages": {"capture": {"wall_ms": {"p50": ..., "p95": ..., "share": ...}, "cpu_pct": ...,
                            "rss_bytes": {"mean": ..., "peak": ...}, ...}, ..., "turn": {...}, "cycle": {...}},
     "curve": {"bucket_ms": 25, "stages": {"ocr": [[0, 31200000], [25, 44100000], ...], ...}},
     "processes": {"tesseract": {"command": [...], "runs": 5, "peak_rss_bytes": {...}, ...}, ...},
     "gate": {"ok": true, "failures": []}}

How each number is made:

- `wall_ms` is the time between two stage boundaries (`on_stage` of the loop, then the
  driver's own boundary for `verify`). Each stage's wall includes the reading the profiler
  makes at its start, and the wait for a reading of the sampler that was under way, so that no
  reading is split between two stages. A reading is about half a millisecond.
- `cpu_ms` is the CPU of the runner's threads and of every child it waited for in the stage:
  the deltas of getrusage(RUSAGE_SELF) and getrusage(RUSAGE_CHILDREN) between the boundaries.
  scrot, tesseract and xdotool are waited for inside their stage, so none of their CPU is lost
  the way a /proc reading loses a process that exits between two samples. The CPU the profiler
  spends on its own readings is measured with time.thread_time() and taken back out; it is
  reported beside as `profiler_cpu_ms`, so `cpu_ms` is the loop without the observer. Two
  threads read those counters, and in a stage shorter than a reading the profiler's share is
  what is left once the loop's is cut off at zero: `cpu_ms` is never below zero, and the two
  always add up to the runner's and the children's CPU.
- `surface_cpu_ms` is the CPU of the X server and of the window the loop acts on (their
  /proc stat utime+stime at the boundaries, which the kernel counts in ticks of 10 ms). They
  are the desktop the loop works on, not the loop, and nothing ever waits for them.
- `rss` is the resident set of the loop's process tree — the runner and its children other than
  the surface — read every 25 ms and at each boundary: `[[ms since the stage began, bytes],
  ...]`, from the reading at the start to the reading at the end. `stages.*.rss_bytes` and
  `curve` are made from these lists, so the gate can make them again. A process shorter than the
  interval may never be sampled: its peak is in the census.
- `processes` is a census: each program the loop ran runs once more on the last screen. Its
  CPU is ru_utime+ru_stime of wait4. Its peak is the VmHWM of its own /proc/PID/status, read
  again and again until it exited: the kernel's high-water mark of that process, which
  ru_maxrss only floors at the resident set of the process that spawned it. It is a lower bound:
  what a program allocates between the last reading and its exit is not in it. The runner's own
  peak is its VmHWM at the end.
- 100% CPU is one logical CPU. `cpu_pct` of a stage is its summed CPU over its summed wall.

`turn` is capture through click (the screen-to-action latency of the suite) and `cycle` is
capture through the verified result; `share` is a stage's part of the cycle's wall.

`analyze()` is the gate: it makes the stage summary and the curve again from the turns and fails
on a stage a turn left out, a number a stopwatch could not have produced, a turn that did not
pass or whose click and result text do not show that it did, turns that are not the declared
tasks times the declared rounds, a turn the sampler never read, a baseline without its peaks, a
profiler that cost more than a tenth of the loop, a machine bigger than the budget, a
peak over the RAM budget, and — given the committed receipt as `baseline` — a stage or a program
whose peak RAM is more than `ram_headroom` above the baseline's. CPU and wall time are not
compared with the baseline: they belong to the machine they ran on.
"""

from __future__ import annotations

import math
import os
import platform
import re
import resource
import shutil
import signal
import threading
import time
from pathlib import Path
from typing import NamedTuple

from . import action_loop, action_tasks, cgroup

SCHEMA = "coreglass/action-profile/v1"
STAGES = ("capture", "ocr", "decide", "click", "verify")
LOOP_STAGES = STAGES[:4]  # capture through click: what `run_action_loop` times
PROGRAMS = ("scrot", "tesseract", "xdotool")  # what the loop runs, by the name of the binary
RUNNER = "runner"
DEFAULT_RAM_BYTES = action_loop.DEFAULT_RAM_BYTES  # the loop's process tree stays under 2 GiB
DEFAULT_CPUS = action_loop.DEFAULT_CPUS
DEFAULT_MEMORY_BYTES = action_loop.DEFAULT_MEMORY_BYTES
MIN_TURNS = action_loop.MIN_TURNS
DEFAULT_HEADROOM = 1.0  # a stage may peak at twice the baseline's RAM before it is a regression
MAX_PROFILER_SHARE = 0.1  # the observer may cost a tenth of the loop's CPU, no more
SAMPLE_INTERVAL_S = 0.025  # the resident set of the tree is read this often
# The kernel cuts utime and stime of a process down to whole ticks, so the difference of two readings
# can be a tick above the CPU really used: in both counters of both surface processes at once.
SURFACE_SLACK_TICKS = 4
BUCKET_MS = 25  # the curve of a stage: mean resident set per bucket since the stage began
PROVS = action_loop.PROVS
PROC = Path("/proc")
TICK_S = 1 / (os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") and os.sysconf("SC_CLK_TCK") > 0
              else 100)
PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


# --- reading /proc ----------------------------------------------------------------------


def process(proc, pid):
    """(parent pid, cpu ticks, resident bytes) of one process, or None once it is gone."""
    try:
        stat = (Path(proc) / str(pid) / "stat").read_bytes()
    except OSError:
        return None
    try:
        fields = stat[stat.rindex(b")") + 2:].split()  # the name can hold spaces; the state cannot
        return int(fields[1]), int(fields[11]) + int(fields[12]), int(fields[21]) * PAGE
    except (IndexError, ValueError):  # cut short, or no number where one should be
        return None


def _children(proc, pid):
    """The child pids of `pid`; None when the kernel has no `children` file for it."""
    try:
        return [int(kid) for kid in (Path(proc) / str(pid) / "task" / str(pid) / "children")
                .read_text().split()]
    except FileNotFoundError:
        return None
    except OSError:  # the process is gone
        return []


def tree(proc, root):
    """Pids of `root` and of every process below it.

    Each process names its children in /proc/PID/task/PID/children, so the tree costs one read
    per member. A kernel without that file gets every /proc/PID/stat read for its parent field.
    """
    todo, seen = [root], []
    if _children(proc, root) is None:
        parents = {}
        for entry in os.listdir(proc):
            if entry.isdigit():
                row = process(proc, int(entry))
                if row:
                    parents[int(entry)] = row[0]
        while todo:
            pid = todo.pop()
            if pid not in seen:
                seen.append(pid)
                todo += [kid for kid, parent in parents.items() if parent == pid]
        return seen
    while todo:
        pid = todo.pop()
        if pid not in seen:
            seen.append(pid)
            todo += _children(proc, pid) or []
    return seen


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def own_cgroup(proc=PROC, base=cgroup.CGROUP_ROOT):
    """The cgroup v2 directory of this process, or None without cgroup v2."""
    try:
        rows = (Path(proc) / "self/cgroup").read_text().splitlines()
    except OSError:
        return None
    path = next((row[3:] for row in rows if row.startswith("0::")), None)
    return None if path is None else Path(base) / path.lstrip("/")


def machine(proc=PROC, base=cgroup.CGROUP_ROOT, os_release="/etc/os-release"):
    """The CPUs and the memory the loop may use: the limits of its own cgroup, else the machine.

    A cgroup limit is what the loop really runs under, so it wins: a CPU quota narrows the
    affinity, a memory limit narrows MemTotal. The CPU and the system are named for anyone
    comparing two receipts.
    """
    if hasattr(os, "sched_getaffinity"):
        cpus = float(len(os.sched_getaffinity(0)))
    else:
        cpus = float(os.cpu_count() or 1)
    cpu_limit = "affinity"
    try:
        meminfo = (Path(proc) / "meminfo").read_text()
    except OSError:
        meminfo = ""
    total = re.search(r"^MemTotal:\s+(\d+) kB$", meminfo, re.MULTILINE)
    memory = int(total[1]) * 1024 if total else 0
    memory_limit = "MemTotal"
    root = own_cgroup(proc, base)
    if root is not None:
        quota = read_text(root / "cpu.max")
        if quota and not quota.startswith("max"):
            allowed, period = (int(part) for part in quota.split())
            if period > 0 and allowed / period < cpus:
                cpus, cpu_limit = allowed / period, "cgroup v2 cpu.max"
        limit = read_text(root / "memory.max")
        if limit and limit != "max" and 0 < int(limit) < memory:
            memory, memory_limit = int(limit), "cgroup v2 memory.max"
    try:
        cpuinfo = (Path(proc) / "cpuinfo").read_text()
    except OSError:
        cpuinfo = ""
    model = re.search(r"^(?:model name|Hardware|Processor)\s*:\s*(.+?)\s*$", cpuinfo, re.MULTILINE)
    release = read_text(os_release)
    return {"cpus": cpus, "cpu_limit": cpu_limit, "memory_bytes": memory, "memory_limit": memory_limit,
            "host_cpus": os.cpu_count() or 1, "host_memory_bytes": int(total[1]) * 1024 if total else 0,
            "cpu": model[1] if model else platform.machine(),
            "kernel": platform.release(),
            "os": next((line.split("=", 1)[1].strip('"') for line in release.splitlines()
                        if line.startswith("PRETTY_NAME=")), platform.platform()),
            "python": platform.python_version()}


# --- the profiler ------------------------------------------------------------------------


class Mark(NamedTuple):
    """One stage boundary of a turn."""
    t: float  # time.perf_counter()
    stage: str | None  # the stage that begins here; None closes the turn
    self_s: float  # RUSAGE_SELF CPU of the runner's threads so far
    children_s: float  # RUSAGE_CHILDREN CPU of every child waited for so far
    loop_rss: int  # resident bytes of the loop's tree
    surface_rss: int  # resident bytes of the surface (the X server and the window)
    surface_ticks: int  # CPU ticks of the surface so far
    sampler_ns: int  # CPU of the sampler thread so far
    overhead_ns: int  # CPU of this boundary's reading, spent after the counters above


class Profiler:
    """Attributes the RAM and the CPU of one process tree to the stages of the loop, turn by turn.

    `enter(stage)` is the `on_stage` of `action_loop.run_action_loop` and the driver's own call
    for `verify`; `start()` opens a turn and `finish()` closes it and returns the turn's rows.
    `outside` holds the pids of the surface: they are read, and counted apart from the loop.
    """

    def __init__(self, outside=(), proc=PROC, root=None, interval=SAMPLE_INTERVAL_S):
        self.proc, self.root = Path(proc), os.getpid() if root is None else root
        self.outside = set(outside)
        self.interval = interval
        self.samples = []  # (time, loop rss) of every sample; its time says which stage it is in
        self.marks = []  # the boundaries of the turn being measured
        self.sampler_ns = 0  # the sampler thread's own CPU so far
        self.lost = None  # why the sampler stopped, when it did
        self._lock = threading.Lock()  # a boundary never falls inside a reading of the sampler
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _read(self):
        """(loop rss, surface rss, surface cpu ticks) of the tree now."""
        loop = surface = ticks = 0
        seen_root = False
        for pid in tree(self.proc, self.root):
            row = process(self.proc, pid)
            if row is None:
                continue  # gone between the walk and the read
            seen_root |= pid == self.root
            if pid in self.outside:
                surface, ticks = surface + row[2], ticks + row[1]
            else:
                loop += row[2]
        if not seen_root:
            raise ValueError(f"cannot read the resident set of pid {self.root} under {self.proc}")
        return loop, surface, ticks

    def _poll(self):
        while not self._stop.wait(self.interval):
            with self._lock:
                moment = time.perf_counter()
                cpu = time.thread_time_ns()
                try:
                    loop = self._read()[0]
                except (OSError, ValueError) as exc:  # /proc is not there: stop, and say so
                    self.lost = str(exc)
                    return
                self.samples.append((moment, loop))
                self.sampler_ns += time.thread_time_ns() - cpu

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, *rest):
        self._stop.set()
        self._thread.join(timeout=10)
        if self.lost and exc_type is None:  # an exception of the body is the finding, not this
            raise ValueError(f"the sampler stopped: {self.lost}")
        return False

    def start(self):
        """A turn begins: forget the boundaries of the last one."""
        self.marks = []

    def enter(self, stage):
        """`stage` begins now; the counters are read before anything of the stage runs."""
        moment = time.perf_counter()  # before the wait for the sampler, which the loop's own clock does not see
        with self._lock:
            own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
            sampler = self.sampler_ns
        cpu = time.thread_time_ns()
        loop, surface, ticks = self._read()
        overhead = time.thread_time_ns() - cpu
        self.marks.append(Mark(moment, stage, own.ru_utime + own.ru_stime,
                               children.ru_utime + children.ru_stime, loop, surface, ticks,
                               sampler, overhead))

    def finish(self):
        """The turn ends; returns {"stages", "cycle_ms"} of it (`turn_rows` of the marks)."""
        self.enter(None)
        marks, self.marks = self.marks, []
        return turn_rows(marks, self.samples)

    def discard(self):
        """A turn that broke before its end is not profiled."""
        self.marks = []


def _stage_row(first, last, samples):
    """One stage: from the boundary `first` to `last`, with the samples that fell inside it."""
    wall_ms = (last.t - first.t) * 1000
    self_cpu = (last.self_s - first.self_s) * 1000
    children_cpu = (last.children_s - first.children_s) * 1000
    measured = (last.sampler_ns - first.sampler_ns) / 1e6 + first.overhead_ns / 1e6
    cpu = max(0.0, self_cpu + children_cpu - measured)
    inside = [(t, loop) for t, loop in samples if first.t <= t < last.t]
    rss = [[0, first.loop_rss],
           # Rounded up, a reading just before the end would lie behind it.
           *[[min(round((t - first.t) * 1000, 1), wall_ms), loop] for t, loop in inside],
           [wall_ms, last.loop_rss]]
    return {"wall_ms": round(wall_ms, 2), "self_cpu_ms": round(self_cpu, 3),
            "children_cpu_ms": round(children_cpu, 3), "profiler_cpu_ms": round(self_cpu + children_cpu - cpu, 3),
            "cpu_ms": round(cpu, 3),
            "surface_cpu_ms": round((last.surface_ticks - first.surface_ticks) * TICK_S * 1000, 3),
            "surface_rss_bytes": last.surface_rss, "runner_rss_bytes": first.loop_rss,
            "rss": rss}


def turn_rows(marks, samples):
    """The stages of one turn from its boundaries, and the samples of the turn, as receipt rows."""
    stages = {}
    for first, last in zip(marks, marks[1:]):
        stages[first.stage] = _stage_row(first, last, samples)
    return {"stages": stages, "cycle_ms": round((marks[-1].t - marks[0].t) * 1000, 1)}


# --- the census --------------------------------------------------------------------------


def high_water(proc, pid):
    """VmHWM of one process in bytes: its own resident high-water mark; None once it is gone.

    A zombie has no mm and no VmHWM, so a reading that returns None means the process exited.
    """
    try:
        text = (Path(proc) / str(pid) / "status").read_text()
    except OSError:
        return None
    found = re.search(r"^VmHWM:\s+(\d+) kB$", text, re.MULTILINE)
    return int(found[1]) * 1024 if found else None


def spawn(cmd, env=None, timeout=60.0, proc=PROC):
    """(exit status, peak rss bytes, cpu s) of one run of `cmd`, waited for with wait4.

    The CPU is ru_utime+ru_stime of the kernel's accounting. The peak is the child's own VmHWM,
    read again and again from its /proc/PID/status until it exited: ru_maxrss of wait4 is the
    same high-water mark only when the child grew past the resident set of this process, which
    its exec makes the floor of the number. A child that exits before one reading, and one that
    runs for `timeout` and is killed, are no measurement: their exit status is None.
    """
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        pid = os.posix_spawn(shutil.which(cmd[0]) or cmd[0], cmd, dict(os.environ if env is None else env),
                             file_actions=[(os.POSIX_SPAWN_DUP2, null, 0), (os.POSIX_SPAWN_DUP2, null, 1),
                                           (os.POSIX_SPAWN_DUP2, null, 2)])
    finally:
        os.close(null)
    peak, readings, deadline, timed_out = 0, 0, time.perf_counter() + timeout, False
    while True:
        reading = high_water(proc, pid)
        if reading is None:
            break  # exited: a zombie has no VmHWM
        peak, readings = max(peak, reading), readings + 1
        if time.perf_counter() > deadline:
            timed_out = True
            os.kill(pid, signal.SIGKILL)
            break
    _pid, status, usage = os.wait4(pid, 0)
    exit_status = os.waitstatus_to_exitcode(status)
    if readings == 0 or (timed_out and exit_status == -signal.SIGKILL):
        exit_status = None
    return exit_status, peak, usage.ru_utime + usage.ru_stime


def census(cmd, runs=5, env=None, timeout=60.0):
    """`runs` runs of `cmd`: the peak RSS and the CPU of that program, from the kernel's accounting."""
    rows = [spawn(cmd, env, timeout) for _ in range(runs)]
    ok = [row for row in rows if row[0] == 0]
    peaks = [row[1] for row in ok]
    cpus = [row[2] * 1000 for row in ok]
    return {"command": list(cmd), "runs": runs, "exit": [row[0] for row in rows],
            "ram_source": "/proc/PID/status VmHWM of the child, read until it exited",
            "peak_rss_bytes": {"max": max(peaks, default=0),
                               "mean": round(math.fsum(peaks) / len(peaks)) if peaks else 0},
            "cpu_ms": {"max": round(max(cpus, default=0), 3),
                       "mean": round(math.fsum(cpus) / len(cpus), 3) if cpus else 0}}


# --- the summary -------------------------------------------------------------------------


def _rank(values, quantile):
    """The nearest-rank percentile: the value at rank ceil(quantile * n) of the sorted values."""
    return sorted(values)[max(1, math.ceil(quantile * len(values))) - 1]


def _mean_rss(row):
    return sum(loop for _offset, loop in row["rss"]) / len(row["rss"])


def _window(row, names):
    """The stages `names` of one turn as one window: a sum for time, the widest for memory.

    Times are added with `math.fsum` here and in the summary. `sum` adds floats in another way
    since Python 3.12, so the gate of one Python would refuse the last digit of another's receipt.
    """
    stages = [row["stages"][name] for name in names]
    weights = [s["wall_ms"] for s in stages]
    means = [_mean_rss(s) for s in stages]
    wall = math.fsum(weights)
    return {"wall_ms": wall, "self_cpu_ms": math.fsum(s["self_cpu_ms"] for s in stages),
            "children_cpu_ms": math.fsum(s["children_cpu_ms"] for s in stages),
            "profiler_cpu_ms": math.fsum(s["profiler_cpu_ms"] for s in stages),
            "cpu_ms": math.fsum(s["cpu_ms"] for s in stages),
            "surface_cpu_ms": math.fsum(s["surface_cpu_ms"] for s in stages),
            "rss": [[0, max(loop for _offset, loop in s["rss"])] for s in stages],
            "mean_rss": math.fsum(w * m for w, m in zip(weights, means)) / wall if wall else 0}


def _stats(values):
    if not values:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0}
    return {"p50": round(_rank(values, 0.50), 2), "p95": round(_rank(values, 0.95), 2),
            "mean": round(math.fsum(values) / len(values), 2), "max": round(max(values), 2)}


def summarize(turns, stages=STAGES):
    """The stage summary over `turns`: each stage, the turn (capture to click) and the cycle.

    `cpu_pct` is the summed CPU over the summed wall of the stage; `share` its part of the
    cycle's wall; `rss_bytes.mean` the mean over the turns of each turn's mean resident set,
    and `rss_bytes.peak` the largest reading of any turn.
    """
    total_cycle = math.fsum(math.fsum(s["wall_ms"] for s in row["stages"].values()) for row in turns)
    summary = {}
    for name in (*stages, "turn", "cycle"):
        rows = ([row["stages"][name] for row in turns] if name in stages
                else [_window(row, LOOP_STAGES if name == "turn" else stages) for row in turns])
        walls = [r["wall_ms"] for r in rows]
        wall = math.fsum(walls)
        means = [_mean_rss(r) if name in stages else r["mean_rss"] for r in rows]
        peaks = [max(loop for _offset, loop in r["rss"]) for r in rows]
        summary[name] = {
            "turns": len(rows), "wall_ms": _stats(walls),
            "share": round(wall / total_cycle, 4) if total_cycle else 0.0,
            "cpu_ms": _stats([r["cpu_ms"] for r in rows]),
            "cpu_pct": round(100 * math.fsum(r["cpu_ms"] for r in rows) / wall, 2) if wall else 0.0,
            "surface_cpu_ms": _stats([r["surface_cpu_ms"] for r in rows]),
            "profiler_cpu_ms": _stats([r["profiler_cpu_ms"] for r in rows]),
            "rss_bytes": {"mean": round(math.fsum(means) / len(means)), "peak": max(peaks)}}
    return summary


def curve(turns, stages=STAGES, bucket_ms=BUCKET_MS):
    """The mean resident set of the loop over each stage, per bucket since the stage began.

    The last reading of a stage (the one at its end) is left out: it is the moment the tool of
    the stage has exited, and a turn whose stage ended early would pull the mean of a late
    bucket down. A turn with no reading in a bucket is left out of that bucket's mean, and a
    bucket no turn reached is left out of the curve.
    """
    result = {}
    for name in stages:
        buckets = {}
        for row in turns:
            for offset, loop in row["stages"][name]["rss"][:-1]:
                buckets.setdefault(int(offset // bucket_ms) * bucket_ms, []).append(loop)
        result[name] = [[offset, round(sum(loops) / len(loops))] for offset, loops in sorted(buckets.items())]
    return {"bucket_ms": bucket_ms, "stages": result}


def peak_rss(turns, stages=STAGES):
    """The largest resident set the loop's tree had in any turn."""
    return max(loop for row in turns for name in stages for _offset, loop in row["stages"][name]["rss"])


# --- the gate ----------------------------------------------------------------------------


def _number(value, where, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:  # a JSON integer has no limit
        raise ValueError(f"{where}: the number is too large") from None
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise ValueError(f"{where}: expected a finite {'positive' if positive else 'non-negative'} number, "
                         f"got {value!r}")
    return number


def _leaf(value, *keys):
    """The value under `keys`, or None where the way to it is not made of objects."""
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _check_stage(where, stage, cpus):
    """Every number of one stage row is one a stopwatch could have produced, and they agree."""
    if not isinstance(stage, dict):
        raise ValueError(f"{where}: expected a stage, got {_brief(stage)}")
    wall = _number(stage.get("wall_ms"), f"{where} wall_ms", positive=True)
    self_cpu = _number(stage.get("self_cpu_ms"), f"{where} self_cpu_ms")
    children = _number(stage.get("children_cpu_ms"), f"{where} children_cpu_ms")
    profiler = _number(stage.get("profiler_cpu_ms"), f"{where} profiler_cpu_ms")
    cpu = _number(stage.get("cpu_ms"), f"{where} cpu_ms")
    if abs(self_cpu + children - profiler - cpu) > 0.01:
        raise ValueError(f"{where} cpu_ms: {cpu} is not self {self_cpu} + children {children} - "
                         f"profiler {profiler}")
    if cpu > cpus * wall + 1 or cpu < -0.01:
        raise ValueError(f"{where} cpu_ms: {cpu} over wall_ms {wall} is more than {cpus:g} CPUs can do")
    surface = _number(stage.get("surface_cpu_ms"), f"{where} surface_cpu_ms")
    if surface > cpus * wall + 1 + SURFACE_SLACK_TICKS * TICK_S * 1000:
        raise ValueError(f"{where} surface_cpu_ms: {surface} over wall_ms {wall} is more than "
                         f"{cpus:g} CPUs can do")
    ticks = surface / (TICK_S * 1000)
    if abs(ticks - round(ticks)) > 1e-3:
        raise ValueError(f"{where} surface_cpu_ms: {surface} is not a whole number of {TICK_S * 1000:g} ms ticks")
    for key in ("surface_rss_bytes", "runner_rss_bytes"):
        _number(stage.get(key), f"{where} {key}", positive=True)
    rss = stage.get("rss")
    if not isinstance(rss, list) or len(rss) < 2:
        raise ValueError(f"{where} rss: it needs a reading at the start and at the end of the stage")
    offsets = []
    for i, point in enumerate(rss):
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"{where} rss[{i}]: not [ms since the stage began, bytes]")
        offset = _number(point[0], f"{where} rss[{i}] offset")
        _number(point[1], f"{where} rss[{i}] bytes", positive=True)
        if offsets and offset < offsets[-1]:
            raise ValueError(f"{where} rss[{i}]: it begins before rss[{i - 1}]")
        offsets.append(offset)
    if offsets[0] != 0 or abs(offsets[-1] - wall) > 0.05:
        raise ValueError(f"{where} rss: it runs {offsets[0]} to {offsets[-1]} ms, the stage 0 to {wall} ms")
    if stage["runner_rss_bytes"] != rss[0][1]:
        raise ValueError(f"{where} runner_rss_bytes: {stage['runner_rss_bytes']} is not the first reading, {rss[0][1]}")


def _check_result(where, row):
    """A turn marked as passed shows it: it clicked the label of its task and read the result."""
    try:
        scene = action_tasks.task(row.get("task"))
    except KeyError:
        raise ValueError(f"{where} task: {row.get('task')!r} is not a task of the suite") from None
    for key, needle in (("clicked_label", scene["instruction"]), ("result_text", scene["expect"])):
        text = row.get(key)
        if not isinstance(text, str) or not action_tasks.holds(text, needle):
            raise ValueError(f"{where} {key}: {text!r} does not show {needle!r}")
    click = row.get("click")
    if not isinstance(click, dict) or click.get("x") is None or click.get("verified") != [click["x"], click.get("y")]:
        raise ValueError(f"{where} click: the pointer was not read back where it was sent: {click!r}")


def _check_coverage(receipt, turns):
    """The turns are each declared task once in each declared round, no more and no less."""
    tasks, rounds = receipt.get("tasks"), receipt.get("rounds")
    if not isinstance(tasks, list) or isinstance(rounds, bool) or not isinstance(rounds, int):
        raise ValueError("the receipt does not declare its tasks and its rounds")
    declared = sorted(repr((task, n)) for task in tasks for n in range(rounds))
    if sorted(repr((_leaf(row, "task"), _leaf(row, "round"))) for row in turns) != declared:
        raise ValueError(f"the {len(turns)} turns are not {len(tasks)} tasks once in each of {rounds} rounds")


def _baseline_peaks(baseline):
    """({stage: peak bytes}, {program: peak bytes}) of a baseline; ValueError when one is missing."""
    if not isinstance(baseline, dict) or baseline.get("schema") != SCHEMA:
        raise ValueError(f"the baseline is not a {SCHEMA} receipt")

    def peak(*keys):
        return _number(_leaf(baseline, *keys), f"the baseline's {' '.join(keys)}", positive=True)

    processes = baseline.get("processes")
    programs = {name: peak("processes", name, "peak_rss_bytes", "max")
                for name in (processes if isinstance(processes, dict) else ())}
    for name in (*PROGRAMS, RUNNER):
        if not any(key == name or key.startswith(name + " ") for key in programs):
            raise ValueError(f"the baseline has no measurement of {name}")
    return {name: peak("stages", name, "rss_bytes", "peak") for name in STAGES}, programs


def _brief(value):
    """A number as it is; anything else by its shape, so a finding stays one line."""
    return repr(value) if value is None or isinstance(value, (int, float, str, bool)) \
        else f"a {type(value).__name__} of {len(value)}"


def _same(stated, mine, where, findings):
    """Compare a stated summary with the one made again; every leaf is a number within 1e-6."""
    if isinstance(mine, dict):
        if not isinstance(stated, dict) or set(stated) != set(mine):
            findings.append(f"{where}: the receipt says {_brief(stated)}, its turns give {_brief(mine)}")
            return
        for key in mine:
            _same(stated[key], mine[key], f"{where}.{key}", findings)
    elif isinstance(mine, list):
        if not isinstance(stated, list) or len(stated) != len(mine):
            findings.append(f"{where}: the receipt says {_brief(stated)}, its turns give {_brief(mine)}")
            return
        for i, item in enumerate(mine):
            _same(stated[i], item, f"{where}[{i}]", findings)
    else:
        try:
            same = (isinstance(stated, (int, float)) and not isinstance(stated, bool)
                    and abs(float(stated) - float(mine)) <= 1e-6 * max(1.0, abs(float(mine))))
        except (TypeError, ValueError, OverflowError):
            same = False
        if not same:
            findings.append(f"{where}: the receipt says {stated!r}, its turns give {mine!r}")


def analyze(receipt, ram_budget_bytes=DEFAULT_RAM_BYTES, cpus=DEFAULT_CPUS, memory_bytes=DEFAULT_MEMORY_BYTES,
            min_turns=MIN_TURNS, baseline=None, ram_headroom=DEFAULT_HEADROOM):
    """Judge a `coreglass/action-profile/v1` receipt. Returns {"ok", "failures", ...}.

    Nothing in the summary is taken on trust: the stage summary and the curve are made again
    from the turns, and every number of every stage is one a stopwatch could have produced.
    Fails when a turn left a stage out or did not pass, when the profiler cost more than a
    tenth of the loop, when the machine is bigger than the budget, when the loop's resident set
    reached the RAM budget, when the census lacks a program of the loop or one of its runs
    failed, and when a stage or a program peaks above the baseline's RAM by more than
    `ram_headroom`.
    """
    failures = []
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        raise ValueError(f'expected a {{"schema": "{SCHEMA}", "machine": {{...}}, "turns": [...]}} receipt')
    prov = receipt.get("prov")
    if prov not in PROVS:
        raise ValueError(f'"prov" is {prov!r}; one of {", ".join(PROVS)}')
    machine = receipt.get("machine")
    if not isinstance(machine, dict):
        raise ValueError('"machine" is missing: it names the CPUs and the memory of the machine the loop ran on')
    machine_cpus = _number(machine.get("cpus"), 'machine "cpus"', positive=True)
    machine_memory = _number(machine.get("memory_bytes"), 'machine "memory_bytes"', positive=True)
    ram_budget = _number(ram_budget_bytes, "--ram-budget-bytes", positive=True)
    cpu_budget = _number(cpus, "--cpus", positive=True)
    memory_budget = _number(memory_bytes, "--memory-bytes", positive=True)
    headroom = _number(ram_headroom, "--ram-headroom")
    if isinstance(min_turns, bool) or not isinstance(min_turns, int) or min_turns < 1:
        raise ValueError("--min-turns: must be a whole number of 1 or more")
    turns = receipt.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError('"turns" is empty: a receipt with no turn in it measures nothing')

    good = []
    for i, row in enumerate(turns):
        where = f"turns[{i}]"
        # A turn that broke before its end has an error and no stages: the error is the finding.
        broke = isinstance(row, dict) and row.get("passed") is False
        if not broke and (not isinstance(row, dict) or not isinstance(row.get("stages"), dict)):
            failures.append(f"stage-missing: {where} is not a turn with stages")
            continue
        if row.get("passed") is not True:
            failures.append(f"turn-failed: {where} ({row.get('task')}) did not pass: "
                            f"{row.get('error') or 'the result was not read on screen'}")
            continue
        stages = row["stages"]
        missing = [name for name in STAGES if name not in stages]
        if missing:
            failures.append(f"stage-missing: {where} ({row.get('task')}) has no {', '.join(missing)}")
            continue
        try:
            _check_result(where, row)
        except ValueError as exc:
            failures.append(f"turn-unproven: {exc}")
            continue
        try:
            for name in STAGES:
                _check_stage(f"{where} {name}", stages[name], machine_cpus)
            # The loop's clock starts a few instructions before the profiler's first boundary, and a
            # scheduler that preempts the runner in that gap stretches it by as many milliseconds.
            latency = _number(row.get("latency_ms"), f"{where} latency_ms", positive=True)
            loop_wall = sum(stages[name]["wall_ms"] for name in LOOP_STAGES)
            if abs(latency - loop_wall) > max(5.0, 0.01 * latency):
                raise ValueError(f"{where} latency_ms: {latency} is not the {loop_wall:.2f} ms of capture to click")
            cycle = _number(row.get("cycle_ms"), f"{where} cycle_ms", positive=True)
            if abs(cycle - sum(stages[name]["wall_ms"] for name in STAGES)) > 0.2:
                raise ValueError(f"{where} cycle_ms: {cycle} is not the sum of its stages")
            if all(len(stages[name]["rss"]) == 2 for name in STAGES):
                raise ValueError(f"{where} rss: the sampler read nothing in the {cycle} ms between the boundaries")
        except ValueError as exc:
            failures.append(f"stage-number: {exc}")
            continue
        good.append(row)

    # With no turn left to summarize, the failed turns are the finding; there is nothing to compare.
    made = summarize(good) if good else {}
    if good:
        _same(receipt.get("stages"), made, "stages", failures)
        _same(receipt.get("curve"), curve(good), "curve", failures)
    try:
        _check_coverage(receipt, turns)
    except ValueError as exc:
        failures.append(f"turns-not-declared: {exc}")
    if len(turns) < min_turns:
        failures.append(f"too-few-turns: {len(turns)} turns in the receipt; a profile needs {min_turns} or more")
    if prov != "measured":
        failures.append(f'not-measured: the receipt is "{prov}"; only a measured loop has a footprint')
    if machine_cpus > cpu_budget:
        failures.append(f"machine-too-big: the loop ran on {machine_cpus:g} CPUs; the budget is {cpu_budget:g}")
    if machine_memory > memory_budget:
        failures.append(f"machine-too-big: the loop ran with {machine_memory / 1024 ** 3:.2f} GiB of memory; "
                        f"the budget is {memory_budget / 1024 ** 3:.2f} GiB")

    peak = peak_rss(good) if good else 0
    if peak >= ram_budget:
        failures.append(f"peak-ram-over-budget: the loop's tree peaked at {peak / 1024 ** 3:.3f} GiB; "
                        f"the budget is under {ram_budget / 1024 ** 3:.2f} GiB")
    cycle = made.get("cycle") or {"wall_ms": _stats([]), "cpu_ms": _stats([]), "profiler_cpu_ms": _stats([]),
                                  "cpu_pct": 0.0}
    gross = cycle["cpu_ms"]["mean"] + cycle["profiler_cpu_ms"]["mean"]
    if gross and cycle["profiler_cpu_ms"]["mean"] > MAX_PROFILER_SHARE * gross:
        failures.append(f"profiler-too-costly: the profiler used {cycle['profiler_cpu_ms']['mean']:.1f} ms of "
                        f"every {gross:.1f} ms of cycle CPU, more than a tenth")

    stage_peaks = program_peaks = None
    if baseline is not None:
        try:
            stage_peaks, program_peaks = _baseline_peaks(baseline)
        except ValueError as exc:
            failures.append(f"baseline-unreadable: {exc}")

    processes = receipt.get("processes")
    if not isinstance(processes, dict):
        failures.append("census-missing: processes is missing")
        processes = {}
    wanted = {name: [key for key in processes if key == name or key.startswith(name + " ")]
              for name in (*PROGRAMS, RUNNER)}
    for name, keys in wanted.items():
        if not keys:
            failures.append(f"census-missing: no measurement of {name}")
        for key in keys:
            row = processes[key] if isinstance(processes[key], dict) else {}
            try:
                peak_here = _number(_leaf(row, "peak_rss_bytes", "max"), f"processes {key} peak", positive=True)
                if not key.startswith(RUNNER):
                    runs = row.get("runs")
                    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
                        raise ValueError(f"processes {key}: runs must be a whole number of 1 or more")
                    exits = row.get("exit")
                    if not isinstance(exits, list) or len(exits) != runs or any(code != 0 for code in exits):
                        raise ValueError(f"processes {key}: a run of the census failed: {exits!r}")
                    _number(_leaf(row, "cpu_ms", "mean"), f"processes {key} cpu_ms")
            except ValueError as exc:
                failures.append(f"census-failed: {exc}")
                continue
            if program_peaks is None:
                continue
            before = program_peaks.get(key)
            if before is None:
                failures.append(f"baseline-unreadable: the baseline has no measurement of {key}")
            elif peak_here > before * (1 + headroom):
                failures.append(f"ram-regression: {key} peaks at {_mib(peak_here)} MiB; the baseline's "
                                f"{_mib(before)} MiB plus {headroom:.0%} is {_mib(before * (1 + headroom))} MiB")

    if stage_peaks and made:
        for name, theirs in stage_peaks.items():
            mine = made[name]["rss_bytes"]["peak"]
            if mine > theirs * (1 + headroom):
                failures.append(f"ram-regression: {name} peaks at {_mib(mine)} MiB; the baseline's "
                                f"{_mib(theirs)} MiB plus {headroom:.0%} is {_mib(theirs * (1 + headroom))} MiB")

    return {"ok": not failures, "failures": failures, "turns": len(turns), "passed": len(good),
            "peak_rss_bytes": peak, "cycle_ms": cycle["wall_ms"]["mean"], "cycle_cpu_pct": cycle["cpu_pct"],
            "profiler_share": round(cycle["profiler_cpu_ms"]["mean"] / gross, 4) if gross else 0.0,
            "budgets": {"ram_bytes": ram_budget, "cpus": cpu_budget, "memory_bytes": memory_budget,
                        "min_turns": min_turns, "ram_headroom": headroom},
            "baseline": {"path": baseline["path"]} if isinstance(baseline, dict) and baseline.get("path") else None}


def _mib(value):
    return f"{value / 1024 ** 2:.1f}"


def markdown(receipt):
    """The profile as text, for a CI log and a job summary."""
    machine, stages = receipt.get("machine") or {}, receipt.get("stages") or {}
    lines = [f"screen-seeing loop: {len(receipt.get('turns') or [])} turns on {machine.get('cpus', 0):g} CPUs and "
             f"{machine.get('memory_bytes', 0) / 1024 ** 3:.2f} GiB ({machine.get('cpu', '?')}, "
             f"{machine.get('os', '?')})",
             "| stage | wall p50 ms | wall p95 ms | share | CPU ms | CPU % | RSS mean MiB | RSS peak MiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in (*STAGES, "turn", "cycle"):
        row = stages.get(name)
        if not row:
            continue
        lines.append(f"| {name} | {row['wall_ms']['p50']} | {row['wall_ms']['p95']} | {row['share']:.0%} | "
                     f"{row['cpu_ms']['mean']} | {row['cpu_pct']} | {_mib(row['rss_bytes']['mean'])} | "
                     f"{_mib(row['rss_bytes']['peak'])} |")
    processes = receipt.get("processes") or {}
    if processes:
        lines += ["", "| program (census) | runs | peak RSS MiB | CPU ms |", "|---|---:|---:|---:|"]
        for name, row in processes.items():
            cpu = row.get("cpu_ms") or {}
            lines.append(f"| {name} | {row.get('runs', '-')} | "
                         f"{_mib((row.get('peak_rss_bytes') or {}).get('max', 0))} | {cpu.get('mean', '-')} |")
    gate = receipt.get("gate") or {}
    lines += ["", *(gate.get("failures") or [])]
    lines.append("gate passed" if gate.get("ok") else "GATE FAILED" if gate else "not gated")
    return "\n".join(lines)
