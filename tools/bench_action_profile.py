#!/usr/bin/env python3
"""G26: the RAM and CPU profile of the screen-seeing loop over the ten desktop tasks.

    systemd-run --user --scope -p CPUQuota=400% -p MemoryMax=8G \
        python3 tools/bench_action_profile.py --rounds 3 -o receipts/action-loop-footprint/receipt.json

Each of the ten desktop tasks of `coreglass.action_tasks` runs `--rounds` times, and once more
first, unrecorded, so the first load of the OCR model is not in the profile. A Tk window is
painted on an Xvfb display; the loop of `coreglass.action_loop` captures the screen, reads it
with local tesseract, clicks the label the task names, and the screen is captured and read again
to check the result. `coreglass.action_profile.Profiler` attributes RAM and CPU to each of the
five stages of every turn, and the census at the end runs each program the loop ran once more
under wait4, on the last screen.

The scope above is the mid-range machine of the G26 budget: 4 CPUs and 8 GiB, as the container
of the CI job. `machine()` reads those limits from the cgroup, so the receipt names them.

Exit 0: the gate passed. With `--baseline`, the committed receipt whose stage and program peaks
the run may exceed by at most `--ram-headroom`; CPU and wall time are not compared.
Exit 1: the gate failed; the receipt is written and says why.
Exit 2: the profile could not run. No receipt is written, and an earlier one at the path is gone.
The receipt goes to `out/action-profile.json` unless `-o` names another file: the committed
baseline under `receipts/` is written only by name.
Wrong arguments are exit 2 too, before anything is touched: an earlier receipt stays.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coreglass import action_loop, action_profile, action_tasks  # noqa: E402
from tools import action_task_suite as suite  # noqa: E402

DESKTOP_TASKS = tuple(scene for scene in action_tasks.TASKS if scene["surface"] == "desktop")
DEFAULT_OUT = ROOT / "out" / "action-profile.json"  # the committed baseline is written by name


class ProfileError(RuntimeError):
    """The profile cannot run: a missing binary, a display that never came up."""


def require_binaries():
    """Name everything the profile needs before any task starts."""
    missing = [name for name in ("tesseract", "xdotool", "scrot", "Xvfb", "xdpyinfo")
               if not shutil.which(name)]
    if importlib.util.find_spec("tkinter") is None:
        missing.append("python3-tk (tkinter)")
    if missing:
        raise ProfileError(f"needs local {', '.join(missing)}; no cloud fallback")


def turn(surface, scene, tmp, profiler, row):
    """One profiled turn: paint `scene`, read it, click the label, read the result back.

    The readiness of the window (capture and OCR until the title reads) is before the first
    boundary: the profiled window opens at the capture of the loop and closes when the result
    has been read, or when the three settles are over.
    """
    before, after = Path(tmp) / f"{scene['id']}-before.png", Path(tmp) / f"{scene['id']}-after.png"
    row.setdefault("passed", False)
    surface.start(scene, tmp)
    suite.wait_for_text(surface, scene["title"], before)
    profiler.outside = surface.pids()
    profiler.start()
    try:
        action = action_loop.run_action_loop(before, scene["instruction"], click_fn=surface.click,
                                             capture_fn=surface.capture, on_stage=profiler.enter)
    except action_loop.ActionLoopError as exc:
        profiler.discard()
        row["error"] = str(exc)
        return row
    profiler.enter("verify")
    words, attempts = [], 0
    for settle in suite.VERIFY_SETTLE_S:
        attempts += 1
        time.sleep(settle)
        surface.capture(after)
        words = action_loop.ocr(after)
        try:
            action_loop.locate(words, scene["expect"])
            row["passed"] = True
            break
        except action_loop.ActionLoopError:
            continue
    row.update(profiler.finish())
    row.update({"latency_ms": action["total_ms"], "stages_ms": action["stages_ms"],
                "clicked_label": action["match"]["text"], "click": action["click"],
                "verify_attempts": attempts, "result_text": suite.screen_text(words)})
    if not row["passed"]:
        row["error"] = f"the screen never read {scene['expect']!r}: {row['result_text']!r}"
    return row


def attempt(surface, scene, round_number, tmp, profiler):
    """Run one turn; a surface that breaks fails that row, not the whole profile."""
    row = {"task": scene["id"], "round": round_number, "surface": "desktop",
           "instruction": scene["instruction"], "expect": scene["expect"], "passed": False}
    try:
        return turn(surface, scene, tmp, profiler, row)
    except (suite.SuiteError, action_loop.ActionLoopError, OSError, ValueError,
            subprocess.SubprocessError) as exc:
        profiler.discard()
        # The result may have been read before the turn broke: without its stages it did not pass.
        row.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        return row


def census(image, x, y, runs):
    """Each program the loop ran, `runs` times under wait4 on the last screen.

    `image` is relative to the run's temporary folder, which is the working directory while the
    census runs, so the receipt names the screen and no path of the machine.
    """
    env = dict(os.environ, OMP_THREAD_LIMIT="1")  # the environment the loop runs its tools in
    return {
        "scrot": action_profile.census([shutil.which("scrot"), "-o", str(image)], runs, env),
        "tesseract": action_profile.census(
            [shutil.which("tesseract"), str(image), "-", "--psm", "11", "tsv"], runs, env),
        "xdotool click": action_profile.census(
            [shutil.which("xdotool"), "mousemove", str(x), str(y), "click", "1"], runs, env),
        "xdotool pointer": action_profile.census(
            [shutil.which("xdotool"), "getmouselocation", "--shell"], runs, env),
        action_profile.RUNNER: {"command": [sys.executable, *sys.argv[1:]], "runs": None,
                                "peak_rss_bytes": {"max": action_profile.high_water(action_profile.PROC,
                                                                                   os.getpid())},
                                "ram_source": "/proc/self/status VmHWM of the runner at the end",
                                "cpu_ms": None},
    }


def tool_versions():
    """What read the pixels and what drew them, for anyone repeating the run."""

    def first_line(cmd):
        try:  # a package manager the system does not have leaves the version unknown, not a fault
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        lines = (proc.stdout or proc.stderr).splitlines()
        return lines[0].strip() if lines else "unknown"

    import tkinter
    return {"tesseract": first_line(["tesseract", "--version"]), "scrot": first_line(["scrot", "--version"]),
            "xdotool": first_line(["xdotool", "version"]), "xvfb": first_line(["dpkg-query", "-W", "-f=${Version}", "xvfb"]),
            "tk": f"Tk {tkinter.TkVersion}", "python": platform.python_version()}


def load_average(proc=Path("/proc/loadavg")):
    """The load average of the machine when the run began, for anyone reading its wall times."""
    try:
        return [float(value) for value in proc.read_text().split()[:3]]
    except (OSError, ValueError):
        return None


def run(args):
    """The receipt of one profile over the tasks, without its gate."""
    tasks = [action_tasks.task(tid) for tid in args.task] if args.task else list(DESKTOP_TASKS)
    require_binaries()
    loadavg = load_average()
    surface = suite.Desktop()
    rows, last = [], None
    with tempfile.TemporaryDirectory(prefix="coreglass-profile-", ignore_cleanup_errors=True) as tmp, \
            action_profile.Profiler() as profiler:
        try:
            for round_number in range(-args.warmup, args.rounds):
                for scene in tasks:
                    row = attempt(surface, scene, round_number, tmp, profiler)
                    last = row
                    if round_number >= 0:
                        rows.append(row)
            display = {"server": "Xvfb", "width": action_tasks.SCREEN[0], "height": action_tasks.SCREEN[1]}
            processes = {}
            if last and last.get("click"):
                before = os.getcwd()
                os.chdir(tmp)
                try:
                    processes = census("census.png", last["click"]["x"], last["click"]["y"], args.census_runs)
                finally:
                    os.chdir(before)
            tools = tool_versions()
        finally:
            surface.close()
    receipt = {"schema": action_profile.SCHEMA, "prov": "measured",
               "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
               "surface": "desktop", "screen": list(action_tasks.SCREEN), "display": display,
               "tasks": [scene["id"] for scene in tasks], "rounds": args.rounds, "warmup_rounds": args.warmup,
               "interfaces": sorted(name for _, name in socket.if_nameindex()),
               "machine": action_profile.machine(), "tools": tools, "loadavg_at_start": loadavg,
               "turns": rows, "processes": processes}
    # A turn that failed may have no stages. The gate names it and makes its numbers from the others.
    passed = [row for row in rows if row["passed"]]
    receipt["stages"] = action_profile.summarize(passed) if passed else {}
    receipt["curve"] = action_profile.curve(passed) if passed else {}
    return receipt


def write_whole(path, text):
    """Write `path` in one step, so that a full disk leaves no part of a receipt there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        part.write_text(text, encoding="utf-8")
        part.replace(path)


def relative(path):
    return str(Path(path).relative_to(ROOT)) if Path(path).is_relative_to(ROOT) else str(path)


def load_baseline(path):
    """The committed receipt a run is compared with, read before the run can overwrite it."""
    try:
        baseline = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"path": relative(path), "error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(baseline, dict):
        return {"path": relative(path), "error": f"a JSON {type(baseline).__name__}, not a receipt"}
    baseline["path"] = relative(path)
    return baseline


def main(argv=None):
    parser = argparse.ArgumentParser(description="RAM and CPU of the screen-seeing loop, stage by stage")
    parser.add_argument("-o", "--out", type=Path, default=DEFAULT_OUT,
                        help="where the receipt goes (default: %(default)s)")
    parser.add_argument("--rounds", type=int, default=3,
                        help="recorded rounds over the desktop tasks, 10 turns each (default 3)")
    parser.add_argument("--warmup", type=int, default=1,
                        help="rounds to run and leave out of the receipt, so the first load of the OCR "
                             "model is not counted (default 1)")
    parser.add_argument("--task", action="append", default=[], metavar="ID",
                        choices=[scene["id"] for scene in DESKTOP_TASKS],
                        help="profile only these desktop tasks (repeatable)")
    parser.add_argument("--census-runs", type=int, default=5,
                        help="runs of each program under wait4 (default 5)")
    parser.add_argument("--baseline", type=Path, help="a committed receipt whose stage and program peaks the "
                        "run may exceed by at most --ram-headroom")
    parser.add_argument("--ram-headroom", type=float, default=action_profile.DEFAULT_HEADROOM,
                        help="how much above the baseline's peak RAM a stage may be, as a fraction (default 1.0)")
    parser.add_argument("--ram-budget-bytes", type=float, default=action_profile.DEFAULT_RAM_BYTES,
                        help="largest peak resident set of the loop's tree that passes (default 2 GiB)")
    parser.add_argument("--cpus", type=float, default=action_profile.DEFAULT_CPUS,
                        help="most CPUs the machine may have (default 4)")
    parser.add_argument("--memory-bytes", type=float, default=action_profile.DEFAULT_MEMORY_BYTES,
                        help="most memory the machine may have (default 8 GiB)")
    parser.add_argument("--min-turns", type=int, default=action_profile.MIN_TURNS,
                        help="fewest turns before the profile means anything (default 20)")
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.warmup < 0 or args.census_runs < 1:
        parser.error("--rounds and --census-runs must be 1 or more, and --warmup 0 or more")
    budgets = (args.ram_budget_bytes, args.cpus, args.memory_bytes)
    if args.min_turns < 1 or not all(math.isfinite(value) and value > 0 for value in budgets):
        parser.error("--min-turns must be 1 or more, and --ram-budget-bytes, --cpus and --memory-bytes above 0")
    if not (math.isfinite(args.ram_headroom) and args.ram_headroom >= 0):
        parser.error("--ram-headroom must be 0 or more")

    baseline = load_baseline(args.baseline) if args.baseline else None
    try:
        args.out.unlink(missing_ok=True)
        receipt = run(args)
        gate = dict(ram_budget_bytes=args.ram_budget_bytes, cpus=args.cpus, memory_bytes=args.memory_bytes,
                    min_turns=args.min_turns, baseline=baseline, ram_headroom=args.ram_headroom)
        report = action_profile.analyze(receipt, **gate)
        receipt["gate"] = report
        if baseline:
            receipt["baseline"] = {"path": baseline["path"]} if "error" not in baseline else baseline
        write_whole(args.out, json.dumps(receipt, indent=1) + "\n")
    except Exception as exc:  # anything else is a run that could not happen: no receipt, exit 2
        print(f"bench_action_profile: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(action_profile.markdown(receipt))
    print(f"receipt: {args.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
