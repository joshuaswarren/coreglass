#!/usr/bin/env python3
"""G26: repeat the desktop action loop on a virtual display and gate its p95 latency and peak RAM.

One fast turn is not a p95, and a loop that needs more memory than a small VM has does not run
on one. This starts a virtual X display with one labelled window on it, repeats the loop
`coreglass.action_loop` times -- capture the whole screen, read it with tesseract, click the
match, wait for the display to acknowledge the pointer -- and gates the run:

    p95 latency  < 1000 ms      (nearest rank over the turns, recomputed from them)
    peak RAM     < 2 GiB        (the largest resident set of the loop's process tree)
    machine      <= 4 CPUs and <= 8 GiB, so the numbers mean what the budget says

Exit 0: under every budget. Exit 1: a budget is broken. Exit 2: the loop did not run, no receipt.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coreglass import action_loop  # the loop and its gate live in the package


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


DECOY = "CANCEL"  # the label the loop must not click
CGROUP = Path("/sys/fs/cgroup")
UNLIMITED = 1 << 62  # cgroup v1 writes a sentinel near 2^63 when a group has no limit


def machine(proc=Path("/proc"), cgroup=CGROUP):
    """The CPUs and the memory the loop may use, and how they were found.

    A cgroup limit is what the loop really runs under, so it wins over what the kernel reports
    for the whole machine; a limit larger than the machine's memory is the machine's memory.
    """
    cpus = float(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    cpu_limit = "affinity"
    quota = read_text(cgroup / "cpu.max")
    if quota and not quota.startswith("max"):
        allowed, period = (int(part) for part in quota.split())
        cpus, cpu_limit = min(cpus, allowed / period), "cgroup v2 cpu.max"
    host_memory = 1024 * int(next(line.split()[1] for line in read_text(proc / "meminfo").splitlines()
                                  if line.startswith("MemTotal:")))
    memory, memory_limit = host_memory, "MemTotal"
    for name, label in (("memory.max", "cgroup v2 memory.max"),
                        ("memory/memory.limit_in_bytes", "cgroup v1 memory.limit_in_bytes")):
        text = read_text(cgroup / name)
        if text and text != "max" and 0 < int(text) < UNLIMITED:
            memory, memory_limit = min(int(text), host_memory), label
            break
    return {"cpus": cpus, "memory_bytes": memory, "memory_limit": memory_limit, "cpu_limit": cpu_limit,
            "host_cpus": os.cpu_count() or 1, "host_memory_bytes": host_memory,
            "kernel": platform.release(),
            "os": next((line.split("=", 1)[1].strip('"') for line in read_text("/etc/os-release").splitlines()
                        if line.startswith("PRETTY_NAME=")), platform.platform())}


def free_display():
    for number in range(90, 200):
        if not Path(f"/tmp/.X11-unix/X{number}").exists() and not Path(f"/tmp/.X{number}-lock").exists():
            return f":{number}"
    raise action_loop.ActionLoopError("no free X display between :90 and :199")


def wait_for(check, what, timeout=30.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if check():
            return
        time.sleep(0.2)
    raise action_loop.ActionLoopError(f"{what} was not ready after {timeout:.0f} s")


def target(text, ready, width, height):
    """Draw the label and a decoy on the desktop and keep the window; the harness waits for `ready`.

    Tk draws with Xft and fontconfig, which a bare container has once a font package is installed; an
    X core font tool can come up with nothing to draw.
    """
    import tkinter as tk

    root = tk.Tk()
    root.geometry(f"{width}x{height}+0+0")
    root.title("coreglass action loop target")
    canvas = tk.Canvas(root, width=width, height=height, bg="white", highlightthickness=0)
    canvas.pack()
    box_w, box_h, top = (width - 160) // 2, height // 3, height // 4
    for i, label in enumerate((DECOY, text)):
        left = 60 + i * (box_w + 40)
        canvas.create_rectangle(left, top, left + box_w, top + box_h, fill="#e8eef7", outline="black")
        canvas.create_text(left + box_w // 2, top + box_h // 2, text=label,
                           font=("DejaVu Sans", max(14, height // 12)), fill="black")
    root.update()
    Path(ready).write_text("ready", encoding="utf-8")
    root.mainloop()


def desktop(display, text, width, height):
    """Start Xvfb on `display` and map the target window; return the Popen of each."""
    for binary in ("Xvfb", "xdpyinfo", "xdotool", "scrot", "tesseract"):
        if not shutil.which(binary):
            raise action_loop.ActionLoopError(f"{binary} is not installed: the loop needs a local display and OCR")
    server = subprocess.Popen(["Xvfb", display, "-screen", "0", f"{width}x{height}x24", "-nolisten", "tcp"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = dict(os.environ, DISPLAY=display)
    wait_for(lambda: subprocess.run(["xdpyinfo"], env=env, capture_output=True, check=False).returncode == 0,
             f"Xvfb on {display}")
    ready = Path(tempfile.mkdtemp(prefix="coreglass-action-loop-")) / "ready"
    window = subprocess.Popen([sys.executable, __file__, "--target", "--text", text, "--ready", str(ready),
                               "--width", str(width), "--height", str(height)], env=env)
    # A bare Xvfb takes the pointer motion and drops it, so an unmapped window would let the loop
    # "succeed" at a click that never moved. Wait for the window itself, and for it to stay up.
    wait_for(lambda: ready.exists() or window.poll() is not None, "the target window")
    if window.poll() is not None:
        raise action_loop.ActionLoopError(f"the target window exited with {window.returncode} before it was ready")
    return server, window


def readable(image, text, display, attempts=6):
    """Wait until OCR reads `text` on the desktop: a desktop with no readable label fails here, once."""
    words = []
    for _ in range(attempts):
        action_loop.scrot(image, display)
        words = action_loop.ocr(image)
        try:
            action_loop.locate(words, text)
            return
        except action_loop.ActionLoopError:
            time.sleep(0.5)  # the first draw reaches the screen a moment after the window is mapped
    raise action_loop.ActionLoopError(
        f"OCR read {[w['text'] for w in words][:20]} on the desktop and none of it matches {text!r}; "
        f"the capture is {image}")


def run(args):
    display = args.display or free_display()
    server, window = desktop(display, args.text, args.width, args.height)
    try:
        os.environ["DISPLAY"] = display  # xdotool clicks the display of this process
        image = Path(args.image)
        readable(image, args.text, display)
        receipt = action_loop.measure(args.text, turns=args.turns, warmup=args.warmup, image=str(image),
                                      capture_fn=lambda path: action_loop.scrot(path, display),
                                      click_fn=lambda x, y: action_loop.click(x, y))
        receipt["machine"] = machine()
        receipt["display"] = {"width": args.width, "height": args.height, "server": "Xvfb"}
    finally:
        window.terminate()
        server.terminate()
        window.wait(timeout=30)
        server.wait(timeout=30)
    gate = dict(p95_budget_ms=args.p95_budget_ms, ram_budget_bytes=args.ram_budget_bytes, cpus=args.cpus,
                memory_bytes=args.memory_bytes, min_turns=args.min_turns)
    report = action_loop.analyze_run(receipt, **gate)
    receipt["summary"] = {key: report[key] for key in ("turns", "p50_ms", "p95_ms", "max_ms", "peak_rss_bytes",
                                                       "lost_clicks", "failed_turns")}
    text = json.dumps(receipt, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    # The verdict is the one of the receipt as written: what CI keeps is what was gated.
    report = action_loop.analyze_run(json.loads(text), **gate)
    print(action_loop.markdown_run(report))
    if args.json:
        print(text)
    return 0 if report["ok"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="action-loop-budget", description=__doc__.splitlines()[0])
    parser.add_argument("--text", default="APPLY", help="label the loop finds and clicks (default APPLY)")
    parser.add_argument("--turns", type=int, default=30, help="turns to measure after the warm-up (default 30)")
    parser.add_argument("--warmup", type=int, default=2,
                        help="turns to run and leave out of the receipt, so the first load of the OCR model is not "
                             "counted (default 2)")
    parser.add_argument("--image", default="action-loop-screen.png", help="where each capture is written")
    parser.add_argument("--display", help="X display to use (default: the first free one from :90)")
    parser.add_argument("--width", type=int, default=900, help="width of the screen (default 900)")
    parser.add_argument("--height", type=int, default=600, help="height of the screen (default 600)")
    parser.add_argument("--p95-budget-ms", type=float, default=action_loop.DEFAULT_P95_MS,
                        help="largest p95 loop latency that passes (default 1000)")
    parser.add_argument("--ram-budget-bytes", type=float, default=action_loop.DEFAULT_RAM_BYTES,
                        help="largest peak RAM of the loop's process tree that passes (default 2 GiB)")
    parser.add_argument("--cpus", type=float, default=action_loop.DEFAULT_CPUS,
                        help="most CPUs the machine may have (default 4)")
    parser.add_argument("--memory-bytes", type=float, default=action_loop.DEFAULT_MEMORY_BYTES,
                        help="most memory the machine may have (default 8 GiB)")
    parser.add_argument("--min-turns", type=int, default=action_loop.MIN_TURNS,
                        help="fewest turns before a p95 means anything (default 20)")
    parser.add_argument("-o", "--out", help="write the JSON receipt here as well")
    parser.add_argument("--json", action="store_true", help="print the JSON receipt as well")
    parser.add_argument("--target", action="store_true", help="draw the target window instead of measuring (internal)")
    parser.add_argument("--ready", help="with --target: the file to write once the buttons are drawn")
    args = parser.parse_args(argv)
    if args.target:
        return target(args.text, args.ready, args.width, args.height)
    if args.turns < 1 or args.warmup < 0:
        parser.error("--turns must be 1 or more and --warmup 0 or more")
    try:
        return run(args)
    except (action_loop.ActionLoopError, OSError, ValueError) as exc:
        print(f"action-loop-budget: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
