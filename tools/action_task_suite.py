#!/usr/bin/env python3
"""G26: twenty fixed screen tasks through capture, OCR, target choice, click and an on-screen check.

    tools/action_task_suite.py -o receipts/action-task-suite/receipt.json
    systemd-run --user --scope python3 tools/action_task_suite.py -o out/suite.json

Ten tasks run on a desktop (a Tk window on an Xvfb display, captured with scrot, clicked with
xdotool) and ten in a browser (headless Chrome over the DevTools pipe). Each task paints a
scene, waits until OCR can read its title, then runs `coreglass.action_loop`: capture the
whole surface, read it with local tesseract, pick the label the instruction names, click its
centre. The clock of that loop is the screen-to-action latency. Afterwards the suite captures
the surface again and reads it: the task passes when the expected result text is on screen.

Nothing in the measured path reads a DOM or a layout: the browser surface is driven with
input events and screenshots only, and every click coordinate comes from an OCR box. The
`coreglass.action_tasks.layout` geometry goes to the surface and is never read back.

Two negative controls ask for the wrong label on a real scene and still expect the right
result; the suite must click them and then reject what the screen shows.

Exit 0: the gate passed. Exit 1: the gate failed (receipt written). Exit 2: the suite could
not run, so there is no receipt.
"""

from __future__ import annotations

import argparse
import base64
import html as html_module
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import action_footprint, action_loop, action_tasks, build
from tools import browser_action_loop
from tools.ci import action_loop_budget

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "receipts" / "action-task-suite" / "baseline.json"
DESKTOP_FIXTURE = ROOT / "tools" / "action_task_desktop.py"
START_TIMEOUT_S = 20
READY_TIMEOUT_S = 20
VERIFY_SETTLE_S = (0.15, 0.35, 0.6)  # between the click and each result capture


class SuiteError(RuntimeError):
    """The suite could not run: a missing binary, a display that never came up, no browser."""


def require_binaries(browser):
    """Name everything the suite needs before any task starts."""
    missing = [name for name in ("tesseract", "xdotool", "scrot", "Xvfb", "xdpyinfo")
               if not shutil.which(name)]
    if importlib.util.find_spec("tkinter") is None:
        missing.append("python3-tk (tkinter)")
    if not browser:
        missing.append("Chrome or Chromium (--browser)")
    if missing:
        raise SuiteError(f"needs local {', '.join(missing)}; no cloud fallback")


def screen_text(words):
    """Every OCR word of a screen, top to bottom and left to right."""
    return " ".join(w["text"] for w in sorted(words, key=lambda w: (w["box"][1], w["box"][0])))


def wait_for_text(surface, text, path, timeout=READY_TIMEOUT_S):
    """Capture and read until `text` is on screen. Readiness is pixels, not a DOM query."""
    deadline = time.monotonic() + timeout
    while True:
        surface.capture(path)
        words = action_loop.ocr(path)
        try:
            action_loop.locate(words, text)
            return words
        except action_loop.ActionLoopError:
            pass
        if time.monotonic() > deadline:
            raise SuiteError(f"{text!r} never became readable on the {surface.name} surface "
                             f"in {timeout}s; the screen read {screen_text(words)!r}")
        time.sleep(0.1)


# --- surfaces ---------------------------------------------------------------------------


class Desktop:
    """One Xvfb display; each task gets its own Tk window on it."""

    name = "desktop"
    click_verification = "pointer position"

    def __init__(self):
        self.display = None
        self._xvfb = None
        self._window = None
        self._display_before = None
        for _attempt in range(4):
            display = action_loop_budget.free_display()
            self._xvfb = subprocess.Popen(
                ["Xvfb", display, "-screen", "0",
                 f"{action_tasks.SCREEN[0]}x{action_tasks.SCREEN[1]}x24", "-nolisten", "tcp"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if self._wait_for_display(display):
                self.display = display
                # xdotool runs through coreglass.action_loop, which inherits this environment.
                self._display_before = os.environ.get("DISPLAY")
                os.environ["DISPLAY"] = display
                return
            self._xvfb.terminate()
            self._xvfb.wait()
        raise SuiteError("no Xvfb display came up")

    def _wait_for_display(self, display):
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._xvfb.poll() is not None:
                return False
            probe = subprocess.run(["xdpyinfo", "-display", display], capture_output=True,
                                   check=False)
            if probe.returncode == 0:
                return True
            time.sleep(0.1)
        return False

    def env(self):
        return {**os.environ, "DISPLAY": self.display}

    def start(self, scene, tmp):
        self.stop_window()
        path = Path(tmp) / f"{scene['id']}-scene.json"
        path.write_text(json.dumps({"title": scene["title"], "width": action_tasks.SCREEN[0],
                                    "height": action_tasks.SCREEN[1],
                                    "items": action_tasks.layout(scene)}))
        self._window = subprocess.Popen([sys.executable, str(DESKTOP_FIXTURE), str(path)],
                                        env=self.env(), stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(0.2)
        if self._window.poll() is not None:
            raise SuiteError(f"the desktop fixture exited: "
                             f"{self._window.stderr.read().decode(errors='replace').strip()}")

    def capture(self, path):
        action_loop.scrot(path, self.display)

    def click(self, x, y):
        return action_loop.click(x, y)

    def pids(self):
        """The X server and the window: the surface the loop acts on, apart from the loop."""
        return {proc.pid for proc in (self._xvfb, self._window) if proc is not None}

    def stop_window(self):
        if self._window is not None:
            self._window.terminate()
            try:
                self._window.wait(5)
            except subprocess.TimeoutExpired:
                self._window.kill()
                self._window.wait()
            if self._window.stderr:
                self._window.stderr.close()
            self._window = None

    def close(self):
        self.stop_window()
        if self._xvfb is not None:
            self._xvfb.terminate()
            self._xvfb.wait()
        # Nothing may inherit a display that is about to be gone.
        if self._display_before is None:
            os.environ.pop("DISPLAY", None)
        else:
            os.environ["DISPLAY"] = self._display_before


class Page(browser_action_loop.Browser):
    """Headless Chrome driven by screenshots and input events only: no DOM is ever read."""

    name = "browser"
    click_verification = "the on-screen result"

    def open(self, markup):
        if not self._session:
            target = self.call("Target.createTarget", url="about:blank")["targetId"]
            self._session = self.call("Target.attachToTarget", targetId=target,
                                      flatten=True)["sessionId"]
        self.call("Emulation.setDeviceMetricsOverride", width=action_tasks.SCREEN[0],
                  height=action_tasks.SCREEN[1], deviceScaleFactor=1, mobile=False)
        self.call("Page.navigate", url="data:text/html;charset=utf-8," + quote(markup))
        # A screenshot taken before the navigation commits is refused; wait for a paint.
        deadline = time.monotonic() + START_TIMEOUT_S
        while True:
            try:
                self.call("Page.captureScreenshot", format="png")
                return
            except action_loop.ActionLoopError:
                if time.monotonic() > deadline:
                    raise SuiteError("the browser page never became capturable") from None
                time.sleep(0.05)

    def capture(self, path):
        shot = self.call("Page.captureScreenshot", format="png")
        Path(path).write_bytes(base64.b64decode(shot["data"]))

    def click(self, x, y):
        self.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        for kind in ("mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left",
                      clickCount=1)
        return [x, y]


def page_markup(scene):
    """The browser fixture for one scene: absolute labels, one status line, clicks set it."""
    parts = [(f"<!doctype html><meta charset=utf-8>"
              f"<title>{html_module.escape(scene['title'])}</title>"
              f"<style>body{{margin:0;background:#fff}}"
              f".label,.button{{position:absolute;box-sizing:border-box;display:flex;"
              f"align-items:center;color:#000;background:#fff}}"
              f".title{{font:bold 30px 'DejaVu Sans',sans-serif}}"
              f".status{{font:26px 'DejaVu Sans',sans-serif}}"
              f".button{{justify-content:center;font:26px 'DejaVu Sans',sans-serif;"
              f"border:2px solid #000}}</style>")]
    for item in action_tasks.layout(scene):
        style = (f"left:{item['x']}px;top:{item['y']}px;width:{item['width']}px;"
                 f"height:{item['height']}px")
        text = html_module.escape(item["text"])
        if item["kind"] == "button":
            parts.append(f"<button class=button style='{style}' "
                         f"data-result='{html_module.escape(item['result'])}'>{text}</button>")
        else:
            parts.append(f"<div class='label {item['kind']}' style='{style}'>{text}</div>")
    parts.append("<script>document.addEventListener('click', e => {"
                 "const b = e.target.closest('button');"
                 "if (b) document.querySelector('.status').textContent ="
                 "'Status ' + b.dataset.result;}, true);</script>")
    return "".join(parts)


class BrowserSurface:
    """One browser for every browser task."""

    name = "browser"
    click_verification = "the on-screen result"

    def __init__(self, binary, extra=()):
        self._tmp = tempfile.TemporaryDirectory(prefix="coreglass-suite-",
                                                ignore_cleanup_errors=True)
        self._page = Page(binary, self._tmp.name, extra)
        self.product = self._page.call("Browser.getVersion")["product"]

    def start(self, scene, _tmp):
        self._page.open(page_markup(scene))

    def capture(self, path):
        self._page.capture(path)

    def click(self, x, y):
        return self._page.click(x, y)

    def close(self):
        try:
            self._page.__exit__(None, None, None)
        finally:
            self._tmp.cleanup()


# --- one task --------------------------------------------------------------------------


def run_one(surface, scene, instruction, expect, tmp, row):
    """Paint `scene`, click the label `instruction` names, check the screen for `expect`."""
    row.update({"surface": surface.name, "instruction": instruction, "expect": expect,
                "passed": False, "latency_ms": None})
    before = Path(tmp) / f"{row['id']}-before.png"
    after = Path(tmp) / f"{row['id']}-after.png"
    surface.start(scene, tmp)
    wait_for_text(surface, scene["title"], before)

    try:
        action = action_loop.run_action_loop(before, instruction, click_fn=surface.click,
                                             capture_fn=surface.capture)
    except action_loop.ActionLoopError as exc:
        row["error"] = str(exc)
        return row

    row.update({"latency_ms": action["total_ms"], "stages_ms": action["stages_ms"],
                "clicked_label": action["match"]["text"], "match": action["match"],
                "click": action["click"], "screen": before.name,
                "click_verified_by": surface.click_verification})

    started = time.perf_counter()
    words = []
    for settle in VERIFY_SETTLE_S:
        time.sleep(settle)
        surface.capture(after)
        words = action_loop.ocr(after)
        try:
            action_loop.locate(words, expect)
            row["passed"] = True
            break
        except action_loop.ActionLoopError:
            continue
    row.update({"verify_ms": round((time.perf_counter() - started) * 1000, 1),
                "result_text": screen_text(words)})
    return row


def attempt(surfaces, scene, instruction, expect, tmp, row, browser, extra):
    """Run one task or control; a surface that breaks fails that row, not the whole suite."""
    row.update({"surface": scene["surface"], "instruction": instruction, "expect": expect,
                "passed": False, "latency_ms": None})
    try:
        return run_one(surface_for(surfaces, scene, browser, extra), scene, instruction,
                       expect, tmp, row)
    except (SuiteError, action_loop.ActionLoopError, OSError, ValueError,
            subprocess.SubprocessError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row


# --- footprint -------------------------------------------------------------------------


def memory_max(proc=Path("/proc"), base=Path("/sys/fs/cgroup")):
    """The memory cap of our own cgroup, when it has one; None when it is unlimited."""
    try:
        rows = (proc / "self/cgroup").read_text().splitlines()
        path = next(row[3:] for row in rows if row.startswith("0::/"))
        raw = (base / path.lstrip("/") / "memory.max").read_text().strip()
    except (OSError, StopIteration):
        return None
    return None if raw == "max" else int(raw)


class TreeFootprint:
    """Peak RSS and CPU of this process and everything it starts, sampled from /proc.

    The tree covers the runner, Xvfb, the Tk windows, Chrome and every tesseract child. A
    cgroup reading is added when the suite runs in its own scope (`systemd-run --user
    --scope`); the /proc numbers are always there, and they are the ones the gate reads.
    """

    INTERVAL_S = 0.05

    def __init__(self):
        self._stop = threading.Event()
        self._thread = None
        self._samples = []
        self._ticks = os.sysconf("SC_CLK_TCK")
        self._page = os.sysconf("SC_PAGE_SIZE")
        self._last_ticks = {}
        self._cpu_ticks = 0

    def _tree(self):
        """(resident bytes, cpu ticks so far, largest single process) of our process tree.

        CPU time is accumulated per process, so the counter never falls when a short-lived
        child — a tesseract run, a scrot — exits between two samples.
        """
        stats = {}
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                raw = Path(f"/proc/{name}/stat").read_text()
                resident = int(Path(f"/proc/{name}/statm").read_text().split()[1])
            except (OSError, ValueError, IndexError):
                continue
            fields = raw[raw.rindex(")") + 2:].split()
            stats[int(name)] = (int(fields[1]), int(fields[11]) + int(fields[12]), resident)
        total, largest, stack = 0, 0, [os.getpid()]
        seen = set()
        while stack:
            pid = stack.pop()
            if pid in seen or pid not in stats:
                continue
            seen.add(pid)
            _ppid, ticks, resident = stats[pid]
            total += resident * self._page
            largest = max(largest, resident * self._page)
            # A process seen for the first time was started inside the window: count all of
            # its ticks. One that comes back with fewer ticks had its pid reused.
            before = self._last_ticks.get(pid)
            self._cpu_ticks += ticks if before is None else max(0, ticks - before)
            self._last_ticks[pid] = ticks
            stack += [child for child, row in stats.items() if row[0] == pid]
        return total, self._cpu_ticks, largest

    def _poll(self):
        while not self._stop.wait(self.INTERVAL_S):
            self._samples.append((time.monotonic_ns(), *self._tree()))

    def __enter__(self):
        self._first = (time.monotonic_ns(), *self._tree())
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join()
        self._last = (time.monotonic_ns(), *self._tree())
        return False

    def summary(self):
        samples = [self._first, *self._samples, self._last]
        machine = action_loop_budget.machine()
        machine["cgroup_memory_max_bytes"] = memory_max()  # this scope, not the cgroup root
        cpus = machine["cpus"]  # the limit the loop really runs under

        def percent(a, b):
            wall = b[0] - a[0]
            if wall <= 0 or b[2] < a[2]:
                return 0.0
            return min(100 * cpus, 100 * (b[2] - a[2]) / self._ticks / (wall / 1e9))

        windows = list(pairwise(samples))
        peak = max(windows, key=lambda pair: percent(*pair)) if windows else (samples[0],
                                                                            samples[0])
        return {
            "scope": "process tree: runner, surfaces, browser and OCR",
            "window": "the whole suite",
            "samples": len(samples),
            "interval_ms": round(self.INTERVAL_S * 1000),
            "peak_ram_bytes": max(s[1] for s in samples),
            "max_process_ram_bytes": max(s[3] for s in samples),
            "ram_source": "/proc statm resident pages of the process tree (sampled)",
            "wall_ms": round((self._last[0] - self._first[0]) / 1e6, 1),
            "cpu_ms": round((self._last[2] - self._first[2]) / self._ticks * 1000, 1),
            "cpu_source": "/proc utime+stime of the process tree over wall time; 100% is one "
                          "logical CPU. A process first seen in a window contributes all of "
                          "its ticks to that window, so the peak is an upper bound.",
            "cpu_pct": round(percent(self._first, self._last), 2),
            "peak_cpu_pct": round(percent(*peak), 2),
            "peak_cpu_window_ms": round((peak[1][0] - peak[0][0]) / 1e6, 1),
            "machine": machine,
        }


def cgroup_scope():
    """Our own cgroup v2 scope, when the suite runs in one; otherwise None."""
    try:
        root = action_footprint.own_scope()
        action_footprint._read(root)
    except (ValueError, OSError):
        return None
    return root


# --- the suite -------------------------------------------------------------------------


def tool_versions(surfaces):
    """What read the pixels and what drew them, for anyone repeating the run."""
    proc = subprocess.run(["tesseract", "--version"], capture_output=True, text=True,
                          check=False)
    lines = (proc.stdout or proc.stderr).splitlines()
    found = {"tesseract": lines[0].strip() if lines else "unknown"}
    if "browser" in surfaces:
        found["browser"] = surfaces["browser"].product
    return found


def surface_for(surfaces, scene, browser, extra):
    """The surface of a scene's kind, started on first use."""
    if scene["surface"] not in surfaces:
        surfaces[scene["surface"]] = (Desktop() if scene["surface"] == "desktop"
                                      else BrowserSurface(browser, extra))
    return surfaces[scene["surface"]]


def run(tasks, controls, browser, extra=(), only=()):
    """Run every task and control; returns the receipt without its gate."""
    surfaces = {}
    results, control_rows = [], []
    scope = cgroup_scope()
    with tempfile.TemporaryDirectory(prefix="coreglass-tasks-", ignore_cleanup_errors=True) as tmp:
        with TreeFootprint() as meter, \
                (action_footprint.measure(scope) if scope else nullcontext()) as cgroup:
            try:
                for scene in tasks:
                    if only and scene["id"] not in only:
                        results.append({"id": scene["id"], "surface": scene["surface"],
                                        "instruction": scene["instruction"],
                                        "expect": scene["expect"], "skipped": True,
                                        "passed": False, "latency_ms": None})
                        continue
                    results.append(attempt(surfaces, scene, scene["instruction"],
                                           scene["expect"], tmp, {"id": scene["id"]},
                                           browser, extra))
                for control in controls:
                    scene = action_tasks.control_task(control)
                    if only and scene["surface"] not in surfaces:
                        # --only left this surface out: the control cannot run, and the
                        # gate must see that it never clicked.
                        control_rows.append({"id": control["id"], "surface": scene["surface"],
                                             "instruction": control["instruction"],
                                             "expect": control["expect"], "clicked": False,
                                             "accepted": False, "latency_ms": None,
                                             "control_of": scene["id"],
                                             "error": "the surface was left out by --only"})
                        continue
                    row = attempt(surfaces, scene, control["instruction"], control["expect"],
                                  tmp, {"id": control["id"]}, browser, extra)
                    row.update({"clicked": row["latency_ms"] is not None,
                                "accepted": row["passed"], "control_of": scene["id"]})
                    control_rows.append(row)
            finally:
                for surface in surfaces.values():
                    surface.close()
        footprint = meter.summary()
        if scope:
            footprint["cgroup"] = cgroup

    receipt = {"schema": action_tasks.TASK_SUITE_SCHEMA, "prov": "measured",
               "screen": list(action_tasks.SCREEN),
               "surfaces": sorted(surfaces),
               "interfaces": sorted(name for _, name in socket.if_nameindex()),
               "tools": tool_versions(surfaces),
               "tasks": results,
               "negative_controls": control_rows,
               "footprint": footprint,
               "budget_ms": action_tasks.BUDGET_MS}
    receipt.update(action_tasks.summarize(results))
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--out", help="write the JSON receipt here instead of stdout")
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE),
                        help="committed baseline receipt the gate compares with")
    parser.add_argument("--browser", default=build.browser(),
                        help="Chrome or Chromium binary (default: the first one on PATH)")
    parser.add_argument("--browser-arg", action="append", default=[], metavar="ARG",
                        help="extra browser switch, e.g. --browser-arg=--no-sandbox")
    parser.add_argument("--only", action="append", default=[], metavar="TASK",
                        help="run only these task ids; the gate then fails on the rest")
    args = parser.parse_args(argv)
    try:
        require_binaries(args.browser)
        receipt = run(action_tasks.TASKS, action_tasks.NEGATIVE_CONTROLS, args.browser,
                      args.browser_arg, args.only)
    except (SuiteError, action_loop.ActionLoopError, OSError, ValueError,
            subprocess.SubprocessError) as exc:
        # A traceback exits 1, and here 1 means "the gate failed": a suite that never ran
        # must not read as a slow one.
        print(f"action-task-suite: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    try:
        baseline = json.loads(Path(args.baseline).read_text())
        receipt["baseline"] = {"path": str(Path(args.baseline).relative_to(ROOT))
                               if Path(args.baseline).is_relative_to(ROOT) else args.baseline,
                               "completion_rate": baseline.get("completion_rate")}
        receipt["gate"] = action_tasks.gate(receipt, baseline)
    except (OSError, ValueError, KeyError) as exc:
        # A baseline that cannot be read, or a control whose instruction names no button,
        # is a broken gate, not a broken suite: fail the run on it.
        receipt["baseline"] = {"path": args.baseline}
        receipt["gate"] = {"ok": False, "failures": [f"{type(exc).__name__}: {exc}"],
                           "baseline_completion_rate": None,
                           "completion_rate": receipt.get("completion_rate"),
                           "p95_ms": (receipt.get("latency_ms") or {}).get("p95"),
                           "budget_ms": action_tasks.BUDGET_MS}
    text = json.dumps(receipt, indent=1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(action_tasks.markdown(receipt))
    if not args.out:
        print(text)
    return 0 if receipt["gate"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
