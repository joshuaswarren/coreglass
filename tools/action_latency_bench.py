#!/usr/bin/env python3
"""G26: the screen-to-action latency benchmark — six desktop and browser workflows, one receipt.

    tools/action_latency_bench.py -o out/action-latency.json
    tools/action_latency_bench.py --reps 7 --scenarios browser-menu,desktop-dialog
    tools/action_latency_bench.py --list

Every scenario is one GUI workflow an agent could be given, on a surface it has to look at first:

    desktop-dialog    a GTK dialog asks "Save changes?": click Apply, not Cancel; the dialog exits 0
    desktop-entry     a GTK entry dialog asks "Name:": click the entry below the label, type a line,
                      Return; yad prints the line
    desktop-terminal  an xterm prints "Name:": click after the prompt, type a line, Return; the
                      shell writes the line
    browser-button    a page with a Cancel and a decoy Apply outside the region: click Apply
    browser-form      a form with two fields: click the "Full name" placeholder, type; the field
                      holds the text
    browser-menu      a menu bar: click File, then Open; the page records the choice

Each step of a workflow is one action loop, receipted as coreglass/action-loop/v1: the clock starts
at the screen capture, local tesseract reads the pixels, the match is located and aimed at, the input
is sent, and the surface must confirm that the action executed — the dialog exits with the right code,
yad or the shell receives the line, the page records a trusted click or its field holds the text. A
sent click or key the surface did not acknowledge is an error, never a receipt. No network, no model.

Setup is not timed: Xvfb, Chrome, the pages and the apps, and the restart between repetitions. Each
scenario runs --warmup unrecorded times, then --reps recorded times. The receipt is
coreglass/action-latency-bench/v1:

    {"schema": "coreglass/action-latency-bench/v1", "prov": "measured", "budget_ms": 1000.0,
     "reps": 5, "warmup": 1, "environment": {"os": "...", "ocr": "tesseract 5.3.0", ...},
     "scenarios": [{"id": "browser-button", "surface": "browser", "title": "...", "tool": "Chrome/...",
                    "region": [100, 160, 600, 200],
                    "steps": [{"label": "Apply", "action": "click", "aim": "centre"}],
                    "runs": [{"run": 1, "total_ms": 312.4, "ok": true,
                              "steps": [{"schema": "coreglass/action-loop/v1", ..., "region": [100, 160, 600, 200],
                                         "match": {"text": "Apply", "conf": 96.8, "box": [290, 88, 80, 30]},
                                         "click": {"x": 430, "y": 263, "verified": [430, 263], "target": "apply",
                                                   "trusted": true}, ...}, ...]}, ...],
                    "total_ms": {"min": 180.2, "median": 210.4, "max": 330.0},
                    "stages_ms": {"capture": 40.1, "ocr": 230.4, "decide": 0.1, "click": 5.2},
                    "ok": true}, ...],
     "max_ms": 330.0, "ok": true}

Each step is a coreglass/action-loop/v1 receipt with `action` (click or type) and `region`, the part
of the surface it looked at: `match.box` is in region pixels, `click` in surface pixels. A type step
adds a `type` stage and `typed`, what the surface received. A run's `total_ms` is the sum of its
steps, consecutive loops without a reset between them; `stages_ms` are the per-stage medians over
the runs. Exit 0: every recorded step under the 1 s budget. Exit 1: any over it (the receipt is still
written). Exit 2: a scenario did not complete, no receipt.
"""

import argparse
import json
import os
import platform
import re
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import action_loop, build
from tools.browser_action_loop import PAGE as BUTTON_PAGE
from tools.browser_action_loop import REGION as BUTTON_REGION
from tools.browser_action_loop import Browser

SCHEMA = "coreglass/action-latency-bench/v1"
STAGES = ("capture", "ocr", "decide", "click", "type")
TYPED = "GLM-5"  # five keys: two capitals, a hyphen and a digit
TYPE_DELAY_MS = 12  # xdotool type --delay 0 drops keys on a busy X server
PRESS_DELAY_MS = 10  # xdotool click holds the button 100 ms by default, a human's press
CONFIRM_TIMEOUT_S = 5
START_TIMEOUT_S = 20
LAUNCH_ATTEMPTS = 5  # an app that could not open a display that is up is launched again
SCREEN = (900, 600)
GTK_FONT = "DejaVu Sans 18"  # yad's labels and buttons, through a private gtk-3.0/settings.ini
XTERM_FONT = ("DejaVu Sans Mono", 20)  # face and size of the terminal's prompt
MENU_TARGETS = {"File": "file", "Open": "open"}  # the menu item each label means on the page


@dataclass(frozen=True)
class Step:
    """One action loop: find `label`, aim at it, click it, and for a type step type `text` there."""
    label: str
    action: str = "click"  # click | type
    aim: str = "centre"  # centre of the match | after it on its line | below it
    text: str = ""

    def as_dict(self):
        return {k: v for k, v in (("label", self.label), ("action", self.action), ("aim", self.aim),
                                  ("text", self.text)) if v}


@dataclass(frozen=True)
class Scenario:
    id: str
    surface: str  # desktop | browser
    title: str
    steps: tuple[Step, ...]


SCENARIOS = {
    "desktop-dialog": Scenario(
        "desktop-dialog", "desktop", "Choose Apply, not Cancel, in a GTK dialog", (Step("Apply"),)),
    "desktop-entry": Scenario(
        "desktop-entry", "desktop", "Answer a GTK entry dialog: click below its label, type, Return",
        (Step("Name:", "type", "below", TYPED),)),
    "desktop-terminal": Scenario(
        "desktop-terminal", "desktop", "Answer an xterm prompt: click after it, type, Return",
        (Step("Name:", "type", "after", TYPED),)),
    "browser-button": Scenario(
        "browser-button", "browser",
        "Click Apply on a page with a Cancel and a decoy Apply outside the region", (Step("Apply"),)),
    "browser-form": Scenario(
        "browser-form", "browser", "Fill the Name field of a two-field form",
        (Step("Full name", "type", "centre", TYPED),)),
    "browser-menu": Scenario(
        "browser-menu", "browser", "Open File, then Open, in a menu bar", (Step("File"), Step("Open"))),
}


def aim(match, rule, origin=(0, 0)):
    """Where to click for `match`, in surface pixels: its centre, just after it on its line, or just below it."""
    x, y, width, height = match["box"]
    if rule == "centre":
        return match["point"][0] + origin[0], match["point"][1] + origin[1]
    if rule == "after":  # the input line of a terminal continues past its prompt
        return x + width + max(12, height // 2) + origin[0], match["point"][1] + origin[1]
    if rule == "below":  # an entry dialog stacks its field under the label
        return match["point"][0] + origin[0], y + height + round(height * 1.25) + origin[1]
    raise ValueError(f"unknown aim {rule!r}")


# --- surfaces -------------------------------------------------------------------------------------


class Surface:
    """What a scenario runs on. The runner times `capture`, `click` and `type`; `reset` is not timed.

    `click` and `type` send the input, wait for the surface to confirm that the action executed, and
    return that confirmation for the receipt; one that does not come is an ActionLoopError. `click`
    always includes `verified`, the position the surface acknowledged the pointer at.
    """

    tool = ""
    region = None  # what the loop looks at on the surface: x, y, width, height in its pixels

    def reset(self):
        raise NotImplementedError

    def wait_ready(self, step):
        """Blocks until a fresh `reset` can be captured; only an app that paints a window needs it."""

    def capture(self, path, step):
        raise NotImplementedError

    def origin(self, step):
        raise NotImplementedError

    def click(self, x, y, step):
        raise NotImplementedError

    def type(self, text, step):
        raise NotImplementedError

    def close(self):
        pass


def _ms(a, b):
    return round((b - a) * 1000, 1)


def _tool(cmd, env=None, timeout=CONFIRM_TIMEOUT_S):
    """Run one local binary and return it; name the binary when it is missing or slow."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False, env=env)
    except FileNotFoundError:
        raise action_loop.ActionLoopError(f"{cmd[0]} not found on PATH") from None
    except subprocess.TimeoutExpired:
        raise action_loop.ActionLoopError(f"{cmd[0]} timed out after {timeout}s") from None


def _run(cmd, env=None):
    proc = _tool(cmd, env)
    if proc.returncode != 0:
        raise action_loop.ActionLoopError(f"{' '.join(cmd)} exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
    return proc.stdout


def _version(cmd, env=None):
    """The first version number the binary prints, or "unknown"."""
    proc = _tool(cmd, env)
    found = re.search(r"\d+(?:\.\d+)+|\d+", f"{proc.stdout}{proc.stderr}")
    return found[0] if found else "unknown"


class _DidNotConnect(action_loop.ActionLoopError):
    """An app could not open a display that is up: a race at startup, not a broken loop."""


class Display:
    """One Xvfb with no window manager. Its address reaches children through `env`, never os.environ."""

    def __init__(self):
        read, write = os.pipe()
        try:
            self._proc = subprocess.Popen(
                ["Xvfb", "-displayfd", str(write), "-screen", "0", f"{SCREEN[0]}x{SCREEN[1]}x24",
                 "-nolisten", "tcp"], pass_fds=(write,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            os.close(write)
        with os.fdopen(read) as pipe:
            # The server writes the display number once it accepts connections; EOF means it died.
            ready = pipe.readline().strip() if select.select([read], [], [], START_TIMEOUT_S)[0] else ""
        if not ready.isdigit():
            self.close()
            raise action_loop.ActionLoopError("Xvfb did not start a display")
        self.name = f":{ready}"

    def env(self, **extra):
        return {**os.environ, "DISPLAY": self.name, **extra}

    def dead(self, wait=0):
        """The server's exit status when it is gone (after waiting `wait` seconds at most), else None."""
        try:
            return self._proc.wait(wait)
        except subprocess.TimeoutExpired:
            return None

    def accepts(self):
        """True while the server takes a connection."""
        return self.dead() is None and _tool(["xdotool", "getmouselocation", "--shell"], self.env()).returncode == 0

    def close(self):
        self._proc.terminate()
        try:
            self._proc.wait(5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()


class App(Surface):
    """One program on the display, restarted for every run; the loop looks at its window."""

    program = ""
    title = ""
    exit_code = None  # a dialog: it exits with this code when the right button is clicked

    def __init__(self, display, root):
        self.display = display
        self.root = Path(root)
        self._proc = None
        self._origin = self._size = (0, 0)
        self._config = Path(tempfile.mkdtemp(prefix="coreglass-gtk-", dir=self.root))
        (self._config / "gtk-3.0").mkdir()
        (self._config / "gtk-3.0" / "settings.ini").write_text(f"[Settings]\ngtk-font-name={GTK_FONT}\n")

    @property
    def tool(self):
        version = _version([self.program, "-version" if self.program == "xterm" else "--version"], self.env())
        return self.program if version == "unknown" else f"{self.program} {version}"

    def argv(self):
        raise NotImplementedError

    def env(self):
        return self.display.env(XDG_CONFIG_HOME=str(self._config))

    def reset(self):
        for attempt in range(1, LAUNCH_ATTEMPTS + 1):
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                self._proc.wait(5)
            self._proc = subprocess.Popen(self.argv(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                          env=self.env())
            try:
                self._locate()
                return
            except _DidNotConnect:
                if attempt == LAUNCH_ATTEMPTS:
                    raise
                time.sleep(0.2 * attempt)

    def _locate(self):
        """Wait for the window to be mapped, then keep where it is: that is the region the loop looks at."""
        deadline = time.monotonic() + START_TIMEOUT_S
        while True:
            found = _tool(["xdotool", "search", "--onlyvisible", "--name", self.title], self.env())
            if found.returncode == 0 and found.stdout.strip():
                break
            if found.stderr.strip():  # xdotool names a display it cannot open
                raise action_loop.ActionLoopError(f"xdotool search: {found.stderr.strip()}")
            if self._proc.poll() is not None:
                why = self._proc.stderr.read().strip()[-300:]
                gone = self.display.dead(1)  # an app cannot close the display; something outside did
                if gone is not None:
                    raise action_loop.ActionLoopError(f"Xvfb exited {gone} during the run; {self.program} said: {why}")
                if "cannot open display" in why and self.display.accepts():
                    # The display is up and takes connections: the app raced its startup. Launch it again.
                    raise _DidNotConnect(f"{self.program} could not open {self.display.name}: {why}")
                raise action_loop.ActionLoopError(
                    f"{self.program} exited {self._proc.returncode} before its window: {why}")
            if time.monotonic() > deadline:
                raise action_loop.ActionLoopError(
                    f"{self.program} showed no window titled {self.title!r} in {START_TIMEOUT_S}s")
            time.sleep(0.05)
        geometry = dict(line.split("=", 1) for line in
                        _run(["xdotool", "getwindowgeometry", "--shell", found.stdout.split()[0]], self.env()).split())
        self._origin = (int(geometry["X"]), int(geometry["Y"]))
        self._size = (int(geometry["WIDTH"]), int(geometry["HEIGHT"]))

    def wait_ready(self, step):
        """The app is ready once its first label reads on the window; the probe is not a measurement.

        Runs after every reset: a window that is mapped is not yet painted, and a capture of a
        blank window would read as a loop that found nothing.
        """
        probe = self.root / "ready.png"
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            self.capture(probe, step)
            try:
                action_loop.locate(action_loop.ocr(probe), step.label)
                return
            except action_loop.ActionLoopError:
                time.sleep(0.1)
        raise action_loop.ActionLoopError(f"{self.title!r} never showed {step.label!r}")

    def capture(self, path, step):
        region = ",".join(map(str, (*self._origin, *self._size)))
        _run(["scrot", "-o", "-a", region, str(path)], self.env())

    def origin(self, step):
        return self._origin

    @property
    def region(self):
        return (*self._origin, *self._size)

    def pointer(self):
        """Where the display reports the pointer."""
        got = dict(line.split("=", 1) for line in
                   _run(["xdotool", "getmouselocation", "--shell"], self.env()).split() if "=" in line)
        try:
            return [int(got["X"]), int(got["Y"])]
        except (KeyError, ValueError):
            raise action_loop.ActionLoopError(f"xdotool did not report the pointer: {got!r}") from None

    def click(self, x, y, step):
        # The display confirms the pointer at the point before the button goes down: a dialog that
        # takes the click is gone by the time a later reading could confirm anything.
        _run(["xdotool", "mousemove", str(x), str(y)], self.env())
        at = self.pointer()
        if at != [x, y]:
            raise action_loop.ActionLoopError(f"click did not land: asked ({x}, {y}), pointer at {tuple(at)}")
        _run(["xdotool", "click", "--delay", str(PRESS_DELAY_MS), "1"], self.env())
        if self.exit_code is None:
            return {"verified": at}
        try:
            code = self._proc.wait(CONFIRM_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise action_loop.ActionLoopError(
                f"click did not land on {step.label!r}: {self.title!r} stayed open") from None
        if code != self.exit_code:
            raise action_loop.ActionLoopError(
                f"click did not land on {step.label!r}: {self.program} exited {code}, not {self.exit_code}")
        return {"verified": at, "exit": code}

    def _keys(self, text):
        _run(["xdotool", "type", "--delay", str(TYPE_DELAY_MS), text], self.env())
        _run(["xdotool", "key", "Return"], self.env())

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._proc.wait(5)
        shutil.rmtree(self._config, ignore_errors=True)


class Dialog(App):
    """yad --question: Apply exits 0 and Cancel 1, so the exit code confirms which one was clicked."""

    program = "yad"
    title = "Coreglass dialog"
    exit_code = 0

    def argv(self):
        return ["yad", "--question", "--title", self.title, "--text", "Save changes?", "--width", "420",
                "--center", "--button", "Apply:0", "--button", "Cancel:1"]


class Entry(App):
    """yad --entry: Return in the entry prints the line to stdout and exits 0."""

    program = "yad"
    title = "Coreglass entry"

    def argv(self):
        return ["yad", "--entry", "--title", self.title, "--text", "Name:", "--width", "360", "--center"]

    def type(self, text, step):
        self._keys(text)
        try:
            out, _ = self._proc.communicate(timeout=CONFIRM_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise action_loop.ActionLoopError(f"Return did not close {self.title!r}: it stayed open") from None
        got = out.strip()
        if self._proc.returncode != 0 or got != text:
            raise action_loop.ActionLoopError(
                f"{self.program} received {got!r} (exit {self._proc.returncode}), not {text!r}")
        return {"text": text, "received": got, "via": "stdout"}


class Terminal(App):
    """xterm running a shell that prints a prompt and writes the line it reads to a file."""

    program = "xterm"
    title = "Coreglass terminal"

    def __init__(self, display, root):
        super().__init__(display, root)
        self.answer = self.root / "answer"

    def argv(self):
        family, size = XTERM_FONT
        prompt = f'printf "Name: "; IFS= read -r answer; printf %s "$answer" > "{self.answer}"'
        return ["xterm", "-geometry", "40x4+100+80", "-fa", family, "-fs", str(size), "-bg", "#ffffff",
                "-fg", "#000000", "-title", self.title, "-e", "sh", "-c", prompt]

    def reset(self):
        self.answer.unlink(missing_ok=True)
        super().reset()

    def type(self, text, step):
        self._keys(text)
        deadline = time.monotonic() + CONFIRM_TIMEOUT_S
        got = None
        while time.monotonic() < deadline:
            if self.answer.exists():
                got = self.answer.read_text()
                if got == text:
                    return {"text": text, "received": got, "via": "read"}
            time.sleep(0.005)
        raise action_loop.ActionLoopError(f"the shell received {got!r}, not {text!r}")


class Tab(Surface):
    """One built-in page in the browser; the loop looks at `region` of it (x, y, width, height)."""

    region = BUTTON_REGION
    html = BUTTON_PAGE
    ready = "Array.isArray(window.clicks)"

    def __init__(self, browser):
        self._b = browser
        self.product = ""

    @property
    def tool(self):
        return self.product

    def open(self):
        self.product = self._b.call("Browser.getVersion")["product"]
        self._b.open(self.html, ready=self.ready)

    def reset(self):
        pass

    def capture(self, path, step):
        self._b.capture(path, self.region)

    def origin(self, step):
        return self.region[:2]

    def close(self):
        self._b.close()


class ButtonTab(Tab):
    """The page of tools/browser_action_loop.py: Apply moves after each click; nothing to reset."""

    def click(self, x, y, step):
        at = self._b.click(x, y)  # the page must have seen exactly this one new trusted click on #apply
        seen = self._b.clicks[-1]
        return {"verified": at, "target": seen["target"], "trusted": seen["trusted"]}


class Page(Tab):
    """A page with `window.state`, a `window.reset()` and a confirmation per step: a JavaScript
    expression that returns the evidence once the action executed, and null before."""

    def __init__(self, browser):
        super().__init__(browser)
        self.clicks = 0  # clicks sent since the reset

    def reset(self):
        self._b.evaluate("window.reset()")
        self.clicks = 0

    def confirm(self, step, expression):
        deadline = time.monotonic() + CONFIRM_TIMEOUT_S
        while True:
            got = self._b.evaluate(expression)
            if got:
                return got
            if time.monotonic() > deadline:
                raise action_loop.ActionLoopError(
                    f"the page did not confirm {step.label!r}: {json.dumps(self._b.evaluate('window.state'))}")
            time.sleep(0.005)

    def expect(self, step, phase):
        """The confirmation of a step's `phase` (click or type): the evidence, or null before."""
        raise NotImplementedError

    def click(self, x, y, step):
        self._b.press(x, y)
        self.clicks += 1
        return {"verified": [x, y], **self.confirm(step, self.expect(step, "click"))}

    def type(self, text, step):
        self._b.type(text)
        return self.confirm(step, self.expect(step, "type"))


FORM = """<!doctype html><meta charset="utf-8"><title>form</title>
<style>
 body { margin: 0; background: #fff; color: #000; font: 28px sans-serif }
 .row { position: absolute; left: 80px; height: 60px; display: flex; align-items: center; gap: 24px }
 input { width: 320px; height: 44px; font: 28px sans-serif; border: 2px solid #000; padding: 4px 8px;
         border-radius: 0 }
 #name { top: 170px } #mail { top: 250px }
</style>
<div class="row" id="name"><label for="n">Name</label><input id="n" placeholder="Full name"></div>
<div class="row" id="mail"><label for="m">Email</label><input id="m" placeholder="Work email"></div>
<script>
 window.state = {clicks: [], focus: [], keys: [], typed: ""};
 window.reset = () => {
   for (const el of document.querySelectorAll("input")) el.value = "";
   document.activeElement.blur();
   window.state = {clicks: [], focus: [], keys: [], typed: ""};
 };
 document.addEventListener("click", e => window.state.clicks.push({target: e.target.id, trusted: e.isTrusted}), true);
 for (const el of document.querySelectorAll("input")) {
   el.addEventListener("focus", e => window.state.focus.push({id: el.id, trusted: e.isTrusted}));
   el.addEventListener("keydown", e => window.state.keys.push({key: e.key, trusted: e.isTrusted}));
   el.addEventListener("input", e => { if (e.isTrusted) window.state.typed += e.data; });
 }
</script>"""


class FormTab(Page):
    region = (40, 140, 620, 200)
    html = FORM
    ready = "typeof window.reset === 'function'"

    def expect(self, step, phase):
        if phase == "click":  # the click itself landed in the Name field (not on its label), which took the focus
            return ("(() => { const s = window.state, c = s.clicks, f = s.focus; "
                    "return c.length === 1 && c[0].target === 'n' && c[0].trusted "
                    "&& f.length === 1 && f[0].id === 'n' && f[0].trusted "
                    "? {target: c[0].target, focus: 'n', trusted: true} : null; })()")
        want = json.dumps(step.text)
        return ("(() => { const s = window.state, v = document.getElementById('n').value; "
                f"return v === {want} && s.typed === {want} && s.keys.length === {len(step.text)} "
                f"&& s.keys.every(k => k.trusted) ? {{text: {want}, received: v, via: 'input events', "
                "keys: s.keys.length, trusted: true} : null; })()")


MENU = """<!doctype html><meta charset="utf-8"><title>menu</title>
<style>
 body { margin: 0; background: #fff; color: #000; font: 28px sans-serif }
 #bar { position: absolute; left: 60px; top: 40px; display: flex; gap: 40px }
 #bar span { padding: 8px 16px; background: #eee; border: 2px solid #000 }
 #menu { position: absolute; left: 60px; top: 110px; width: 220px; background: #fff;
         border: 2px solid #000; display: none }
 #menu div { padding: 8px 16px }
</style>
<div id="bar"><span id="file">File</span><span id="edit">Edit</span><span id="view">View</span></div>
<div id="menu"><div id="open">Open</div><div id="save">Save</div><div id="close">Close</div></div>
<script>
 window.state = {open: null, chosen: null, clicks: []};
 document.addEventListener("click", e => {
   window.state.clicks.push({target: e.target.id, trusted: e.isTrusted});
   if (e.target.parentElement.id === "bar") {
     window.state.open = e.target.textContent;
     document.getElementById("menu").style.display = "block";
   } else if (e.target.parentElement.id === "menu") {
     window.state.chosen = e.target.textContent;
     window.state.open = null;
     document.getElementById("menu").style.display = "none";
   }
 }, true);
 window.reset = () => {
   document.getElementById("menu").style.display = "none";
   window.state = {open: null, chosen: null, clicks: []};
 };
</script>"""


class MenuTab(Page):
    """Each click must be the next trusted one the page saw, on the item its label names."""

    region = (40, 30, 620, 250)
    html = MENU
    ready = "typeof window.reset === 'function'"

    def expect(self, step, phase):
        if phase != "click":
            raise action_loop.ActionLoopError(f"{self.__class__.__name__} has no field to type into")
        n, target = self.clicks, MENU_TARGETS[step.label]
        # The first click opens the menu under File; the second chooses an item from it.
        effect = f"s.open === '{step.label}'" if step.label == "File" else f"s.chosen === '{step.label}'"
        return (f"(() => {{ const s = window.state, last = s.clicks[{n} - 1]; "
                f"return s.clicks.length === {n} && last.target === '{target}' && last.trusted && {effect} "
                f"? {{target: last.target, trusted: true}} : null; }})()")


TABS = {"browser-button": ButtonTab, "browser-form": FormTab, "browser-menu": MenuTab}
APPS = {"desktop-dialog": Dialog, "desktop-entry": Entry, "desktop-terminal": Terminal}


# --- the benchmark -------------------------------------------------------------------------------


class Session:
    """Chrome and Xvfb start once each, when the first scenario on that surface needs them."""

    def __init__(self, binary, args, root):
        self._binary, self._args = binary, args
        self.root = Path(root)
        self._browser = self._display = None
        self.product = None

    def browser(self):
        if self._browser is None:
            (self.root / "chrome").mkdir()
            self._browser = Browser(self._binary, self.root / "chrome", self._args).__enter__()
        return self._browser

    def display(self):
        if self._display is None:
            self._display = Display()
        return self._display

    @property
    def started_display(self):
        """The Xvfb a desktop scenario started, or None when none ran."""
        return self._display

    def close(self):
        if self._browser is not None:
            self._browser.__exit__(None, None, None)
        if self._display is not None:
            self._display.close()


def surface_for(scenario, session):
    """A fresh surface for `scenario`, ready for its first run, on the session's browser or display."""
    if scenario.surface == "browser":
        tab = TABS[scenario.id](session.browser())
        tab.open()
        session.product = tab.product
        return tab
    return APPS[scenario.id](session.display(), session.root)  # the first reset starts the app


def run_step(surface, step, screen):
    """One action loop on `surface`; the receipt times capture, ocr, decide, click and type."""
    start = time.perf_counter()
    surface.capture(screen, step)
    t_capture = time.perf_counter()
    words = action_loop.ocr(screen)
    t_ocr = time.perf_counter()
    match = action_loop.locate(words, step.label)
    x, y = aim(match, step.aim, surface.origin(step))
    t_decide = time.perf_counter()
    evidence = surface.click(x, y, step)
    t_click = time.perf_counter()
    stages = {"capture": _ms(start, t_capture), "ocr": _ms(t_capture, t_ocr), "decide": _ms(t_ocr, t_decide),
              "click": _ms(t_decide, t_click)}
    receipt = {"schema": action_loop.ACTION_LOOP_SCHEMA, "prov": "measured", "screen": screen.name,
               "text": step.label, "action": step.action,
               "match": {k: match[k] for k in ("text", "conf", "box")},
               "click": {"x": x, "y": y, **evidence}}
    if surface.region is not None:
        receipt["region"] = list(surface.region)  # where match.box sits on the surface
    if step.action == "type":
        receipt["typed"] = surface.type(step.text, step)
        stages["type"] = _ms(t_click, time.perf_counter())
    elapsed_ms = (time.perf_counter() - start) * 1000
    total_ms = round(elapsed_ms, 1)
    if elapsed_ms < action_loop.DEFAULT_BUDGET_MS <= total_ms:
        total_ms = elapsed_ms  # don't print a passing 999.96 ms as a failing 1000.0
    receipt |= {"stages_ms": stages, "total_ms": total_ms,
                "budget_ms": action_loop.DEFAULT_BUDGET_MS, "ok": elapsed_ms < action_loop.DEFAULT_BUDGET_MS}
    return receipt


def run_scenario(scenario, surface, reps, warmup, root):
    """Warm the scenario up unrecorded, then record `reps` runs; the scenario's part of the receipt."""
    for i in range(warmup):
        surface.reset()
        surface.wait_ready(scenario.steps[0])
        for j, step in enumerate(scenario.steps, 1):
            run_step(surface, step, Path(root) / f"{scenario.id}-warmup-{i + 1}-{j}.png")
    runs = []
    for i in range(1, reps + 1):
        surface.reset()
        surface.wait_ready(scenario.steps[0])
        steps = [run_step(surface, step, Path(root) / f"{scenario.id}-run-{i}-{j}.png")
                 for j, step in enumerate(scenario.steps, 1)]
        runs.append({"run": i, "total_ms": round(sum(s["total_ms"] for s in steps), 1),
                     "ok": all(s["ok"] for s in steps), "steps": steps})
    return summarize(scenario, surface, runs)


def summarize(scenario, surface, runs):
    """Min, median and max of the runs' end-to-end time, and the per-stage medians over the runs.

    `region` is where `match.box` sits on the surface in the first run: a page's fixed region, or
    where a desktop scenario's window was. Every step carries the region of its own capture.
    """
    totals = [run["total_ms"] for run in runs]
    stages = {}
    for name in STAGES:
        if any(name in s["stages_ms"] for run in runs for s in run["steps"]):
            stages[name] = round(statistics.median(
                sum(s["stages_ms"].get(name, 0) for s in run["steps"]) for run in runs), 1)
    return {"id": scenario.id, "surface": scenario.surface, "title": scenario.title, "tool": surface.tool,
            "region": runs[0]["steps"][0].get("region"),
            "steps": [s.as_dict() for s in scenario.steps], "runs": runs,
            "total_ms": {"min": min(totals), "median": round(statistics.median(totals), 1), "max": max(totals)},
            "stages_ms": stages, "ok": all(run["ok"] for run in runs)}


def environment(session, scenarios):
    """What the numbers were measured on. Program versions only: no host name, no path."""
    info = {"os": f"{platform.system()} {platform.machine()}",
            "ocr": f"tesseract {_version(['tesseract', '--version'])}"}
    if any(s.surface == "browser" for s in scenarios):
        info["browser"] = session.product
    if any(s.surface == "desktop" for s in scenarios):
        env = session.started_display.env()
        info["desktop"] = {"display": f"Xvfb {SCREEN[0]}x{SCREEN[1]}",
                           "font": f"{GTK_FONT}; {XTERM_FONT[0]} {XTERM_FONT[1]}",
                           "xdotool": _version(["xdotool", "version"], env),
                           "scrot": _version(["scrot", "--version"])}
    return info


def require_binaries(scenarios, browser):
    """Name every missing local binary before any work starts."""
    needed = {"tesseract"}
    for s in scenarios:
        needed |= {"Xvfb", "xdotool", "scrot", APPS[s.id].program} if s.surface == "desktop" else {browser}
    missing = [b for b in sorted(needed) if not b or not shutil.which(b)]
    if missing:
        raise action_loop.ActionLoopError(f"needs local {' and '.join(missing)} on PATH; no cloud fallback")


def run(names, reps, warmup, browser_binary, browser_args):
    scenarios = [SCENARIOS[name] for name in names]
    require_binaries(scenarios, browser_binary)
    session = Session(browser_binary, browser_args, tempfile.mkdtemp(prefix="coreglass-action-bench-"))
    try:
        parts = []
        for scenario in scenarios:
            surface = surface_for(scenario, session)
            try:
                parts.append(run_scenario(scenario, surface, reps, warmup, session.root))
            finally:
                surface.close()
        info = environment(session, scenarios)
    finally:
        session.close()
        shutil.rmtree(session.root, ignore_errors=True)
    worst = max(step["total_ms"] for part in parts for run in part["runs"] for step in run["steps"])
    return {"schema": SCHEMA, "prov": "measured", "budget_ms": action_loop.DEFAULT_BUDGET_MS, "reps": reps,
            "warmup": warmup, "environment": info, "scenarios": parts, "max_ms": worst,
            "ok": all(part["ok"] for part in parts)}


def markdown(receipt):
    """Two tables for a CI log: the end-to-end times per scenario, then the stage medians."""
    rows = ["| scenario | surface | runs | min ms | median ms | max ms | worst step ms | verdict |",
            "|---|---|---|---|---|---|---|---|"]
    for s in receipt["scenarios"]:
        worst = max(step["total_ms"] for run in s["runs"] for step in run["steps"])
        t = s["total_ms"]
        rows.append(f"| {s['id']} | {s['surface']} | {len(s['runs'])} | {t['min']} | {t['median']} | {t['max']} "
                    f"| {worst} | {'under budget' if s['ok'] else 'OVER BUDGET'} |")
    rows += ["", "| scenario | " + " | ".join(STAGES) + " |", "|---|" + "---|" * len(STAGES)]
    for s in receipt["scenarios"]:
        rows.append(f"| {s['id']} | " + " | ".join(str(s["stages_ms"].get(name, "-")) for name in STAGES) + " |")
    steps = sum(len(r["steps"]) for s in receipt["scenarios"] for r in s["runs"])
    rows += ["", ("every recorded step under the" if receipt["ok"] else "NOT every recorded step under the")
             + f" {receipt['budget_ms']} ms budget; worst step {receipt['max_ms']} ms over {steps} steps"]
    return "\n".join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--out", help="write the JSON receipt here instead of stdout")
    parser.add_argument("--reps", type=int, default=5, metavar="N",
                        help="recorded repetitions of each scenario (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, metavar="N",
                        help="unrecorded repetitions before the recorded ones (default: 1)")
    parser.add_argument("--scenarios", default="all", metavar="IDS",
                        help="comma-separated scenario ids to run (default: all; --list names them)")
    parser.add_argument("--list", action="store_true", help="print the scenario ids and exit")
    parser.add_argument("--browser", default=build.browser(),
                        help="Chrome or Chromium binary (default: the first one on PATH)")
    parser.add_argument("--browser-arg", action="append", default=[], metavar="ARG",
                        help="extra browser switch, e.g. --browser-arg=--no-sandbox in a container")
    args = parser.parse_args(argv)
    if args.list:
        for s in SCENARIOS.values():
            print(f"{s.id:18} {s.surface:8} {s.title}")
        return 0
    names = list(SCENARIOS) if args.scenarios == "all" else [n.strip() for n in args.scenarios.split(",")]
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        parser.error(f"no scenario {', '.join(map(repr, unknown))}; --list names them")
    if args.reps < 1:
        parser.error("--reps must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if any(SCENARIOS[n].surface == "browser" for n in names) and not args.browser:
        parser.error("needs Chrome or Chromium on PATH, or --browser")
    try:
        receipt = run(names, args.reps, args.warmup, args.browser, args.browser_arg)
        text = json.dumps(receipt, indent=1)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n")
    except action_loop.ActionLoopError as exc:
        parser.error(str(exc))
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        # A traceback exits 1, and here 1 means "over budget": a broken loop must not read as slow.
        parser.error(f"{type(exc).__name__}: {exc}")
    if args.out:
        print(markdown(receipt))
    else:
        print(text)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
