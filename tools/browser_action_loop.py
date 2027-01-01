#!/usr/bin/env python3
"""G26: screen-to-action latency in a browser — capture a region, click Apply, print a receipt.

    tools/browser_action_loop.py -o out/browser-action-loop.json
    tools/browser_action_loop.py --steps 3 -o out/browser-task-loop.json
    systemd-run --user --scope -p MemoryAccounting=yes python3 tools/browser_action_loop.py \
        --footprint -o out/footprint.json

Headless Chrome shows a built-in page. The clock starts, Chrome captures one region of it, and
`coreglass.action_loop` reads the region with local tesseract, picks the label, and clicks it.
The clock stops when the page confirms the click. Starting Chrome and loading the page are not
timed. No network, no model.

The receipt is `coreglass/action-loop/v1` with a `capture` stage and three more fields:

    "surface": "browser", "browser": "Chrome/161.0.0.0", "region": [100, 160, 600, 200]

`match.box` is in region pixels; `click` is in page pixels. A second button with the same label
sits outside the region, so a wrong region or offset hits the wrong button and is an error.

With --steps N (N > 1), Apply moves after each click in the same tab. Each step starts with a
fresh capture and ends when the page confirms one new trusted click. The browser-task-loop/v1
receipt holds the steps in order, without retries. The 1 s budget applies to each step.

With --footprint, start this script alone in a fresh Linux cgroup v2 scope. Each step records
peak RAM and CPU (average and sampled peak, 100% per core) for the whole scope, including
Chrome and tesseract. The counters bracket capture through the page's trusted Apply click.

Exit 0: all under budget. Exit 1: any over it. Exit 2: the loop did not complete, no receipt.
"""

import argparse
import base64
import fcntl
import json
import os
import select
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import action_footprint, action_loop, build

CDP_TIMEOUT_S = 20
START_TIMEOUT_S = 60  # the first command waits for the browser to start; no receipt times that
VIEWPORT = (900, 600)
REGION = (100, 160, 600, 200)  # x, y, width, height in page pixels
LABEL = "Apply"
PAGE = """<!doctype html><meta charset="utf-8"><title>action loop</title>
<style>
 body { margin: 0; background: #fff }
 button { position: absolute; width: 260px; height: 80px; font: 32px sans-serif;
          color: #000; background: #fff; border: 0 }
 #decoy { left: 20px; top: 20px }
 #apply { left: 300px; top: 220px }
</style>
<button id="decoy">Apply</button><button id="apply">Apply</button>
<script>
 window.clicks = [];
 document.addEventListener("click", e => {
   window.clicks.push({target: e.target.id, x: e.clientX, y: e.clientY, trusted: e.isTrusted});
   // Move far enough that clicking the previous label's centre misses the button.
   if (e.target.id === "apply")
     e.target.style.left = [300, 110, 435][window.clicks.length % 3] + "px";
 }, true);
</script>"""


class Browser:
    """Headless Chrome over --remote-debugging-pipe: NUL-ended JSON on its fds 3 and 4."""

    def __init__(self, binary, profile, extra=()):
        # Numbers from 10 up, so that neither end is overwritten when the child fills 3 and 4.
        fds = []
        for fd in (*os.pipe(), *os.pipe()):
            fds.append(fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 10))
            os.close(fd)
        child_in, self._out, self._in, child_out = fds

        def wire():
            os.dup2(child_in, 3)
            os.dup2(child_out, 4)

        self._log = open(Path(profile) / "browser.log", "w+b")
        try:
            self._proc = subprocess.Popen(
                [binary, "--headless=new", "--remote-debugging-pipe", f"--user-data-dir={profile}",
                 "--disable-gpu", "--hide-scrollbars", "--no-first-run", *extra, "about:blank"],
                stdin=subprocess.DEVNULL, stdout=self._log, stderr=self._log,
                preexec_fn=wire, pass_fds=(3, 4))
        except OSError as exc:
            os.close(self._in)
            os.close(self._out)
            self._log.close()
            raise action_loop.ActionLoopError(f"cannot start {binary}: {exc}") from None
        finally:
            os.close(child_in)
            os.close(child_out)
        self._buf = b""
        self._id = 0
        self._session = None
        self._target = None
        self.clicks = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        os.close(self._in)
        os.close(self._out)
        self._proc.terminate()
        try:
            self._proc.wait(5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._log.close()

    def _failed(self, what):
        self._log.seek(0)
        lines = self._log.read().decode(errors="replace").strip().splitlines()
        # A crash prints its reason first and a long stack trace after it.
        why = [line for line in lines if ":FATAL:" in line][:1] or lines[-3:]
        return action_loop.ActionLoopError(f"{what}: {' / '.join(why) or 'the browser logged nothing'}")

    def call(self, method, **params):
        """Send one command and return its result; events that arrive meanwhile are dropped."""
        self._id += 1
        message = {"id": self._id, "method": method, "params": params}
        if self._session:
            message["sessionId"] = self._session
        data = json.dumps(message).encode() + b"\0"
        try:
            while data:
                data = data[os.write(self._out, data):]
        except BrokenPipeError:
            raise self._failed(f"browser closed during {method}") from None
        timeout = START_TIMEOUT_S if self._id == 1 else CDP_TIMEOUT_S
        deadline = time.monotonic() + timeout
        while True:
            while b"\0" not in self._buf:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([self._in], [], [], left)[0]:
                    raise self._failed(f"{method} timed out after {timeout}s")
                chunk = os.read(self._in, 1 << 20)
                if not chunk:
                    raise self._failed(f"browser closed during {method}")
                self._buf += chunk
            raw, self._buf = self._buf.split(b"\0", 1)
            reply = json.loads(raw)
            if reply.get("id") == self._id:
                if "error" in reply:
                    raise action_loop.ActionLoopError(f"{method}: {reply['error'].get('message')}")
                return reply["result"]

    def evaluate(self, expression):
        got = self.call("Runtime.evaluate", expression=expression, returnByValue=True,
                        awaitPromise=True)
        if "exceptionDetails" in got:
            raise action_loop.ActionLoopError(f"page script failed: {got['exceptionDetails'].get('text')}")
        return got["result"].get("value")

    def open(self, html, ready="Array.isArray(window.clicks)"):
        """Show `html` in a new tab, painted at VIEWPORT with one image pixel per page pixel.

        `ready` is a JavaScript expression that is true once the page has set up what the
        loop will confirm its actions against.
        """
        self.attach()
        self.goto("data:text/html;charset=utf-8," + quote(html), ready)

    def attach(self):
        """Open a new tab of VIEWPORT size; every later command goes to it."""
        target = self.call("Target.createTarget", url="about:blank")["targetId"]
        self._target = target
        self._session = self.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
        self.clicks = []
        self.call("Emulation.setDeviceMetricsOverride", width=VIEWPORT[0], height=VIEWPORT[1],
                  deviceScaleFactor=1, mobile=False)

    def goto(self, url, ready="Array.isArray(window.clicks)"):
        """Load `url` and wait until it is painted and `ready` is true."""
        self.call("Page.navigate", url=url)
        deadline = time.monotonic() + CDP_TIMEOUT_S
        while not self.evaluate(f"document.readyState === 'complete' && ({ready})"):
            if time.monotonic() > deadline:
                raise action_loop.ActionLoopError(f"page did not load in {CDP_TIMEOUT_S}s")
            time.sleep(0.02)
        self.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(1))))")

    def close(self):
        """Close the tab that `attach` opened; the next `attach` starts in a fresh one."""
        if getattr(self, "_target", None) is not None:
            self._session = None
            self.call("Target.closeTarget", targetId=self._target)
            self._target = None
            self.clicks = []

    def capture(self, path, region=REGION):
        """Write a PNG of `region` (x, y, width, height in page pixels) to `path`."""
        x, y, width, height = region
        shot = self.call("Page.captureScreenshot", format="png",
                         clip={"x": x, "y": y, "width": width, "height": height, "scale": 1})
        Path(path).write_bytes(base64.b64decode(shot["data"]))

    def press(self, x, y):
        """Send one left click at (x, y) and return; the page has not confirmed it yet."""
        self.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        for kind in ("mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)

    def type(self, text):
        """Send `text` as key presses, one keyDown and keyUp per character."""
        for char in text:
            self.call("Input.dispatchKeyEvent", type="keyDown", key=char, text=char)
            self.call("Input.dispatchKeyEvent", type="keyUp", key=char)

    def click(self, x, y):
        """One left click at (x, y); returns the position the page saw it at."""
        self.press(x, y)
        seen = self.evaluate("window.clicks")
        at = confirmed(seen, x, y, self.clicks)
        self.clicks = seen
        return at


def confirmed(clicks, x, y, previous=()):
    """The page must have seen the entire sequence so far plus exactly one new real click."""
    if clicks != [*previous, {"target": "apply", "x": x, "y": y, "trusted": True}]:
        raise action_loop.ActionLoopError(
            f"click did not land: asked for click {len(previous) + 1} on #apply at ({x}, {y}), "
            f"page saw {clicks}")
    return [x, y]


def run(binary, extra=(), steps=1, footprint=False):
    scope = action_footprint.own_scope() if footprint else None
    actions = []
    with tempfile.TemporaryDirectory(prefix="coreglass-browser-", ignore_cleanup_errors=True) as tmp:
        with Browser(binary, tmp, extra) as browser:
            product = browser.call("Browser.getVersion")["product"]
            browser.open(PAGE)
            for i in range(1, steps + 1):
                screen = Path(tmp) / ("region.png" if steps == 1 else f"region-{i}.png")
                meter = action_footprint.measure(scope) if footprint else nullcontext()
                with meter as usage:
                    action = action_loop.run_action_loop(screen, LABEL, click_fn=browser.click,
                                                         capture_fn=browser.capture, origin=REGION[:2])
                action["screen"] = screen.name  # no private paths in the public receipt
                if footprint:
                    action["footprint"] = usage
                if steps > 1:
                    action["step"] = len(browser.clicks)
                if steps > 1 or footprint:
                    action["click"].update(browser.clicks[-1])
                actions.append(action)
    surface = {"surface": "browser", "browser": product, "region": list(REGION)}
    if steps == 1:
        return actions[0] | surface
    return {"schema": "coreglass/browser-task-loop/v1", "prov": "measured", **surface,
            "steps": actions, "budget_ms": action_loop.DEFAULT_BUDGET_MS,
            "max_ms": max(a["total_ms"] for a in actions), "ok": all(a["ok"] for a in actions)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--out", help="write the JSON receipt here instead of stdout")
    parser.add_argument("--steps", type=int, default=1, metavar="N",
                        help="consecutive capture-to-Apply clicks in one tab (default: 1)")
    parser.add_argument("--footprint", action="store_true",
                        help="measure RAM and CPU per click in a dedicated Linux cgroup v2 scope")
    parser.add_argument("--browser", default=build.browser(),
                        help="Chrome or Chromium binary (default: the first one on PATH)")
    parser.add_argument("--browser-arg", action="append", default=[], metavar="ARG",
                        help="extra browser switch, e.g. --browser-arg=--no-sandbox in a container")
    args = parser.parse_args(argv)
    if not args.browser:
        parser.error("needs Chrome or Chromium on PATH, or --browser")
    if args.steps < 1:
        parser.error("--steps must be positive")
    try:
        receipt = run(args.browser, args.browser_arg, args.steps, args.footprint)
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
        for action in receipt.get("steps", [receipt]):
            print(action_loop.markdown(action))
    else:
        print(text)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
