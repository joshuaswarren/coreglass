"""`coreglass app` end to end: the real server, its page in a headless Chrome, and what the page then shows.

Chrome is driven over `--remote-debugging-pipe` with the standard library alone. Where no Chrome or Chromium is on
PATH the tests are skipped; COREGLASS_E2E_BROWSER names another binary. On GitHub Actions a missing browser is a
failure, so that the tests cannot go quiet there. COREGLASS_E2E_SHOTS names a folder that gets every screenshot.
"""

import base64
import json
import os
import select
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from coreglass import app as appmod
from coreglass import build, remote

BROWSER = os.environ.get("COREGLASS_E2E_BROWSER") or build.browser()
SHOTS = os.environ.get("COREGLASS_E2E_SHOTS")
FIXTURES = Path(__file__).with_name("fixtures") / "xray"
WIDTH, HEIGHT = 1440, 900

# What the page keeps for the test to read: the URLs it opened in a new window, and every error it did not catch.
PRELUDE = """
window.__opened = []; window.open = url => { window.__opened.push(String(url)); return null };
window.__errors = [];
addEventListener('error', e => window.__errors.push(String(e.message)));
addEventListener('unhandledrejection', e => window.__errors.push(String(e.reason && e.reason.message || e.reason)));
"""


class Chrome:
    """One headless Chrome, spoken to over its debugging pipe: JSON messages that end in a zero byte."""

    def __init__(self, binary):
        self.profile = tempfile.mkdtemp(prefix="coreglass-e2e-")
        to_chrome, mine_out = os.pipe()
        mine_in, from_chrome = os.pipe()
        # --no-sandbox: the runners of GitHub Actions do not let Chrome build its sandbox. The page is our own.
        args = [binary, "--headless", "--remote-debugging-pipe", "--no-sandbox", "--disable-gpu", "--no-first-run",
                "--hide-scrollbars", f"--user-data-dir={self.profile}", f"--window-size={WIDTH},{HEIGHT}"]
        self.proc = subprocess.Popen(["sh", "-c", f'exec "$@" 3<&{to_chrome} 4>&{from_chrome}', "sh", *args],
                                     pass_fds=(to_chrome, from_chrome), stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        os.close(to_chrome)
        os.close(from_chrome)
        self.out, self.inp, self.sent, self.unread = mine_out, mine_in, 0, b""

    def call(self, method, params=None, session=None, timeout=20):
        self.sent += 1
        message = {"id": self.sent, "method": method, "params": params or {}}
        if session:
            message["sessionId"] = session
        os.write(self.out, json.dumps(message).encode() + b"\0")
        deadline = time.monotonic() + timeout
        while True:
            while b"\0" not in self.unread:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([self.inp], [], [], left)[0]:
                    raise AssertionError(f"Chrome did not answer {method} within {timeout} s")
                chunk = os.read(self.inp, 1 << 16)
                if not chunk:
                    raise AssertionError(f"Chrome closed its pipe before it answered {method}")
                self.unread += chunk
            raw, self.unread = self.unread.split(b"\0", 1)
            reply = json.loads(raw)
            if reply.get("id") == self.sent:  # every other message is an event, and no test needs one
                if "error" in reply:
                    raise AssertionError(f"{method}: {reply['error'].get('message')}")
                return reply["result"]

    def close(self):
        try:
            self.call("Browser.close", timeout=5)
        except (AssertionError, OSError):
            self.proc.kill()
        self.proc.wait(timeout=10)
        os.close(self.out)
        os.close(self.inp)
        shutil.rmtree(self.profile, ignore_errors=True)


class Page:
    """One tab on a URL. Animations are off, so the splash is gone and a click lands where it is aimed."""

    def __init__(self, chrome, url):
        self.chrome = chrome
        self.target = chrome.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        self.session = chrome.call("Target.attachToTarget", {"targetId": self.target, "flatten": True})["sessionId"]
        self.call("Page.enable")
        self.call("Emulation.setDeviceMetricsOverride", {"width": WIDTH, "height": HEIGHT, "deviceScaleFactor": 1,
                                                         "mobile": False})
        self.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
        self.call("Page.addScriptToEvaluateOnNewDocument", {"source": PRELUDE})
        self.call("Page.navigate", {"url": url})
        self.wait("document.readyState === 'complete'")

    def call(self, method, params=None):
        return self.chrome.call(method, params, self.session)

    def js(self, expression):
        """The value of a JavaScript expression in the page; a promise is awaited."""
        got = self.call("Runtime.evaluate", {"expression": expression, "awaitPromise": True, "returnByValue": True})
        if "exceptionDetails" in got:
            detail = got["exceptionDetails"]
            raise AssertionError(f"{expression}: {detail.get('exception', {}).get('description', detail['text'])}")
        return got["result"].get("value")

    def wait(self, expression, timeout=8):
        """Poll until the expression is truthy. Returns its value."""
        deadline = time.monotonic() + timeout
        while True:
            value = self.js(expression)
            if value:
                return value
            if time.monotonic() > deadline:
                raise AssertionError(f"not within {timeout} s: {expression}\npage: {self.text('body')[:1500]}")
            time.sleep(0.05)

    def text(self, selector):
        """The text a reader sees in the first element that matches, or None where nothing matches."""
        return self.js(f"(el => el ? el.innerText : null)(document.querySelector({json.dumps(selector)}))")

    def texts(self, selector):
        return self.js(f"[...document.querySelectorAll({json.dumps(selector)})].map(el => el.innerText)")

    def count(self, selector):
        return self.js(f"document.querySelectorAll({json.dumps(selector)}).length")

    def html(self, selector):
        return self.js(f"(el => el ? el.innerHTML : null)(document.querySelector({json.dumps(selector)}))")

    def see(self, selector, text, timeout=8):
        """Wait until the element shows the text."""
        probe = f"(el => el && el.innerText.includes({json.dumps(text)}))(document.querySelector({json.dumps(selector)}))"
        self.wait(probe, timeout)

    def visible(self, selector):
        return bool(self.js(f"""(el => {{ if (!el) return false; const box = el.getBoundingClientRect(),
            style = getComputedStyle(el); return box.width > 0 && box.height > 0 && style.display !== 'none'
            && style.visibility !== 'hidden' }})(document.querySelector({json.dumps(selector)}))"""))

    def click(self, selector):
        """A mouse click on the middle of the element. It fails where another element lies over that point."""
        spot = self.js(f"""(el => {{ if (!el) return null; el.scrollIntoView({{block: 'center'}});
            const box = el.getBoundingClientRect(), x = box.left + box.width / 2, y = box.top + box.height / 2,
            top = document.elementFromPoint(x, y);
            return {{x, y, hit: !!top && (el === top || el.contains(top)), over: top ? top.outerHTML.slice(0, 120) : ''}}
            }})(document.querySelector({json.dumps(selector)}))""")
        if spot is None:
            raise AssertionError(f"nothing to click: {selector}\npage: {self.text('body')[:1500]}")
        if not spot["hit"]:
            raise AssertionError(f"{selector} is covered by {spot['over']}")
        for kind in ("mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", {"type": kind, "x": spot["x"], "y": spot["y"], "button": "left",
                                                   "clickCount": 1})

    def key(self, key):
        """One key press on the page, as the shortcuts of the app read it."""
        extra = {"text": key} if len(key) == 1 else {}
        self.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, **extra})
        self.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key})

    def fill(self, selector, value):
        self.js(f"(el => {{ el.focus(); el.value = {json.dumps(value)} }})(document.querySelector({json.dumps(selector)}))")

    def shot(self, name):
        """A PNG of the window: (width, height, distinct colours among 4000 pixels spread over it)."""
        png = base64.b64decode(self.call("Page.captureScreenshot", {"format": "png"})["data"])
        if SHOTS:
            Path(SHOTS).mkdir(parents=True, exist_ok=True)
            (Path(SHOTS) / f"{name}.png").write_bytes(png)
        return png_summary(png)

    def errors(self):
        return self.js("window.__errors")

    def close(self):
        self.chrome.call("Target.closeTarget", {"targetId": self.target})


def png_summary(png):
    """(width, height, distinct colours among about 4000 pixels) of an 8-bit RGB or RGBA PNG that is not interlaced."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    at, data, head = 8, b"", None
    while at < len(png):
        size, kind = struct.unpack(">I4s", png[at:at + 8])
        body = png[at + 8:at + 8 + size]
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            data += body
        at += 12 + size
    width, height, depth, colour, _, _, interlace = head
    assert depth == 8 and colour in (2, 6) and not interlace, head
    step, raw = (3 if colour == 2 else 4), zlib.decompress(data)
    line, rows, before = width * step, [], bytearray(width * step)
    for y in range(height):  # undo the filter of each row
        kind, row = raw[y * (line + 1)], bytearray(raw[y * (line + 1) + 1:(y + 1) * (line + 1)])
        for i in range(line):
            left, up, corner = (row[i - step] if i >= step else 0), before[i], (before[i - step] if i >= step else 0)
            if kind == 1:
                row[i] = (row[i] + left) & 255
            elif kind == 2:
                row[i] = (row[i] + up) & 255
            elif kind == 3:
                row[i] = (row[i] + (left + up) // 2) & 255
            elif kind == 4:
                guess = left + up - corner
                near = min((abs(guess - left), 0, left), (abs(guess - up), 1, up), (abs(guess - corner), 2, corner))
                row[i] = (row[i] + near[2]) & 255
        rows.append(row)
        before = row
    colours = {bytes(rows[y][x * step:x * step + 3]) for y in range(0, height, max(1, height // 50))
               for x in range(0, width, max(1, width // 80))}
    return width, height, len(colours)


READY = {"reachable": True, "hostname": "lab", "arch": "aarch64", "model": "Apple MacBook Pro (14-inch, M2 Max)",
         "chip": "M2 Max", "kernel": "6.17", "python": "3.12.1", "load1": 0.07, "gpu_lock_held": False, "busy": [],
         "mlx_python": True, "stats": ["agx_stats", "ane_stats", "vulkan:honeykrisp"], "accel": ["ane0"],
         "modules": [], "system": "Linux", "icds": [], "tools": []}


def request(port, path, method="GET", headers=None):
    """(status, body) of one request to the app, sent as the page sends it unless headers say otherwise."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, headers=headers or {},
                                 data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=10) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


class Gui(unittest.TestCase):
    """A fresh app, data folder and hosts file for each test, and one Chrome for the class.

    `preflights` answers for the targets in place of a probe over ssh: {target: what the probe reports}. A target
    that is not listed is ready.
    """

    chrome = None

    @classmethod
    def setUpClass(cls):
        if cls is Gui:
            raise unittest.SkipTest("the base of the GUI tests")
        if not BROWSER:
            if os.environ.get("GITHUB_ACTIONS") == "true":
                raise AssertionError("no Chrome or Chromium on PATH: the GUI tests cannot run on this runner")
            raise unittest.SkipTest("no Chrome or Chromium on PATH (COREGLASS_E2E_BROWSER names another binary)")
        cls.chrome = Chrome(BROWSER)

    @classmethod
    def tearDownClass(cls):
        if cls.chrome:
            cls.chrome.close()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="coreglass-gui-"))
        self.data, self.hosts_file, self.preflights, self.pages = self.tmp / "data", self.tmp / "hosts.toml", {}, []
        for target, name, value in ((appmod, "DATA", self.data), (appmod, "PREFS", self.tmp / "prefs" / "app.json"),
                                    (remote, "HOSTS_FILE", self.hosts_file),
                                    (remote, "preflight", lambda host: self.preflights.get(host["name"], READY))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.app = appmod.App()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), appmod.handler(self.app))
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        try:
            for page in self.pages:
                self.assertEqual(page.errors(), [], "the page threw an error that nothing caught")
        finally:
            for page in self.pages:
                page.close()
            self.app.stop()
            self.server.shutdown()
            self.server.server_close()
            shutil.rmtree(self.tmp, ignore_errors=True)

    def open(self, path="/"):
        """The app in a new tab, once its first poll of the state has been drawn."""
        page = Page(self.chrome, f"http://127.0.0.1:{self.port}{path}")
        self.pages.append(page)
        if path == "/":
            page.wait("typeof poll === 'function' && poll._mk !== undefined && hk !== null")
        return page

    def receipt(self, name, source="cpu-xray.json"):
        """A copy of a bundled x-ray receipt in the folder the app lists."""
        path = self.data / "xray" / name
        shutil.copy(FIXTURES / source, path)
        return path

