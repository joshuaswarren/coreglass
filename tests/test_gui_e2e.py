"""`coreglass app` end to end: the real server, its page in a headless Chrome, and what the page then shows.

Chrome is driven over `--remote-debugging-pipe` with the standard library alone. Where no Chrome or Chromium is on
PATH the tests are skipped; COREGLASS_E2E_BROWSER names another binary. On GitHub Actions a missing browser is a
failure, so that the tests cannot go quiet there. COREGLASS_E2E_SHOTS names a folder that gets every screenshot.
"""

import base64
import fcntl
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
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

# What the page keeps for the test to read: the URLs it opened in a new window, every error it did not catch, and
# the timers it set, so that a test can hold the poll of the state.
PRELUDE = """
window.__opened = []; window.open = url => { window.__opened.push(String(url)); return null };
window.__timers = [];
(set => { window.setInterval = (...args) => { const id = set(...args); window.__timers.push(id); return id }
    })(setInterval);
window.__errors = [];
addEventListener('error', e => window.__errors.push(String(e.message)));
addEventListener('unhandledrejection', e => window.__errors.push(String(e.reason && e.reason.message || e.reason)));
"""


class Chrome:
    """One headless Chrome, spoken to over its debugging pipe: JSON messages that end in a zero byte."""

    def __init__(self, binary):
        self.profile = tempfile.mkdtemp(prefix="coreglass-e2e-")
        ends = []
        for theirs, mine in ((0, 1), (1, 0)):  # Chrome reads the first pipe and writes the second
            pair = os.pipe()
            # Chrome wants the pipes as its descriptors 3 and 4. Ours are moved above them first, so that putting
            # one in place cannot close the other.
            ends += [fcntl.fcntl(pair[theirs], fcntl.F_DUPFD, 10), pair[mine]]
            os.close(pair[theirs])
        to_chrome, mine_out, from_chrome, mine_in = ends
        # --no-sandbox: the runners of GitHub Actions do not let Chrome build its sandbox. The page is our own.
        args = [binary, "--headless", "--remote-debugging-pipe", "--no-sandbox", "--disable-gpu", "--no-first-run",
                "--hide-scrollbars", f"--user-data-dir={self.profile}", f"--window-size={WIDTH},{HEIGHT}"]
        place = ("import os, sys; os.dup2(int(sys.argv[1]), 3); os.dup2(int(sys.argv[2]), 4); "
                 "os.execvp(sys.argv[3], sys.argv[3:])")
        self.proc = subprocess.Popen([sys.executable, "-c", place, str(to_chrome), str(from_chrome), *args],
                                     pass_fds=(to_chrome, from_chrome), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        """Poll until the expression is truthy in the page."""
        deadline = time.monotonic() + timeout
        while True:
            if self.js(f"Boolean({expression})"):
                return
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

    def table(self, title):
        """The rows under a title on the stage, each a list of the text of its cells, without the header row. None
        where the stage has no table of that title."""
        return self.js(f"""(title => {{
            const head = [...document.querySelectorAll('#stage .hx')].find(el => el.innerText === title),
                table = head && head.nextElementSibling && head.nextElementSibling.querySelector('table');
            return table ? [...table.rows].slice(1).map(r => [...r.cells].map(c => c.innerText)) : null
            }})({json.dumps(title)})""")

    def see(self, selector, text, timeout=8):
        """Wait until the element shows the text."""
        self.wait(f"(el => el && el.innerText.includes({json.dumps(text)}))"
                  f"(document.querySelector({json.dumps(selector)}))", timeout)

    def visible(self, selector):
        return bool(self.js(f"""(el => {{ if (!el) return false; const box = el.getBoundingClientRect(),
            style = getComputedStyle(el); return box.width > 0 && box.height > 0 && style.display !== 'none'
            && style.visibility !== 'hidden' }})(document.querySelector({json.dumps(selector)}))"""))

    def click(self, selector):
        """A mouse click on the middle of the element. It fails where another element lies over that point."""
        spot = self.js(f"""(el => {{ if (!el) return null; el.scrollIntoView({{block: 'center'}});
            const box = el.getBoundingClientRect(), x = box.left + box.width / 2, y = box.top + box.height / 2,
            top = document.elementFromPoint(x, y);
            return {{x, y, hit: !!top && (el === top || el.contains(top)),
                over: top ? top.outerHTML.slice(0, 120) : ''}}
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

    def redraw(self, act, title):
        """Do something that draws the stage again, and wait for the new stage: one with this title that is not the
        one on it now."""
        self.js("document.querySelectorAll('#stage h2').forEach(el => el.dataset.before = '1')")
        act()
        self.wait(f"(h => h && !h.dataset.before && h.innerText === {json.dumps(title)})"
                  "(document.querySelector('#stage h2'))")

    def fill(self, selector, value):
        self.js(f"(el => {{ el.focus(); el.value = {json.dumps(value)} }})"
                f"(document.querySelector({json.dumps(selector)}))")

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
        """A path of the app, or another URL, in a new tab. The app itself is returned once it has drawn its targets,
        its matrix and its first poll of the state."""
        page = Page(self.chrome, path if "://" in path else f"http://127.0.0.1:{self.port}{path}")
        self.pages.append(page)
        if path == "/":
            page.wait("typeof poll === 'function' && poll._mk !== undefined && hk !== null && hosts.length > 0")
        return page


def write_capture(folder, stem, *, run=True, host="lab", model="lab-soc", body=None):
    """A capture as `coreglass` records one: a meta line, 12 samples, and for a run the manifest of its steps."""
    samples = [{"t": float(i), "cpu": [0.1, 0.1, 0.9, 0.9], "c": {}, "w": {"power4 heatpipe": 5.0 + i}, "irq": {},
                "gpu": {}, "khz": {"P": 2400000, "E": 1600000}, "eng": {"ane": {"busy": 0.5, "jobs_s": 2.0}}}
               for i in range(12)]
    meta = {"meta": {"host": host, "model": model, "kernel": "lab", "hz": 2, "rails": ["power4 heatpipe"], "irq": [],
                     "engines": ["ane"], "clusters": [{"label": "P", "cpus": [0, 1], "max_khz": 3000000},
                                                      {"label": "E", "cpus": [2, 3], "max_khz": 2000000}]}}
    capture = folder / f"{stem}.jsonl"
    lines = [json.dumps(m) for m in [meta, *samples]] if body is None else [json.dumps(meta), body]
    capture.write_text("\n".join(lines) + "\n")
    if run:
        capture.with_suffix(".run.json").write_text(json.dumps({"seconds": 11.0, "steps": [
            {"label": "ANE", "t_start": 2.0, "t_end": 4.0, "rc": 0, "kernel": []},
            {"label": "Q8 · mlx", "t_start": 5.0, "t_end": 8.0, "rc": 0, "kernel": ["warn1"],
             "result": {"prefill_tok_s": 100.0, "ttft_ms": 50.0, "model": "lab-q8", "decode_tok_s": 20.0,
                        "prompt_tokens": 512, "gen_tokens": 128, "tokens_sha": "aa"}}]}))
    return capture


def row(label, value, unit="ms", **extra):
    return {"component": "gpu", "label": label, "value": value, "unit": unit, "tool": "t", "src": "s", **extra}


def report(rows, **extra):
    """A report that `xray` wrote earlier; it reads such a file back as it is."""
    return json.dumps({"schema": "coreglass/xray-report/v2", "tools": ["t"], "sources": [], "flags": [],
                       "skipped": [], "timeline": [], "compile": [], "meta": {}, "headroom": [],
                       "attribution": rows, **extra})


HTML = "<img src=x onerror=window.__xss=1>"  # in a name or a value this must be shown as text


class Shell(Gui):
    def test_the_window_draws_its_four_lists_the_welcome_screen_and_no_overlay(self):
        page = self.open()
        self.assertEqual(page.js("document.title"), "Coreglass")
        self.assertEqual(page.texts("aside h3"), ["TARGETS", "CAPTURES", "X-RAY", "HAWKEYE"])
        self.assertEqual(page.text("#status"), "IDLE")
        for part in ("#hosts", "#caps", "#xrays", "#hawkeyes", "#stage", "header.bar"):
            self.assertTrue(page.visible(part), part)
        for overlay in ("#splash", "#help", "#toast"):
            self.assertFalse(page.visible(overlay), overlay)
        self.assertIn("See where local inference loses speed on Apple Silicon under Linux.", page.text("#stage"))
        width, height, colours = page.shot("welcome")
        self.assertEqual((width, height), (WIDTH, HEIGHT))
        self.assertGreater(colours, 100)  # a window that drew nothing is one colour
        self.assertTrue(page.js("document.documentElement.scrollWidth <= innerWidth"))

    def test_a_narrow_window_keeps_the_side_list_and_a_stage_without_a_sideways_scroll(self):
        page = self.open()
        page.call("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 600, "deviceScaleFactor": 1,
                                                         "mobile": False})
        page.wait("innerWidth === 800")
        self.assertTrue(page.js("document.documentElement.scrollWidth <= innerWidth"))
        self.assertGreater(page.js("document.querySelector('#stage').clientWidth"), 300)
        self.assertEqual(page.shot("narrow")[:2], (800, 600))

    def test_the_help_card_opens_on_the_key_and_closes_on_escape_or_a_click(self):
        page = self.open()
        page.key("?")
        page.wait("!document.querySelector('#help').hidden")
        card = page.text("#help")
        for line in ("pick a target", "watch the target live", "run the probe", "replay it", "build shareable frames",
                     "export the current view as an image", "refresh x-ray receipts",
                     "open the Hawkeye kernel matrix"):
            self.assertIn(line, card)
        self.assertGreater(page.shot("help")[2], 100)
        page.key("Escape")
        self.assertFalse(page.visible("#help"))
        page.click("header.bar button[onclick='toggleHelp()']")
        self.assertTrue(page.visible("#help"))
        page.click("#help")
        self.assertFalse(page.visible("#help"))

    def test_export_with_nothing_on_the_stage_says_so(self):
        page = self.open()
        page.click("header.bar button[onclick='exportView()']")
        page.see("#toast", "nothing to export")
        self.assertTrue(page.visible("#toast"))
        self.assertEqual(page.js("window.__opened"), [])

    def test_the_theme_button_changes_the_theme_and_the_app_keeps_it(self):
        page = self.open()
        self.assertTrue(page.text("#themeBtn").startswith("synthwave"))
        page.click("#themeBtn")
        page.wait("typeof st === 'object' && st.theme === 'omarchy'")
        self.assertTrue(page.text("#themeBtn").startswith("omarchy"))
        self.assertEqual(json.loads((self.tmp / "prefs" / "app.json").read_text()), {"theme": "omarchy"})
        page.key("t")
        page.wait("typeof st === 'object' && st.theme === 'synthwave'")
        self.assertEqual(self.app.theme_name, "synthwave")

    def test_a_key_typed_into_a_field_is_text_and_not_a_shortcut(self):
        page = self.open()
        page.click("#xpath")
        for key in "k?e":
            page.key(key)
        self.assertEqual(page.js("document.querySelector('#xpath').value"), "k?e")
        self.assertFalse(page.visible("#help"))
        self.assertFalse(page.visible("#toast"))

    def test_the_live_screen_with_no_session_draws_and_throws_nothing(self):
        page = self.open("/live")
        page.see("body", "live · coreglass")
        self.assertGreater(page.shot("live-idle")[2], 20)


class Targets(Gui):
    """The Targets list. Live and Run probe are recorded and start nothing."""

    def setUp(self):
        super().setUp()
        self.started = []
        self.app.start_live = lambda name: self.started.append(("live", name))
        self.app.start_run = lambda name: self.started.append(("run", name))

    def targets(self, page, count):
        page.wait(f"hosts.length === {count} && document.querySelectorAll('#hosts .host').length === {count}")
        return page.texts("#hosts .host")

    def test_with_no_hosts_file_this_machine_is_the_one_target_and_it_is_ready(self):
        page = self.open()
        (card,) = self.targets(page, 1)
        for part in ("local", "READY", "MacBook Pro (14-inch, M2 Max)", "aarch64 · load 0.07 · GPU stats · Honeykrisp",
                     "MLX ✓", "ANE stats ✓"):
            self.assertIn(part, card)
        self.assertNotIn("Apple MacBook", card)
        self.assertEqual(page.count("#hosts .host.sel"), 1)
        self.assertEqual(page.count("#hosts button:disabled"), 0)

    def test_a_target_that_cannot_be_reached_is_offline_with_the_reason_and_no_way_to_start(self):
        self.hosts_file.write_text('[down]\nssh = "lab@down"\n')
        self.preflights["down"] = {"reachable": False, "error": "ssh: connect to host down port 22: timed out"}
        page = self.open()
        card = self.targets(page, 2)[0]
        for part in ("down", "OFFLINE", "lab@down", "unreachable: ssh: connect to host down port 22: timed out"):
            self.assertIn(part, card)
        self.assertEqual(page.count("#hosts .host:nth-child(1) button:disabled"), 2)
        page.key("r")
        page.see("#toast", "down: unreachable: ssh: connect to host down port 22: timed out")
        self.assertEqual(self.started, [])
        self.assertGreater(page.shot("target-offline")[2], 100)

    @unittest.expectedFailure  # the button is disabled and the key is not: `l` posts /api/live for the target
    def test_the_l_key_starts_nothing_on_a_target_that_cannot_be_reached(self):
        self.hosts_file.write_text('[down]\nssh = "lab@down"\n')
        self.preflights["down"] = {"reachable": False, "error": "timed out"}
        page = self.open()
        self.targets(page, 2)
        page.key("l")
        page.key("r")
        page.see("#toast", "down: unreachable")  # the answer to `r` comes after whatever `l` did
        time.sleep(0.3)
        self.assertEqual(self.started, [])

    def test_a_busy_target_says_why_and_a_target_in_use_says_what_the_numbers_include(self):
        self.hosts_file.write_text('[job]\nssh = "lab@job"\n[loud]\nssh = "lab@loud"\n[held]\nssh = "lab@held"\n'
                                   '[turn]\nssh = "lab@turn"\ngpu_turn = true\n')
        self.preflights.update(job={**READY, "busy": ["python train.py"]}, loud={**READY, "load1": 0.8},
                               held={**READY, "gpu_lock_held": True}, turn={**READY, "gpu_lock_held": True},
                               local={**READY, "load1": 2.5, "stats": [], "accel": [], "mlx_python": False})
        page = self.open()
        job, loud, held, turn, local = self.targets(page, 5)
        for card, badge, why in ((job, "BUSY", "lab job running: python train.py"),
                                 (loud, "BUSY", "not quiet: load1 0.80 >= 0.5"),
                                 (held, "BUSY", "GPU lock held by another job"),
                                 (turn, "READY", "GPU in use; Run waits for its turn"),
                                 (local, "READY", "in use: load1 2.50 (numbers include this machine's other work)")):
            self.assertIn(badge, card)
            self.assertIn(why, card)
        self.assertIn("GPU irq · MLX –", local)
        self.assertIn("ANE – · ANE probe –", local)
        # Live stays open on a busy target, and Run probe does not
        self.assertEqual(page.js("[...document.querySelectorAll('#hosts .host')].map(card => "
                                 "[...card.querySelectorAll('button')].map(b => b.disabled))"),
                         [[False, True], [False, True], [False, True], [False, False], [False, False]])

    def test_a_number_key_picks_a_target_and_the_buttons_start_a_session_on_it(self):
        self.hosts_file.write_text('[m2]\nssh = "lab@m2"\n["m 3&x"]\nssh = "lab@m3"\n')
        page = self.open()
        self.targets(page, 3)
        page.key("2")
        self.assertEqual(page.js("[...document.querySelectorAll('#hosts .host')]"
                                 ".map(c => c.classList.contains('sel'))"), [False, True, False])
        page.key("l")
        page.wait("true")
        page.click("#hosts .host:nth-child(1) button.primary")
        deadline = time.monotonic() + 5
        while len(self.started) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.started, [("live", "m 3&x"), ("run", "m2")])

    def test_a_session_that_the_app_refuses_is_reported(self):
        def refuse(name):
            raise SystemExit(f"{name}: a session is already starting")
        self.app.start_run = refuse
        page = self.open()
        self.targets(page, 1)
        page.click("#hosts button.primary")
        page.see("#toast", "local: a session is already starting")
        self.assertEqual(page.text("#status"), "IDLE")

    def test_refresh_probes_the_targets_again(self):
        page = self.open()
        self.assertIn("READY", self.targets(page, 1)[0])
        self.preflights["local"] = {"reachable": False, "error": "gone"}
        page.key("h")
        page.see("#hosts", "OFFLINE")
        self.preflights["local"] = READY
        page.click("aside button[onclick='loadHosts()']")
        page.see("#hosts", "READY")

    def test_a_name_an_address_and_an_error_with_html_in_them_are_shown_as_text(self):
        self.hosts_file.write_text(f'["{HTML}"]\nssh = "{HTML}"\n[m2]\nssh = "lab@m2"\n')
        self.preflights[HTML] = {"reachable": False, "error": HTML}
        self.preflights["m2"] = {**READY, "model": HTML, "arch": HTML, "busy": [HTML]}
        page = self.open()
        evil, m2, _local = self.targets(page, 3)
        self.assertEqual(evil.count(HTML), 3)  # the name, the address and the reason
        self.assertEqual(m2.count(HTML), 3)  # the model, the architecture and the job
        self.assertEqual(page.count("#hosts img"), 0)
        self.assertIsNone(page.js("window.__xss"))


class Captures(Gui):
    def capture(self, stem, **how):
        """A capture in the folder the app lists; each one is newer than the one before, so it is listed above."""
        path = write_capture(self.data / "captures", stem, **how)
        self.written = getattr(self, "written", 0) + 1
        os.utime(path, (1_800_000_000 + self.written, 1_800_000_000 + self.written))
        return path

    def pick(self, page, index, stem):
        page.redraw(lambda: page.click(f"#caps .cap:nth-child({index})"), stem)

    def test_an_empty_folder_says_how_to_make_a_capture(self):
        page = self.open()
        self.assertEqual(page.text("#caps"), "Captures land here. Press r to make one.")
        self.assertEqual(page.count("#caps .cap"), 0)

    def test_runs_and_live_captures_are_listed_newest_first_and_a_capture_with_no_samples_is_left_out(self):
        self.capture("lab-20261101T000000Z")
        self.capture("lab-20261102T000000Z", run=False)
        (self.data / "captures" / "dead-20261103T000000Z.jsonl").write_text("")
        page = self.open()
        page.wait("caps.length === 2")
        live, run = page.texts("#caps .cap")
        self.assertEqual(live.split("\n")[0], "lab-20261102T000000Z")
        self.assertTrue(live.endswith("· lab\nLIVE"), live)
        self.assertEqual(run.split("\n")[0], "lab-20261101T000000Z")
        self.assertTrue(run.endswith("· lab · 11s\nANEQ8 · mlx"), run)
        self.assertEqual(page.texts("#caps .cap:nth-child(2) .tag"), ["ANE", "Q8 · mlx"])

    def test_a_picked_capture_shows_its_phases_its_results_and_how_to_build_frames(self):
        self.capture("lab-20261101T000000Z")
        page = self.open()
        self.pick(page, 1, "lab-20261101T000000Z")
        self.assertEqual(page.text("#stage .sub"), "lab-soc · 11 s · run")
        self.assertEqual(page.texts("#stage .actions button"), ["Replayenter", "Build framesb", "Share comparisonc",
                                                               "Exporte"])
        table = page.js("[...document.querySelector('#stage table').rows].map(r => [...r.cells].map(c => c.innerText))")
        self.assertEqual(table[0], ["phase", "n", "seconds", "p_busy", "e_busy", "heatpipe_w", "ane_busy",
                                    "ane_jobs_s"])
        self.assertEqual([r[0] for r in table[1:]], ["idle", "ANE", "Q8 · mlx"])
        self.assertEqual(table[3], ["Q8 · mlx", "2", "3", "0.1", "0.9", "11.5", "0.5", "2"])
        self.assertEqual(page.texts("#stage td.hot"), ["0.9"] * 3)  # a cluster 90% busy is marked in every phase
        self.assertIn("Q8 · mlx · lab-q8 · 512 prompt + 128 generated tokens", page.text("#stage"))
        self.assertEqual(page.texts("#stage .res"), ["20\ndecode tok/s", "50\ntime to first token, ms",
                                                    "100\nprefill tok/s", "1\nkernel warnings"])
        self.assertEqual(page.count("#stage .res.warn"), 1)
        self.assertEqual(page.text("#gallery"), "Press b to render shareable 1600×900 frames.")
        self.assertGreater(page.shot("capture")[2], 100)

    def test_the_arrow_keys_pick_a_capture_and_space_marks_it(self):
        self.capture("lab-20261101T000000Z")
        self.capture("lab-20261102T000000Z")
        page = self.open()
        page.wait("caps.length === 2")
        page.key("ArrowDown")
        page.wait("document.querySelector('#stage h2') && document.querySelector('#stage h2').innerText "
                  "=== 'lab-20261102T000000Z'")
        page.key("ArrowDown")
        page.wait("document.querySelector('#stage h2').innerText === 'lab-20261101T000000Z'")
        page.key("ArrowDown")  # the last one stays picked
        self.assertEqual(page.js("[...document.querySelectorAll('#caps .cap')].map(c => c.classList.contains('sel'))"),
                         [False, True])
        page.key(" ")
        self.assertEqual(page.texts("#caps .cap:nth-child(2) .tag.hot"), ["MARKED"])
        page.key(" ")
        self.assertEqual(page.count("#caps .tag.hot"), 0)

    def test_build_frames_renders_seven_frames_that_load_and_a_report_that_the_app_serves(self):
        self.capture("lab-20261101T000000Z")
        page = self.open()
        self.pick(page, 1, "lab-20261101T000000Z")
        page.key("b")
        page.wait("document.querySelectorAll('#gallery img').length === 7", 60)
        page.wait("[...document.querySelectorAll('#gallery img')].every(i => i.complete && i.naturalWidth === 1600)",
                  30)
        self.assertEqual(page.texts("#caps .cap .tag")[-1], "FRAMES")
        self.assertIn("Open report", page.texts("#stage .actions button"))
        page.js("[...document.querySelectorAll('#stage .actions button')].find(b => b.innerText === 'Open report')"
                ".click()")
        self.assertEqual(page.js("window.__opened"), ["/out/lab-20261101T000000Z/index.html"])
        status, body = request(self.port, "/out/lab-20261101T000000Z/index.html")
        self.assertEqual(status, 200)
        self.assertIn(b"<svg", body)
        self.assertGreater(page.shot("capture-frames")[2], 150)

    def test_a_comparison_of_a_capture_with_one_engine_says_why_it_cannot_be_drawn(self):
        self.capture("lab-20261101T000000Z")
        page = self.open()
        self.pick(page, 1, "lab-20261101T000000Z")
        page.key("c")
        page.see("#toast", "compare needs 2 to 4 variants; got 1")
        page.see("#gallery", "Press b to render shareable 1600×900 frames.")

    def test_replay_puts_the_live_screen_on_the_stage_and_stop_brings_the_capture_back(self):
        self.capture("lab-20261101T000000Z")
        page = self.open()
        self.pick(page, 1, "lab-20261101T000000Z")
        page.key("Enter")
        page.wait("st.mode === 'replay' && document.querySelector('iframe.screen')")
        self.assertEqual(page.text("#status"), "REPLAY · LAB-20261101T000000Z")
        self.assertTrue(page.js("document.querySelector('#status').classList.contains('live')"))
        self.assertIn("Replay · lab-20261101T000000Z", page.text(".stagebar"))
        page.see("#stage .log", "replaying lab-20261101T000000Z.jsonl")
        frames = page.call("Page.getFrameTree")["frameTree"]["childFrames"]
        self.assertEqual(len(frames), 1)
        self.assertIn(f"http://127.0.0.1:{self.port}/live?embed=1", frames[0]["frame"]["url"])
        page.key("m")
        page.see("#toast", "mark 1")
        self.assertGreater(page.shot("replay")[2], 100)
        page.key("Escape")
        page.wait("st.mode === 'idle' && document.querySelector('#stage h2')")
        self.assertEqual(page.text("#stage h2"), "lab-20261101T000000Z")
        self.assertEqual(page.text("#status"), "IDLE")
        self.assertEqual(page.count("iframe.screen"), 0)

    def test_a_capture_whose_samples_cannot_be_read_still_opens_with_its_actions_and_no_table(self):
        self.capture("lab-20261101T000000Z", body="{not json")
        self.server.handle_error = lambda *args: None  # the handler raises; the traceback is not ours to print
        page = self.open()
        self.pick(page, 1, "lab-20261101T000000Z")
        self.assertEqual(page.count("#stage table"), 0)
        self.assertEqual(page.count("#stage .actions button"), 4)
        self.assertEqual(page.text("#gallery"), "Press b to render shareable 1600×900 frames.")

    def test_a_name_a_host_and_a_model_with_html_in_them_are_shown_as_text(self):
        self.capture(f"{HTML}-20261101T000000Z", host=HTML, model=HTML)
        page = self.open()
        page.wait("caps.length === 1")
        self.assertEqual(page.text("#caps .cn"), f"{HTML}-20261101T000000Z")
        self.pick(page, 1, f"{HTML}-20261101T000000Z")
        self.assertEqual(page.text("#stage .sub"), f"{HTML} · 11 s · run")
        self.assertEqual(page.count("#caps img") + page.count("#stage img"), 0)
        self.assertIsNone(page.js("window.__xss"))

    @unittest.expectedFailure  # the name goes into onclick="window.open('/out/…')" with its quote: a syntax error
    def test_the_report_of_a_capture_with_a_quote_in_its_name_opens(self):
        stem = "joshua's-mac-20261101T000000Z"
        self.capture(stem)
        (self.data / "out" / stem).mkdir(parents=True)
        (self.data / "out" / stem / "index.html").write_text("<p>report</p>")
        page = self.open()
        self.pick(page, 1, stem)
        page.js("[...document.querySelectorAll('#stage .actions button')].find(b => b.innerText === 'Open report')"
                ".click()")
        try:
            self.assertEqual(page.js("window.__opened"), ["/out/joshua's-mac-20261101T000000Z/index.html"])
        finally:
            page.js("window.__errors.length = 0")


def fixture_receipts():
    """Every bundled receipt that `xray` is tested on: {name in the app: path}."""
    files = {}
    for folder in ("xray", "attunekv", "ggml-vulkan", "xray-counters"):
        for path in sorted((FIXTURES.parent / folder).iterdir()):
            if path.is_file():
                files[f"{folder}--{path.name}"] = path
    return files


class Xray(Gui):
    def receipt(self, name, source="cpu-xray.json", text=None):
        """A receipt in the folder the app lists: a bundled one, or the text given. A later one is listed above."""
        path = self.data / "xray" / name
        if text is None:
            shutil.copy(FIXTURES / source, path)
        else:
            path.write_text(text)
        self.written = getattr(self, "written", 0) + 1
        os.utime(path, (1_800_000_000 + self.written, 1_800_000_000 + self.written))
        return path

    def open(self, path="/", hold=True):
        """The app with its poll of the state held after the first one. The poll takes an x-ray report off the stage
        (see test_a_report_stays_on_the_stage), and with it running nothing below could be read."""
        page = super().open(path)
        if hold:
            page.js("window.__timers.forEach(clearInterval)")
        return page

    def show(self, page, index, name):
        page.redraw(lambda: page.click(f"#xrays .cap:nth-child({index})"), name)

    def api(self, name):
        status, body = request(self.port, "/api/xray/report?name=" + urllib.parse.quote(name))
        self.assertEqual(status, 200)
        return json.loads(body)

    def test_an_empty_folder_names_the_folder_and_offers_to_ingest_a_path(self):
        page = self.open()
        self.assertEqual(page.text("#xrays"), f"Drop receipts into\n{self.data / 'xray'}\nor ingest a path:\ningest")
        self.assertTrue(page.visible("#xpath"))
        self.assertEqual(page.count("#xrays .cap"), 0)

    def test_ingest_copies_a_receipt_in_and_reports_a_path_that_is_no_file_or_no_receipt(self):
        page = self.open()
        for path, message in (("/no/such/receipt.json", "no such file: /no/such/receipt.json"),
                              (str(FIXTURES / "unrecognized.txt"), "not a parseable xray receipt")):
            page.fill("#xpath", path)
            page.click("#xrays button")
            page.see("#toast", message)
            self.assertEqual(page.count("#xrays .cap"), 0)
        self.assertEqual(list((self.data / "xray").iterdir()), [])
        page.fill("#xpath", str(FIXTURES / "cpu-xray.json"))
        page.click("#xrays button")
        page.wait("document.querySelectorAll('#xrays .cap').length === 1")
        self.assertEqual(page.text("#xrays .cn"), "cpu-xray.json")
        self.assertTrue((self.data / "xray" / "cpu-xray.json").is_file())

    def test_the_x_key_and_the_refresh_button_list_a_receipt_that_was_dropped_in(self):
        page = self.open()
        self.receipt("one.json")
        page.key("x")
        page.wait("xrays.length === 1")
        self.receipt("two.json")
        page.click("aside button[onclick='loadXray()']")
        page.wait("xrays.length === 2")
        self.assertEqual(page.texts("#xrays .cn"), ["two.json", "one.json"])
        self.assertRegex(page.text("#xrays .cm"), r"^\w{3} \d\d \d\d:\d\d · \d+\.\d KiB$")

    def test_a_report_shows_its_tool_and_a_table_for_each_part_with_the_rows_of_the_api(self):
        self.receipt("cpu.json")
        page = self.open()
        self.show(page, 1, "cpu.json")
        got = self.api("cpu.json")
        self.assertEqual(page.texts("#stage .sub .tag"), ["cpu-xray:live-receipt"])
        self.assertEqual(page.texts("#stage .actions button"), ["set BEFORE", "set AFTER"])
        attribution, headroom = page.table("attribution"), page.table("headroom")
        self.assertEqual((len(attribution), len(headroom)), (4, 3))
        self.assertEqual([r[1] for r in attribution], [a["label"] for a in got["attribution"]])
        self.assertEqual([r[0] for r in headroom], [h["label"] for h in got["headroom"]])
        first = got["attribution"][0]
        self.assertEqual(attribution[0][:4], [first["component"], first["label"], str(first["value"]), first["unit"]])
        self.assertIsNone(page.table("compile"))
        self.assertGreater(page.shot("xray-report")[2], 100)

    @unittest.expectedFailure  # the next poll of the state takes the report off the stage: its key has a | in it
    def test_a_report_stays_on_the_stage(self):
        self.receipt("cpu.json")
        page = self.open(hold=False)
        self.show(page, 1, "cpu.json")
        time.sleep(2.5)
        self.assertEqual(page.text("#stage h2"), "cpu.json")

    def test_every_bundled_receipt_is_drawn_with_the_tools_rows_flags_and_skips_of_its_report(self):
        files = fixture_receipts()
        self.assertGreater(len(files), 50)
        for name, path in files.items():
            shutil.copy(path, self.data / "xray" / name)
        page = self.open()
        page.wait(f"xrays.length === {len(files)}")
        order = page.texts("#xrays .cn")
        self.assertEqual(sorted(order), sorted(files))
        for index, name in enumerate(order, 1):
            with self.subTest(receipt=name):
                self.show(page, index, name)
                got = self.api(name)
                tags = page.texts("#stage .sub .tag")
                self.assertEqual([t.lower() for t in tags], [t.lower() for t in got["tools"]])
                if not got["tools"]:
                    self.assertEqual(page.text("#stage .sub"), "no recognized receipts")
                for part in ("attribution", "headroom", "compile"):
                    table = page.table(part)
                    self.assertEqual(len(table or []), len(got.get(part) or []), part)
                self.assertEqual(page.texts("#stage > .why"), got["flags"])
                skipped = [f"{s['src']}: {s['error']}" for s in got.get("skipped") or []]
                self.assertEqual((page.text("#stage .log") or "").split("\n") if skipped else page.count("#stage .log"),
                                 skipped or 0)
                self.assertEqual(page.errors(), [])

    def test_a_report_with_no_attribution_rows_shows_what_it_has(self):
        self.receipt("package.json", "ane-package-v2.json")
        self.receipt("unknown.txt", "unrecognized.txt")
        page = self.open()
        self.show(page, 1, "unknown.txt")
        self.assertEqual(page.text("#stage .sub"), "no recognized receipts")
        self.assertEqual(page.count("#stage table"), 0)
        self.assertIn("unknown.txt: ", page.text("#stage .log"))
        self.show(page, 2, "package.json")
        self.assertEqual(page.texts("#stage .sub .tag"), ["mil-hwxc:anec-package"])
        self.assertIsNone(page.table("attribution"))
        self.assertEqual((len(page.table("headroom")), len(page.table("compile"))), (2, 1))

    @unittest.expectedFailure  # the page draws an empty report under the name; the error of the API is not shown
    def test_a_receipt_that_was_removed_after_it_was_listed_is_reported(self):
        gone = self.receipt("gone.json")
        page = self.open()
        page.wait("xrays.length === 1")
        gone.unlink()
        page.click("#xrays .cap")
        page.see("#toast", "no such xray receipt: gone.json", timeout=3)

    def test_a_missing_value_and_a_missing_share_are_dashes_and_a_share_is_a_percent(self):
        self.receipt("rows.json", text=report([row("decode", 12.5, share=0.25, prov="measured", note="per token"),
                                               row("idle", None, unit=""), row("zero", 0, share=0.0)],
                                              flags=["the trace holds no timed spans"]))
        page = self.open()
        self.show(page, 1, "rows.json")
        self.assertEqual(page.table("attribution"), [["gpu", "decode", "12.5", "ms", "25.0%", "measured", "per token"],
                                                    ["gpu", "idle", "–", "", "–", "", ""],
                                                    ["gpu", "zero", "0", "ms", "0.0%", "", ""]])
        self.assertEqual(page.texts("#stage > .why"), ["the trace holds no timed spans"])

    def before_and_after(self, before, after):
        self.receipt("before.json", text=before)
        self.receipt("after.json", text=after)
        page = self.open()
        self.show(page, 2, "before.json")
        self.assertEqual(page.count("#stage .actions button"), 2)  # one side is not enough for a diff
        page.click("#stage .actions button:nth-child(1)")
        self.show(page, 1, "after.json")
        page.click("#stage .actions button:nth-child(2)")
        self.assertEqual(page.texts("#xrays .tag.hot"), ["AFTER", "BEFORE"])
        self.show(page, 1, "after.json")
        self.assertEqual(page.texts("#stage .actions button"), ["set BEFORE", "✓ AFTER",
                                                               "Diff before.json → after.json"])
        return page

    @unittest.expectedFailure  # setting a side draws the list again and not the stage: no Diff button yet
    def test_the_diff_is_offered_as_soon_as_both_sides_are_set(self):
        self.receipt("before.json", text=report([row("decode", 10.0)]))
        self.receipt("after.json", text=report([row("decode", 12.0)]))
        page = self.open()
        self.show(page, 2, "before.json")
        page.click("#stage .actions button:nth-child(1)")
        self.show(page, 1, "after.json")
        page.click("#stage .actions button:nth-child(2)")
        page.wait("xa === 'after.json' && xb === 'before.json'")
        time.sleep(0.5)
        self.assertEqual(page.count("#stage .actions button.primary"), 1)

    def test_a_diff_shows_what_changed_what_is_new_and_what_is_gone_and_a_gate_trips_on_the_worst_row(self):
        page = self.before_and_after(report([row("decode", 10.0), row("prefill", 4.0), row("gone", 1.0)]),
                                     report([row("decode", 12.0), row("prefill", 4.0), row("new", 2.0)]))
        page.click("#stage .actions button.primary")
        page.wait("screenKey === 'xdiff'")
        self.assertEqual(page.text("#stage h2"), "before.json → after.json")
        self.assertEqual(page.text("#stage .sub"), "before/after diff · 2 matched · 1 changed · 1 new · 1 removed")
        self.assertEqual(page.count("#stage > .why"), 0)  # no gate was asked for
        deltas = page.table("deltas")
        self.assertEqual(deltas[0], ["gpu", "decode", "10", "12", "2", "20%", "regression"])
        self.assertEqual(page.texts("#stage td .tag.hot"), ["regression"])
        self.assertEqual([r[:2] for r in page.table("new in after")], [["gpu", "new"]])
        self.assertEqual([r[:2] for r in page.table("removed in after")], [["gpu", "gone"]])
        self.assertGreater(page.shot("xray-diff")[2], 100)
        page.key("e")
        page.wait("window.__opened.length === 1")
        status, body = request(self.port, page.js("window.__opened[0]"))
        self.assertEqual(status, 200)
        self.assertIn(b"<svg", body)
        self.show(page, 1, "after.json")
        for gate, verdict in (("5", "⛔ GATE TRIPPED — worst 20.0% vs threshold 5% on decode"),
                              ("50", "✓ gate clear — worst 20.0% vs threshold 50% on decode")):
            with self.subTest(gate=gate):
                self.show(page, 1, "after.json")
                page.fill("#xgate", gate)
                page.click("#stage .actions button.primary")
                page.see("#stage", verdict)

    @unittest.expectedFailure  # the page reads `value`; the rows of the diff carry `after` and `before`: a dash
    def test_the_rows_that_are_new_and_gone_in_a_diff_show_their_values(self):
        page = self.before_and_after(report([row("decode", 10.0), row("gone", 1.0)]),
                                     report([row("decode", 12.0), row("new", 2.0)]))
        page.click("#stage .actions button.primary")
        page.wait("screenKey === 'xdiff'")
        self.assertEqual((page.table("new in after"), page.table("removed in after")),
                         ([["gpu", "new", "2", "ms"]], [["gpu", "gone", "1", "ms"]]))

    def test_a_row_that_grew_from_zero_is_an_infinite_change_and_trips_any_gate(self):
        page = self.before_and_after(report([row("faults", 0.0)]), report([row("faults", 3.0)]))
        page.fill("#xgate", "1000")
        page.click("#stage .actions button.primary")
        page.wait("screenKey === 'xdiff'")
        self.assertEqual(page.table("deltas")[0][5], "∞")
        self.assertIn("⛔ GATE TRIPPED — worst ∞ vs threshold 1000% on faults", page.text("#stage"))

    def test_a_diff_that_cannot_be_made_says_why_and_leaves_the_report_on_the_stage(self):
        page = self.before_and_after(report([row("decode", 10.0)]), report([row("decode", 12.0)]))
        for gate, message in (("abc", "could not convert string to float"), ("-1", "--gate must be a finite"),
                              ("inf", "--gate must be a finite")):
            with self.subTest(gate=gate):
                page.fill("#xgate", gate)
                page.click("#stage .actions button.primary")
                page.see("#toast", message)
                self.assertEqual(page.text("#stage h2"), "after.json")
        (self.data / "xray" / "before.json").unlink()
        page.fill("#xgate", "")
        page.click("#stage .actions button.primary")
        page.see("#toast", "no such xray receipt: before.json")
        self.assertEqual(page.js("screenKey"), "xray|after.json")

    def test_a_diff_against_a_file_that_is_no_receipt_names_the_side(self):
        page = self.before_and_after((FIXTURES / "unrecognized.txt").read_text(), report([row("decode", 12.0)]))
        page.click("#stage .actions button.primary")
        page.see("#toast", "before")
        self.assertEqual(page.text("#stage h2"), "after.json")

    def test_export_of_a_report_opens_an_image_that_the_app_serves(self):
        self.receipt("cpu.json")
        page = self.open()
        self.show(page, 1, "cpu.json")
        page.key("e")
        page.wait("window.__opened.length === 1")
        url = page.js("window.__opened[0]")
        self.assertRegex(url, r"^/out/xray-\d{8}-\d{6}\.svg$")
        status, body = request(self.port, url)
        self.assertEqual(status, 200)
        self.assertIn(b"<svg", body)

    def test_a_name_and_every_text_of_a_report_with_html_in_them_are_shown_as_text(self):
        name = f"{HTML}.json"
        self.receipt(name, text=report([row(HTML, 1.0, unit=HTML, component=HTML, prov=HTML, note=HTML)],
                                       tools=[HTML], flags=[HTML], skipped=[{"src": HTML, "error": HTML}],
                                       headroom=[{"label": HTML, "value": 1, "ceiling": 2, "unit": HTML, "prov": HTML,
                                                  "note": HTML}],
                                       compile=[{"target": HTML, "label": HTML, "value": 1, "unit": HTML,
                                                 "note": HTML}]))
        self.receipt(f"{HTML}-2.json", text=report([row(HTML, 2.0, unit=HTML, component=HTML)]))
        page = self.open()
        self.assertEqual(page.texts("#xrays .cn"), [f"{HTML}-2.json", name])
        self.show(page, 2, name)
        self.assertEqual(page.table("attribution"), [[HTML, HTML, "1", HTML, "–", HTML, HTML]])
        self.assertEqual(page.table("headroom"), [[HTML, "1", "2", HTML, HTML, HTML]])
        self.assertEqual(page.table("compile"), [[HTML, HTML, "1", HTML, HTML]])
        self.assertEqual(page.texts("#stage > .why"), [HTML])
        self.assertEqual(page.text("#stage .log"), f"{HTML}: {HTML}")
        page.click("#stage .actions button:nth-child(1)")
        self.show(page, 1, f"{HTML}-2.json")
        page.click("#stage .actions button:nth-child(2)")
        self.show(page, 1, f"{HTML}-2.json")
        self.assertEqual(page.text("#stage .actions button.primary"), f"Diff {name} → {HTML}-2.json")
        page.click("#stage .actions button.primary")
        page.wait("screenKey === 'xdiff'")
        self.assertEqual(page.text("#stage h2"), f"{name} → {HTML}-2.json")
        self.assertEqual(page.table("deltas")[0][:2], [HTML, HTML])
        self.assertEqual(page.count("#xrays img") + page.count("#stage img"), 0)
        self.assertIsNone(page.js("window.__xss"))


class Hawkeye(Gui):
    CHIP, STRATEGY = "nvidia-sm120", "mma-unit"

    def cell(self, page):
        """The stage on one cell of the matrix, reached by the clicks a reader makes."""
        page.click("#hawkeyes .cap:nth-child(1)")
        page.wait("screenKey === 'hawkeye' && document.querySelector('#stage h2')")
        page.js(f"""[...document.querySelectorAll('#stage table')].pop().rows[1].cells[
            1 + hk.strategies.findIndex(s => s.id === {json.dumps(self.STRATEGY)})].click()""")
        page.wait(f"(h => h && h.innerText === {json.dumps(self.CHIP + ' / ' + self.STRATEGY)})"
                  "(document.querySelector('#stage h2'))")

    def test_the_list_has_every_chip_with_its_cells_and_a_chip_opens_its_strategies_and_the_matrix(self):
        page = self.open()
        chips = page.texts("#hawkeyes .cap")
        self.assertEqual(len(chips), 5)
        self.assertEqual(chips[0], "nvidia-sm120\nNVIDIA Blackwell SM120 (RTX 50 consumer)\n10 cells")
        self.assertEqual(page.count("#hawkeyes .tag.hot"), 0)  # no cell of the bundled matrix has a problem
        page.click("#hawkeyes .cap:nth-child(1)")
        page.wait("screenKey === 'hawkeye' && document.querySelector('#stage h2')")
        self.assertEqual(page.text("#stage h2"), "NVIDIA Blackwell SM120 (RTX 50 consumer)")
        self.assertTrue(page.text("#stage .sub").startswith("nvidia-sm120 · "))
        self.assertEqual(len(page.table("strategies")), 10)
        matrix = page.js("[...[...document.querySelectorAll('#stage table')].pop().rows].map(r => r.cells.length)")
        self.assertEqual(matrix, [11] * 6)  # a header and five chips, each a name and ten strategies
        self.assertGreater(page.shot("hawkeye-chip")[2], 100)

    def test_a_cell_shows_its_kernels_its_check_and_its_guide_and_the_back_button_returns_to_the_chip(self):
        page = self.open()
        self.cell(page)
        self.assertEqual([r[0] for r in page.table("kernel pair")], ["naive", "optimized"])
        self.assertGreater(len(page.table("check contract")), 0)
        self.assertIn("check tool: ", page.text("#stage"))
        self.assertGreater(len(page.text("#stage .log")), 200)  # the guide of the cell
        self.assertGreater(page.shot("hawkeye-cell")[2], 100)
        page.click("#stage .actions button")
        page.wait("document.querySelector('#stage h2').innerText === 'NVIDIA Blackwell SM120 (RTX 50 consumer)'")

    def test_a_receipt_is_scored_against_the_cell_and_a_path_that_is_no_file_is_reported(self):
        good = {"schema": "coreglass/hawkeye-check/v1", "chip": self.CHIP, "strategy": self.STRATEGY,
                "workload": "gemm_bf16_128x128x64", "naive_us": 800.0, "optimized_us": 400.0,
                "metrics": {"sm__inst_executed_pipe_tensor": 0.4, "sm__inst_executed_pipe_fma": 0.2,
                            "sm__warps_active.avg.pct_of_peak_sustained_active": 0.3}, "naive_metrics": {}}
        (self.tmp / "good.json").write_text(json.dumps(good))
        (self.tmp / "slow.json").write_text(json.dumps({**good, "optimized_us": 790.0}))
        (self.tmp / "idle.json").write_text(json.dumps({**good, "metrics": {**good["metrics"],
                                                                         "sm__inst_executed_pipe_tensor": 0.0}}))
        page = self.open()
        self.cell(page)
        page.fill("#hkpath", "/no/such/receipt.json")
        page.click("#stage .actions button.primary")
        page.see("#hkresult", "no such file: /no/such/receipt.json")
        page.fill("#hkpath", str(self.tmp / "good.json"))
        page.click("#stage .actions button.primary")
        page.see("#hkresult", "PASS — speedup 2x")
        self.assertTrue(all(r[4] == "ok" for r in page.table("metrics")), page.table("metrics"))
        page.fill("#hkpath", str(self.tmp / "slow.json"))
        page.click("#stage .actions button.primary")
        page.see("#hkresult", "FAIL — speedup 1.01")
        self.assertEqual(page.texts("#hkresult .why")[-1], "speedup 1.013x below expected 1.5x")
        page.fill("#hkpath", str(self.tmp / "idle.json"))
        page.click("#stage .actions button.primary")
        page.see("#hkresult", "FAIL — speedup 2x")
        self.assertEqual([r[4] for r in page.table("metrics")], ["FAIL", "ok", "ok"])

    def test_a_matrix_with_no_chips_says_it_is_unavailable_and_a_cell_with_a_problem_is_marked(self):
        full = self.app.hawkeye_matrix()
        self.app.hawkeye_matrix = lambda: {**full, "chips": [], "cells": {}}
        page = self.open()
        self.assertEqual(page.text("#hawkeyes"), "Hawkeye matrix unavailable.")
        cells = json.loads(json.dumps(full["cells"]))
        cells[self.CHIP][self.STRATEGY]["problems"] = [HTML]
        self.app.hawkeye_matrix = lambda: {**full, "cells": cells}
        page.key("k")
        page.wait("document.querySelectorAll('#hawkeyes .cap').length === 5")
        self.assertEqual(page.texts("#hawkeyes .tag.hot"), ["1 problems"])
        page.click("#hawkeyes .cap:nth-child(1)")
        page.wait("screenKey === 'hawkeye' && document.querySelector('#stage h2')")
        self.assertEqual(len(page.texts("#stage td.hot")), 1)
        self.assertTrue(page.text("#stage td.hot").endswith(" !"))


class Guard(Gui):
    POSTS = ("/api/live?host=local", "/api/run?host=local", "/api/replay?name=x.jsonl", "/api/stop",
             "/api/theme?name=omarchy", "/api/build?name=x.jsonl", "/api/compare?names=x.jsonl",
             "/api/xray/ingest?path=/etc/hostname", "/api/hawkeye/check?chip=a&strategy=b&path=/etc/hostname",
             "/mark?label=x")

    def test_a_post_with_the_host_or_the_origin_of_another_site_is_refused_and_changes_nothing(self):
        started = []
        self.app.start_live = self.app.start_run = self.app.start_replay = started.append
        for path in self.POSTS:
            for headers in ({"Host": "evil.example"}, {"Origin": "http://evil.example"},
                            {"Origin": f"http://127.0.0.1:{self.port + 1}"}, {"Origin": "null"}):
                with self.subTest(path=path, headers=headers):
                    self.assertEqual(request(self.port, path, "POST", headers)[0], 403)
        self.assertEqual((started, self.app.theme_name, list((self.data / "xray").iterdir())), ([], "synthwave", []))
        self.assertEqual(request(self.port, "/api/export?view=live", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(request(self.port, "/api/theme?name=omarchy", "POST",
                                 {"Origin": f"http://localhost:{self.port}"})[0], 200)

    def test_a_page_of_another_origin_cannot_post_to_the_app(self):
        from http.server import BaseHTTPRequestHandler

        class Other(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b"<!doctype html><title>other</title>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        other = ThreadingHTTPServer(("127.0.0.1", 0), Other)
        threading.Thread(target=other.serve_forever, daemon=True).start()
        self.addCleanup(other.server_close)
        self.addCleanup(other.shutdown)
        page = self.open(f"http://127.0.0.1:{other.server_address[1]}/")
        sent = page.js(f"""fetch('http://127.0.0.1:{self.port}/api/theme?name=omarchy', {{method: 'POST',
            mode: 'no-cors'}}).then(r => r.type, e => 'failed: ' + e.message)""")
        self.assertEqual(sent, "opaque")  # the request went out; the page of another origin cannot read the answer
        self.assertEqual(self.app.theme_name, "synthwave")
        self.assertFalse((self.tmp / "prefs" / "app.json").exists())


if __name__ == "__main__":
    unittest.main()
