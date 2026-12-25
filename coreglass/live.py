"""Live capture: stream the sampler from a host (or replay a capture), record it, serve the dashboard over SSE."""

import json
import math
import queue
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import livepage

SAMPLER = Path(__file__).with_name("sampler.py")
BACKLOG = 1200
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]


def command(target, cmd):
    """argv that runs shell `cmd` on `target`: in place for "local", else over ssh."""
    return ["bash", "-c", cmd] if target == "local" else [*SSH, target, cmd]


class Hub:
    """Fan-out of sampler lines to SSE clients, plus the capture file."""

    def __init__(self, record):
        self.lock = threading.Lock()
        self.clients, self.meta, self.backlog = [], None, []
        self.record = open(record, "a", buffering=1) if record else None
        self.count, self.t = 0, 0.0
        self.has_meta = threading.Event()

    def publish(self, line):
        msg = json.loads(line)
        with self.lock:
            if "meta" in msg:
                self.meta = line
                self.has_meta.set()
            else:
                self.backlog = (self.backlog + [line])[-BACKLOG:]
                if "cpu" in msg:
                    self.count += 1
                    self.t = msg["t"]
            if self.record:
                self.record.write(line + "\n")
            for q in self.clients:
                q.put(line)

    def subscribe(self):
        q = queue.Queue()
        with self.lock:
            for line in ([self.meta] if self.meta else []) + self.backlog:
                q.put(line)
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            self.clients.remove(q)


class LiveHandler(BaseHTTPRequestHandler):
    """Dashboard routes: `/` page, `/events` SSE, `POST /mark`. Subclasses set `hub()` and `title()`."""

    def hub(self):
        raise NotImplementedError

    def title(self):
        return "coreglass"

    def log_message(self, *args):
        pass

    def send_body(self, body, ctype, code=200):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def serve_events(self):
        hub = self.hub()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if hub is None:  # session still connecting: tell EventSource to reconnect in 1 s
            self.wfile.write(b"retry: 1000\n\n")
            return
        q = hub.subscribe()
        try:
            while True:
                self.wfile.write(f"data: {q.get()}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            hub.unsubscribe(q)

    def post_mark(self):
        hub = self.hub()
        if hub is not None:
            label = parse_qs(urlparse(self.path).query).get("label", ["mark"])[0][:80]
            hub.publish(json.dumps({"mark": label, "t": hub.t}))
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send_body(livepage.render(self.title()), "text/html; charset=utf-8")
        elif path == "/events":
            self.serve_events()
        else:
            self.send_error(404)

    def do_POST(self):
        if urlparse(self.path).path == "/mark":
            return self.post_mark()
        self.send_error(404)


def handler(hub, title):
    return type("Handler", (LiveHandler,), {"hub": lambda self: hub, "title": lambda self: title})


class Session:
    """One sampler stream: `ssh` (or a local process, or a replayed file) -> Hub -> capture file + dashboard."""

    def __init__(self, ssh, hz=10, record=None, port=None, replay=None, speed=1.0):
        if not isinstance(hz, (int, float)) or not math.isfinite(hz) or hz <= 0:
            raise SystemExit(f"live: --hz must be a positive finite number, got {hz!r}")
        if not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
            raise SystemExit(f"live: --speed must be a positive finite number, got {speed!r}")
        self.ssh, self.hz, self.record, self.port, self.replay, self.speed = ssh, hz, record, port, replay, speed
        if record:
            Path(record).parent.mkdir(parents=True, exist_ok=True)
        self.hub, self.stopped, self.server, self.proc = Hub(record), threading.Event(), None, None

    def start(self):
        if self.port:
            title = Path(self.replay).name if self.replay else self.ssh
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", self.port), handler(self.hub, title))
            except OSError as e:
                raise SystemExit(f"port {self.port}: {e.strerror}; pass --port with a free port") from None
            self.server.daemon_threads = True
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self._replay if self.replay else self._pump, daemon=True).start()
        end = time.monotonic() + 30
        while not self.hub.has_meta.wait(0.1) and not self.stopped.is_set() and time.monotonic() < end:
            pass
        if not self.hub.has_meta.is_set():
            ended = self.stopped.is_set()  # as it does at once on a host that is down
            self.stop()
            raise SystemExit(f"{self.ssh}: " + ("the sampler ended before its first line. `coreglass hosts` says what is wrong with a host"
                                                if ended else "sampler sent no meta line within 30 s"))
        return self

    def _pump(self):
        self.proc = subprocess.Popen(command(self.ssh, f"python3 -u - --hz {self.hz}"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.proc.stdin.write(SAMPLER.read_text())
            self.proc.stdin.close()
        except BrokenPipeError:  # ssh ended first, and has said why
            pass
        for line in self.proc.stdout:
            if self.stopped.is_set():
                break
            self.hub.publish(line.strip())
        self.stopped.set()

    def _replay(self):
        prev = None
        for line in Path(self.replay).read_text().splitlines():
            if self.stopped.is_set():
                break
            msg = json.loads(line)
            if "meta" in msg:
                msg["meta"]["replay"] = Path(self.replay).name
                line = json.dumps(msg)
            elif "cpu" in msg:
                if prev is not None:
                    time.sleep(max(0.0, (msg["t"] - prev) / self.speed))
                prev = msg["t"]
            self.hub.publish(line)
        self.stopped.set()

    @property
    def meta(self):
        return json.loads(self.hub.meta)["meta"]

    def mark(self, label):
        self.hub.publish(json.dumps({"mark": label, "t": self.hub.t}))

    def stop(self):
        self.stopped.set()
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        if self.server:
            self.server.shutdown()


def run(ssh, hz, record, port, seconds, serve, replay=None, speed=1.0):
    s = Session(ssh, hz, None if replay else record, port if serve else None, replay, speed).start()
    where = f"http://127.0.0.1:{port}/" if serve else "headless"
    print(f"live: {where}  source={replay or ssh}  recording={None if replay else record}", flush=True)
    deadline = time.monotonic() + seconds if seconds else None
    try:
        while (deadline is None or time.monotonic() < deadline) and not (s.stopped.is_set() and not serve):
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    s.stop()
    print(f"{record if not replay else replay}: {s.hub.count} samples, {s.hub.t:.1f} s", flush=True)
