"""mtp-audit from end to end: the command runs in the app and in a shell, with every option, and reads a published file from a
real HTTP server on this machine. tests/test_mtp_audit_remote.py has the rules; there the network is a stand-in.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import test_gui_forms as forms
import test_gui_parity as gui
import test_mtp_audit_remote as remote
from test_app_xray_cost import KEY

from coreglass import app_tools
from coreglass.__main__ import build_parser

ROOT = Path(__file__).resolve().parent.parent
FILES = {"m.gguf": remote.model(), "old.gguf": remote.model(changed=["blk.40.attn_q.weight"]), "bare.gguf": remote.model(remote.TRUNK)}
SERVE = "llama-server -m m.gguf --spec-type draft-mtp"
HUB = "HUB/m.gguf"  # HUB is the address of the server
WAIT = {"--budget-s": "60"}  # a busy machine
# (what is typed into the form, exit code, kinds of the findings)
RUNS = (
    ({"path": "bare.gguf", "--parent": "m.gguf", "--emit": "out.json"}, 1, ["dropped"]),
    ({"path": "m.gguf", "--url": HUB, "--samples": "2", "--sample-kib": "1", "--block": "40", "--fingerprint": True, **WAIT}, 0, []),
    ({"path": "old.gguf", "--url": HUB, "--emit": "out.json", **WAIT}, 1, ["stale"]),
    ({"--url": HUB, "--expect": "00000000", **WAIT}, 1, ["fingerprint"]),
    ({"--url": HUB, "--server-cmd": f"docker run -e LLAMA_ARG_CPU_MOE=1 image {SERVE}", **WAIT}, 1, ["cpu-mtp"]),
    ({"path": "m.gguf", "--server-cmd": f"cd /srv && {SERVE} > log.txt"}, 0, []),
    ({"path": "m.gguf", "--server-cmd": "vllm serve m"}, 2, "no llama-server in it"),
    ({"path": "m.gguf", "--samples": "3"}, 2, "--samples and --sample-kib go with --url"),
    ({"path": "m.gguf", "--url": "HUB/gone.gguf", **WAIT}, 2, "404"),
)


class Hub(BaseHTTPRequestHandler):
    """Answers Range requests as a hub does."""
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        body = FILES.get(self.path.lstrip("/"))
        first, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
        part = body[first:last + 1] if body else b""
        self.send_response(206 if body else 404)
        self.send_header("Content-Range", f"bytes {first}-{first + len(part) - 1}/{len(body or b'')}")
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        self.wfile.write(part)

    def log_message(self, *_):
        pass


def steady(text):
    """A report without the seconds that its requests took."""
    report = json.loads(text) if text else None
    if report and report["remote"]:
        report["remote"].pop("seconds")
    return report


def emitted(folder):
    path = folder / "out.json"
    return steady(path.read_text()) if path.exists() else None


class Runs(unittest.TestCase):
    def setUp(self):
        hub = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        hub.daemon_threads = True
        threading.Thread(target=hub.serve_forever, daemon=True).start()
        self.addCleanup(hub.server_close)
        self.addCleanup(hub.shutdown)
        self.address = f"http://127.0.0.1:{hub.server_address[1]}"

    def shell(self, folder, values):
        line = [sys.executable, "-m", "coreglass", *app_tools.argv(build_parser(), "mtp-audit", values)]
        return subprocess.run(line, cwd=folder, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=120, check=False)

    @forms.needs_node
    def test_the_app_the_shell_the_text_and_the_receipt_agree(self):
        reports = []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            folders = app.tools.folder, Path(tmp)
            for folder in folders:
                folder.mkdir(parents=True, exist_ok=True)
                for name, content in FILES.items():
                    (folder / name).write_bytes(content)
            for typed, code, expected in RUNS:
                values = {k: v.replace("HUB", self.address) if k == "--url" else v for k, v in typed.items()} | {"--json": True}
                with self.subTest(typed):
                    for folder in folders:
                        (folder / "out.json").unlink(missing_ok=True)
                    status, job = gui.call(port, "/api/tools/run", {"command": "mtp-audit", "values": values}, {KEY: app.key})
                    self.assertEqual(status, 200, job)
                    shell = self.shell(tmp, values)
                    receipt = emitted(Path(tmp))
                    text = self.shell(tmp, {**values, "--json": False})
                    for _ in range(2400):
                        done = app.tools.status(job["id"])
                        if not done["running"]:
                            break
                        time.sleep(0.05)
                    printed = app.tools.jobs[job["id"]]["out"].read_text()
                    self.assertEqual((done["code"], steady(printed), done["errors"]), (shell.returncode, steady(shell.stdout), shell.stderr))
                    self.assertEqual((shell.returncode, text.returncode), (code, code), shell.stderr)
                    self.assertEqual((emitted(folders[0]), receipt), (steady(shell.stdout),) * 2 if "--emit" in values else (None, None))
                    if code == 2:
                        self.assertIn(expected, " ".join(shell.stderr.split()))
                        self.assertEqual(shell.stdout + text.stdout, "")
                        continue
                    report = json.loads(shell.stdout)
                    self.assertEqual([f["kind"] for f in report["findings"]], expected)
                    for finding in report["findings"]:
                        self.assertIn(f"{finding['kind']}: {finding['detail']}", text.stdout)
                    reports.append(report)
        for report, page in zip(reports, gui.rendered(reports)):
            for finding in report["findings"]:
                self.assertIn(finding["detail"], gui.html.unescape(page))

    def test_the_runs_use_every_option(self):
        options = app_tools.options(dict(app_tools.leaves(build_parser()))["mtp-audit"])
        self.assertEqual(options.keys() - {name for typed, _, _ in RUNS for name in typed}, {"--json"}, "Add a run with these")


if __name__ == "__main__":
    unittest.main()
