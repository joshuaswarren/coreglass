"""mtp-audit from end to end: the command runs in the app and in a shell, with every option, and reads a published file from a
real HTTP server on this machine, down to the Range windows of the head block (blk.40.*), a command that skips the head
without a word, and --n-cpu-moe just short of and past that block. tests/test_mtp_audit_remote.py has the rules; there the
network is a stand-in.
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
FILES = {"m.gguf": remote.model(), "old.gguf": remote.model(changed=["blk.40.attn_q.weight"]), "bare.gguf": remote.model(remote.TRUNK),
         "plain.gguf": remote.model([*remote.TRUNK, "blk.40.attn_q.weight", *remote.EXPERTS])}
SERVE = "llama-server -m m.gguf --spec-type draft-mtp"
MOE = r"blk\.I\.ffn_(up|down|gate|gate_up)_(ch|)exps"  # what --n-cpu-moe N sends to the CPU, I below N
HUB = "HUB/m.gguf"  # HUB is the address of the server
WAIT = {"--budget-s": "60"}  # a busy machine

# What a run must say beyond the kinds of its findings: the report behind --json, and the page that the app shows for it.
def a_head_nothing_names(t, r):
    m = r["model"]
    t.assertEqual((m["declared"], m["mtp_tensors"], m["mtp_blocks"]), (1, 0, []))
    t.assertEqual(r["notes"], [])
    t.assertTrue(r["findings"][0]["detail"].startswith("the config declares an MTP head (qwen4.nextn_predict_layers=1)"))

def the_block_makes_it_whole(t, r):
    m = r["model"]
    t.assertEqual((m["declared"], m["mtp_tensors"], m["mtp_layers"], m["mtp_blocks"]), (1, 4, 1, ["40"]))
    t.assertIsNone(m["head"])  # no fingerprint without --url, --fingerprint or --expect
    t.assertEqual((r["ok"], r["notes"]), (True, []))

def the_range_windows_of_the_head(t, r):
    head, net = r["model"]["head"], r["remote"]
    t.assertEqual((r["model"]["mtp_blocks"], r["model"]["mtp_tensors"]), (["40"], 5))
    t.assertEqual((head["sampled"], head["sampled_bytes"], head["window_bytes"]), (2, 192, 1024))
    t.assertEqual([t["name"] for t in head["tensors"] if t["sample_sha256"]],
                  ["blk.40.attn_q.weight", "blk.40.nextn.eh_proj.weight"])  # spread over the names of blk.40.*
    t.assertEqual((r["freshness"]["same"], r["freshness"]["compared"]), (True, 2))
    t.assertEqual(r["published"]["head"]["fingerprint"], head["fingerprint"])
    t.assertEqual(net["requests"], 3)  # the header, and one window per sampled tensor
    t.assertEqual(net["bytes_fetched"], net["bytes"] + head["sampled_bytes"])  # nothing else left the server
    t.assertIn("the first bytes of 2 of them", r["notes"][0])

def the_server_skips_the_head(t, r):
    s = r["server"]
    t.assertEqual((s["drafts_with"], s["spec_types"], s["draft_model"], s["overrides"]), ("none", [], None, []))
    t.assertEqual((s["head_on_cpu"], {t["device"] for t in s["head"]}), ({"tensors": 0, "bytes": 0}, {None}))
    t.assertEqual(r["notes"], [])
    t.assertTrue(r["findings"][0]["detail"].startswith("the file has an MTP head (5 tensors in block 40, 0.000 GiB)"))

def short_of_the_head_block(t, r):
    s = r["server"]
    t.assertEqual(s["overrides"], [{"from": "-ncmoe 40", "pattern": MOE, "device": "CPU"}])
    t.assertEqual(s["head_on_cpu"], {"tensors": 0, "bytes": 0})
    t.assertEqual((r["findings"], r["notes"]), ([], []))

def past_the_head_block(t, r):
    s, net = r["server"], r["remote"]
    t.assertEqual(s["overrides"], [{"from": "--n-cpu-moe 41", "pattern": MOE, "device": "CPU"}])
    t.assertEqual(s["head_on_cpu"], {"tensors": 3, "bytes": 288})
    t.assertEqual([(t["name"], t["device"], t["from"]) for t in s["head"] if t["device"]],
                  [(f"blk.40.ffn_{part}_exps.weight", "CPU", "--n-cpu-moe 41") for part in ("down", "gate", "up")])
    t.assertEqual((r["freshness"]["same"], r["freshness"]["compared"]), (True, 5))
    t.assertEqual((net["requests"], net["bytes_fetched"]), (6, net["bytes"] + 480))
    t.assertEqual([note for note in r["notes"] if "matches the published file" in note], r["notes"])

def the_skip_is_not_silent(t, page):
    t.assertIn('<div class="res warn"><b>no MTP head</b><span>is what llama-server drafts with</span></div>', page)
    t.assertIn('<div class="why"><b>mtp-skipped</b> · ', page)

def the_boundary_marks_nothing(t, page):
    t.assertNotIn('class="hot"', page)
    t.assertIn(f'<td class="">-ncmoe 40</td><td class=""><code>{MOE}</code></td><td class="">CPU</td></tr>', page)

def the_head_experts_are_marked_cpu(t, page):
    t.assertEqual(page.count('<td class="hot">CPU</td>'), 3)
    t.assertIn('<td class="">--n-cpu-moe 41</td>', page)

def the_block_is_on_the_page(t, page):
    t.assertIn('<div class="res "><b>4</b><span>MTP tensors in the model, in block 40</span></div>', page)

def the_range_read_is_on_the_page(t, page):
    t.assertIn("read from the server with Range requests", page)
    t.assertIn("the head matches the published file", page)
    t.assertNotIn('class="hot"', page)

# (what is typed into the form, exit code, kinds of the findings, what the receipt and the page must say)
RUNS = (
    ({"path": "bare.gguf", "--parent": "m.gguf", "--emit": "out.json"}, 1, ["dropped"]),
    # A head that nothing names: the file alone reads as dropped, and the block number makes it whole again.
    ({"path": "plain.gguf", "--emit": "out.json"}, 1, ["dropped"], {"report": [a_head_nothing_names]}),
    ({"path": "plain.gguf", "--block": "40"}, 0, [], {"report": [the_block_makes_it_whole], "page": [the_block_is_on_the_page]}),
    ({"path": "m.gguf", "--url": HUB, "--samples": "2", "--sample-kib": "1", "--block": "40", "--fingerprint": True, **WAIT}, 0, [],
     {"report": [the_range_windows_of_the_head], "page": [the_range_read_is_on_the_page]}),
    ({"path": "old.gguf", "--url": HUB, "--emit": "out.json", **WAIT}, 1, ["stale"]),
    ({"--url": HUB, "--expect": "00000000", **WAIT}, 1, ["fingerprint"]),
    ({"--url": HUB, "--block": "41", **WAIT}, 2, "no tensor of block 41"),
    ({"--url": HUB, "--server-cmd": f"docker run -e LLAMA_ARG_CPU_MOE=1 image {SERVE}", **WAIT}, 1, ["cpu-mtp"]),
    ({"path": "m.gguf", "--server-cmd": f"cd /srv && {SERVE} > log.txt"}, 0, []),
    ({"path": "m.gguf", "--server-cmd": "llama-server -m m.gguf -ngl 99", "--emit": "out.json"}, 1, ["mtp-skipped"],
     {"report": [the_server_skips_the_head], "page": [the_skip_is_not_silent]}),
    ({"path": "m.gguf", "--server-cmd": "llama-server -m m.gguf -ncmoe 40 --spec-type draft-mtp"}, 0, [],
     {"report": [short_of_the_head_block], "page": [the_boundary_marks_nothing]}),
    ({"path": "m.gguf", "--url": HUB, "--block": "40",
      "--server-cmd": f"llama-server -m m.gguf --n-cpu-moe 41 --spec-type draft-mtp", **WAIT}, 1, ["cpu-mtp"],
     {"report": [past_the_head_block], "page": [the_head_experts_are_marked_cpu]}),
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
        reports, pages_checks = [], []
        with gui.served() as (app, port), tempfile.TemporaryDirectory() as tmp:
            folders = app.tools.folder, Path(tmp)
            for folder in folders:
                folder.mkdir(parents=True, exist_ok=True)
                for name, content in FILES.items():
                    (folder / name).write_bytes(content)
            for typed, code, expected, *rest in RUNS:
                checks = rest[0] if rest else {}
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
                    for check in checks.get("report", ()):
                        check(self, report)
                    pages_checks.append(checks.get("page", ()))
                    reports.append(report)
        for report, page, checks in zip(reports, gui.rendered(reports), pages_checks):
            for finding in report["findings"]:
                self.assertIn(finding["detail"], gui.html.unescape(page))
            for check in checks:
                check(self, page)

    def test_the_runs_use_every_option(self):
        options = app_tools.options(dict(app_tools.leaves(build_parser()))["mtp-audit"])
        self.assertEqual(options.keys() - {name for run in RUNS for name in run[0]}, {"--json"}, "Add a run with these")


if __name__ == "__main__":
    unittest.main()
