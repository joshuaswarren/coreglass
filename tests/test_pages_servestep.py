import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from coreglass import apppage, livepage, theme

ROOT = Path(__file__).resolve().parent.parent


class AppPage(unittest.TestCase):
    def test_render_fills_palette_and_keeps_the_single_page_shell(self):
        page = apppage.render(theme.SYNTHWAVE)
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertIn("<title>Coreglass</title>", page)
        for needle in ("loadHosts()", "loadCaps()", "poll()", "compareNow()"):
            self.assertIn(needle, page)
        self.assertEqual(page.count("<script>"), 1)

    def test_render_uses_the_given_palette(self):
        alt = dict(theme.SYNTHWAVE, bg="#010203")
        self.assertIn("--bg:#010203", apppage.render(alt))
        self.assertIn(f"--bg:{theme.SYNTHWAVE['bg']}", apppage.render(theme.SYNTHWAVE))


class LivePage(unittest.TestCase):
    def test_render_fills_every_placeholder(self):
        page = livepage.render("m2 box", theme.SYNTHWAVE)
        for needle in ("__TITLE__", "__FONTS__", "__CHROME__", "__PAL__"):
            self.assertNotIn(needle, page)
        self.assertIn("live · m2 box", page)
        self.assertIn('"cmap"', page)  # the palette lands as JSON for the canvas code

    def test_render_escapes_the_title(self):
        page = livepage.render('<img src=x onerror=alert(1)> "q"', theme.SYNTHWAVE)
        self.assertNotIn("<img src=x", page)
        self.assertIn("&lt;img src=x", page)


SERVE_FIXTURE = r"""
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

chunks = int(sys.argv[2])
port = int(sys.argv[1])

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "fixture-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        if self.path != "/v1/completions":
            self.send_response(404); self.end_headers(); return
        n = int(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["max_tokens"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(chunks):
            msg = {"choices": [{"text": "tok"}]}
            if i == chunks - 1:
                msg["usage"] = {"completion_tokens": n, "prompt_tokens": 18}
            line = "data: " + json.dumps(msg) + "\n\n"
            self.wfile.write(line.encode()); self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""

# The same server with a final choice that carries a finish_reason, so the result line
# can carry it to the eval summaries: "length" cuts at the output cap, "stop" ends the answer.
FINISH_FIXTURE = {
    reason: SERVE_FIXTURE.replace(
        '''            if i == chunks - 1:
                msg["usage"] = {"completion_tokens": n, "prompt_tokens": 18}''',
        f'''            if i == chunks - 1:
                msg["choices"].append({{"finish_reason": "{reason}"}})
                msg["usage"] = {{"completion_tokens": n, "prompt_tokens": 18}}''')
    for reason in ("length", "stop")
}


def model_dir(tmp, name="fixture-model"):
    d = Path(tmp) / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3", "quantization": {"bits": 4}}))
    (d / "README.md").write_text("# org/fixture-model\n\nmodel card\n")
    (d / "w.safetensors").write_bytes(b"\0" * 4096)
    return d


def run_servestep(tmp, server_script, model, chunks=4, extra=()):
    serve = Path(tmp) / "fake-serve.py"
    serve.write_text(server_script)
    cmd = f"{sys.executable} {serve} {{port}} {chunks}"
    return subprocess.run(
        [sys.executable, str(ROOT / "coreglass" / "servestep.py"), cmd, str(model), "18", "7", *extra],
        capture_output=True, text=True, timeout=120)


class ServeStep(unittest.TestCase):
    def test_a_measured_run_prints_the_result_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = model_dir(tmp)
            r = run_servestep(tmp, SERVE_FIXTURE, model)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = json.loads(r.stdout.strip().splitlines()[-1])
            res = out["coreglass_result"]
            self.assertEqual(res["model"], "fixture-model")  # README "# org/name" → the name part
            self.assertEqual(res["arch"], "qwen3")
            self.assertEqual(res["gen_tokens"], 7)           # from the server's usage, not the chunk count
            self.assertEqual(res["prompt_tokens"], 18)
            self.assertEqual(res["stream_chunks"], 4)
            self.assertEqual(res["weights_gb"], round(4096 / 1e9, 3))
            self.assertEqual(len(out["token_unix"]), 4)
            self.assertTrue(all(isinstance(t, float) for t in out["token_unix"]))

    def test_the_result_carries_the_finish_reason_and_the_cap(self):
        for reason in ("length", "stop"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                model = model_dir(tmp)
                r = run_servestep(tmp, FINISH_FIXTURE[reason], model)
                self.assertEqual(r.returncode, 0, r.stderr)
                res = json.loads(r.stdout.strip().splitlines()[-1])["coreglass_result"]
                self.assertEqual(res["finish_reason"], reason)
                self.assertEqual(res["max_tokens"], 7)

    def test_a_server_without_finish_reason_leaves_the_field_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = model_dir(tmp)
            r = run_servestep(tmp, SERVE_FIXTURE, model)
            self.assertEqual(r.returncode, 0, r.stderr)
            res = json.loads(r.stdout.strip().splitlines()[-1])["coreglass_result"]
            self.assertIsNone(res["finish_reason"])
            self.assertEqual(res["max_tokens"], 7)

    def test_a_model_listing_without_the_dir_name_falls_back_to_default_model(self):
        fixture = SERVE_FIXTURE.replace('{"id": "fixture-model"}', '{"id": "other"}')
        with tempfile.TemporaryDirectory() as tmp:
            model = model_dir(tmp)
            r = run_servestep(tmp, fixture, model)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_server_that_exits_before_it_is_ready_fails_with_its_log(self):
        fixture = "import sys; sys.stderr.write('boom: no such model\\n'); sys.exit(3)\n"
        with tempfile.TemporaryDirectory() as tmp:
            model = model_dir(tmp)
            r = run_servestep(tmp, fixture, model)
            self.assertEqual(r.returncode, 4)
            self.assertIn("exited with 3", r.stderr)
            self.assertIn("boom: no such model", r.stderr)


if __name__ == "__main__":
    unittest.main()
