"""macOS SSH target + live oMLX endpoint support tests."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreglass import doctor, livepage, remote

ROOT = Path(__file__).resolve().parent.parent


class LiveEndpointServer:
    """In-process OpenAI/oMLX-compatible HTTP server for testing servestep live endpoint mode."""

    def __init__(self, models=("Qwen4-35B-A3B",), api_key=None, chat=True, reasoning=True, cached=128):
        self.models = list(models)
        self.api_key = api_key
        self.chat = chat
        self.reasoning = reasoning
        self.cached = cached
        self.requests = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _check_auth(self):
                if parent.api_key and self.headers.get("Authorization") != f"Bearer {parent.api_key}":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b'{"error":{"message":"API key required"}}')
                    return False
                return True

            def do_GET(self):
                if not self._check_auth():
                    return
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": m} for m in parent.models]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if not self._check_auth():
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                parent.requests.append((self.path, body))
                if self.path == "/v1/chat/completions":
                    if not parent.chat:
                        self.send_response(404)
                        self.end_headers()
                        return
                    n = int(body["max_tokens"])
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunks = (
                        [{"delta": {"reasoning_content": "think"}}] if parent.reasoning else []
                    ) + [{"delta": {"content": "tok"}} for _ in range(3)]
                    for i, ch in enumerate(chunks):
                        msg = {"choices": [ch]}
                        if i == len(chunks) - 1:
                            msg["usage"] = {
                                "prompt_tokens": 64,
                                "completion_tokens": n,
                                "prompt_tokens_details": {"cached_tokens": parent.cached},
                            }
                        self.wfile.write(("data: " + json.dumps(msg) + "\n\n").encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                elif self.path == "/v1/completions":
                    n = int(body["max_tokens"])
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for i in range(4):
                        msg = {"choices": [{"text": "tok"}]}
                        if i == 3:
                            msg["usage"] = {"prompt_tokens": 32, "completion_tokens": n}
                        self.wfile.write(("data: " + json.dumps(msg) + "\n\n").encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self.send_response(404)
                    self.end_headers()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()


class LiveEndpointServeStep(unittest.TestCase):
    def _run(self, url, model="", extra_env=None):
        env = dict(os.environ)
        env.pop("COREGLASS_API_KEY_ENV", None)
        env.pop("COREGLASS_API_KEY", None)
        env.pop("COREGLASS_ENDPOINT_API", None)
        env.pop("COREGLASS_WARMUP_TOKENS", None)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, str(ROOT / "coreglass" / "servestep.py"), url, model, "36", "12"],
            capture_output=True, text=True, timeout=30, env=env)

    def test_probes_running_omlx_endpoint_with_auth_reasoning_and_cached_tokens(self):
        with LiveEndpointServer(models=("Qwen4-35B-A3B",), api_key="secret-token") as srv:
            r = self._run(srv.url, "", {"COREGLASS_API_KEY_ENV": "TEST_OMLX_KEY", "TEST_OMLX_KEY": "secret-token"})
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        res = out["coreglass_result"]
        self.assertEqual(res["model"], "Qwen4-35B-A3B")
        self.assertEqual(res["load_s"], 0.0)
        self.assertEqual(res["gen_tokens"], 12)       # from usage (multi-token MTP chunks)
        self.assertEqual(res["stream_chunks"], 4)     # 1 reasoning_content + 3 content
        self.assertEqual(res["cached_tokens"], 128)
        self.assertIsNone(res["weights_gb"])
        self.assertEqual(len(srv.requests), 2)        # warmup + measured
        self.assertEqual(srv.requests[-1][0], "/v1/chat/completions")

    def test_falls_back_to_completions_when_chat_is_404(self):
        with LiveEndpointServer(chat=False) as srv:
            r = self._run(srv.url, "Qwen4-35B-A3B", {"COREGLASS_WARMUP_TOKENS": "0"})
        self.assertEqual(r.returncode, 0, r.stderr)
        res = json.loads(r.stdout.strip().splitlines()[-1])["coreglass_result"]
        self.assertEqual((res["model"], res["prompt_tokens"], res["gen_tokens"]), ("Qwen4-35B-A3B", 32, 12))
        self.assertEqual(srv.requests[-1][0], "/v1/completions")

    def test_missing_api_key_reports_clear_401_hint(self):
        with LiveEndpointServer(api_key="needed") as srv:
            r = self._run(srv.url)
        self.assertEqual(r.returncode, 4)
        self.assertIn("HTTP 401", r.stderr)
        self.assertIn("api_key_env", r.stderr)

    def test_redirect_to_different_origin_is_refused_without_leaking_auth(self):
        sink_seen = []

        class Sink(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                sink_seen.append(("GET", self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "evil"}]}')

            def do_POST(self):
                sink_seen.append(("POST", self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()

        sink = ThreadingHTTPServer(("127.0.0.1", 0), Sink)
        sink_url = f"http://127.0.0.1:{sink.server_address[1]}"
        sink_thread = threading.Thread(target=sink.serve_forever, daemon=True)
        sink_thread.start()

        class Redirector(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", sink_url + self.path)
                self.end_headers()

        redir = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
        redir_url = f"http://127.0.0.1:{redir.server_address[1]}"
        redir_thread = threading.Thread(target=redir.serve_forever, daemon=True)
        redir_thread.start()
        try:
            r = self._run(redir_url, "", {"COREGLASS_API_KEY_ENV": "TEST_SECRET", "TEST_SECRET": "do-not-leak"})
        finally:
            redir.shutdown()
            redir.server_close()
            sink.shutdown()
            sink.server_close()
        self.assertEqual(r.returncode, 4)
        self.assertIn("refused redirect", r.stderr)
        self.assertEqual(sink_seen, [])


class MacosSshSupport(unittest.TestCase):
    def test_darwin_probe_steps_avoid_taskset_and_support_live_endpoint_without_gpu_lock(self):
        host = {
            "name": "mac-omlx", "ssh": "my-mac", "quiet": False,
            "llm_runs": [{"label": "oMLX live", "url": "http://127.0.0.1:8000", "api_key_env": "OMLX_API_KEY",
                          "prompt_tokens": 20000, "gen_tokens": 128}],
        }
        meta = {"system": "Darwin", "clusters": [{"label": "P0", "cpus": [0, 1, 2, 3], "max_khz": 0}]}
        steps = remote.probe_steps(host, meta, 5)
        self.assertEqual([lab for lab, _, _ in steps], ["CPU spin", "oMLX live"])
        self.assertNotIn("taskset", steps[0][1])
        self.assertIn("coreglass-spin", steps[0][1])
        self.assertIn("COREGLASS_API_KEY_ENV=OMLX_API_KEY", steps[1][1])
        self.assertIn("http://127.0.0.1:8000", steps[1][1])
        self.assertIn("20000 128", steps[1][1])
        self.assertFalse(steps[1][2])  # no gpu_lock configured -> endpoint probe runs without demanding one

    def test_endpoint_honors_gpu_lock_when_configured(self):
        host = {"name": "mac", "ssh": "my-mac", "gpu_lock": "/tmp/gpu.lock", "cpu_steps": False,
                "llm_runs": [{"label": "oMLX live", "engine": "endpoint", "url": "http://127.0.0.1:8000"}]}
        steps = remote.probe_steps(host, {"system": "Darwin", "clusters": []}, 5)
        self.assertEqual(len(steps), 1)
        self.assertTrue(steps[0][2])

    def test_remote_host_with_quiet_false_records_caution_instead_of_blocking(self):
        pf = {"reachable": True, "gpu_lock_held": False, "load1": 2.4, "busy": []}
        host = {"name": "mac-omlx", "ssh": "my-mac", "quiet": False}
        self.assertEqual(remote.blockers(pf, host), [])
        self.assertEqual(remote.cautions(pf, host),
                         ["in use: load1 2.40 (numbers include this machine's other work)"])

    def test_flock_wrap_falls_back_to_python_fcntl_when_flock_binary_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "g.lock"
            script = remote._flock_wrap(str(lock), "echo locked-ok")
            # Run with PATH containing only python3/bash dir or hide flock by shadowing command
            wrapper = "flock() { return 127; }; command() { if [ \"$1\" = -v ] && [ \"$2\" = flock ]; then return 1; fi; builtin command \"$@\"; }\n" + script
            p = subprocess.run(["bash", "-s"], input=wrapper, text=True, capture_output=True, timeout=10)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), "locked-ok")
        self.assertIn("flock -w 60", script)

    def test_doctor_metal_reports_ioreg_gpu_and_shader_profile(self):
        pf_live = {"system": "Darwin", "arch": "arm64", "model": "Mac16,6", "kernel": "25.6.0",
                   "stats": ["metal-gpu"], "accel": [], "modules": [], "icds": [], "tools": ["metal-xray"],
                   "mlx_python": False, "accel_rw": False}
        row = next(r for r in doctor.backends(pf_live) if r["backend"] == "Metal (macOS)")
        self.assertEqual(row["state"], "live")
        self.assertIn("IORegistry GPU", row["why"])
        self.assertIn("shader-profile", row["next"])

        pf_no_xray = {**pf_live, "tools": []}
        row2 = next(r for r in doctor.backends(pf_no_xray) if r["backend"] == "Metal (macOS)")
        self.assertEqual(row2["state"], "partial")
        self.assertIn("coreglass live", row2["why"])

    def test_livepage_renders_gpu_gauge_support(self):
        html = livepage.render("mac-omlx")
        self.assertIn("hasGpuGauge", html)
        self.assertIn("read-only macOS sampler (mach + ioreg)", html)


if __name__ == "__main__":
    unittest.main()
