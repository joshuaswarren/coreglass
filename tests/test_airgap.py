"""Air-gapped mode: `COREGLASS_AIR_GAPPED=1` refuses Coreglass's outbound HTTP calls before any bytes move."""

import io
import json
import os
import struct
import threading
import unittest
import urllib.request
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from coreglass import __main__ as cli
from coreglass import airgap
from coreglass import export, hf_forensics as hf, mtp_audit, range_health

OUTBOUND = "https://huggingface.co/api/models/org/model"


def env(value=None):
    """The whole environment with COREGLASS_AIR_GAPPED set, or absent when value is None."""
    whole = dict(os.environ)
    whole.pop(airgap.ENV, None)
    if value is not None:
        whole[airgap.ENV] = value
    return patch.dict("os.environ", whole, clear=True)


def no_network():
    """A urlopen that fails the test if it is ever reached: the guard must refuse first."""
    return patch("urllib.request.urlopen",
                 side_effect=AssertionError("network I/O attempted in air-gapped mode"))


def refusing_client(url):
    """An audit client of the caller's own; its refusal is not the guard's."""
    raise hf.ForensicsError(f"{url}: HTTP 404")


class _RedirectServer:
    """A loopback server: /out 302s to an outbound address, /jump 302s to /ok, /ok answers 200."""

    def __init__(self):
        outer = self
        outer.requests = 0

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests += 1
                if self.path == "/out":
                    self.send_response(302)
                    self.send_header("Location", "http://192.0.2.1/")  # TEST-NET-1: never routable
                    self.end_headers()
                elif self.path == "/jump":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{outer.port}/ok")
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        return False


class Mode(unittest.TestCase):
    def test_it_is_off_when_the_variable_is_absent(self):
        with env(None):
            self.assertFalse(airgap.enabled())
            airgap.guard(OUTBOUND)  # nothing is refused

    def test_1_true_yes_and_on_switch_it_on_in_any_case(self):
        for value in ("1", "true", "TRUE", "Yes", "on", " 1 "):
            with env(value):
                self.assertTrue(airgap.enabled(), value)

    def test_any_other_value_leaves_it_off(self):
        for value in ("", "0", "false", "no", "off", "2", "enabled", "air-gapped"):
            with env(value):
                self.assertFalse(airgap.enabled(), value)


class Guard(unittest.TestCase):
    def test_an_outbound_request_is_refused_naming_the_mode_and_the_url(self):
        with env("1"):
            with self.assertRaises(airgap.AirGapBlocked) as ctx:
                airgap.guard(OUTBOUND)
        message = str(ctx.exception)
        self.assertIn("air-gapped", message)
        self.assertIn("COREGLASS_AIR_GAPPED", message)
        self.assertIn(OUTBOUND, message)

    def test_a_loopback_request_stays_allowed_in_air_gapped_mode(self):
        with env("1"):
            for url in ("http://127.0.0.1:8777/api/state", "http://localhost:8777/api/state",
                        "http://[::1]:8777/api/state"):
                airgap.guard(url)

    def test_a_public_name_is_outbound_even_before_dns_answers(self):
        self.assertFalse(airgap.is_loopback(OUTBOUND))
        self.assertFalse(airgap.is_loopback("https://gpu-box.local:8080/v1"))

    def test_a_url_without_a_host_is_outbound(self):
        with env("1"):
            with self.assertRaises(airgap.AirGapBlocked):
                airgap.guard("weights.example/m.safetensors")

    def test_qualified_and_mapped_loopback_names_stay_allowed(self):
        self.assertTrue(airgap.is_loopback("http://LOCALHOST./x"))
        self.assertTrue(airgap.is_loopback("http://[::ffff:127.0.0.1]/x"))
        # a *.localhost name is not: whether it resolves locally is the resolver's choice
        self.assertFalse(airgap.is_loopback("http://app.localhost/x"))

    def test_a_spelling_that_is_not_an_ip_literal_fails_closed(self):
        self.assertFalse(airgap.is_loopback("http://127.000.0.1/"))


class Redirects(unittest.TestCase):
    """A redirect is a request for its target: in air-gapped mode it obeys the guard too."""

    def test_an_outbound_redirect_is_refused_before_it_connects(self):
        with _RedirectServer() as server, env("1"):
            with self.assertRaises(airgap.AirGapBlocked):
                airgap.open(f"http://127.0.0.1:{server.port}/out")

    def test_a_loopback_redirect_still_follows_in_air_gapped_mode(self):
        with _RedirectServer() as server, env("1"):
            with airgap.open(f"http://127.0.0.1:{server.port}/jump") as response:
                self.assertEqual(response.status, 200)

    def test_mode_off_keeps_the_plain_urlopen_path(self):
        with _RedirectServer() as server, env(None):
            with patch("urllib.request.urlopen", wraps=urllib.request.urlopen) as urlopen:
                with airgap.open(f"http://127.0.0.1:{server.port}/jump") as response:
                    self.assertEqual(response.status, 200)
            self.assertTrue(urlopen.called)

    def test_a_proxy_variable_cannot_carry_an_allowed_request_out(self):
        with _RedirectServer() as app_server, _RedirectServer() as proxy, env("1"):
            with patch.dict("os.environ", {"http_proxy": f"http://127.0.0.1:{proxy.port}",
                                           "https_proxy": f"http://127.0.0.1:{proxy.port}",
                                           "no_proxy": ""}):
                with airgap.open(f"http://127.0.0.1:{app_server.port}/ok") as response:
                    self.assertEqual(response.status, 200)  # direct to the app, not through the proxy
            self.assertEqual(proxy.requests, 0, "the proxy must not have seen the request")


class Surfaces(unittest.TestCase):
    """Every fetch Coreglass performs consults the guard before it touches the network."""

    def test_the_hf_forensics_audit_refuses_without_any_network_io(self):
        with env("1"), no_network():
            with self.assertRaises(airgap.AirGapBlocked):
                hf.audit("org/model")

    def test_the_range_health_probe_refuses_without_any_network_io(self):
        with env("1"), no_network():
            with self.assertRaises(airgap.AirGapBlocked):
                range_health.http_fetch_range("https://weights.example/m.safetensors", 0, 7)

    def test_the_range_health_audit_refuses_without_any_network_io(self):
        with env("1"), no_network():
            with self.assertRaises(airgap.AirGapBlocked):
                range_health.run("https://weights.example/m.safetensors")

    def test_a_refusal_at_a_row_fetch_refuses_the_whole_range_health_probe(self):
        header = {"blk.0.h.0.weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}
        body = json.dumps(header, separators=(",", ":")).encode()
        blob = struct.pack("<Q", len(body)) + body + struct.pack("<6f", 1, 2, 3, 4, 5, 6)
        calls = {"n": 0}

        def fetch(url, start, end):
            calls["n"] += 1
            if calls["n"] <= 2:  # the container head and the header JSON succeed
                return blob[start:end + 1]
            raise airgap.AirGapBlocked("outbound HTTP request refused in air-gapped mode")

        with env("1"):
            with self.assertRaises(airgap.AirGapBlocked):  # not folded into a row_fetch_failed finding
                range_health.probe("https://weights.example/m.safetensors", fetch=fetch)
        self.assertGreater(calls["n"], 2, "the refusal must happen after the header, at a row fetch")

    def test_the_mtp_audit_remote_reader_refuses_without_any_network_io(self):
        with env("1"), no_network():
            with self.assertRaises(airgap.AirGapBlocked):
                mtp_audit._Remote(budget=10).get("https://weights.example/model.gguf", 0, 7)

    def test_the_mtp_audit_of_a_url_only_model_refuses_without_any_network_io(self):
        with env("1"), no_network():
            with self.assertRaises(airgap.AirGapBlocked):
                mtp_audit.inspect(url="https://weights.example/model.gguf")

    def test_the_export_live_view_refuses_without_any_network_io(self):
        with env("1"), no_network():
            with self.assertRaises(airgap.AirGapBlocked):
                export.live_state("https://gpu-box.example:8777")

    def test_an_injected_client_is_the_caller_s_own_and_the_guard_does_not_stand_in_it(self):
        with env("1"), no_network():
            with self.assertRaises(hf.ForensicsError):  # the client's refusal, not the guard's
                hf.audit("org/model", client=refusing_client)

    def test_loopback_survives_the_guard_and_fails_as_an_ordinary_dead_connection(self):
        with env("1"):
            with self.assertRaises(SystemExit) as ctx:  # a dead app, not a refusal
                export.live_state("http://127.0.0.1:1")
        self.assertNotIn("air-gapped", str(ctx.exception))


class Cli(unittest.TestCase):
    def test_xray_audit_hf_refuses_with_a_clean_message_not_a_traceback(self):
        with env("1"):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                cli.main(["xray", "--audit-hf", "org/model"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("air-gapped", stderr.getvalue())

    def test_xray_audit_range_refuses_with_a_clean_message_not_a_traceback(self):
        with env("1"):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                cli.main(["xray", "--audit-range", "https://weights.example/m.safetensors"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("air-gapped", stderr.getvalue())

    def test_mtp_audit_of_a_url_refuses_with_a_clean_message_not_a_traceback(self):
        with env("1"):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                cli.main(["mtp-audit", "--url", "https://weights.example/model.gguf"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("air-gapped", stderr.getvalue())

    def test_export_live_from_a_remote_app_refuses_with_a_clean_message(self):
        with env("1"):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["export", "--view", "live", "--app", "https://gpu-box.example:8777", "-o", "x.svg"])
        self.assertIn("air-gapped", str(ctx.exception))  # the image is never written


if __name__ == "__main__":
    unittest.main()
