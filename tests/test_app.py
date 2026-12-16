import json
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from coreglass import app as appmod


from contextlib import contextmanager


@contextmanager
def fixture_app(tmp):
    data = Path(tmp) / "data"
    prefs = Path(tmp) / "prefs" / "app.json"
    with mock.patch.object(appmod, "DATA", data), mock.patch.object(appmod, "PREFS", prefs):
        yield appmod.App(), data, prefs


class State(unittest.TestCase):
    def test_a_fresh_app_is_idle_on_synthwave_with_no_session(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            st = a.state()
            self.assertEqual((st["mode"], st["theme"], st["samples"], st["error"]), ("idle", "synthwave", 0, None))
            self.assertEqual(st["palette"], "synthwave")
            self.assertTrue((data / "captures").is_dir())

    def test_set_theme_rejects_unknown_names_and_persists_the_pick(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, _, prefs):
            a.set_theme("omarchy")
            self.assertEqual(a.theme_name, "omarchy")
            self.assertEqual(json.loads(prefs.read_text())["theme"], "omarchy")
            a.set_theme("neon-1999")
            self.assertEqual(a.theme_name, "synthwave")

    def test_state_returns_the_last_twelve_log_lines(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, _, _):
            for i in range(15):
                a.say(f"step {i}")
            self.assertEqual(len(a.state()["log"]), 12)
            self.assertIn("step 14", a.state()["log"][-1])


class Captures(unittest.TestCase):
    def test_only_captures_that_open_with_a_meta_line_are_listed(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            caps = data / "captures"
            good = caps / "m2-20261101T000000Z.jsonl"
            good.write_text(json.dumps({"meta": {"host": "m2", "model": "qwen3"}}) + "\n")
            (caps / "dead-20261102T000000Z.jsonl").write_text("")  # stopped before the sampler spoke
            (caps / "m2-20261101T000000Z.run.json").write_text(json.dumps({"seconds": 12.34,
                "steps": [{"label": "idle"}, {"label": "bench"}]}))
            rows = a.captures()
            self.assertEqual([r["name"] for r in rows], [good.name])
            row = rows[0]
            self.assertEqual((row["host"], row["model"], row["kind"]), ("m2", "qwen3", "run"))
            self.assertEqual(row["steps"], ["idle", "bench"])
            self.assertFalse(row["built"])


def serve(a):
    server = ThreadingHTTPServer(("127.0.0.1", 0), appmod.handler(a))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def get(port, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(port, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=b"", method="POST",
                                 headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class Sessions(unittest.TestCase):
    def test_a_session_still_connecting_when_replaced_is_stopped_not_leaked(self):
        """Switching target while the first sampler connects must stop the first stream, not keep it recording."""
        made = []

        class Slow:
            def __init__(self, *args, **kw):
                self.gate, self.stopped = threading.Event(), False
                made.append(self)

            def start(self):
                self.gate.wait(5)
                return self

            def stop(self):
                self.stopped = True

        def until(cond):
            for _ in range(200):
                if cond():
                    return
                threading.Event().wait(0.01)

        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, _, _), \
                mock.patch.object(appmod, "Session", Slow), \
                mock.patch.object(appmod.remote, "resolve", lambda n: {"name": n, "ssh": n}):
            a.start_live("first")
            a.start_live("second")
            until(lambda: len(made) == 2)
            made[1].gate.set()
            until(lambda: a.session is made[1])
            made[0].gate.set()
            until(lambda: made[0].stopped)
            self.assertTrue(made[0].stopped)
            self.assertIs(a.session, made[1])


def write_xray(path, rows):
    """A previously written xray-report/v2 dict -> verbatim through load_report."""
    path.write_text(json.dumps({
        "schema": "coreglass/xray-report/v2", "tools": ["t"], "sources": [],
        "flags": [], "skipped": [], "timeline": [], "compile": [], "meta": {},
        "headroom": [], "attribution": rows}))


def row(label, value, unit="ms"):
    return {"component": "gpu", "label": label, "value": value, "unit": unit,
            "tool": "t", "src": "s"}


class Xray(unittest.TestCase):
    def test_xray_endpoints_list_ingest_report_diff_and_gate(self):
        before = {"kernel_a": row("kernel_a", 10.0), "kernel_b": row("kernel_b", 5.0)}
        after = {"kernel_a": row("kernel_a", 20.0), "kernel_b": row("kernel_b", 2.5),
                 "kernel_new": row("kernel_new", 1.0)}
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            src = Path(tmp) / "src"
            src.mkdir()
            write_xray(src / "before.json", list(before.values()))
            write_xray(src / "after.json", list(after.values()))
            server = serve(a)
            try:
                port = server.server_address[1]
                code, body = post(port, f"/api/xray/ingest?path={urllib.parse.quote(str(src / 'before.json'))}")
                self.assertEqual(code, 200)
                self.assertEqual([f["name"] for f in json.loads(body)["files"]], ["before.json"])
                post(port, f"/api/xray/ingest?path={urllib.parse.quote(str(src / 'after.json'))}")
                code, body = get(port, "/api/xray")
                self.assertEqual(code, 200)
                names = {f["name"] for f in json.loads(body)["files"]}
                self.assertEqual(names, {"before.json", "after.json"})
                code, body = get(port, "/api/xray/report?name=before.json")
                self.assertEqual(code, 200)
                self.assertEqual([(r["label"], r["value"]) for r in json.loads(body)["attribution"]],
                                 [("kernel_a", 10.0), ("kernel_b", 5.0)])
                code, body = get(port, "/api/xray/diff?before=before.json&after=after.json&gate=50")
                d = json.loads(body)
                self.assertEqual(code, 200)
                worst = {r["label"]: r for r in d["deltas"]}
                self.assertEqual(worst["kernel_a"]["direction"], "regression")
                self.assertEqual(worst["kernel_b"]["direction"], "improvement")
                self.assertEqual([r["label"] for r in d["new"]], ["kernel_new"])
                self.assertTrue(d["gate"]["tripped"])
                self.assertEqual(d["gate"]["worst"]["row"]["label"], "kernel_a")
            finally:
                server.shutdown(); server.server_close()

    def test_xray_rejects_traversal_bad_names_and_bad_gates(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            (data / "xray" / "one.json").write_text("{}")
            write_xray(data / "xray" / "b.json", [row("k", 1.0)])
            write_xray(data / "xray" / "a.json", [row("k", 2.0)])
            server = serve(a)
            try:
                port = server.server_address[1]
                code, body = get(port, "/api/xray/report?name=..%2F..%2Fetc%2Fpasswd")
                self.assertEqual(code, 400)
                self.assertIn("no such", body.decode())
                code, body = get(port, "/api/xray/diff?before=one.json&after=nope.json")
                self.assertEqual(code, 400)
                code, body = get(port, "/api/xray/diff?before=one.json&after=a.json")
                self.assertEqual(code, 400)
                code, body = get(port, "/api/xray/diff?before=b.json&after=a.json&gate=nan")
                self.assertEqual(code, 400)
                code, body = get(port, "/api/xray/report")
                self.assertEqual(code, 400)
                code, body = get(port, "/api/xray/diff?before=b.json")
                self.assertEqual(code, 400)
                code, body = post(port, "/api/xray/ingest")
                self.assertEqual(code, 400)
            finally:
                server.shutdown(); server.server_close()

    def test_xray_diff_gate_body_is_strict_json(self):
        """A gate trip on a zero baseline is an infinite percent; the API body
        must never contain a bare `Infinity` token (JSON.parse rejects it)."""
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            write_xray(data / "xray" / "b.json", [row("k", 0.0)])
            write_xray(data / "xray" / "a.json", [row("k", 5.0)])
            server = serve(a)
            try:
                port = server.server_address[1]
                code, body = get(port, "/api/xray/diff?before=b.json&after=a.json&gate=50")
                self.assertEqual(code, 200)
                self.assertNotIn(b"Infinity", body)
                d = json.loads(body)
                self.assertTrue(d["gate"]["tripped"])
                self.assertIsNone(d["gate"]["worst"]["pct"])
            finally:
                server.shutdown(); server.server_close()

    def test_xray_ingest_requires_same_origin_and_a_real_receipt(self):
        """The POST surface is loopback-only (Host/Origin) and ingest only
        accepts files that parse to attribution rows - not arbitrary copies."""
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            (data / "xray").mkdir(parents=True, exist_ok=True)
            secret = data / "secret.txt"
            secret.write_text("not a receipt")
            server = serve(a)
            try:
                port = server.server_address[1]
                code, _ = post(port, "/api/xray/ingest?path=x",
                               headers={"Origin": "http://evil.example"})
                self.assertEqual(code, 403)
                code, _ = post(port, "/api/theme?name=omarchy",
                               headers={"Host": "evil.example"})
                self.assertEqual(code, 403)
                code, body = post(port, "/api/theme?name=omarchy",
                                  headers={"Origin": "http://127.0.0.1:%d" % port})
                self.assertEqual(code, 200)
                code, body = post(port, f"/api/xray/ingest?path={secret}")
                self.assertEqual(code, 400)
                self.assertFalse((data / "xray" / "secret.txt").exists())
            finally:
                server.shutdown(); server.server_close()


class Export(unittest.TestCase):
    def test_export_views_to_svg_and_serve_them_back(self):
        from test_ledger_and_build import write_capture
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            write_capture(data / "captures")
            write_xray(data / "xray" / "b.json", [row("k", 1.0)])
            write_xray(data / "xray" / "a.json", [row("k", 2.0)])
            server = serve(a)
            try:
                port = server.server_address[1]
                for view, extra in (("live", ""), ("run", "&name=run.jsonl"),
                                    ("compare", "&names=run.jsonl"),
                                    ("xray", "&name=b.json"),
                                    ("diff", "&before=b.json&after=a.json")):
                    code, body = get(port, f"/api/export?view={view}{extra}")
                    self.assertEqual((view, code), (view, 200), body[:200])
                    url = json.loads(body)["svg"]
                    self.assertTrue(url.startswith(f"/out/{view}-"), url)
                    self.assertTrue((data / "out" / url.split("/")[-1]).is_file())
                    self.assertEqual(get(port, url)[0], 200)
                code, _ = get(port, "/api/export?view=xray&name=nope.json")
                self.assertEqual(code, 400)
                code, _ = get(port, "/api/export?view=nope")
                self.assertEqual(code, 400)
                code, _ = get(port, "/api/export")
                self.assertEqual(code, 400)
                for fmt in ("svg/../../x.txt", "html", "svg%2f..%2fescape.txt"):
                    code, _ = get(port, f"/api/export?view=live&fmt={fmt}")
                    self.assertEqual((fmt, code), (fmt, 400))
                self.assertFalse((Path(tmp) / "escape.txt").exists())
                code, _ = get(port, "/api/export?view=live",
                              headers={"Origin": "http://evil.example"})
                self.assertEqual(code, 403)
            finally:
                server.shutdown(); server.server_close()

    def test_cli_export_xray(self):
        from coreglass.__main__ import main
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "r.json"
            write_xray(f, [row("k", 1.0)])
            out = Path(tmp) / "shot.svg"
            main(["export", "--view", "xray", "--name", str(f), "-o", str(out)])
            self.assertIn("<svg", out.read_text())
            self.assertRaises(SystemExit, main,
                              ["export", "--view", "xray", "-o", str(out)])

    def test_diff_export_escapes_labels_once(self):
        from coreglass import export
        from coreglass.theme import SYNTHWAVE
        with tempfile.TemporaryDirectory() as tmp:
            b, a = Path(tmp) / "b.json", Path(tmp) / "a.json"
            write_xray(b, [row('k<float>&"x"', 1.0)])
            write_xray(a, [row('k<float>&"x"', 2.0)])
            out = Path(tmp) / "d.svg"
            export.export({"view": "diff", "before": str(b), "after": str(a)},
                          out, theme_name=SYNTHWAVE)
            svg = out.read_text()
            self.assertIn("&lt;float&gt;", svg)
            self.assertNotIn("&amp;lt;", svg)
            self.assertIn("&quot;x&quot;", svg)


class Handler(unittest.TestCase):
    def test_state_and_pages_and_the_theme_post(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, _, _):
            server = serve(a)
            try:
                port = server.server_address[1]
                code, body = get(port, "/api/state")
                self.assertEqual((code, json.loads(body)["mode"]), (200, "idle"))
                code, body = get(port, "/")
                self.assertEqual((code, body[:15]), (200, b"<!doctype html>"))
                code, body = post(port, "/api/theme?name=omarchy")
                self.assertEqual(code, 200)
                self.assertEqual(a.theme_name, "omarchy")
            finally:
                server.shutdown(); server.server_close()

    def test_out_traversal_and_unknown_paths_get_404(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            (data / "out").mkdir(exist_ok=True)
            server = serve(a)
            try:
                port = server.server_address[1]
                self.assertEqual(get(port, "/nope")[0], 404)
                self.assertEqual(post(port, "/api/nope")[0], 404)
                self.assertEqual(get(port, "/out/../captures/x.jsonl")[0], 404)
                self.assertEqual(get(port, "/out/missing.html")[0], 404)
            finally:
                server.shutdown(); server.server_close()


if __name__ == "__main__":
    unittest.main()
