"""The app's X-Ray view against the CLI for two kinds of receipt: decode A/B logs, and shader-db dumps that
name each shader. The app has to show the rows, the flags and the gate verdicts that the CLI prints."""
import contextlib
import io
import json
import tempfile
import unittest
import urllib.parse
from contextlib import contextmanager
from pathlib import Path

from coreglass.__main__ import main
from test_app import fixture_app, get, post, serve
from test_token_ab import run_log

QUIET = (("f", 17.8), ("o", 18.1), ("o", 18.08), ("f", 17.82))
SLOWED = (("o", 18.063), ("f", 17.842), ("f", 17.881), ("o", 18.593), ("o", 18.060), ("f", 18.35),
          ("f", 21.379, {"load": 8.42, "die": 110.9}), ("o", 18.015))
AGX = "CS shader: {} instrs, {} alu, 4292 code size, {} gprs, 78 uniforms, 0 scratch, 1024 threads, 9 loops, 0:0 spills:fills"


def shaders(base):
    """Three shaders with their names in front, in the two ways scripts write them."""
    return "\n".join(["-- lse_base: " + AGX.format(*base), "-- lse_comb: " + AGX.format(174, 72, 17),
                      "shaderdb nt k4s8 " + AGX.format(594, 410, 155)]) + "\n"


def cli(*argv):
    """(exit code, stdout, stderr) of one `coreglass` call."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(argv)) or 0
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def shown(report):
    """What a reader sees of a report. `src` is left out: the app reads its own copy of the file."""
    return ([{k: v for k, v in row.items() if k != "src"} for key in ("attribution", "headroom", "compile")
             for row in report[key]], report["flags"], report["tools"])


class Parity(unittest.TestCase):
    @contextmanager
    def app(self, **files):
        """The app with `files` ingested over its API. Yields (port, {name: path of the original})."""
        with tempfile.TemporaryDirectory() as tmp, fixture_app(tmp) as (a, data, _):
            src = Path(tmp) / "src"
            src.mkdir()
            server = serve(a)
            try:
                port, paths = server.server_address[1], {}
                for name, text in files.items():
                    paths[name] = src / name.replace("_", ".")
                    paths[name].write_text(text)
                    code, body = post(port, "/api/xray/ingest?path=" + urllib.parse.quote(str(paths[name])))
                    self.assertEqual(code, 200, body)
                self.data = data
                yield port, paths
            finally:
                server.shutdown(); server.server_close()

    def report(self, port, path):
        """The app's report of an ingested file, after checking it against the CLI's."""
        code, body = get(port, "/api/xray/report?name=" + path.name)
        self.assertEqual(code, 200, body)
        app_report = json.loads(body)
        code, out, _ = cli("xray", str(path), "--json")
        self.assertEqual(code, 0)
        self.assertEqual(shown(app_report), shown(json.loads(out)))
        return app_report

    def exported(self, port, query):
        code, body = get(port, "/api/export?" + query)
        self.assertEqual(code, 200, body)
        return (self.data / "out" / json.loads(body)["svg"].split("/")[-1]).read_text()


class DecodeAB(Parity):
    def test_a_decode_ab_log_shows_in_the_app_as_the_cli_prints_it(self):
        with self.app(quiet_log=run_log(*QUIET), slowed_log=run_log(*SLOWED)) as (port, paths):
            quiet = self.report(port, paths["quiet_log"])
            self.assertTrue(quiet["tools"][0].endswith(":decode-ab"))
            self.assertEqual({(r["label"], r["value"]) for r in quiet["attribution"]},
                             {("decode chat, arm f", 17.81), ("decode chat, arm o", 18.09)})
            self.assertEqual([r["label"] for r in quiet["compile"]], ["decode chat, arm o / arm f"])
            self.assertEqual(quiet["flags"], [])

            slowed = self.report(port, paths["slowed_log"])
            self.assertEqual(sum("slowed:" in f for f in slowed["flags"]), 3)
            self.assertTrue(any("no winner between arm o and arm f for chat" in f for f in slowed["flags"]))
            self.assertIn("decode chat, arm f", self.exported(port, "view=xray&name=slowed.log"))

    def test_two_decode_ab_logs_diff_and_gate_in_the_app_as_in_the_cli(self):
        with self.app(quiet_log=run_log(*QUIET), slowed_log=run_log(*SLOWED)) as (port, paths):
            code, body = get(port, "/api/xray/diff?before=quiet.log&after=slowed.log&gate=1")
            self.assertEqual(code, 200, body)
            d = json.loads(body)
            self.assertEqual(d["counts"]["matched"], 2)
            self.assertEqual({r["label"]: r["direction"] for r in d["deltas"]},
                             {"decode chat, arm f": "regression", "decode chat, arm o": "improvement"})
            self.assertTrue(d["gate"]["tripped"])
            self.assertEqual(d["gate"]["worst"]["row"]["label"], "decode chat, arm f")
            code, _, err = cli("xray", "--diff", str(paths["quiet_log"]), str(paths["slowed_log"]), "--ci-gate", "1")
            self.assertEqual(code, 3)
            self.assertIn(f"'decode chat, arm f' regressed {d['gate']['worst']['pct']:.1f}%", err)
            self.assertIn("gate TRIPPED", self.exported(port, "view=diff&before=quiet.log&after=slowed.log&gate=1"))

    def test_a_log_whose_process_printed_no_row_is_no_receipt_in_either(self):
        died = ("== decode 1 arm f load 1.5 1.20 0.90; cool: waited 0 s; before: soc_die 78.0 C, max sensor 78.0 C\n"
                "decode exit 139\n== done load 1.0 1.0 1.0\n")
        with self.app() as (port, _), tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "died.log"
            path.write_text(died)
            code, body = post(port, "/api/xray/ingest?path=" + urllib.parse.quote(str(path)))
            self.assertEqual(code, 400)
            self.assertIn("not a parseable xray receipt", json.loads(body)["error"])
            code, out, _ = cli("xray", str(path), "--json")
            self.assertEqual((code, json.loads(out)["attribution"]), (0, []))


class NamedShaders(Parity):
    def test_named_shaders_show_under_their_names_as_in_the_cli(self):
        with self.app(dump_log=shaders((630, 410, 49))) as (port, paths):
            report = self.report(port, paths["dump_log"])
            self.assertEqual({r["label"].split(" shader")[0]: r["value"] for r in report["attribution"]},
                             {"lse_base": 49, "lse_comb": 17, "nt k4s8": 155})
            self.assertIn("lse_base", self.exported(port, "view=xray&name=dump.log"))

    def test_a_named_shader_that_got_worse_trips_the_counter_gate_by_its_name(self):
        """What the names are for. The ci-gate cannot see it: with another instruction count the shader is a
        removed row and a new one."""
        why = "'lse_base' registers 49 -> 71 registers, worse by 44.9% (threshold 5)"
        with self.app(b_log=shaders((630, 410, 49)), a_log=shaders((600, 410, 71))) as (port, paths):
            code, body = get(port, "/api/xray/diff?before=b.log&after=a.log&gate=5&counter_gate=5")
            self.assertEqual(code, 200, body)
            d = json.loads(body)
            self.assertEqual((d["counts"]["new"], d["counts"]["removed"], d["gate"]["tripped"]), (1, 1, False))
            self.assertEqual(d["counter_gate"], {"threshold": 5.0, "tripped": True, "why": why})
            counters = d["kernel_counters"]
            self.assertEqual((counters["compared"], counters["unchanged"], counters["worse"]), (3, 2, 1))
            self.assertEqual({r["kernel"] for r in counters["rows"]}, {"lse_base"})
            b, a = str(paths["b_log"]), str(paths["a_log"])
            self.assertEqual(cli("xray", "--diff", b, a, "--counter-gate", "5")[::2], (3, f"counter-gate: {why}\n"))
            self.assertEqual(cli("xray", "--diff", b, a, "--ci-gate", "5")[::2], (0, ""))
            svg = self.exported(port, "view=diff&before=b.log&after=a.log&counter_gate=5")
            self.assertIn("counter-gate TRIPPED:", svg)
            self.assertIn("lse_base", svg)
