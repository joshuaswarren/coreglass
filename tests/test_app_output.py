"""What a shell does for the CLI, in the app: a result as a file, the way a command ended, and an answer for every failure.

The checks of the server run real commands and real requests. The checks of the page run its script in Node, with as much of
a browser as the parts under test read.
"""

import contextlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import test_app as ta
import test_app_stop as stopped
from coreglass import app as appmod
from coreglass import app_tools, apppage, theme, xray
from coreglass.__main__ import build_parser, main
from test_ledger_and_build import write_capture

needs_node = unittest.skipUnless(shutil.which("node") or os.environ.get("CI"), "node runs the script of the page")
TCO = {"--tok-s": "30", "--device": "apple_m4_max", "--json": True}


def printed(*argv):
    """(exit code, stdout, stderr) of one `coreglass` call. stdout is no terminal, as with `> FILE`."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(argv)) or 0
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def done(tools, command, values, stdin=""):
    """The status of a command of the app, after it ended."""
    job = tools.start(command, values, stdin)["id"]
    end = time.monotonic() + 120
    while tools.status(job)["running"]:
        if time.monotonic() > end:
            tools.stop(job)
            raise AssertionError(f"{command} did not end")
        time.sleep(0.05)
    return tools.status(job)


def replay(tools):
    """The job of a command that prints a line and then runs until it is stopped, on every machine: a replay that waits
    for its second sample."""
    (tools.folder / "in.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (tools.folder / "in.jsonl").write_text("".join(json.dumps(row) + "\n" for row in stopped.CAPTURE))
    job = tools.start("live", {"host": "x", "--replay": "in.jsonl", "--headless": True})["id"]
    if not stopped.wait(lambda: "live:" in tools.status(job).get("text", "")):
        raise AssertionError(tools.status(job))
    return job


def call(port, path, method="GET", key=None, body=None):
    """(status, JSON) of a request, or ("no answer", the reason). The second is what the page cannot show."""
    data = body if body is not None else b"" if method == "POST" else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=data,
                                 headers={"X-Coreglass-Key": key} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    except (OSError, ValueError) as e:
        return "no answer", f"{type(e).__name__}: {e}"


@contextlib.contextmanager
def served():
    with tempfile.TemporaryDirectory() as tmp, ta.fixture_app(tmp) as (a, data, _):
        server = ta.serve(a)
        try:
            with contextlib.redirect_stderr(io.StringIO()) as said:  # the tracebacks of the failures that the tests cause
                yield a, data, server.server_address[1], said
        finally:
            a.tools.stop_all()
            server.shutdown()
            server.server_close()


class SavedOutput(unittest.TestCase):
    """`coreglass ... > FILE` in the app."""

    def test_commands_print_a_receipt_that_no_option_of_theirs_writes(self):
        # the reason for Save output: without it the app cannot make the file that `tco-diff` and `xray` read
        commands = dict(app_tools.leaves(build_parser()))
        writes = ("--emit", "--out", "--bundle")
        only_print = [n for n, sub in commands.items() if "--json" in app_tools.options(sub)
                      and not any(o.startswith(writes) for o in app_tools.options(sub))]
        self.assertIn("tco", only_print)
        self.assertGreaterEqual(len(only_print), 30)

    def test_the_file_has_what_the_cli_prints_and_the_next_command_reads_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = app_tools.Tools(Path(tmp) / "tools", build_parser())
            job = done(tools, "tco", TCO)
            self.assertEqual(job["code"], 0, job["errors"])
            saved = tools.save(job["id"])
            self.assertEqual(saved["file"], str(Path(tmp) / "tools" / "tco-1.json"))
            self.assertEqual((saved["replaced"], saved["running"]), (False, False))
            code, out, _ = printed("tco", "--tok-s", "30", "--device", "apple_m4_max", "--json")
            self.assertEqual((code, Path(saved["file"]).read_text()), (0, out))
            self.assertEqual(saved["bytes"], len(out.encode()))
            # the workflow of the CLI: tco --json > base.json; tco-diff base.json candidate.json
            diff = done(tools, "tco-diff", {"baseline": saved["file"], "candidate": "tco-1.json", "--json": True})
            self.assertEqual(diff["code"], 0, diff["errors"])
            self.assertEqual(diff["json"]["schema"], "coreglass/tco-diff/v1")

    def test_a_name_is_free_or_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = app_tools.Tools(Path(tmp) / "tools", build_parser())
            job = done(tools, "tco", TCO)["id"]
            names = [Path(tools.save(job)["file"]).name for _ in range(3)]
            self.assertEqual(names, ["tco-1.json", "tco-1-2.json", "tco-1-3.json"])  # no file of an earlier run is lost
            first = tools.save(job, "base.json")
            plain = Path(first["file"])
            plain.write_text("keep this file")
            padded = tools.save(job, "  base.json ")
            self.assertFalse(padded["replaced"])
            self.assertEqual(padded["file"], str(Path(tmp) / "tools" / "  base.json "))
            self.assertEqual(plain.read_text(), "keep this file")
            self.assertTrue(tools.save(job, "  base.json ")["replaced"])  # the exact name replaces, as with >
            elsewhere = tools.save(job, str(Path(tmp) / "abs.json"))
            self.assertEqual(Path(elsewhere["file"]).read_bytes(), Path(padded["file"]).read_bytes())

    def test_what_cannot_be_saved_gives_its_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = app_tools.Tools(Path(tmp) / "tools", build_parser())
            job = done(tools, "tco", TCO)["id"]
            for args, reason in (((job, "", "err"), "the command printed no errors"),
                                 ((job, "", "both"), "no such output: both"),
                                 (("7",), "no such job: 7"),
                                 ((job, "logs"), "is a folder"),
                                 ((job, "logs/1.out"), "holds the outputs of the commands of the app"),
                                 ((job, "no/such/folder/x.json"), "cannot write")):
                with self.assertRaises(ValueError) as failed:
                    tools.save(*args)
                self.assertIn(reason, str(failed.exception), args)
            self.assertEqual((Path(tmp) / "tools" / "logs" / "1.out").read_text()[:1], "{")  # the log is as it was
            bad = done(tools, "tco", {"--tok-s": "30"})  # argparse refuses it: errors, and no output
            self.assertEqual(bad["code"], 2)
            with self.assertRaises(ValueError) as failed:
                tools.save(bad["id"])
            self.assertIn("the command printed nothing", str(failed.exception))
            errors = tools.save(bad["id"], stream="err")
            self.assertEqual(Path(errors["file"]).name, "tco-2.log")
            self.assertIn("--device", Path(errors["file"]).read_text())

    def test_a_file_of_a_command_that_still_runs_is_called_a_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = app_tools.Tools(Path(tmp) / "tools", build_parser())
            try:
                job = replay(tools)
                self.assertTrue(tools.status(job)["running"])
                part = tools.save(job, "part.txt")
            finally:
                tools.stop_all()
            self.assertTrue(part["running"])
            self.assertTrue(Path(part["file"]).read_text().startswith("live:"))
            self.assertFalse(tools.save(job, "whole.txt")["running"])

    def test_the_ending_of_a_free_name_says_what_the_file_is(self):
        with tempfile.TemporaryDirectory() as tmp:
            for text, kind in (('{"a": 1}\n', "json"), ("\n [1, 2]", "json"), ("{not json", "txt"), ("# Title\n", "md"),
                               ("| a | b |\n", "md"), ("plain words\n", "txt"), ('{"a": 1}\n{"a": 2}\n', "txt")):
                log = Path(tmp) / "x.out"
                log.write_text(text)
                self.assertEqual(app_tools._kind(log), kind, text)

    def test_the_route_needs_the_key_of_the_app(self):
        with served() as (a, data, port, _):
            job = done(a.tools, "tco", TCO)["id"]
            self.assertEqual(call(port, f"/api/tools/save?id={job}", "POST")[0], 403)
            self.assertEqual(call(port, f"/api/tools/save?id={job}", "POST", key="wrong")[0], 403)
            code, saved = call(port, f"/api/tools/save?id={job}&name=base.json", "POST", key=a.key)
            self.assertEqual((code, saved["file"]), (200, str(data / "tools" / "base.json")))
            self.assertIn(saved["file"], call(port, "/api/tools")[1]["files"])  # the next form offers it
            self.assertEqual(call(port, "/api/tools/save", "POST", key=a.key), (400, {"error": "missing value: 'id'"}))
            self.assertEqual(call(port, f"/api/tools/save?id={job}&stream=err", "POST", key=a.key),
                             (400, {"error": "the command printed no errors"}))


class ReceiptText(unittest.TestCase):
    """The open receipt or diff as the file that `xray` writes."""

    @contextlib.contextmanager
    def receipts(self):
        with served() as (a, data, port, _):
            ta.write_xray(data / "xray" / "before.json", [ta.row("kernel_a", 10.0), ta.row("kernel_b", 5.0), ta.row("gone", 1.0)])
            ta.write_xray(data / "xray" / "after.json", [ta.row("kernel_a", 20.0), ta.row("kernel_b", 2.5), ta.row("new", 3.0)])
            (data / "xray" / "b.log").write_text(ta.SHADER.format(630, 49))
            (data / "xray" / "a.log").write_text(ta.SHADER.format(600, 71))
            yield data, port

    def text(self, data, port, query):
        code, made = call(port, "/api/export?" + query)
        self.assertEqual(code, 200, made)
        kind = re.search(r"fmt=(\w+)", query)[1]
        self.assertEqual(sorted(made), sorted([kind, "file"]))
        self.assertEqual(made[kind], "/out/" + Path(made["file"]).name)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{made[kind]}", timeout=30) as r:
            self.assertEqual(r.read(), Path(made["file"]).read_bytes())  # the page opens the same file
            if kind == "md":
                self.assertIn("charset=utf-8", r.headers["Content-Type"])
        return Path(made["file"]).read_text(encoding="utf-8")

    def test_a_receipt_is_the_json_and_the_markdown_of_xray(self):
        with self.receipts() as (data, port):
            log = str(data / "xray" / "b.log")
            self.assertEqual(self.text(data, port, "view=xray&name=b.log&fmt=json"), printed("xray", log, "--json")[1])
            self.assertEqual(self.text(data, port, "view=xray&name=b.log&fmt=md"), printed("xray", log)[1])
            self.assertIn("| ", self.text(data, port, "view=xray&name=b.log&fmt=md"))

    def test_a_diff_is_the_json_and_the_compare_table_of_xray(self):
        with self.receipts() as (data, port):
            for b, a in (("before.json", "after.json"), ("b.log", "a.log")):
                sides = [str(data / "xray" / b), str(data / "xray" / a)]
                query = f"view=diff&before={b}&after={a}"
                self.assertEqual(self.text(data, port, query + "&fmt=json"), printed("xray", "--diff", *sides)[1])
                self.assertEqual(self.text(data, port, query + "&fmt=md"), printed("xray", "--diff", *sides, "--compare")[1])
            one = json.loads(self.text(data, port, "view=diff&before=before.json&after=after.json&fmt=json&top=1"))
            self.assertEqual(len(one["deltas"]), 1)
            self.assertEqual(self.text(data, port, "view=diff&before=before.json&after=after.json&fmt=json&top=1"),
                             printed("xray", "--diff", str(data / "xray" / "before.json"), str(data / "xray" / "after.json"),
                                     "--top", "1")[1])

    def test_a_gate_is_in_the_file_as_the_cli_says_it(self):
        # the table of `xray --diff --compare`, and under it the sentence that the CLI writes to stderr with exit 3
        with self.receipts() as (data, port):
            sides = [str(data / "xray" / "before.json"), str(data / "xray" / "after.json")]
            query = "view=diff&before=before.json&after=after.json"
            table = printed("xray", "--diff", *sides, "--compare")[1]
            code, _, err = printed("xray", "--diff", *sides, "--compare", "--ci-gate", "50")
            self.assertEqual((code, err), (3, "ci-gate: 'kernel_a' regressed 100.0% of its ms baseline (threshold 50.0%)\n"))
            self.assertEqual(self.text(data, port, query + "&gate=50&fmt=md"), table + "\n" + err)
            self.assertTrue(json.loads(self.text(data, port, query + "&gate=50&fmt=json"))["gate"]["tripped"])
            self.assertEqual(self.text(data, port, query + "&gate=500&fmt=md"), table + "\nci-gate: clear at 500.0%\n")
            sides = [str(data / "xray" / "b.log"), str(data / "xray" / "a.log")]
            table = printed("xray", "--diff", *sides, "--compare")[1]
            code, _, err = printed("xray", "--diff", *sides, "--compare", "--counter-gate", "5")
            self.assertEqual((code, err), (3, f"counter-gate: {ta.GREW}\n"))
            self.assertEqual(self.text(data, port, "view=diff&before=b.log&after=a.log&counter_gate=5&fmt=md"), table + "\n" + err)

    def test_a_file_that_cannot_be_made_gives_its_reason(self):
        with self.receipts() as (data, port):
            write_capture(data / "captures")
            for query, reason in (("view=xray&name=b.log&fmt=csv", "unknown fmt 'csv'"),
                                  ("view=run&name=run.jsonl&fmt=json", "the run view has no json file"),
                                  ("view=xray&fmt=json", "missing query param: 'name'"),
                                  ("view=xray&name=none.log&fmt=md", "no such xray receipt: none.log"),
                                  ("view=diff&before=b.log&after=a.log&fmt=json&top=0", "whole number of 1 or more"),
                                  ("view=diff&before=b.log&after=a.log&fmt=md&top=ten", "whole number of 1 or more"),
                                  ("view=diff&before=b.log&after=a.log&fmt=md&gate=-1", "finite non-negative percent")):
                code, made = call(port, "/api/export?" + query)
                self.assertEqual(code, 400, query)
                self.assertIn(reason, made["error"], query)

    def test_the_image_of_a_diff_has_the_rows_that_top_asks_for(self):
        # `coreglass export --view diff --top N`; the app left the number out
        with self.receipts() as (data, port):
            shots = {}
            for top in ("", "&top=1"):
                code, made = call(port, "/api/export?view=diff&before=before.json&after=after.json" + top)
                self.assertEqual(code, 200, made)
                shots[top] = (data / "out" / Path(made["svg"]).name).read_text()
            self.assertIn("kernel_b", shots[""])
            self.assertIn("kernel_a", shots["&top=1"])
            self.assertNotIn("kernel_b", shots["&top=1"])


class Comparison(unittest.TestCase):
    """Runs side by side: each has a name of its own, and the numbers are files as with `coreglass compare`."""

    def test_two_runs_are_told_apart(self):
        def names(*stems, anonymize=False):
            return appmod.run_labels([Path(f"/c/{s}.jsonl") for s in stems], anonymize)
        self.assertEqual(names("m1-20261101T140501Z", "m1-20261101T150900Z"), ["14:05Z run", "15:09Z run"])
        self.assertEqual(names("m1-20261101T140501Z", "m1-20261101T140544Z"), ["14:05:01Z run", "14:05:44Z run"])
        self.assertEqual(names("m1-20261101T140501Z", "m1-20261102T140501Z"), ["11-01 14:05:01Z run", "11-02 14:05:01Z run"])
        self.assertEqual(names("m1-20261101T140501Z", "m2-max-20261101T140501Z"),
                         ["m1 11-01 14:05:01Z", "m2-max 11-01 14:05:01Z"])
        self.assertEqual(names("before", "after-the-patch"), ["before", "after-the-patch"])
        self.assertEqual(names("m1-20261101T140501Z", "copy"), ["14:05Z run", "copy"])
        # a frame for posting has no name of a target or of a file
        self.assertEqual(names("m1-20261101T140501Z", "m2-max-20261101T140501Z", anonymize=True), ["run 1", "run 2"])
        self.assertEqual(names("lab-secret", "m1-20261101T140501Z", anonymize=True), ["run 1", "14:05Z run"])
        for stems in (("a", "b", "c", "d"), ("m1-20261101T140501Z", "m1-20261101T140502Z", "x")):
            for anonymize in (False, True):
                self.assertEqual(len(set(names(*stems, anonymize=anonymize))), len(stems))

    def test_the_app_names_the_runs_of_one_minute_and_links_the_numbers(self):
        with served() as (a, data, port, _), mock.patch.object(appmod.build, "browser", lambda: None):
            write_capture(data / "captures")
            for stem in ("lab-20261101T140501Z", "lab-20261101T140544Z"):
                shutil.copy(data / "captures" / "run.jsonl", data / "captures" / f"{stem}.jsonl")
                shutil.copy(data / "captures" / "run.run.json", data / "captures" / f"{stem}.run.json")
            code, made = call(port, "/api/compare?names=lab-20261101T140501Z.jsonl,lab-20261101T140544Z.jsonl", "POST")
            self.assertEqual(code, 200, made)
            self.assertEqual(made["variants"], ["14:05:01Z run", "14:05:44Z run"])  # both were ":05Z run" before
            folder = Path(made["out"])
            for kind in ("json", "md"):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{made[kind]}", timeout=30) as r:
                    self.assertEqual(r.read(), (folder / f"compare.{kind}").read_bytes())
            self.assertEqual(json.loads((folder / "compare.json").read_text())["baseline"], "14:05:01Z run")
            self.assertIn("14:05:44Z run", (folder / "compare.md").read_text())

    def test_a_comparison_that_cannot_be_made_gives_its_reason(self):
        with served() as (a, data, port, _):
            write_capture(data / "captures")
            self.assertEqual(call(port, "/api/compare?names=run.jsonl,run.jsonl", "POST"),
                             (400, {"error": "a capture is in the comparison twice"}))
            self.assertEqual(call(port, "/api/compare?names=run.jsonl,none.jsonl", "POST"),
                             (400, {"error": "no such capture: none.jsonl"}))
            self.assertEqual(call(port, "/api/build?name=none.jsonl", "POST"), (400, {"error": "no such capture: none.jsonl"}))
            # a replay of it waited 30 s and then said that the sampler sent no meta line
            self.assertEqual(call(port, "/api/replay?name=none.jsonl", "POST"), (400, {"error": "no such capture: none.jsonl"}))
            self.assertEqual((a.mode, a.error), ("idle", None))


class EveryFailureHasAnAnswer(unittest.TestCase):
    """A request without an answer is a page that waits, or that says "the app does not answer" while it runs."""

    def test_damaged_files_get_a_reason_and_no_silence(self):
        with served() as (a, data, port, said):
            x, caps = data / "xray", data / "captures"
            (x / "junk.bin").write_bytes(bytes(range(256)) * 20)
            (x / "cut.json").write_text(json.dumps({"schema": xray.REPORT_SCHEMA}))
            (caps / "nometa.jsonl").write_text('{"meta": {}}\n{"t": 1}\n')
            (caps / "short.jsonl").write_text('{"meta": {"host": "h", "model": "m"}}\n')
            asked = [("GET", f"/api/xray/{what}") for name in ("junk.bin", "cut.json")
                     for what in (f"report?name={name}", f"diff?before={name}&after={name}")]
            asked += [("GET", f"/api/export?view=xray&name={name}{fmt}") for name in ("junk.bin", "cut.json")
                      for fmt in ("", "&fmt=json", "&fmt=md")]
            asked += [(method, path + name) for name in ("nometa.jsonl", "short.jsonl", "none.jsonl")
                      for method, path in (("GET", "/api/phases?name="), ("POST", "/api/build?name="),
                                           ("POST", "/api/compare?names="), ("GET", "/api/export?view=run&name="))]
            asked += [("GET", "/api/phases"), ("POST", "/api/replay"), ("POST", "/api/compare")]
            for method, path in asked:
                code, answer = call(port, path, method)
                self.assertNotEqual(code, "no answer", f"{method} {path}: {answer}")
                if code != 200:
                    self.assertTrue(answer.get("error"), f"{method} {path}")
            self.assertEqual(call(port, "/api/xray/report?name=junk.bin")[1]["skipped"][0]["error"], "unrecognized receipt format")
            self.assertIn("a saved xray report without its attribution rows", call(port, "/api/xray/report?name=cut.json")[1]["error"])

    def test_a_failure_of_the_app_is_named_as_one_and_its_place_is_in_the_output(self):
        with served() as (a, data, port, said):
            with mock.patch.object(a, "xray_receipts", side_effect=RuntimeError("the disk is gone")):
                self.assertEqual(call(port, "/api/xray"),
                                 (500, {"error": "the app failed: RuntimeError: the disk is gone", "crash": True}))
            self.assertIn("Traceback", said.getvalue())
            self.assertIn("RuntimeError: the disk is gone", said.getvalue())
            with mock.patch.object(a, "hawkeye_matrix", side_effect=SystemExit("no such chip")):  # ended the thread in silence
                self.assertEqual(call(port, "/api/hawkeye"), (400, {"error": "no such chip"}))
            # a KeyError from deeper code was "missing value: 'meta'": it sent the user to look for a value to fill in
            with mock.patch.object(a, "build", side_effect=KeyError("meta")):
                code, answer = call(port, "/api/build?name=run.jsonl", "POST")
            self.assertEqual((code, answer["error"]), (500, "the app failed: KeyError: 'meta'"))
            self.assertEqual(call(port, "/api/build", "POST"), (400, {"error": "missing value: 'name'"}))
            self.assertEqual(call(port, "/api/replay", "POST"), (400, {"error": "missing value: 'name'"}))
            self.assertEqual(call(port, "/api/state")[0], 200)  # and the app goes on

    def test_a_file_that_the_system_refuses_is_a_reason_and_no_failure_of_the_app(self):
        """The CLI ends such a command with the reason and exit 2. The app said "the app failed: OSError", as for an error
        in its own code. A path is too long when the text of a receipt is pasted into the box for its path."""
        long = "x" * 300  # no file system takes a name of this length
        with served() as (a, data, port, said):
            asked = [("GET", f"/api/xray/report?name={long}"), ("GET", f"/api/xray/diff?before={long}&after={long}"),
                     ("GET", f"/api/export?view=xray&name={long}"), ("GET", f"/api/export?view=run&name={long}"),
                     ("POST", f"/api/replay?name={long}"), ("POST", f"/api/build?name={long}"),
                     ("POST", f"/api/compare?names={long}"),
                     ("POST", f"/api/xray/ingest?path={long}"), ("POST", f"/api/xray/ingest?path={data / long}"),
                     ("POST", f"/api/hawkeye/check?chip=nvidia-sm120&strategy=mma-unit&path={long}")]
            for method, path in asked:
                with self.subTest(path=path.split("=")[0]):
                    code, answer = call(port, path, method)
                    self.assertEqual((code, "crash" in answer), (400, False), answer)
                    self.assertTrue(answer["error"])
            refused = OSError(36, "File name too long", "/data/xray/a name")
            with mock.patch.object(a, "xray_receipts", side_effect=refused):
                self.assertEqual(call(port, "/api/xray"), (400, {"error": "[Errno 36] File name too long: '/data/xray/a name'"}))
            self.assertNotIn("Traceback", said.getvalue())
            with mock.patch.object(a, "xray_receipts", side_effect=OSError("no file is named")):  # this one is ours
                self.assertEqual(call(port, "/api/xray"),
                                 (500, {"error": "the app failed: OSError: no file is named", "crash": True}))
            self.assertIn("Traceback", said.getvalue())

    def test_a_form_that_is_no_form_is_refused(self):
        with served() as (a, data, port, _):
            for form in ({"command": "hosts", "stdin": 5}, {"command": "tco", "values": ["x"]}, {"command": 7},
                         {"command": ["tco"]}):
                code, answer = call(port, "/api/tools/run", "POST", key=a.key, body=json.dumps(form).encode())
                self.assertEqual(code, 400, form)
                self.assertIn("expected a command", answer["error"])
            self.assertEqual(call(port, "/api/tools/run", "POST", key=a.key, body=b"{}"),
                             (400, {"error": "missing value: 'command'"}))
            self.assertEqual(a.tools.jobs, {})

    def test_a_log_that_was_removed_is_a_note_and_the_other_commands_still_stop(self):
        with served() as (a, data, port, _):
            first = done(a.tools, "tco", TCO)["id"]
            a.tools.jobs[first]["out"].unlink()
            second = replay(a.tools)
            self.assertTrue(a.tools.status(second)["running"])
            code, job = call(port, f"/api/tools/job?id={first}", key=a.key)
            self.assertEqual(code, 200, job)
            self.assertIn("the output of this command is gone", job["text"])
            self.assertEqual(call(port, f"/api/tools/save?id={first}", "POST", key=a.key)[0], 400)
            a.tools.stop_all()  # it stopped at the first command without a log, and left the others running
            self.assertFalse(a.tools.status(second)["running"])

    def test_a_session_that_fails_leaves_its_place_in_the_output_of_the_app(self):
        with tempfile.TemporaryDirectory() as tmp, ta.fixture_app(tmp) as (a, _, _):
            with contextlib.redirect_stderr(io.StringIO()) as said:
                a._begin("run", "m1")
                a._thread(lambda: {}["no such step"])
                end = time.monotonic() + 60
                while a.mode != "idle" and time.monotonic() < end:
                    time.sleep(0.01)
            self.assertEqual(a.state()["error"], "KeyError: 'no such step'")
            self.assertIn("Traceback", said.getvalue())
            self.assertIn("test_app_output.py", said.getvalue())

    def test_the_menu_names_the_signals_of_this_machine(self):
        with tempfile.TemporaryDirectory() as tmp, ta.fixture_app(tmp) as (a, _, _):
            names = a.tools_menu()["signals"]
            for sig in (signal.SIGKILL, signal.SIGSEGV, signal.SIGINT, signal.SIGTERM):
                self.assertEqual(names[str(int(sig))], sig.name)


class TheCli(unittest.TestCase):
    """The same files in the CLI: a reason and an exit code, no traceback."""

    def test_a_diff_of_bytes_that_are_no_text_is_refused_with_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            junk, cut = Path(tmp) / "junk.bin", Path(tmp) / "cut.json"
            junk.write_bytes(bytes(range(256)) * 20)
            cut.write_text(json.dumps({"schema": xray.REPORT_SCHEMA}))
            code, _, err = printed("xray", "--diff", str(junk), str(junk))  # a UnicodeDecodeError and a traceback before
            self.assertEqual(code, 2)
            self.assertIn("--diff before: no attribution rows parsed (unrecognized receipt format)", err)
            code, _, err = printed("export", "--view", "xray", "--name", str(junk), "-o", str(Path(tmp) / "x.svg"))
            self.assertEqual((code, err), (0, ""))
            self.assertIn("unrecognized receipt format", (Path(tmp) / "x.svg").read_text())
            for argv in (("xray", "--diff", str(cut), str(cut)),
                         ("export", "--view", "diff", "--before", str(cut), "--after", str(cut), "-o", str(Path(tmp) / "d.svg"))):
                code, _, _ = printed(*argv)  # a KeyError and a traceback before
                self.assertIn("a saved xray report without its attribution rows", str(code), argv)
            self.assertEqual(xray.load_report(junk)["skipped"][0]["error"], "unrecognized receipt format")


def saved_report():
    """A report as `coreglass xray RECEIPT ... --json > report.json` saves it, with rows of every kind."""
    fixtures = Path(__file__).parent / "fixtures" / "xray"
    names = ("cuda-profile.json", "cuda-ptxas.log", "metal-analyze.json", "perf-stat.csv", "pipeline-stats-llama.log",
             "shaderdb-agx.log")
    return json.loads(json.dumps(xray.ingest([fixtures / name for name in names])))


def edited(report, section, change):
    """The report with `change` done to the first row of a section, or to the section when it has no rows."""
    report = json.loads(json.dumps(report))
    rows = report.get(section)
    change(rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else report)
    return report


# (what was done to the file, the place that `--validate` names). Each ended a reader with a KeyError or a TypeError.
EDITS = (
    (lambda r: edited(r, "tools", lambda report: report.update(tools=5)), "$.tools"),
    (lambda r: edited(r, "flags", lambda report: report.update(flags=[None])), "$.flags[0]"),
    (lambda r: edited(r, "skipped", lambda report: report.update(skipped=[5])), "$.skipped[0]"),
    (lambda r: edited(r, "kernels", lambda row: row.pop("counters")), "$.kernels[0].counters"),
    (lambda r: edited(r, "kernels", lambda row: row.update(tool_kind=["cuda-xray:ptxas-sass"])), "$.kernels[0].tool_kind"),
    (lambda r: edited(r, "attribution", lambda row: row.pop("label")), "$.attribution[0].label"),
    (lambda r: edited(r, "attribution", lambda row: row.update(counter=["registers"])), "$.attribution[0].counter"),
    (lambda r: edited(r, "attribution", lambda row: row.update(share="most")), "$.attribution[0].share"),
    (lambda r: edited(r, "attribution", lambda row: row.update(value=10 ** 400)), "$.attribution[0].value"),
    (lambda r: edited(r, "headroom", lambda row: row.update(value="most of it")), "$.headroom[0].value"),
    (lambda r: edited(r, "timeline", lambda row: row.pop("spans")), "$.timeline[0].spans"),
    (lambda r: edited(r, "timeline", lambda row: row.pop("tool")), "$.timeline[0].tool"),
    (lambda r: edited(r, "compile", lambda row: row.pop("tool")), "$.compile[0].tool"),
)


class SavedReports(unittest.TestCase):
    """A saved xray report that was cut or edited: `xray --diff`, `export` and the app read it as a report, and `--validate`
    is there to say what is wrong with it. None of them may end with a traceback, which a gate reads as a finding."""

    @classmethod
    def setUpClass(cls):
        cls.report = saved_report()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        (cls.folder / "good.json").write_text(json.dumps(cls.report))
        cls.enterClassContext(mock.patch("coreglass.__main__.build_parser", return_value=build_parser()))  # it is slow to build

    def write(self, report):
        (self.folder / "edited.json").write_text(json.dumps(report))
        return str(self.folder / "edited.json"), str(self.folder / "good.json")

    def reads(self, bad, good):
        """Each command line that reads a saved report."""
        out = str(self.folder / "out.svg")
        return (("xray", "--diff", bad, good), ("xray", "--diff", good, bad, "--compare", "--ci-gate", "5", "--counter-gate", "5"),
                ("export", "--view", "xray", "--name", bad, "-o", out),
                ("export", "--view", "diff", "--before", bad, "--after", good, "--gate", "5", "--counter-gate", "5", "-o", out))

    def test_the_example_has_a_row_of_each_kind_and_is_valid(self):
        sections = ("attribution", "headroom", "timeline", "compile", "kernels", "flags")
        self.assertEqual([key for key in sections if not self.report[key]], [])
        self.assertEqual(printed("xray", "--validate", str(self.folder / "good.json"))[0], 0)
        for argv in self.reads(str(self.folder / "good.json"), str(self.folder / "good.json")):
            self.assertEqual(printed(*argv)[0], 0, argv)

    def test_validate_says_what_is_wrong_with_a_section_of_another_type(self):
        # it ended with "TypeError: 'int' object is not iterable" in the check that compares the sections
        for section in ("attribution", "headroom", "timeline", "compile", "sources", "evidence", "flags", "tools"):
            for value in (5, True, "rows", {"a": 1}, [[1]], [{"tool": ["a"], "label": {}, "prov": "modeled", "src": [1]}]):
                with self.subTest(section=section, value=value):
                    path, _ = self.write({**self.report, section: value})
                    code, text, _ = printed("xray", "--validate", path)
                    self.assertEqual(code, 1)
                    self.assertIn(f"error: $.{section}", text)
                    code, text, _ = printed("xray", "--validate", path, "--json")
                    self.assertEqual((code, json.loads(text)["ok"]), (1, False))

    def test_validate_names_each_edit_that_stops_a_reader(self):
        for edit, place in EDITS:
            with self.subTest(place=place):
                path, _ = self.write(edit(self.report))
                code, text, _ = printed("xray", "--validate", path)
                self.assertEqual(code, 1)
                self.assertIn(f"error: {place}: ", text)

    def test_the_command_line_gives_the_reason_and_where_validate_finds_it(self):
        refused = 0
        for edit, place in EDITS:
            path, good = self.write(edit(self.report))
            for argv in self.reads(path, good):
                with self.subTest(place=place, argv=argv[:4]):
                    code, _, _ = printed(*argv)  # any other end than SystemExit is a traceback, and fails the test here
                    if code not in (0, 3):  # a reader that does not come to the row ends as it does without the edit
                        refused += 1
                        self.assertIn(f"{path}: this saved xray report could not be read (", str(code))
                        self.assertRegex(str(code), rf"`coreglass xray --validate {re.escape(path)}` finds \d+ errors? in it, "
                                                    rf"the first at {re.escape(place)}: ")
        self.assertGreaterEqual(refused, len(EDITS))  # each edit stopped a reader

    def test_the_app_gives_the_same_reason(self):
        with served() as (a, data, port, said):
            (data / "xray" / "good.json").write_text(json.dumps(self.report))
            sides = "before=edited.json&after=good.json"
            asked = (f"/api/xray/diff?{sides}&gate=5&counter_gate=5", "/api/xray/report?name=edited.json",
                     "/api/export?view=xray&name=edited.json", "/api/export?view=xray&name=edited.json&fmt=md",
                     "/api/export?view=xray&name=edited.json&fmt=json", "/api/export?view=diff&before=good.json&after=edited.json",
                     f"/api/export?view=diff&{sides}&fmt=md", f"/api/export?view=diff&{sides}&fmt=json")
            refused = 0
            for edit, place in EDITS:
                (data / "xray" / "edited.json").write_text(json.dumps(edit(self.report)))
                for path in asked:
                    with self.subTest(place=place, path=path):
                        code, answer = call(port, path)
                        self.assertIn(code, (200, 400), answer)  # 500 is "the app failed"
                        if code == 400:
                            refused += 1
                            self.assertIn("edited.json: this saved xray report could not be read (", answer["error"])
                            self.assertIn(f" in it, the first at {place}: ", answer["error"])
            self.assertGreaterEqual(refused, len(EDITS))
            self.assertNotIn("Traceback", said.getvalue())

    def test_an_error_of_a_reader_on_a_valid_report_stays_one(self):
        good = str(self.folder / "good.json")
        with mock.patch.object(xray, "diff", side_effect=KeyError("a row that the reader lost")):
            with self.assertRaisesRegex(KeyError, "a row that the reader lost"):
                printed("xray", "--diff", good, good)
        receipt = str(Path(__file__).parent / "fixtures" / "xray" / "perf-stat.csv")  # no saved report: nothing to blame
        with mock.patch.object(xray, "diff", side_effect=TypeError("ours")), self.assertRaisesRegex(TypeError, "ours"):
            printed("xray", "--diff", receipt, receipt)

    def test_the_validator_takes_every_edit_of_a_field(self):
        """One field at a time gets a value of another type, or is removed. The validator may refuse the report and may
        not raise: it is what the other commands send the user to."""
        from coreglass import xray_schema
        values, seen, raised = (None, True, 5, -1.5, 10 ** 400, "", "x", [], {}, [None], {"a": 1}, [[1]], [{}]), {}, []

        def fields(value, path=()):
            if path:
                yield path
            for key, below in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
                yield from fields(below, (*path, key))

        for path in fields(self.report):
            name = ".".join("#" if isinstance(key, int) else key for key in path)
            seen[name] = seen.get(name, 0) + 1
            if seen[name] > 1:
                continue
            for value in (*values, KeyError):
                report = json.loads(json.dumps(self.report))
                holder = report
                for key in path[:-1]:
                    holder = holder[key]
                if value is KeyError:
                    del holder[path[-1]]
                else:
                    holder[path[-1]] = value
                try:
                    xray_schema.report_findings(report)
                except Exception as e:  # noqa: BLE001 - each of them is a traceback of `xray --validate`
                    raised.append(f"{name} = {value!r}: {type(e).__name__}: {e}")
        self.assertEqual(raised, [])
        self.assertGreater(len(seen), 80)


# -- the page -----------------------------------------------------------------------------------------------------------

# The parts of a browser that the script reads. `#stage` and the output of a form keep their HTML as text, and what the
# script puts next to a part goes into that text, where a reader would see it.
BROWSER = r"""
const made={},listeners=[],opened=[],calls=[],toasts=[];
const FAILED=/<div id="failed">[^]*?Dismiss<\/button><\/div><\/div>/, STATE=/<div class="hx jobstate">[^]*?<\/div>/;
const node=sel=>made[sel]=made[sel]||{sel,innerHTML:'',textContent:'',value:'',hidden:false,dataset:{},firstChild:{},style:{},
  classList:{contains:()=>true,add(){}},querySelectorAll:()=>[],requestFullscreen(){},focus(){},
  insertAdjacentHTML(where,html){if(where==='afterbegin')this.innerHTML=html+this.innerHTML;else this.innerHTML+=html},
  querySelector(s){return find(sel+' '+s)}};
const OPTIONAL=['#xtop','#xgate','#xcgate','#gallery a.wide','#ref','#anon','#xpath','#hkpath','#hkresult'];
function find(sel){const stage=node('#stage'),out=node('#card0 .jobout');
  if(sel==='#failed')return FAILED.test(stage.innerHTML)?{remove(){stage.innerHTML=stage.innerHTML.replace(FAILED,'')}}:null;
  if(sel==='#card0 .jobstate')return STATE.test(out.innerHTML)?{set textContent(t){},insertAdjacentHTML(where,html){out.innerHTML=out.innerHTML.replace(STATE,m=>m+html)}}:null;
  if(sel==='#toast')return{style:{},set textContent(t){toasts.push(t)}};
  if(OPTIONAL.includes(sel))return made[sel]||null;
  return node(sel)}
const routes={'/api/hosts':{hosts:[],file:''},'/api/captures':[],'/api/xray':{dir:'/x',files:[]},'/api/hawkeye':{chips:[],cells:{},strategies:[]},
  '/api/state':{mode:'idle',log:[]}};
Object.assign(globalThis,{document:{querySelector:find,addEventListener(type,run,capture){listeners.push([type,run,!!capture])},createElement:()=>node('new')},
  location:{hash:'#key=k3y',pathname:'/',reload(){}},sessionStorage:{},history:{replaceState(){}},matchMedia:()=>({matches:true}),
  window:{open(url){opened.push(url)}},open(url){opened.push(url)},setInterval:()=>0,setTimeout:()=>0,clearTimeout(){},
  fetch(url,options){calls.push([url,options||{}]);const r=routes[url.split('?')[0]];
    return Promise.resolve({status:200,json:async()=>typeof r==='function'?r(url,options):r===undefined?{}:r})}});
process.on('unhandledRejection',()=>{});
const fs=require('fs'),job=JSON.parse(fs.readFileSync(0,'utf8'));
routes['/api/tools']=job.menu;
const rest=()=>new Promise(r=>setImmediate(r));
(0,eval)(job.script+';globalThis.body=async()=>{'+job.body+'}');  // in one piece: `let` and `const` of the page end with their eval
const press=(k,target)=>listeners.filter(([type])=>type==='keydown').forEach(([,run])=>run({key:k,target:target||{closest:()=>null},preventDefault(){}}));
(async()=>{await rest();await rest();const result=await body();
  fs.writeSync(1,JSON.stringify(result===undefined?null:result));process.exit(0)})().catch(e=>{fs.writeSync(2,String(e&&e.stack||e));process.exit(1)});
"""
MENU = {"groups": [{"group": "Cost", "commands": [{"command": "tco", "help": "cost", "stdin": False, "fields": []}]}],
        "screens": [], "receipts": [], "files": [], "folder": "/data/tools",
        "signals": {"2": "SIGINT", "9": "SIGKILL", "11": "SIGSEGV", "15": "SIGTERM", "31": "SIGSYS"}}
JOB = {"id": "3", "command": "tco", "line": "coreglass tco --json", "running": False, "code": 0, "seconds": 0.4, "errors": "",
       "folder": "/data/tools", "text": ""}
TRACEBACK = 'Traceback (most recent call last):\n  File "x.py", line 1, in <module>\n    1/0\nZeroDivisionError: division by zero\n'


def page(body):
    """What `body` returns. It is the body of an async function that runs in the script of the page, after the page loaded."""
    script = apppage.render(theme.get("synthwave")).split("<script>", 1)[1].split("</script>", 1)[0]
    with tempfile.TemporaryFile("w+") as out:
        ran = subprocess.run(["node", "-e", BROWSER], input=json.dumps({"script": script, "menu": MENU, "body": body}),
                             stdout=out, stderr=subprocess.PIPE, text=True, timeout=120)
        if ran.returncode:
            raise AssertionError(ran.stderr)
        out.seek(0)
        return json.load(out)


def job(**changes):
    return json.dumps({**JOB, **changes})


def shown(*jobs):
    """The output part of the form of `tco`, after each job was shown in it."""
    return page("showTool(0,0);const seen=[];for(const j of [%s]){cards[0].job=j.id;showJob(0,j);seen.push(find('#card0 .jobout').innerHTML)}"
                "return seen" % ",".join(jobs))


def words(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


@needs_node
class XrayViewErrors(unittest.TestCase):
    def test_an_edited_saved_report_does_not_leave_the_previous_report_visible(self):
        text = words(page("""
            find('#stage').innerHTML='<h2>Previously selected report</h2>';
            xrays=[{name:'edited.json'}];xi=0;
            routes['/api/xray/report']={schema:'coreglass/xray-report/v2',attribution:[],flags:{bad:'shape'}};
            await showXray();
            return find('#stage').innerHTML;
        """))
        self.assertIn("edited.json Cannot display this X-Ray report", text)
        self.assertIn("coreglass xray --validate", text)
        self.assertNotIn("Previously selected report", text)


@needs_node
class HowACommandEnded(unittest.TestCase):
    def test_a_signal_has_its_name_and_what_a_shell_shows(self):
        killed, crashed, stopped, unknown = (words(re.search(r'<div class="why jobverdict">(.*?)</div>', part, re.S)[1])
                                             for part in shown(job(code=-9), job(code=-11, errors="Fatal Python error\n"),
                                                               job(code=-2), job(code=-64)))
        self.assertTrue(killed.startswith("ended by SIGKILL (signal 9; a shell shows exit 137). It was killed"), killed)
        self.assertIn("when the memory ran out", killed)
        self.assertTrue(crashed.startswith("ended by SIGSEGV (signal 11; a shell shows exit 139). It crashed outside Python"), crashed)
        self.assertEqual(stopped, "ended by SIGINT (signal 2; a shell shows exit 130). It was stopped.")
        self.assertEqual(unknown, "ended by signal 64 (signal 64; a shell shows exit 192).")

    def test_a_traceback_is_named_as_a_failure_of_coreglass_with_its_last_line(self):
        failed, = shown(job(code=1, errors=TRACEBACK))
        self.assertIn("the command failed inside Coreglass: ZeroDivisionError: division by zero. The lines below say where.",
                      words(failed))
        self.assertIn("line 1, in &lt;module&gt;", failed)  # and the lines are below
        self.assertLess(failed.index("jobverdict"), failed.index("Traceback"))
        self.assertLess(failed.index("jobstate"), failed.index("jobverdict"))

    def test_an_exit_code_without_words_gets_words(self):
        findings, gate = shown(job(code=1, json={"ok": False}), job(code=3, text="| a |\n"))
        for part, code in ((findings, 1), (gate, 3)):
            self.assertIn(f"exit {code} and no error text.", words(part))
        self.assertIn("with 3 when a gate failed", words(gate))

    def test_no_line_where_the_page_has_the_reason_or_nothing_is_wrong(self):
        usage = "usage: coreglass tco [-h]\ncoreglass tco: error: the following arguments are required: --tok-s\n"
        for part in shown(job(code=0, json={"ok": True}), job(code=2, errors=usage), job(code=1, errors="no such file: x\n"),
                          job(running=True, code=None), job(code=0, errors="a warning\n", text="done\n")):
            self.assertNotIn("jobverdict", part)
        self.assertIn("the following arguments are required", shown(job(code=2, errors=usage))[0])

    def test_a_text_of_the_command_cannot_become_a_part_of_the_page(self):
        bad = "<img src=x onerror=alert(1)>"
        for part in shown(job(code=1, errors=TRACEBACK + bad + "\n"), job(code=1, line=f"coreglass tco {bad}", text="x")):
            self.assertNotIn("<img", part)
            self.assertIn("&lt;img", part)


@needs_node
class SaveOnThePage(unittest.TestCase):
    def test_a_finished_command_has_save_output_and_a_running_one_has_not(self):
        running, ended, failed, silent = shown(job(running=True, code=None, text="so far\n"), job(text="| a |\n"),
                                               job(code=1, errors="no such file\n"), job())
        self.assertNotIn("savebar", running)
        self.assertIn("Save output", ended)
        self.assertNotIn("Save errors", ended)
        self.assertIn("Save errors", failed)
        self.assertNotIn("Save output", failed)  # it printed nothing
        self.assertNotIn("savebar", silent)
        self.assertIn("as COMMAND &gt; FILE does in a shell", ended)  # the tooltip says what it is in a shell
        buttons = re.findall(r"<button[^>]*>", ended[ended.index("savebar"):])
        self.assertTrue(buttons and all('type="button"' in b and "title=" in b for b in buttons), buttons)  # no second Run
        self.assertIn("event.preventDefault();saveJob(0)", ended)  # Enter in the name saves, and does not run the command
        bar = ended[ended.index("savebar"):]
        self.assertNotIn(">", "".join(re.findall(r'title="([^"]*)"', bar)))  # a > in a tooltip would end the tag for a simple reader

    def test_save_sends_the_name_with_the_key_and_says_where_the_file_is(self):
        said, sent, files, quiet = page(
            "showTool(0,0);cards[0].job='3';showJob(0,%s);node('#card0 .savename').value=' base & more.json ';"
            "routes['/api/tools/save']={id:'3',file:'/data/tools/ base & more.json ',bytes:412,replaced:true,running:false};"
            "routes['/api/tools']={...job.menu,files:['/data/tools/ base & more.json ']};"
            "await saveJob(0);await rest();const save=calls.filter(([u])=>u.startsWith('/api/tools/save')).pop();"
            "const said=made['#card0 .saved'].textContent;routes['/api/tools/save']={error:'the command printed no errors'};await saveJob(0,'err');"
            "return [said,[save[0],save[1].method,save[1].headers['X-Coreglass-Key']],node('#files').innerHTML,toasts.pop()]"
            % job(text="x"))
        self.assertEqual(sent, ["/api/tools/save?id=3&stream=out&name=%20base%20%26%20more.json%20", "POST", "k3y"])
        self.assertEqual(said, "replaced /data/tools/ base & more.json  · 412 bytes")
        self.assertIn('value="/data/tools/ base &amp; more.json "', files)  # the next form offers the exact file
        self.assertEqual(quiet, "the command printed no errors")


@needs_node
class ViewsAsText(unittest.TestCase):
    OPEN = "const urls=()=>calls.map(([u])=>u).filter(u=>u.startsWith('/api/export'));"

    def test_the_header_and_the_key_card_have_the_two_buttons(self):
        header, card = page("return [node('header.bar button').innerHTML,node('#help dl').innerHTML]")
        buttons = re.findall(r"<button[^>]*>(.*?)</button>", header, re.S)
        self.assertEqual(buttons, ["JSON<kbd>j</kbd>", "Markdown<kbd>d</kbd>"])
        self.assertEqual(len(re.findall(r'<button onclick="exportText\(\'(?:json|md)\'\)" title="[^"]+">', header)), 2)
        self.assertIn("<kbd>j</kbd> <kbd>d</kbd>", card)

    def test_the_page_has_one_listener_for_its_keys(self):
        # a second one would see a key that only ends the splash, and a test that keeps one listener would lose the other
        self.assertEqual(page("return listeners.map(([type])=>type)"), ["keydown"])

    def test_a_receipt_and_a_diff_ask_the_server_for_the_file(self):
        urls, opened, toasts = page(
            self.OPEN + "routes['/api/export']=u=>u.includes('fmt=md')?{md:'/out/x.md',file:'/data/out/x.md'}:{json:'/out/x.json',file:'/data/out/x.json'};"
            "screenKey='xray|a b.log';await exportText('json');"
            "xb='b.log';xa='a.log';screenKey='xdiff';made['#xgate']={value:'5'};made['#xcgate']={value:''};made['#xtop']={value:' 25 '};"
            "await exportText('md');delete made['#xgate'];delete made['#xcgate'];delete made['#xtop'];press('j');await rest();"
            "return [urls(),opened,toasts]")
        self.assertEqual(urls, ["/api/export?view=xray&fmt=json&name=a%20b.log",
                                "/api/export?view=diff&fmt=md&before=b.log&after=a.log&gate=5&top=25",
                                "/api/export?view=diff&fmt=json&before=b.log&after=a.log&gate=5&top=25"])  # the boxes are gone
        self.assertEqual(opened, ["/out/x.json", "/out/x.md", "/out/x.json"])
        self.assertEqual(toasts, ["saved /data/out/x.json", "saved /data/out/x.md", "saved /data/out/x.json"])

    def test_the_diff_asks_for_the_rows_of_the_box(self):
        asked = page("xb='b.log';xa='a.log';routes['/api/xray/diff']={counts:{}};made['#xgate']={value:''};made['#xcgate']={value:'5'};"
                     "made['#xtop']={value:'40'};await diffXray();return calls.map(([u])=>u).filter(u=>u.startsWith('/api/xray/diff'))")
        self.assertEqual(asked, ["/api/xray/diff?before=b.log&after=a.log&counter_gate=5&top=40"])

    def test_a_comparison_and_a_built_capture_open_the_files_of_the_cli(self):
        opened, toasts = page(
            "caps=[{name:'m1-20261101T140501Z.jsonl',built:false},{name:'m2.jsonl',built:true}];ci=0;screenKey='';"
            "exportText('json');"  # nothing is built
            "made['#gallery a.wide']={getAttribute:()=>'/out/compare-140501Z-140544Z/compare.png'};exportText('json');exportText('md');"
            "delete made['#gallery a.wide'];ci=1;press('d');press('j');"
            "screenKey='tool';exportText('md');press('j',{closest:s=>s.includes('input')});"  # typing a j into a field is no export
            "return [opened,toasts]")
        self.assertEqual(opened, ["/out/compare-140501Z-140544Z/compare.json", "/out/compare-140501Z-140544Z/compare.md",
                                  "/out/m2/summary.md", "/out/m2/summary.json"])
        self.assertEqual(len(toasts), 2)
        self.assertIn("build the frames of this capture first (b)", toasts[0])
        self.assertIn("this screen has no Markdown file", toasts[1])
        self.assertIn("Save output", toasts[1])


@needs_node
class AFailedSession(unittest.TestCase):
    FAIL = "st={mode:'idle',target:'m1',error:%s,log:%s};stage();"

    def test_the_reason_and_the_log_stay_on_the_page(self):
        log = ["14:05:01  connecting to m1 …", "14:05:03  ssh: connect to host m1 port 22: No route to host"]
        fail = self.FAIL % (json.dumps("ssh: connect to host m1 port 22: No route to host"), json.dumps(log))
        first, later, other_view, running, again, dismissed, same, anew = page(
            "const seen=[],look=()=>seen.push(node('#stage').innerHTML);"
            "st={mode:'run',target:'m1',log:[]};stage();" + fail + "look();"
            "stage();stage();look();"  # every second, for as long as the page is open
            "node('#stage').innerHTML='<h2>a receipt</h2>';stage();look();"  # another view: the reason is still there
            "st={mode:'live',target:'m2',log:[]};stage();look();" + fail + "look();"
            "failDismiss();look();stage();look();"
            + self.FAIL % (json.dumps("ssh: connect to host m1 port 22: No route to host"), json.dumps([l.replace("14:05", "14:09") for l in log]))
            + "look();return seen")
        self.assertEqual(first.count('id="failed"'), 1)
        self.assertTrue(first.startswith('<div id="failed">'))
        self.assertIn("the probe of m1 failed: ssh: connect to host m1 port 22: No route to host", words(first))
        self.assertIn("14:05:01  connecting to m1 …", first)
        self.assertEqual(later, first)  # not a second copy with each second
        self.assertTrue(other_view.startswith('<div id="failed">') and other_view.endswith("<h2>a receipt</h2>"))
        self.assertNotIn('id="failed"', running)  # the next session takes it away
        self.assertIn("the live view of m1 failed", words(again))
        self.assertNotIn('id="failed"', dismissed)
        self.assertNotIn('id="failed"', same)  # dismissed stays dismissed
        self.assertIn("14:09:03", anew)  # the same reason at another time is another failure

    def test_a_dismissed_message_stays_away_when_the_page_is_loaded_again(self):
        fail = self.FAIL % (json.dumps("no route to m1"), json.dumps(["14:05:03  no route to m1"]))
        kept, = page(fail + "failDismiss();return [sessionStorage.cgFailGone]")
        self.assertEqual(kept, "no route to m1\n14:05:03  no route to m1")
        self.assertIn("failGone=sessionStorage.cgFailGone||''", apppage.render(theme.get("synthwave")))

    def test_no_message_without_a_failure_and_no_part_of_the_page_from_its_text(self):
        idle, bad = page("const seen=[];st={mode:'idle',target:null,error:null,log:[]};stage();seen.push(node('#stage').innerHTML);"
                         + self.FAIL % (json.dumps("<img src=x onerror=alert(1)>"), json.dumps(["<b>log</b>"]))
                         + "seen.push(node('#stage').innerHTML);return seen")
        self.assertNotIn('id="failed"', idle)
        self.assertNotIn("<img", bad)
        self.assertNotIn("<b>log", bad)
        self.assertIn("the session of m1 failed: &lt;img", bad)


if __name__ == "__main__":
    unittest.main()
