"""The image of a receipt, from `coreglass export` and from the export of the app: the edges.

What a receipt holds is not ours to choose: a span name with the color escape of a terminal, a file name with spaces or
`&`, forty rows, a value that is no number. The image must still be an image, show what was asked, and name the receipt
without the folders of the machine it was made on. The receipts are Chrome traces and shader logs, read by the real
parsers. No test here needs Node, a browser or a target.
"""

import contextlib
import io
import json
import re
import tempfile
import unittest
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import test_gui_parity as gui
from coreglass import app as appmod
from coreglass import views
from coreglass.__main__ import main

SHADER = "CS shader: {} instrs, 410 alu, {} gprs, 0 scratch, 1024 threads, 0 loops, 0:0 spills:fills\n"
SVG = "{http://www.w3.org/2000/svg}"


def trace(path, names, slower=1):
    """A Chrome trace with one span for each name, the first the longest. `slower` times as long, for an "after"."""
    spans = [{"name": name, "ph": "X", "ts": i * 100_000, "dur": (9_000 - i) * slower, "pid": 1, "tid": 1, "cat": "gpu"}
             for i, name in enumerate(names)]
    path.write_text(json.dumps({"traceEvents": spans}))
    return path


def cli(*args):
    """(exit code, stdout, stderr) of `coreglass ARGS`."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            main([str(a) for a in args])
        except SystemExit as e:
            return (e.code if isinstance(e.code, int) else 1), out.getvalue(), err.getvalue() + (e.code if isinstance(e.code, str) else "")
    return 0, out.getvalue(), err.getvalue()


def report(path, slower=1):
    """A saved report of 48 rows, as `coreglass xray A B C D --json` prints it. The reader of one trace keeps 12 spans."""
    parts = [trace(path.with_name(f"{path.stem}-{part}.json"), [f"kernel{part}{i:02d}" for i in range(12)], slower) for part in "abcd"]
    code, printed, _ = cli("xray", *parts, "--json", "--top", "100")
    assert code == 0 and len(json.loads(printed)["attribution"]) == 48
    path.write_text(printed)
    return path


def texts(svg):
    """The text of each <text> of an image. It fails here when the image is no XML, as a browser does."""
    return [node.text or "" for node in ET.fromstring(svg).iter(SVG + "text")]


def exported(port, query):
    """The image that the app writes for `/api/export?QUERY`."""
    code, answer = gui.call(port, "/api/export?" + query)
    if code != 200:
        raise AssertionError(f"{query}: {code} {answer}")
    return (appmod.DATA / "out" / Path(answer["svg"]).name).read_text()


class Wellformed(unittest.TestCase):
    """A receipt can hold characters that XML forbids. One of them in the image, and a browser shows an error for all of it."""

    def test_no_character_of_a_text_breaks_the_image(self):
        allowed = "tab\there, line\nbreak, return\r, café 日本 \U0001f9e0"
        self.assertEqual(views.esc(allowed), allowed)
        for forbidden in (*map(chr, range(9)), "\x0b", "\x0c", *map(chr, range(14, 32)), "\ufffe", "\uffff", "\ud800", "\udfff"):
            with self.subTest(character=repr(forbidden)):
                said = views.esc(f"a{forbidden}b")
                self.assertEqual(said, "a\ufffdb", "the place of the character stays visible")
                ET.fromstring(f"<t>{said}</t>")
        self.assertEqual(views.esc("<a href=\"x\">&amp;</a>"), "&lt;a href=&quot;x&quot;&gt;&amp;amp;&lt;/a&gt;")

    def test_a_span_name_with_a_color_escape_is_in_an_image_that_opens(self):
        names = ["\x1b[31mmatmul\x1b[0m", "norm\x00alize", "soft\x0bmax", "<b>&amp;</b>"]
        with tempfile.TemporaryDirectory() as tmp:
            before, after = trace(Path(tmp) / "before.json", names), trace(Path(tmp) / "after.json", names[::-1])
            for view, options in (("xray", ("--name", before)), ("diff", ("--before", before, "--after", after))):
                with self.subTest(view=view):
                    out = Path(tmp) / f"{view}.svg"
                    self.assertEqual(cli("export", "--view", view, *options, "-o", out)[0], 0)
                    shown = texts(out.read_text())
                    for label in ("\ufffd[31mmatmul\ufffd[0m", "norm\ufffdalize", "soft\ufffdmax", "<b>&amp;</b>"):
                        self.assertIn(label, shown)


class Top(unittest.TestCase):
    def test_top_bounds_the_rows_of_a_receipt_and_of_a_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            before, after = report(Path(tmp) / "before.json"), report(Path(tmp) / "after.json", slower=2)
            names = [row["label"] for row in json.loads(before.read_text())["attribution"]]
            for top, rows in ((None, 15), (3, 3), (1, 1), (48, 48), (100, 48)):
                with self.subTest(view="xray", top=top):
                    out = Path(tmp) / "xray.svg"
                    self.assertEqual(cli("export", "--view", "xray", "--name", before, "-o", out, *(["--top", top] if top else []))[0], 0)
                    shown = [t for t in texts(out.read_text()) if t.startswith("kernel")]
                    self.assertEqual(shown, names[:rows], "the first rows of the report, in its order")
            for top, rows in ((None, 10), (3, 3), (1, 1)):
                with self.subTest(view="diff", top=top):
                    out = Path(tmp) / "diff.svg"
                    self.assertEqual(cli("export", "--view", "diff", "--before", before, "--after", after, "-o", out,
                                         *(["--top", top] if top else []))[0], 0)
                    self.assertEqual(len([t for t in texts(out.read_text()) if t.startswith("kernel")]), rows)

    def test_the_image_says_how_many_rows_it_leaves_out(self):
        """It showed 15 rows of 72 and looked complete."""
        def said(svg):
            return [int(n) for t in texts(svg) for n in re.findall(r"(\d+) more rows? ", t)]
        with gui.served() as (_, port), tempfile.TemporaryDirectory() as tmp:
            before, after = report(Path(tmp) / "before.json"), report(Path(tmp) / "after.json", slower=2)
            for path in (before, after):
                (appmod.DATA / "xray" / path.name).write_text(path.read_text())
            out = Path(tmp) / "x.svg"
            for options, query, cut in ((("--view", "xray", "--name", before), "view=xray&name=before.json", (33, 45, 1, 0)),
                                        (("--view", "diff", "--before", before, "--after", after),
                                         "view=diff&before=before.json&after=after.json", (38, 45, 1, 0))):
                self.assertEqual(said(exported(port, query)), [cut[0]], "the export button")
                for top, left in zip((None, 3, 47, 48), cut):
                    with self.subTest(query=query, top=top):
                        self.assertEqual(cli("export", *options, "-o", out, *(["--top", top] if top else []))[0], 0)
                        self.assertEqual(said(out.read_text()), [left] if left else [])

    def test_top_bounds_the_new_and_the_removed_rows_of_a_diff_too(self):
        """They stopped at 6, also with a larger --top."""
        with tempfile.TemporaryDirectory() as tmp:
            before = trace(Path(tmp) / "before.json", [f"old{i}" for i in range(9)])
            after, out = trace(Path(tmp) / "after.json", [f"new{i}" for i in range(9)]), Path(tmp) / "x.svg"
            for top, rows in ((None, 9), (8, 8), (2, 2)):
                with self.subTest(top=top):
                    self.assertEqual(cli("export", "--view", "diff", "--before", before, "--after", after, "-o", out,
                                         *(["--top", top] if top else []))[0], 0)
                    shown = texts(out.read_text())
                    self.assertEqual([sum(t.startswith(mark) for t in shown) for mark in ("+ new", "- old")], [rows, rows])

    def test_a_top_that_is_no_count_is_refused_as_xray_refuses_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt, out = trace(Path(tmp) / "r.json", ["a", "b"]), Path(tmp) / "x.svg"
            for top in ("0", "-3", "many", "1.5"):
                with self.subTest(top=top):
                    code, _, said = cli("export", "--view", "xray", "--name", receipt, "-o", out, "--top", top)
                    self.assertEqual(code, 2)
                    self.assertIn("argument --top:", said)
                    self.assertEqual(cli("xray", receipt, "--top", top)[0], 2)
            self.assertFalse(out.exists(), "a refused export writes no image")


class Titles(unittest.TestCase):
    """The image is made to be shared. Its title names the receipt, not the home folder of who made it."""

    def title(self, svg):
        return next(t for t in texts(svg) if t.startswith("xray"))

    def test_the_export_of_the_app_names_the_receipt_as_the_page_does(self):
        with gui.served() as (_, port):
            for name, numbers in (("before.log", (630, 49)), ("after.log", (600, 71))):
                (appmod.DATA / "xray" / name).write_text(SHADER.format(*numbers))
            one, two = exported(port, "view=xray&name=before.log"), exported(port, "view=diff&before=before.log&after=after.log")
            self.assertEqual(self.title(one), "xray · before.log")
            self.assertEqual(self.title(two), "xray diff · before.log → after.log")
            for svg in (one, two):
                self.assertNotIn(str(appmod.DATA.parent), svg, "the folder of the app's data is in the image")

    def test_a_typed_path_stays_and_an_absolute_one_is_shown_by_its_file(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            for folder, numbers in (("old", (630, 49)), ("new", (600, 71))):
                Path(folder).mkdir()
                Path(folder, "shader.log").write_text(SHADER.format(*numbers))
            Path("other.log").write_text(SHADER.format(610, 50))
            here = Path(tmp).resolve()
            for options, title in (
                    (("--view", "xray", "--name", "old/shader.log"), "xray · old/shader.log"),
                    (("--view", "xray", "--name", here / "old" / "shader.log"), "xray · shader.log"),
                    (("--view", "diff", "--before", "old/shader.log", "--after", "new/shader.log"), "xray diff · old/shader.log → new/shader.log"),
                    (("--view", "diff", "--before", here / "old" / "shader.log", "--after", here / "other.log"), "xray diff · shader.log → other.log"),
                    # two files of one name: the folder tells them apart
                    (("--view", "diff", "--before", here / "old" / "shader.log", "--after", here / "new" / "shader.log"),
                     "xray diff · old/shader.log → new/shader.log"),
                    (("--view", "diff", "--before", here / "old" / "shader.log", "--after", "new/shader.log"),
                     "xray diff · old/shader.log → new/shader.log")):
                with self.subTest(title=title):
                    self.assertEqual(cli("export", *options, "-o", "out.svg")[0], 0)
                    svg = Path("out.svg").read_text()
                    self.assertEqual(self.title(svg), title)
                    self.assertNotIn(str(here.parent), svg)


class AppAndCommand(unittest.TestCase):
    """The export of the app is `coreglass export` with the options of the page: one image, whoever asks."""

    def test_the_app_writes_the_image_that_the_command_writes(self):
        with gui.served() as (_, port), tempfile.TemporaryDirectory() as tmp:
            folder = appmod.DATA / "xray"
            for name, numbers in (("before.log", (630, 49)), ("after.log", (600, 71))):
                (folder / name).write_text(SHADER.format(*numbers))
            trace(folder / "trace.json", [f"kernel{i:02d}" for i in range(20)])
            before, after = folder / "before.log", folder / "after.log"
            for query, options in (
                    ("view=xray&name=trace.json", ("--view", "xray", "--name", folder / "trace.json")),
                    ("view=xray&name=before.log", ("--view", "xray", "--name", before)),
                    ("view=diff&before=before.log&after=after.log", ("--view", "diff", "--before", before, "--after", after)),
                    ("view=diff&before=before.log&after=after.log&gate=5", ("--view", "diff", "--before", before, "--after", after, "--gate", "5")),
                    ("view=diff&before=before.log&after=after.log&counter_gate=0&gate=0",
                     ("--view", "diff", "--before", before, "--after", after, "--counter-gate", "0", "--gate", "0"))):
                with self.subTest(query=query):
                    out = Path(tmp) / "cli.svg"
                    self.assertEqual(cli("export", *options, "-o", out)[0], 0)
                    self.assertEqual(exported(port, query), out.read_text())

    def test_a_receipt_of_any_name_opens_and_exports(self):
        names = ("two words.json", "naïve café → 日本.json", "a#b.json", "a&b=c.json", "a%20b.json", "-dash.json", ".hidden.json",
                 "it's \"quoted\".json", "a<b>.json", "long" * 50 + ".json")
        with gui.served() as (_, port):
            for name in names:
                trace(appmod.DATA / "xray" / name, ["matmul", "norm"])
            for name in names:
                with self.subTest(name=name):
                    asked = urllib.parse.quote(name)
                    code, report = gui.call(port, "/api/xray/report?name=" + asked)
                    self.assertEqual((code, [r["label"] for r in report["attribution"]]), (200, ["matmul", "norm"]))
                    self.assertIn(f"xray · {name}", texts(exported(port, "view=xray&name=" + asked)))
                    self.assertIn(f"xray diff · xray/{name} → xray/{name}", texts(exported(port, f"view=diff&before={asked}&after={asked}")))

    def test_a_gate_that_is_no_percent_is_refused_with_its_name(self):
        with gui.served() as (_, port):
            for name, numbers in (("before.log", (630, 49)), ("after.log", (600, 71))):
                (appmod.DATA / "xray" / name).write_text(SHADER.format(*numbers))
            base = "/api/export?view=diff&before=before.log&after=after.log"
            for gate in ("gate", "counter_gate"):
                option = "--" + gate.replace("_", "-")
                for value in ("nan", "inf", "-inf", "-1", "1e999"):
                    with self.subTest(gate=gate, value=value):
                        code, answer = gui.call(port, f"{base}&{gate}={value}")
                        self.assertEqual((code, answer["error"]), (400, f"{option} must be a finite non-negative percent"))
                with self.subTest(gate=gate, value="empty"):  # an empty box is no gate
                    self.assertFalse([t for t in texts(exported(port, f"view=diff&before=before.log&after=after.log&{gate}=")) if "gate" in t])
                with self.subTest(gate=gate, value="0"):  # zero is a gate: any regression trips it
                    self.assertTrue([t for t in texts(exported(port, f"view=diff&before=before.log&after=after.log&{gate}=0")) if "gate" in t])


class Rows(unittest.TestCase):
    def test_a_file_that_is_no_receipt_is_an_image_that_says_so(self):
        with gui.served() as (_, port):
            (appmod.DATA / "xray" / "notes.txt").write_text("nothing that a profiler wrote\n")
            svg = exported(port, "view=xray&name=notes.txt")
            self.assertEqual(texts(svg)[:2], ["xray · notes.txt", "no recognized receipts"])
            self.assertEqual(texts(svg)[-1], "notes.txt: unrecognized receipt format", "the reason of the reader, under the table")
            self.assertNotIn(str(appmod.DATA.parent), svg, "the folder of the app's data is in the image")

    def test_a_long_label_is_cut_with_a_mark_and_stays_in_its_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.svg"
            self.assertEqual(cli("export", "--view", "xray", "--name", trace(Path(tmp) / "r.json", ["k" * 500]), "-o", out)[0], 0)
            (label,) = [t for t in texts(out.read_text()) if t.startswith("kkk")]
            self.assertEqual(label, "k" * 39 + "…")
            self.assertIsNone(re.search("k{41}", out.read_text()))


if __name__ == "__main__":
    unittest.main()
