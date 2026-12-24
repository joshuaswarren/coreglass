"""b-sweep: one row at every batch size, and the summation order that gave another number (Workbook #334)."""

import contextlib
import copy
import io
import json
import math
import random
import shutil
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import test_app_checks as tac
import test_gui_parity as gui

from coreglass import b_sweep
from coreglass.__main__ import main

BIG = 2.0**24
CANCEL = [BIG, 1.0, 1.0, 1.0, -BIG, 1.0, 1.0, 1.0]  # the exact sum is 6


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def add(terms):
    total = 0.0
    for term in terms:
        total = f32(total + term)
    return total


def lanes(terms, n):
    return add([add(terms[i::n]) for i in range(n)])


def engine(terms, sizes, path):
    """Runs of an engine whose row `i` of a batch of `b` is `path(terms, b, i)`."""
    return [{"b": b, "out": [path(terms, b, i) for i in range(b)]} for b in sizes]


def one_row_path(terms, b, _):
    """The fault: B=1 adds from first to last, and a batch adds in four lanes."""
    return add(terms) if b == 1 else lanes(terms, 4)


def tail_row(terms, b, i):
    """The fault in the last row only: four rows at a time in lanes, and the rest one by one."""
    return add(terms) if i >= b - b % 4 else lanes(terms, 4)


def receipt(runs, terms=CANCEL, **case):
    return {"schema": b_sweep.SCHEMA, "engine": "toy", "cases": [{"id": "gemv", "terms": terms, "runs": runs, **case}]}


def same(sizes=(1, 1, 2, 4, 5)):
    return receipt(engine(CANCEL, sizes, lambda t, b, i: add(t)))


class Gate(unittest.TestCase):
    def kinds(self, doc):
        return [f["kind"] for f in b_sweep.check(doc)["findings"]]

    def test_the_sums_by_hand(self):
        sums = b_sweep.order_sums(CANCEL, "fp32")
        self.assertEqual(sums["first to last"], 3)  # 2^24 + 1 rounds to 2^24, so three of the ones are lost
        self.assertEqual(sums["last to first"], 6)  # 3 - 2^24 is exact, and so is each step after it
        self.assertEqual(sums["4 lanes"], 6)  # the two large terms are in one lane and meet first
        self.assertEqual(sums["2 lanes"], 5)  # one of the ones is added to 2^24 before the large terms meet
        self.assertEqual(b_sweep.order_sums([2048.0, 1.0, -2048.0], "fp16")["first to last"], 0)
        self.assertEqual(b_sweep.order_sums([2048.0, 1.0, -2048.0], "fp32")["first to last"], 1)

    def test_one_order_at_every_batch_size_passes(self):
        report = b_sweep.check(same())
        self.assertTrue(report["ok"], report["findings"])
        self.assertEqual((report["same"], report["rows"], report["batch_sizes"]), (11, 11, [2, 4, 5]))
        self.assertIn("first to last", report["cases"][0]["reference_orders"])

    def test_another_order_above_batch_size_1_is_found_and_named(self):
        report = b_sweep.check(receipt(engine(CANCEL, (1, 1, 2, 4), one_row_path)))
        self.assertEqual([f["kind"] for f in report["findings"]], ["batch-size", "batch-size"])
        self.assertTrue(all("4 lanes" in s["orders"] for s in report["cases"][0]["sizes"]))
        self.assertNotIn("4 lanes", report["cases"][0]["reference_orders"])
        self.assertIn("at B=2, 2 of 2 rows differ from B=1. Row 0 is 6", report["findings"][0]["detail"])

    def test_only_the_rows_on_the_other_path_are_counted(self):
        sizes = b_sweep.check(receipt(engine(CANCEL, (1, 1, 4, 5, 7), tail_row)))["cases"][0]["sizes"]
        self.assertEqual([(s["b"], s["differ"], s["first_row"]) for s in sizes], [(4, 4, 0), (5, 4, 0), (7, 4, 0)])

    def test_terms_that_hide_the_order_are_refused(self):
        terms = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(self.kinds(receipt(engine(terms, (1, 1, 4), one_row_path), terms)), ["order-hidden"])

    def test_the_control_and_a_sweep_without_a_batch(self):
        self.assertEqual(self.kinds(receipt([{"b": 1, "out": [5]}, {"b": 1, "out": [6]}, {"b": 2, "out": [5, 5]}])), ["repeat"])
        self.assertEqual(self.kinds(receipt([{"b": 1, "out": [5]}])), ["no-sweep"])
        self.assertIn("no second run at B=1", b_sweep.describe(b_sweep.check(receipt([{"b": 1, "out": [5]}]))))

    def test_a_row_that_is_not_finite_is_a_finding_and_the_report_stays_json(self):
        for bad in (float("nan"), float("inf")):
            report = b_sweep.check(receipt([{"b": 1, "out": [5]}, {"b": 2, "out": [5, bad]}]))
            json.dumps(report, allow_nan=False)
            size = report["cases"][0]["sizes"][0]
            self.assertEqual((size["differ"], size["first_row"], size["value"], size["max_abs_change"]), (1, 1, None, 0.0))
            size = b_sweep.check(receipt([{"b": 1, "out": [5]}, {"b": 2, "out": [bad, bad]}]))["cases"][0]["sizes"][0]
            self.assertEqual((size["differ"], size["max_abs_change"]), (2, None))  # no finite change is not a change of 0

    def test_a_number_no_order_gives_is_named_as_such(self):
        report = b_sweep.check(receipt([{"b": 1, "out": [5]}, {"b": 2, "out": [5, 123.5]}]))
        self.assertIn("123.5 (no order of the list gives it)", report["findings"][0]["detail"])

    def test_bad_input_is_refused(self):
        good = same()
        for edit in (lambda d: d.update(schema="x"), lambda d: d.update(engine=" "), lambda d: d.update(cases=[]),
                     lambda d: d.update(extra=1), lambda d: d["cases"][0].update(dtype="bf16"),
                     lambda d: d["cases"][0].update(dtype=["fp32"]),
                     lambda d: d["cases"][0].update(terms=[1, 2]), lambda d: d["cases"][0].update(terms=[1, 2, "3"]),
                     lambda d: d["cases"][0].update(terms=[1, 2, 0.1]),  # not an fp32 number
                     lambda d: d["cases"][0].update(dtype="fp16"),  # 2^24 is not an fp16 number
                     lambda d: d["cases"][0].update(runs=[]), lambda d: d["cases"][0].update(runs=[{"b": 2, "out": [5, 5]}]),
                     lambda d: d["cases"][0]["runs"].append({"b": 3, "out": [5]}),
                     lambda d: d["cases"][0]["runs"].append({"b": True, "out": [5]}),
                     lambda d: d["cases"][0]["runs"].append({"b": 1, "out": ["5"]}),
                     lambda d: d["cases"][0].update(runs=[{"b": 1, "out": [float("nan")]}]),
                     lambda d: d["cases"].append(copy.deepcopy(d["cases"][0]))):
            doc = copy.deepcopy(good)
            edit(doc)
            with self.subTest(str(doc)[:200]), self.assertRaises(ValueError):
                b_sweep.check(doc)


class Rounding(unittest.TestCase):
    def test_an_addition_that_goes_through_a_double_is_rounded_as_if_once(self):
        rng = random.Random(334)
        for fmt, bits, low in (("<f", 24, -149), ("<e", 11, -24)):
            for _ in range(4000):
                a, b = (b_sweep._cast(rng.choice((-1, 1)) * rng.uniform(1, 2) * 2.0 ** rng.randint(-14, 9), fmt) for _ in "ab")
                exact = Fraction(a) + Fraction(b)
                top = math.frexp(float(exact))[1] - 1
                ulp = Fraction(2) ** max(top - bits + 1, low)
                self.assertEqual(b_sweep._chain([a, b], fmt), float(round(exact / ulp) * ulp), (a, b, fmt))


class Probe(unittest.TestCase):
    def test_every_other_order_gives_another_sum(self):
        for dtype in b_sweep.DTYPES:
            for k in (8, 100, 512):
                with self.subTest(dtype=dtype, k=k):
                    doc = b_sweep.probe(k, dtype)
                    self.assertEqual(doc, b_sweep.probe(k, dtype))
                    (case,) = doc["cases"]
                    sums = b_sweep.order_sums(case["terms"], dtype)
                    first = sums.pop("first to last")
                    self.assertNotIn(first, sums.values())
                    doc["engine"], case["runs"] = "toy", [{"b": 1, "out": [first]}, {"b": 2, "out": [first, sums["blocks of 4"]]}]
                    report = b_sweep.check(doc)
                    self.assertEqual([f["kind"] for f in report["findings"]], ["batch-size"])
                    self.assertEqual(report["cases"][0]["reference_orders"], ["first to last"])

    def test_a_length_out_of_range_is_refused(self):
        for k in (-1, 0, 7, b_sweep.K_MAX + 1):
            with self.subTest(k), self.assertRaises(ValueError):
                b_sweep.probe(k)


class Command(unittest.TestCase):
    def run_cli(self, *args):
        out, err, code = io.StringIO(), io.StringIO(), 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                main(["b-sweep", *map(str, args)])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_exit_codes_and_the_probe(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "r.json"
            for doc, code in ((same(), 0), (receipt(engine(CANCEL, (1, 2), one_row_path)), 1), ({"schema": "x"}, 2)):
                path.write_text(json.dumps(doc))
                self.assertEqual(self.run_cli(path)[0], code)
            path.write_text("{")
            self.assertEqual(self.run_cli(path)[0], 2)
        code, out, _ = self.run_cli("--probe", 16, "--dtype", "fp16")
        self.assertEqual((code, json.loads(out)), (0, b_sweep.probe(16, "fp16")))
        for args in ((), ("r.json", "--probe", 16), ("r.json", "--dtype", "fp16"), ("--probe", 3)):
            with self.subTest(args):
                self.assertEqual(self.run_cli(*args)[0], 2)


class App(unittest.TestCase):
    finish, run_form = gui.Runner.finish, tac.Form.run_form

    def test_the_form_gives_the_report_of_the_command(self):
        doc = receipt(engine(CANCEL, (1, 1, 2), one_row_path))
        done = self.run_form("b-sweep", tac.Form.doc(doc), **{"--json": True})
        self.assertEqual((done["code"], done["errors"], done["json"]), (1, "", tac.json_copy(b_sweep.check(doc))))

    @unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
    def test_the_view_shows_no_0_for_a_change_that_is_not_finite(self):
        nan = float("nan")
        report = tac.json_copy(b_sweep.check(receipt([{"b": 1, "out": [5]}, {"b": 2, "out": [nan, nan]}])))
        (page,) = gui.rendered([report])
        self.assertEqual(tac.cells(page)[:7], ["gemv", "2", "2 of 2", "0", "not finite", "no order of the list", "no finite number"])

    @unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
    def test_the_view_marks_the_batch_sizes_that_differ(self):
        clean, bad = (tac.json_copy(b_sweep.check(doc)) for doc in (same(), receipt(engine(CANCEL, (1, 1, 2, 4), one_row_path))))
        calm, page = gui.rendered([clean, bad])
        tac.View.assert_calm(self, calm)
        tac.View.assert_whole(self, bad, page)
        self.assertEqual(tac.tiles(page)[0], ("0 of 6", "rows give the number of batch size 1", True))
        self.assertEqual(tac.cells(page, "hot"), ["2 of 2", "4 of 4"])
        self.assertIn("4 lanes", tac.words(page))

    # -- --probe prints a receipt, and no report ----------------------------------------------------------------------------

    def test_the_probe_of_the_form_is_saved_filled_in_and_checked_without_a_shell(self):
        """`coreglass b-sweep --probe 16 > r.json`, the outputs of an engine added, `coreglass b-sweep r.json`: in the app."""
        with gui.served() as (app, port):
            key = {"X-Coreglass-Key": app.key}

            def run(**values):
                code, job = gui.call(port, "/api/tools/run", {"command": "b-sweep", "values": {**values, "--json": True}}, key)
                self.assertEqual(code, 200, job)
                return self.finish(app, job["id"])

            made = run(**{"--probe": "16", "--dtype": "fp16"})
            self.assertEqual((made["code"], made["errors"], made["json"]), (0, "", b_sweep.probe(16, "fp16")))
            code, saved = gui.call(port, f"/api/tools/save?id={made['id']}&name=r.json", {}, key)
            self.assertEqual(code, 200, saved)
            path = Path(saved["file"])
            self.assertEqual(json.loads(path.read_text()), b_sweep.probe(16, "fp16"))
            empty = run(path="r.json")
            self.assertEqual(empty["code"], 2)
            self.assertIn("engine", empty["errors"])  # what the view says is still to fill in
            doc = json.loads(path.read_text())
            (case,) = doc["cases"]
            sums = b_sweep.order_sums(case["terms"], "fp16")
            doc["engine"], case["runs"] = "toy", [{"b": 1, "out": [sums["first to last"]]}, {"b": 2, "out": [sums["first to last"], sums["in pairs"]]}]
            path.write_text(json.dumps(doc))
            done = run(path="r.json")
            self.assertEqual((done["code"], [f["kind"] for f in done["json"]["findings"]]), (1, ["batch-size"]))

    @unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
    def test_the_view_of_a_probe_says_that_no_engine_ran_and_what_to_fill_in(self):
        doc = tac.json_copy(b_sweep.probe(12))
        (page,) = gui.rendered([doc])
        shown = tac.words(page)
        tac.View.assert_calm(self, page)  # nothing was measured, so nothing is a finding
        self.assertEqual(tac.tiles(page), [("12", "terms of one output, in fp32", False), ("0", "runs of an engine in the receipt", False)])
        self.assertIn("coreglass/b-sweep/v1 · engine: not named yet", shown)
        for said in ("no result: no engine ran", "Save output writes it to a file", "ones as the input of every row", "at batch size 1",
                     'into "engine"', '{"b": 2, "out": [X, X]}', "leave --probe empty"):
            self.assertIn(said, shown)
        self.assertEqual(tac.cells(page)[:4], ["k12-fp32", "fp32", "12", "none"])
        self.assertIn(", ".join(str(int(t)) for t in doc["cases"][0]["terms"]), shown)  # every term, in the order of the weights
        for broken in tac.BROKEN:
            self.assertNotIn(broken, shown)
        self.assertNotIn('class="opts rest"', page)  # nothing of the receipt is left for "more from this report"

    @unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
    def test_the_view_of_a_receipt_with_runs_counts_them_and_sends_it_to_the_check(self):
        doc = tac.json_copy(receipt([{"b": 1, "out": [3]}, {"b": 2, "out": [3, 6]}], id=tac.BAD, note="from a harness"))
        doc["engine"], doc["made_by"] = tac.BAD, "a script"
        (page,) = gui.rendered([doc])
        shown = tac.words(page)
        self.assertNotIn("<img", page)
        self.assertEqual(tac.tiles(page)[1], ("2", "runs of an engine in the receipt", False))
        self.assertIn(f"engine: {tac.BAD}", shown)
        self.assertIn("2 runs in the receipt. To check them, give the file to this form as RECEIPT.json", shown)
        self.assertNotIn("no engine ran", shown)
        for kept in ("from a harness", "a script"):  # a key that this view does not know is shown, and not dropped
            self.assertIn(kept, shown)
        rest = page[page.index('class="opts rest"'):]
        self.assertIn(">out<", rest)  # the outputs are in the receipt, and so on the page

    @unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
    def test_a_receipt_that_is_no_receipt_is_shown_and_does_not_break_the_page(self):
        pages = gui.rendered([{"schema": b_sweep.SCHEMA}, {"schema": b_sweep.SCHEMA, "engine": 7, "cases": [None, {"id": 3, "terms": "x"}]}])
        self.assertIn("0", tac.tiles(pages[0])[0])
        self.assertIn("engine: 7", tac.words(pages[1]))


if __name__ == "__main__":
    unittest.main()
