"""ane-binary-point: the numbers that ane-native documents for an M4, a toy accumulator with each fault switched on, and the
screen of the app (Workbook #334)."""

import contextlib
import html
import io
import json
import math
import random
import re
import shutil
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import test_gui_parity as gui

from coreglass import ane_binary_point as abp
from coreglass import app_binary_point, app_screens, app_tools
from coreglass.__main__ import build_parser, main

INF = math.inf


def half(value):
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError:
        return math.copysign(INF, value)


def toy(lhs, rhs, b, *, nearest=True, order=None):
    """One output of an accumulator with `b` fractional bits, in fractions: each product is rounded, then added, and a
    partial sum that leaves the range ends the sum. It shares no code with the command."""
    total, step, top = Fraction(0), Fraction(1, 2 ** b), Fraction(2) ** (31 - b)
    for i in order or range(len(lhs)):
        steps = Fraction(lhs[i]) * Fraction(rhs[i]) / step
        total += (round(steps) if nearest else int(steps)) * step
        if total >= top:
            return INF
        if total < -top:
            return -INF
    return half(float(total))


def case(lhs, rhs, runs, name="c"):
    return {"id": name, "lhs": lhs, "rhs": rhs,
            "runs": [r if isinstance(r, dict) else {"b": r[0], "out": r[1]} for r in runs]}


def receipt(*cases, **extra):
    return {"schema": abp.SCHEMA, "engine": "toy", "chip": "toy M4", "cases": list(cases), **extra}


def means(first=((4, 0), (6, 0.0625), (31, 0.0625)), second=((4, 1), (6, 1), (31, INF))):
    """examples/graph/binary_point.c of ane-native, with the output that it expects on an M4."""
    return [case([0.0625] * 4, [0.25] * 4, first, "sixteenths"), case([0, 1, 1, 2], [0.25] * 4, second, "ones")]


def kinds(report):
    return [f["kind"] for f in report["findings"]]


def verdicts(report):
    return {(c["id"], r["b"]): r["verdict"] for c in report["cases"] for r in c["runs"]}


class Documented(unittest.TestCase):
    """The outputs that ane-native gives for an M4 on macOS 26.7.1."""

    def test_the_two_row_means_of_the_example(self):
        report = abp.check(receipt(*means()))
        self.assertEqual((report["ok"], report["settings"], report["exact"]), (True, [4, 6, 31], [6]))
        self.assertEqual(verdicts(report), {
            ("sixteenths", 4): "rounded", ("sixteenths", 6): "exact", ("sixteenths", 31): "exact",
            ("ones", 4): "exact", ("ones", 6): "exact", ("ones", 31): "overflow"})

    def test_the_products_of_its_integration_test(self):
        small, tiny = 2.0 ** -3, 2.0 ** -10
        report = abp.check(receipt(
            case([small] * 64, [tiny] * 64, [(4, 0), (20, 2.0 ** -7), (31, 2.0 ** -7)], "even"),
            case([tiny] * 64, [tiny] * 64, [(4, 0), (16, 0), (20, 2.0 ** -14), (31, 2.0 ** -14)], "odd"),
            case([16] * 64, [tiny] * 64, [(20, 1), (31, INF)], "one")))
        self.assertEqual((report["findings"], report["settings"], report["exact"]), ([], [20, 31], [20]))
        self.assertEqual(report["cases"][1]["runs"][1]["zeroed"], 64)

    def test_the_three_k_orders_of_its_accumulation_survey(self):
        lhs = [2048, *[1, 1, -1] * 10, -2048]
        orders = {"first to last": lhs, "large terms first": [2048, -2048, *lhs[1:-1]], "rotated": [*lhs[1:], 2048]}
        runs = [{"b": None, "order": name, "out": sum(terms)} for name, terms in orders.items()]
        doc = receipt(case(lhs, [1] * 32, [*runs, (4, 10), (31, INF)]))
        self.assertEqual(abp.check(doc)["findings"], [])
        doc["cases"][0]["runs"][1]["out"] = 8
        self.assertEqual(kinds(abp.check(doc)), ["order"])


class MeasuredOnM1(unittest.TestCase):
    """The outputs of an M1 under Linux: 126 as 256 terms in five K orders, small products, sums at the edge of the range,
    and a whole matmul. Three calls of each program gave the same bits."""

    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).parent / "fixtures/ane/binary-point-m1.json"
        cls.doc = json.loads(cls.path.read_text())

    def test_the_engine_adds_as_modeled(self):
        report = abp.check(self.doc)
        self.assertEqual(kinds(report), ["no-setting"])
        self.assertEqual(verdicts(report)["cancels to 126", 20], "overflow-zero")
        self.assertEqual(verdicts(report)["cancels to 126", 16], "exact")

    def test_an_overflow_that_reads_as_0_is_a_finding_at_the_setting_in_use(self):
        report = abp.check(self.doc, use=20)
        details = [f["detail"] for f in report["findings"] if f.get("case") == "cancels to 126"]
        self.assertEqual(len(details), 5)
        self.assertIn("products of both signs overflow, which gives 0", details[0])

    def test_a_sum_in_the_middle_of_two_fp16_numbers_may_be_either(self):
        rows = verdicts(abp.check(self.doc))
        self.assertEqual((rows["-1024, -1024, -1", 16], rows["-1024, -1024, -1", 20]), ("exact", "overflow"))
        for out, kind in ((-2050, "exact"), (-2048, "exact"), (-2052, "unexplained"), (-2046, "unexplained")):
            self.assertEqual(verdicts(abp.check(receipt(case([-1024, -1024, -1], [1, 1, 1], [(16, out)]))))["c", 16], kind)

    def test_a_product_under_two_steps_may_be_dropped(self):
        """1.125 steps of 2^-16. An M1 and an M2 Max drop it: the exponents of its factors add up to -17."""
        def verdict(factor, out):
            return verdicts(abp.check(receipt(case([factor], [1.5 * 2.0 ** -9], [(16, out)]))))["c", 16]

        self.assertEqual(verdict(1.5 * 2.0 ** -8, 0), "rounded")
        self.assertEqual(verdict(-1.5 * 2.0 ** -8, 0), "rounded")
        self.assertEqual(verdict(1.5 * 2.0 ** -7, 0), "unexplained")  # 2.25 steps

    def test_a_0_without_overflow_on_both_sides_stays_unexplained(self):
        self.assertEqual(kinds(abp.check(receipt(case([2048, 1], [1, 1], [(20, 0), (4, 2048)])))), ["unexplained"])

    def test_two_runs_of_one_k_order_differ_even_when_it_is_not_the_first(self):
        """At a B where the K order may move the sum, two runs of another order that disagree are still a repeat."""
        lhs, rhs = [2048, -2048, 1024, -1024, 1.0], [1, 1, 1, 1, 2.0 ** -11]
        runs = [(20, INF), (16, 2.0 ** -11), (4, 0.0),
                {"b": 20, "order": "big first", "out": INF},
                {"b": 20, "order": "small first", "out": 2.0 ** -11},
                {"b": 16, "order": "small first", "out": 2.0 ** -11},
                {"b": 4, "order": "small first", "out": 0.0},
                {"b": 20, "order": "small first", "out": -INF}]
        report = abp.check(receipt(case(lhs, rhs, runs)))
        self.assertEqual([(f["kind"], f.get("b")) for f in report["findings"]], [("repeat", 20)])
        self.assertIn("two runs of the K order small first differ", report["findings"][0]["detail"])

    def test_the_error_of_the_matmul_against_double_precision(self):
        report = abp.check(self.doc, use=16, max_error=3e-4)
        self.assertNotIn("error", kinds(report))
        rows = {r["b"]: r for r in report["matmul"]["runs"]}
        self.assertEqual(rows[None]["error"], rows[16]["error"])
        self.assertEqual([f"{rows[b]['error']:.3e}" for b in (4, 16, 20)], ["5.290e-01", "2.218e-04", "2.120e-04"])
        self.assertEqual((rows[4]["lost"], rows[31]["overflow"], rows[31]["error"]), (10, 158, None))
        for use, limit, expected in ((8, 3e-4, "the relative error is 0.0287"), (31, 3e-4, "158 outputs overflow"),
                                     (None, 1e-4, "with the compiler's choice, the relative error is 0.000222")):
            details = [f["detail"] for f in abp.check(self.doc, use=use, max_error=limit)["findings"] if f["kind"] == "error"]
            self.assertEqual(len(details), 1)
            self.assertIn(expected, details[0])
        self.assertIn("error-not-run", kinds(abp.check(self.doc, use=5, max_error=1)))

    def test_the_command_and_the_screen_show_it(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            main(["ane-binary-point", str(self.path), "--use", "8", "--max-error", "0.001"])
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("B=20: 0.000212, 1 times that", out.getvalue())
        (page,) = gui.rendered([json.loads(json.dumps(abp.check(self.doc, use=8, max_error=1e-3), allow_nan=False))])
        self.assertEqual(page.count("OVER THE LIMIT"), 1)
        self.assertIn("0 after overflow both ways", page)
        self.assertNotIn("undefined", page)

    def test_out_of_range_json_integers_name_the_output_field(self):
        oversized = 10 ** 400
        cases = receipt(case([1], [1], [(4, oversized)]))
        matmul = {"reference": [1, 2], "runs": [{"b": 16, "out": [1, -oversized]}]}
        for doc, field in ((cases, "cases[0].runs[0].out"),
                           (receipt(*means(), matmul=matmul), "matmul.runs[0].out[1]")):
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as stop:
                    abp.check(doc)
                self.assertIn(field, str(stop.exception))
                self.assertIn("too large", str(stop.exception))


    def test_a_bad_matmul_is_refused(self):
        good = {"reference": [1, 2], "runs": [{"b": 16, "out": [1, 2]}]}
        abp.check(receipt(*means(), matmul=good, max_error=0))
        for matmul in ({**good, "reference": [0, 0]}, {**good, "reference": [1e6, 1]}, {**good, "runs": []},
                       {**good, "runs": good["runs"] * 2}, {**good, "runs": [{"b": 16, "out": [1]}]},
                       {**good, "runs": [{"b": 16, "out": [1, None]}]}, {**good, "runs": [{"b": 3, "out": [1, 2]}]}):
            with self.assertRaises(ValueError):
                abp.check(receipt(*means(), matmul=matmul))
        for options in ({"max_error": -1}, {"max_error": INF}):
            with self.assertRaises(ValueError):
                abp.check(receipt(*means(), matmul=good), **options)
        with self.assertRaisesRegex(ValueError, "needs a matmul"):
            abp.check(receipt(*means()), max_error=1)


class Toy(unittest.TestCase):
    def random_case(self, rng, name, bits, **options):
        k = rng.choice((1, 4, 33, 128))
        lhs = [half(rng.uniform(-4, 4)) for _ in range(k)]
        rhs = [half(rng.uniform(-1, 1) * 2.0 ** -rng.randint(0, 12)) for _ in range(k)]
        order = rng.sample(range(k), k)
        return case(lhs, rhs, [run for b in bits for run in (
            {"b": b, "out": toy(lhs, rhs, b, **options)}, {"b": b, "order": "shuffled", "out": toy(lhs, rhs, b, order=order, **options)})], name)

    def test_an_accumulator_that_works_is_never_called_faulty(self):
        rng = random.Random(334)
        seen = set()
        for i in range(150):
            report = abp.check(receipt(self.random_case(rng, f"r{i}", range(4, 32), nearest=i % 2 == 0)))
            self.assertLessEqual(set(kinds(report)), {"no-setting", "cannot-show"}, report["findings"])
            seen |= set(verdicts(report).values())
        self.assertEqual(seen, {"exact", "rounded", "overflow"})

    def test_an_engine_that_ignores_the_setting_is_found(self):
        report = abp.check(receipt(*means(first=((4, 0.0625), (6, 0.0625), (31, 0.0625)), second=((4, 1), (6, 1), (31, 1)))))
        self.assertEqual([(f["kind"], f["case"], f["b"]) for f in report["findings"]],
                         [("ignored", "sixteenths", 4), ("ignored", "ones", 31)])
        self.assertEqual(report["exact"], [6])

    def test_a_setting_applied_as_another_one_is_unexplained(self):
        lhs, rhs = [0.0625] * 3 + [1], [0.25] * 3 + [0.5]
        wrong = toy(lhs, rhs, 4)
        self.assertNotEqual(wrong, toy(lhs, rhs, 6))
        report = abp.check(receipt(case(lhs, rhs, [(4, wrong), (6, wrong)])))
        self.assertEqual([(f["kind"], f.get("b")) for f in report["findings"]], [("unexplained", 6), ("no-setting", None)])

    def test_nan_and_an_overflow_that_cannot_be_are_unexplained(self):
        for out in (math.nan, INF, -INF):
            with self.subTest(out=out):
                self.assertIn("unexplained", kinds(abp.check(receipt(case([0.0625] * 4, [0.25] * 4, [(4, 0), (6, out)])))))

    def test_terms_that_cancel_may_overflow_on_the_way(self):
        """At B=31 the sum is 0.25, and the products reach 1 before they cancel: both outputs are possible."""
        lhs = [0.75, 0.75, -0.75, -0.5]
        self.assertEqual(toy(lhs, [1] * 4, 31), INF)
        for out in (0.25, INF):
            report = abp.check(receipt(case(lhs, [1] * 4, [(4, 0.25), (31, out)])))
            self.assertNotIn("unexplained", kinds(report))
            self.assertEqual(report["cases"][0]["runs"][1]["overflow"], "possible")
        both = [(4, 0.25), {"b": 31, "out": INF}, {"b": 31, "order": "pairs", "out": 0.25}]
        self.assertNotIn("order", kinds(abp.check(receipt(case(lhs, [1] * 4, both)))))

    def test_another_order_must_give_the_same_sum_when_nothing_can_overflow(self):
        runs = [(4, 0), (6, 0.0625), {"b": 6, "order": "reversed", "out": 0.046875}]
        report = abp.check(receipt(case([0.0625] * 4, [0.25] * 4, runs)))
        self.assertIn("order", kinds(report))
        self.assertIn("the K order reversed gives 0.046875", " ".join(f["detail"] for f in report["findings"]))

    def test_two_runs_of_one_order_that_differ(self):
        self.assertEqual(kinds(abp.check(receipt(case([0.0625] * 4, [0.25] * 4, [(4, 0), (6, 0.0625), (None, 0.0625), (None, 0)])))),
                         ["repeat"])


class Gate(unittest.TestCase):
    def test_a_loss_is_a_finding_only_at_the_setting_in_use(self):
        doc = receipt(*means())
        self.assertEqual(abp.check(doc, use=6)["findings"], [])
        (low,) = abp.check(doc, use=4)["findings"]
        self.assertEqual((low["kind"], low["case"]), ("setting", "sixteenths"))
        self.assertIn("the exact sum is 0.0625, and the accumulator rounds 4 products, 4 of them to zero", low["detail"])
        (high,) = abp.check({**doc, "use": 31})["findings"]
        self.assertIn("the output is inf: the sum overflows the accumulator", high["detail"])
        self.assertEqual(abp.check({**doc, "use": 31}, use=6)["use"], 6)

    def test_the_setting_in_use_must_be_in_each_case(self):
        self.assertEqual(kinds(abp.check(receipt(*means()), use=20)), ["setting-not-run"] * 2)

    def test_a_sweep_that_cannot_show_an_ignored_setting_is_refused(self):
        flat = case([1, 2], [1, 1], [(4, 3), (6, 3)])
        self.assertEqual(kinds(abp.check(receipt(flat))), ["cannot-show"])
        self.assertEqual(kinds(abp.check(receipt(flat, case([0.0625] * 4, [0.25] * 4, [(4, 0), (6, 0.0625)], "d")))), [])

    def test_no_setting_is_exact_everywhere_or_none_was_run_everywhere(self):
        self.assertEqual(kinds(abp.check(receipt(*means(first=((4, 0),), second=((4, 1),))))), ["no-setting"])
        self.assertEqual(kinds(abp.check(receipt(*means(first=((4, 0),), second=((6, 1),))))), ["no-sweep"])
        self.assertEqual(kinds(abp.check(receipt(case([1], [1], [(None, 1)])))), ["no-sweep"])

    def test_the_choice_of_the_compiler_has_no_limits(self):
        report = abp.check(receipt(case([0.0625] * 4, [0.25] * 4, [(4, 0), (6, 0.0625), (None, 0)])))
        self.assertEqual((report["findings"], report["cases"][0]["runs"][2]["verdict"]), ([], "other"))
        self.assertIsNone(report["cases"][0]["runs"][2]["overflow"])

    def test_the_sum_is_rounded_to_fp16_once(self):
        rng = random.Random(5)
        for _ in range(2000):
            units = rng.getrandbits(rng.randint(1, 63)) * rng.choice((-1, 1))
            exact = Fraction(units, 2 ** 48)
            got = abp._half(units)
            if math.isinf(got):
                self.assertGreaterEqual(abs(exact), 65520)
                continue
            step = Fraction(2) ** max(-24, math.frexp(got)[1] - 11)
            self.assertLessEqual(abs(Fraction(got) - exact), step / 2)
        tie = (2 ** 11 + 1) << 53  # halfway between two fp16 numbers; one more unit rounds up
        self.assertEqual(abp._half((tie >> 11) + 1), half(math.nextafter(float(Fraction(tie >> 11, 2 ** 48)), INF)))

    def test_bad_input_is_refused(self):
        good = case([1], [1], [(4, 1)])
        for doc, message in (
                (receipt({**good, "lhs": [0.1]}), "is not an fp16 number"), (receipt({**good, "lhs": [1e9]}), "is not an fp16 number"),
                (receipt({**good, "lhs": []}), "non-empty list"), (receipt({**good, "lhs": [True]}), "expected a finite number"),
                (receipt({**good, "rhs": [1, 1]}), "lhs has 1 factors and rhs has 2"), (receipt({**good, "runs": []}), "non-empty list"),
                (receipt(case([1], [1], [(3, 1)])), "from 4 to 31"), (receipt(case([1], [1], [(32, 1)])), "from 4 to 31"),
                (receipt(case([1], [1], [(True, 1)])), "from 4 to 31"), (receipt(case([1], [1], [(4, "1")])), "expected a number"),
                (receipt(case([65504, 65504], [1, 1], [(4, INF)])), "does not fit in fp16"), (receipt(good, good), "id"),
                (receipt(good, use=3), "use: expected"), ({**receipt(good), "schema": "x"}, "schema must be"), ([], "receipt")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, re.escape(message)):
                abp.check(doc)

    def test_the_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(json.dumps(receipt(*means())))
            for arguments, code, text in ((["--use", "6"], 0, "1 of 3 settings give the exact sum in every case (fractional bits: 6)"),
                                          (["--use", "31"], 1, "FINDING setting: ones"), (["--use", "3"], 2, "")):
                out = io.StringIO()
                with self.subTest(arguments), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    try:
                        main(["ane-binary-point", str(path), *arguments])
                        got = 0
                    except SystemExit as stop:
                        got = stop.code
                    self.assertEqual(got, code)
                    self.assertIn(text, out.getvalue())


class Screen(unittest.TestCase):
    finish = gui.Runner.finish

    def test_no_option_is_folded_away_and_the_report_has_a_view(self):
        ((card,),) = [s["cards"] for s in app_binary_point.SCREENS]
        self.assertEqual(set(card["fields"]), set(app_tools.options(dict(app_tools.leaves(build_parser()))[card["command"]])))
        self.assertIn(f"RENDER['{abp.REPORT_SCHEMA.rsplit('/', 1)[0]}']=", app_screens.scripts())

    def test_the_form_gives_the_report_of_the_command_line(self):
        with gui.served() as (app, port):
            self.assertIn("binary-point", [s["id"] for s in gui.call(port, "/api/tools")[1]["screens"]])
            app.tools.folder.mkdir(parents=True, exist_ok=True)
            (app.tools.folder / "r.json").write_text(json.dumps(receipt(*means())))
            for use, code in (("6", 0), ("31", 1), ("40", 2)):
                form = {"command": "ane-binary-point", "values": {"path": "r.json", "--use": use, "--json": True}}
                status, job = gui.call(port, "/api/tools/run", form, {"X-Coreglass-Key": app.key})
                self.assertEqual(status, 200, job)
                done = self.finish(app, job["id"])
                with self.subTest(use=use):
                    self.assertEqual(done["code"], code, done["errors"])
                    if code < 2:
                        self.assertEqual(done["json"], abp.check(receipt(*means()), use=int(use)))


@unittest.skipUnless(shutil.which("node"), "node runs the script of the page")
class View(unittest.TestCase):
    def page(self, report):
        (page,) = gui.rendered([json.loads(json.dumps(report, allow_nan=False))])
        shown = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))
        for finding in report["findings"]:
            self.assertIn(finding["detail"], shown)
            self.assertLess(page.index(f"<b>{finding['kind']}</b>"), page.index("<table"))
        for broken in ("NaN", "undefined", "null", "[object", "–"):
            self.assertNotIn(broken, shown)
        tiles = re.findall(r'<div class="res ?(warn)?"><b>(.*?)</b>', page)
        return shown, tiles, [html.unescape(t) for t in re.findall(r'<td class="hot">(.*?)</td>', page)]

    def test_a_sweep_without_a_fault_marks_nothing(self):
        shown, tiles, hot = self.page(abp.check(receipt(*means()), use=6))
        self.assertEqual((tiles, hot), ([("", "1 of 3"), ("", "0")], []))
        self.assertIn("fractional bits that give the exact sum in every case: 6", shown)
        self.assertIn("limits modeled: steps of 2^-B", shown)

    def test_a_loss_is_marked_only_at_the_setting_in_use(self):
        doc = receipt(*means())
        self.assertEqual(self.page(abp.check(doc))[2], [])
        self.assertEqual(self.page(abp.check(doc, use=4))[1:], ([("", "1 of 3"), ("warn", "1")], ["products rounded, IN USE"]))
        self.assertEqual(self.page(abp.check(doc, use=31))[2], ["overflow, IN USE"])

    def test_an_ignored_and_an_unexplained_setting_are_marked(self):
        doc = receipt(*means(first=((4, 0.0625), (6, 0.5), (31, 0.0625)), second=((4, 1), (None, 1), (6, 1), (31, 1))))
        for use in (None, 4):
            shown, _, hot = self.page(abp.check(doc, use=use))
            self.assertEqual(hot, ["SETTING IGNORED", "UNEXPLAINED", "SETTING IGNORED"])
        self.assertIn("the compiler's choice", shown)

    def test_no_exact_setting_marks_the_first_tile_and_markup_is_text(self):
        bad = "<img src=x onerror=alert(1)>"
        report = abp.check({**receipt(case([0.0625] * 4, [0.25] * 4, [(4, 0)], bad)), "engine": bad, "chip": bad})
        (page,) = gui.rendered([report])
        self.assertNotIn("<img", page)
        self.assertEqual(self.page(report)[1], [("warn", "0 of 1"), ("warn", "1")])


if __name__ == "__main__":
    unittest.main()
