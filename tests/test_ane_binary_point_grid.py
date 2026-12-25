"""Finite ANEBinaryPoint outputs must fit both the accumulator grid and fp16."""
import math
import unittest

from coreglass import ane_binary_point as abp


def case(name, lhs, rhs, *outputs):
    return {"id": name, "lhs": lhs, "rhs": rhs,
            "runs": [{"b": b, "out": out} for b, out in outputs]}


def check(*cases):
    return abp.check({"schema": abp.SCHEMA, "engine": "synthetic", "chip": "synthetic", "cases": list(cases)})


class AccumulatorGrid(unittest.TestCase):
    def test_exact_but_off_grid_output_reveals_an_ignored_setting(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                # The product 3/64 fits fp16 but not the B=4 grid of 1/16.
                exact = sign * 3 / 64
                report = check(
                    case("grid", [sign * 3 / 16], [1 / 4], (4, exact), (6, exact)),
                    # An independent product makes the sweep discriminating even
                    # if the checker misses the off-grid result in the first case.
                    case("control", [1 / 16], [1 / 4], (4, 0), (6, 1 / 64)),
                )
                coarse, fine = report["cases"][0]["runs"]
                self.assertEqual((coarse["verdict"], coarse["exact_possible"]), ("ignored", False))
                self.assertEqual(fine["verdict"], "exact")
                self.assertEqual(report["exact"], [6])
                self.assertEqual([f["kind"] for f in report["findings"]], ["ignored"])
                self.assertFalse(report["ok"])

    def test_off_grid_wrong_answer_is_unexplained_but_grid_neighbors_are_legal(self):
        for sign in (1, -1):
            for out, verdict in ((0, "rounded"), (sign / 16, "rounded"), (sign / 32, "unexplained")):
                with self.subTest(sign=sign, out=out):
                    report = check(case("grid", [sign * 3 / 16], [1 / 4], (4, out), (6, sign * 3 / 64)))
                    self.assertEqual(report["cases"][0]["runs"][0]["verdict"], verdict)
                    self.assertEqual(report["ok"], verdict == "rounded")

    def test_fp16_midpoint_allows_either_neighbor_but_not_the_midpoint(self):
        for out, verdict in ((2048, "exact"), (2050, "exact"), (2049, "unexplained")):
            with self.subTest(out=out):
                # 2049 is on the fixed-point grid but is between fp16 values.
                report = check(case("tie", [2048, 1], [1, 1], (4, out), (6, 2048), (31, math.inf)))
                self.assertEqual(report["cases"][0]["runs"][0]["verdict"], verdict)
                self.assertEqual(report["cases"][0]["runs"][-1]["verdict"], "overflow")
                self.assertEqual(report["ok"], verdict == "exact")
