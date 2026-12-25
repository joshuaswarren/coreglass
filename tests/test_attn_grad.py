"""attn-grad: a toy attention whose two faults the Workbook #335 gate must name."""

import io
import json
import math
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import attn_grad as ag

DIM, ITEM = 4, 8  # values in a row, bytes in a value


class ToyAttention:
    """One head of attention over rows kept in flat buffers, and its backward pass.

    `fused` works one query at a time. Without it the pass builds the scores and the weights of every query first,
    as an unfused graph does. `double_offset` is the fault of ml-explore/mlx#5223: the start of a row in a view is
    found by adding the offset of the view to a position that already has it. `peak` is the most values held at
    once.
    """

    def __init__(self, fused=True, double_offset=False):
        self.fused, self.double_offset, self.peak = fused, double_offset, 0

    def rows(self, buf, offset, count):
        starts = [offset + t * DIM + (offset if self.double_offset else 0) for t in range(count)]
        if starts[-1] + DIM > len(buf):
            raise IndexError(f"row at {starts[-1]} is past a buffer of {len(buf)} values")
        return [buf[start:start + DIM] for start in starts]

    @staticmethod
    def scores(query, keys):
        return [math.fsum(a * b for a, b in zip(query, key, strict=True)) / math.sqrt(DIM) for key in keys]

    @staticmethod
    def weights(scores):
        raw = [math.exp(s - max(scores)) for s in scores]
        return [r / math.fsum(raw) for r in raw]

    def forward(self, q, k, v):
        return [[math.fsum(w * row[d] for w, row in zip(self.weights(self.scores(query, k)), v, strict=True))
                 for d in range(DIM)] for query in q]

    def backward(self, q, k, v, cot):
        """Gradients of sum(out * cot) with respect to q, k and v, each as a flat list."""
        dq, dk, dv = ([[0.0] * DIM for _ in rows] for rows in (q, k, v))
        table = None
        if not self.fused:
            every = [self.scores(query, k) for query in q]
            table = [self.weights(row) for row in every]
        self.peak = max(self.peak, sum(map(len, (q, k, v, cot, dq, dk, dv))) * DIM
                        + 2 * len(k) * (1 if self.fused else len(q)))
        for i, query in enumerate(q):
            w = table[i] if table else self.weights(self.scores(query, k))
            pull = [math.fsum(a * b for a, b in zip(cot[i], row, strict=True)) for row in v]
            mean = math.fsum(a * b for a, b in zip(w, pull, strict=True))
            for j, key in enumerate(k):
                ds = w[j] * (pull[j] - mean) / math.sqrt(DIM)
                for d in range(DIM):
                    dv[j][d] += w[j] * cot[i][d]
                    dq[i][d] += ds * key[d]
                    dk[j][d] += ds * query[d]
        return {name: [x for row in rows for x in row] for name, rows in (("q", dq), ("k", dk), ("v", dv))}

    def grads(self, bufs, batch, length):
        """Gradients for one batch of `bufs`, read as a view that starts at that batch."""
        q, k, v, cot = (self.rows(bufs[name], batch * length * DIM, length) for name in ("q", "k", "v", "cot"))
        return self.backward(q, k, v, cot)


def data(batches, length, seed=0):
    rng = random.Random(seed)
    return {name: [rng.gauss(0, 1) for _ in range(batches * length * DIM)] for name in ("q", "k", "v", "cot")}


def cut(bufs, batch, length):
    """A copy of one batch that starts its own buffers."""
    return {name: buf[batch * length * DIM:(batch + 1) * length * DIM] for name, buf in bufs.items()}


def peak_bytes(length, **fault):
    engine = ToyAttention(**fault)
    engine.grads(data(1, length), 0, length)
    return engine.peak * ITEM


def toy_sweep(short=8, long=64, **fault):
    return {"id": f"L{short}-{long}", "batch": 1, "heads": 1, "itemsize": ITEM,
            **{end: {"q_len": n, "k_len": n, "peak_bytes": peak_bytes(n, **fault)}
               for end, n in (("short", short), ("long", long))}}


def toy_slices(views=(0, 1, 2), batches=5, length=6, **fault):
    bufs = data(batches, length, seed=1)
    return [{"id": f"b{b}", "offset": b * length * DIM,
             "grads": {name: {"copy": copy, "view": view[name]}
                       for name, copy in ToyAttention(**fault).grads(cut(bufs, b, length), 0, length).items()}}
            for b in views for view in [ToyAttention(**fault).grads(bufs, b, length)]]


def receipt(sweeps, slices, **extra):
    return {"schema": ag.SCHEMA, "engine": "toy", "sweeps": sweeps, "slices": slices, **extra}


def kinds(report):
    return [f["kind"] for f in report["findings"]]


def grad(copy, view, **extra):
    return {"q": {"copy": list(copy), "view": list(view), **extra}}


SWEEP = {"id": "s", "batch": 1, "heads": 8, "itemsize": 2,
         "short": {"q_len": 4096, "k_len": 4096, "peak_bytes": 100 * 2 ** 20},
         "long": {"q_len": 16384, "k_len": 16384, "peak_bytes": 400 * 2 ** 20}}  # one score matrix: 4 GiB
SLICE = {"id": "b1", "offset": 24, "grads": grad([1.0, -2.0, 0.5], [1.0, -2.0, 0.5])}


class Toy(unittest.TestCase):
    def test_the_backward_pass_is_the_gradient_of_the_forward_pass(self):
        engine, bufs = ToyAttention(), data(1, 5)
        q, k, v, cot = (engine.rows(bufs[name], 0, 5) for name in ("q", "k", "v", "cot"))
        grads = engine.backward(q, k, v, cot)

        def loss():
            return math.fsum(a * b for out, c in zip(engine.forward(q, k, v), cot, strict=True)
                             for a, b in zip(out, c, strict=True))

        for name, rows in (("q", q), ("k", k), ("v", v)):
            for row, d in ((0, 0), (2, 3), (4, 1)):
                keep = rows[row][d]
                rows[row][d] = keep + 1e-6
                up = loss()
                rows[row][d] = keep - 1e-6
                down = loss()
                rows[row][d] = keep
                self.assertAlmostEqual(grads[name][row * DIM + d], (up - down) / 2e-6, places=6)

    def test_the_unfused_pass_gives_the_same_gradients_and_holds_two_score_matrices(self):
        bufs = data(1, 16)
        fused, unfused = ToyAttention(), ToyAttention(fused=False)
        self.assertEqual(fused.grads(bufs, 0, 16), unfused.grads(bufs, 0, 16))
        self.assertEqual(unfused.peak - fused.peak, 2 * 16 * 16 - 2 * 16)


class Sweep(unittest.TestCase):
    def test_the_fused_toy_grows_as_the_lengths_do(self):
        result = ag.sweep(toy_sweep(), "s")
        self.assertEqual((result["verdict"], result["excess_bytes"], result["ratio"]), ("linear", 0.0, 8.0))
        self.assertEqual(result["score_bytes"], 64 * 64 * ITEM)

    def test_the_unfused_toy_is_caught_with_the_matrices_it_holds(self):
        report = ag.check(receipt([toy_sweep(fused=False)], toy_slices()))
        self.assertEqual(kinds(report), ["score-matrix"])
        self.assertAlmostEqual(report["sweeps"][0]["matrices"], 2.0)
        self.assertIn("L8-64: from 8x8 to 64x64 the peak grows 56.0 KiB more than the lengths do, and one score "
                      "matrix at the long length is 32.0 KiB: the backward pass holds at least 2.0 of them",
                      report["findings"][0]["detail"])

    def test_lengths_too_short_to_tell_are_refused(self):
        report = ag.check(receipt([toy_sweep(8, 16)], toy_slices()))
        self.assertEqual(kinds(report), ["too-short"])
        self.assertIn("the short run holds 1.9 KiB and one score matrix at the long length is 2.0 KiB",
                      report["findings"][0]["detail"])
        # a pass that holds score matrices shows even there
        self.assertEqual(ag.sweep(toy_sweep(8, 16, fused=False), "s")["verdict"], "score-matrix")

    def test_the_limit_is_half_a_score_matrix_of_growth(self):
        per_matrix = 4 * 2 ** 30 * 0.75  # what one score matrix adds over a 4x sweep
        for extra, verdict in ((0, "linear"), (per_matrix / 2 - 1, "linear"), (per_matrix / 2, "score-matrix"),
                               (6 * per_matrix, "score-matrix")):
            with self.subTest(extra=extra):
                row = {**SWEEP, "long": {**SWEEP["long"], "peak_bytes": 400 * 2 ** 20 + int(extra)}}
                self.assertEqual(ag.sweep(row, "s")["verdict"], verdict)
        # fixed overhead in both runs lowers the excess; it never makes a finding
        padded = {**SWEEP, "short": {**SWEEP["short"], "peak_bytes": 500 * 2 ** 20},
                  "long": {**SWEEP["long"], "peak_bytes": 800 * 2 ** 20}}
        self.assertEqual(ag.sweep(padded, "s")["verdict"], "linear")
        self.assertLess(ag.sweep(padded, "s")["excess_bytes"], 0)
        # and a short run that holds more than a third of the limit cannot clear the sweep
        heavy = {**SWEEP, "short": {**SWEEP["short"], "peak_bytes": 2 ** 29 + 1},
                 "long": {**SWEEP["long"], "peak_bytes": 4 * (2 ** 29 + 1)}}
        self.assertEqual(ag.sweep(heavy, "s")["verdict"], "too-short")

    def test_overhead_never_clears_a_pass_that_holds_a_score_matrix(self):
        """Peaks of fixed overhead, a part that grows with the length, and 0, 1 or 3 score matrices."""
        rng, seen = random.Random(7), set()
        for _ in range(2000):
            short, ratio = rng.choice((256, 1024, 4096)), rng.choice((2, 4, 8))
            cell, fixed, per_row = rng.choice((2, 4, 16, 32)), rng.randrange(1, 2 ** 28), rng.randrange(1, 2 ** 16)
            for matrices in (0, 1, 3):
                short_peak, long_peak = (fixed + per_row * n + matrices * cell * n * n for n in (short, short * ratio))
                result = ag.sweep({"id": "s", "batch": 1, "heads": 1, "itemsize": cell,
                                   "short": {"q_len": short, "k_len": short, "peak_bytes": short_peak},
                                   "long": {"q_len": short * ratio, "k_len": short * ratio, "peak_bytes": long_peak}},
                                  "s")
                seen.add((matrices, result["verdict"]))
                self.assertNotEqual(result["verdict"], "linear" if matrices else "score-matrix")
                if result["verdict"] == "score-matrix":
                    self.assertLessEqual(result["matrices"], matrices + 1e-9)
        self.assertEqual(seen, {(0, "linear"), (0, "too-short"), (1, "score-matrix"), (1, "too-short"),
                                (3, "score-matrix"), (3, "too-short")})

    def test_distinct_large_lengths_do_not_round_to_a_zero_growth_interval(self):
        short, long = 2 ** 53, 2 ** 53 + 1
        row = {"id": "adjacent", "batch": 1, "heads": 1, "itemsize": 1,
               "short": {"q_len": short, "k_len": short, "peak_bytes": short},
               "long": {"q_len": long, "k_len": long, "peak_bytes": long}}
        result = ag.sweep(row, "s")
        self.assertEqual((result["verdict"], result["excess_bytes"], result["matrices"]), ("linear", 0, 0))

    def test_queries_and_keys_may_differ_when_they_grow_together(self):
        row = {**SWEEP, "short": {"q_len": 1024, "k_len": 4096, "peak_bytes": 50 * 2 ** 20},
               "long": {"q_len": 4096, "k_len": 16384, "peak_bytes": 200 * 2 ** 20}}
        self.assertEqual(ag.sweep(row, "s")["score_bytes"], 8 * 2 * 4096 * 16384)


class Slices(unittest.TestCase):
    def test_the_honest_toy_passes(self):
        report = ag.check(receipt([toy_sweep()], toy_slices()))
        self.assertTrue(report["ok"], report["findings"])
        self.assertEqual([s["offset"] for s in report["slices"]], [0, 24, 48])
        self.assertEqual({g["outside"] for s in report["slices"] for g in s["grads"].values()}, {0})
        text = ag.describe(report)
        self.assertIn("toy: 1 of 1 length sweeps show a backward pass that holds no score matrix", text)
        self.assertIn("L8-64: 8x8 to 64x64, peak 1.9 KiB to 15.0 KiB, no more than the lengths grow; one score "
                      "matrix at the long length is 32.0 KiB", text)
        self.assertIn("9 of 9 gradients of a batch slice match the copy's (the same numbers), at offsets 0, 24, 48",
                      text)
        self.assertIn("no second run of a copy", text)

    def test_an_offset_applied_twice_is_caught_and_the_batch_it_read_is_named(self):
        report = ag.check(receipt([toy_sweep()], toy_slices(double_offset=True)))
        self.assertEqual(kinds(report), ["slice-mismatch"] * 6)  # q, k and v of b1 and of b2; b0 starts at 0
        self.assertEqual([(f["slice"], f["grad"]) for f in report["findings"][:3]],
                         [("b1", "q"), ("b1", "k"), ("b1", "v")])
        self.assertIn("b1.q: the view at offset 24 differs from its copy in 24 of 24 values, first at value 0",
                      report["findings"][0]["detail"])
        self.assertIn("; it is the gradient of the copy of b2", report["findings"][0]["detail"])
        self.assertEqual(report["slices"][1]["grads"]["v"]["equals"], "b2")
        self.assertIsNone(report["slices"][2]["grads"]["q"]["equals"])  # b2 read b4, which the receipt does not have
        self.assertEqual(report["slices"][0]["grads"]["q"]["outside"], 0)

    def test_the_fault_reads_past_the_buffer_in_the_last_batches(self):
        with self.assertRaises(IndexError):
            toy_slices(views=(3,), double_offset=True)

    def test_views_that_all_start_at_zero_prove_nothing(self):
        report = ag.check(receipt([toy_sweep()], toy_slices(views=(0,), double_offset=True)))
        self.assertEqual(kinds(report), ["no-offset"])
        self.assertEqual(report["slices"][0]["grads"]["q"]["outside"], 0)

    def test_the_default_is_the_same_numbers_and_a_tolerance_is_a_fraction_of_the_largest(self):
        doc = receipt([SWEEP], [{**SLICE, "grads": grad([1.0, -2.0, 0.5], [1.0, -2.0, 0.5004])}])
        report = ag.check(doc)
        self.assertEqual(kinds(report), ["slice-mismatch"])
        self.assertIn("differs from its copy in 1 of 3 values, first at value 2, by up to 0.0004",
                      report["findings"][0]["detail"])
        self.assertFalse(ag.check(doc, tol=1e-4)["ok"])  # 0.0002 allowed
        self.assertTrue(ag.check(doc, tol=3e-4)["ok"])  # 0.0006 allowed
        self.assertTrue(ag.check({**doc, "tolerance": 3e-4})["ok"])
        self.assertFalse(ag.check({**doc, "tolerance": 3e-4}, tol=0)["ok"])
        self.assertIn("(within 0.0003 of its largest)", ag.describe(ag.check(doc, tol=3e-4)))

    def test_a_gradient_that_is_not_finite_is_a_finding_under_any_tolerance(self):
        for copy, view in (([1.0, 2.0], [1.0, float("nan")]), ([1.0, float("inf")], [1.0, float("inf")]),
                           ([float("nan"), 2.0], [float("nan"), 2.0])):
            with self.subTest(view=view):
                report = ag.check(receipt([SWEEP], [{**SLICE, "grads": grad(copy, view)}]), tol=1e9)
                self.assertEqual(kinds(report), ["slice-mismatch"])
                json.dumps(report, allow_nan=False)

    def test_a_nonfinite_gradient_still_fails_when_the_tolerance_scale_overflows(self):
        for view in (float("inf"), -1e308):
            with self.subTest(view=view):
                doc = receipt([SWEEP], [{**SLICE, "grads": grad([1e308], [view])}])
                report = ag.check(doc, tol=2)
                self.assertEqual(kinds(report), ["slice-mismatch"])
                json.dumps(report, allow_nan=False)

    def test_two_runs_of_the_copy_that_differ_are_the_finding(self):
        doc = receipt([SWEEP], [{**SLICE, "grads": grad([1.0, 2.0], [1.0, 2.0], again=[1.0, 2.5])}])
        report = ag.check(doc)
        self.assertEqual(kinds(report), ["copy-unstable"])
        self.assertIn("b1.q: two runs of the copy differ at value 1", report["findings"][0]["detail"])
        doc["slices"][0]["grads"]["q"]["again"] = [1.0, 2.0]
        steady = ag.check(doc)
        self.assertTrue(steady["ok"])
        self.assertNotIn("no second run of a copy", ag.describe(steady))

    def test_unstable_copy_controls_cannot_identify_a_slice_offset_fault(self):
        for unstable in ("b1", "b2"):
            slices = [
                {"id": "b1", "offset": 8, "grads": grad([1.0, 2.0], [3.0, 4.0])},
                {"id": "b2", "offset": 16, "grads": grad([3.0, 4.0], [3.0, 4.0])},
            ]
            row = next(s for s in slices if s["id"] == unstable)
            row["grads"]["q"]["again"] = [5.0, 6.0]
            report = ag.check(receipt([SWEEP], slices))
            with self.subTest(unstable=unstable):
                got = report["slices"][0]["grads"]["q"]
                self.assertEqual((got["first"], got["outside"], got["equals"]), (0, 2, None))
                self.assertFalse(report["ok"])
                self.assertEqual(kinds(report).count("copy-unstable"), 1)
                self.assertEqual(kinds(report).count("slice-mismatch"), int(unstable == "b2"))
                self.assertNotIn("it is the gradient of the copy of", ag.describe(report))


    def test_a_view_is_not_matched_to_a_copy_of_another_input(self):
        slices = [{"id": "b1", "offset": 8, "grads": {"q": {"copy": [1.0, 2.0], "view": [3.0, 4.0]}}},
                  {"id": "b2", "offset": 16, "grads": {"k": {"copy": [3.0, 4.0], "view": [3.0, 4.0]}}}]
        report = ag.check(receipt([SWEEP], slices))
        self.assertEqual(kinds(report), ["slice-mismatch"])
        self.assertIsNone(report["slices"][0]["grads"]["q"]["equals"])


class Cli(unittest.TestCase):
    def run_cli(self, doc, *argv):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    cli.main(["attn-grad", str(path), *argv])
                    code = 0
                except SystemExit as exc:
                    code = exc.code or 0
        return code, out.getvalue() + err.getvalue()

    def test_exit_codes(self):
        good = receipt([toy_sweep()], toy_slices())
        self.assertEqual(self.run_cli(good)[0], 0)
        report = json.loads(self.run_cli(good, "--json")[1])
        self.assertEqual((report["schema"], report["prov"], report["ok"]), (ag.REPORT_SCHEMA, "measured", True))
        self.assertEqual(self.run_cli(receipt([toy_sweep(fused=False)], toy_slices()))[0], 1)
        code, out = self.run_cli(receipt([toy_sweep()], toy_slices(double_offset=True)))
        self.assertEqual(code, 1)
        self.assertIn("FINDING slice-mismatch: b1.q", out)
        near = receipt([SWEEP], [{**SLICE, "grads": grad([1.0, -2.0], [1.0, -2.0002])}])
        self.assertEqual(self.run_cli(near)[0], 1)
        self.assertEqual(self.run_cli(near, "--tol", "0.001")[0], 0)

    def test_bad_receipts_exit_2(self):
        def sweep(**changes):
            return receipt([{**SWEEP, **changes}], [SLICE])

        def sliced(**changes):
            return receipt([SWEEP], [{**SLICE, **changes}])

        for doc, message in (
                ("{", "Expecting"),
                ({"schema": "x", "engine": "e", "sweeps": [SWEEP], "slices": [SLICE]}, "schema must be"),
                ({"schema": ag.SCHEMA, "engine": "e", "sweeps": [SWEEP]}, "missing slices"),
                (receipt([], [SLICE]), "sweeps: expected a non-empty list"),
                (receipt([SWEEP], []), "slices: expected a non-empty list"),
                (receipt([SWEEP, SWEEP], [SLICE]), "ids must be unique"),
                (receipt([SWEEP], [SLICE], tolerance=-1), "expected 0 or more"),
                (sweep(heads=0), "sweeps[0].heads: expected a whole number of 1 or more"),
                (sweep(itemsize=2.0), "sweeps[0].itemsize: expected a whole number"),
                (sweep(short={"q_len": 4096, "k_len": 4096}), "sweeps[0].short: missing peak_bytes"),
                (sweep(long={**SWEEP["long"], "peak_bytes": 0}), "sweeps[0].long.peak_bytes: expected a whole"),
                (sweep(long={**SWEEP["long"], "peak_bytes": 10 ** 400}), "sweeps[0].long.peak_bytes: expected a whole"),
                (sweep(long=SWEEP["short"]), "must have more queries than the short run"),
                (sweep(long={**SWEEP["long"], "k_len": 8192}), "keys that grew by the same ratio"),
                (sliced(offset=-1), "slices[0].offset: expected a whole number of 0 or more"),
                (sliced(grads={}), "expected one gradient or more"),
                (sliced(grads={"q": {"copy": [1.0]}}), "slices[0].grads.q: missing view"),
                (sliced(grads=grad([], [])), "slices[0].grads.q.copy: expected a non-empty list of numbers"),
                (sliced(grads=grad([1.0], [True])), "slices[0].grads.q.view: expected a non-empty list of numbers"),
                (sliced(grads=grad([10 ** 400], [10 ** 400])), "numbers that a float can hold"),
                (sliced(grads=grad([1.0, 2.0], [1.0])), "expected one value for each value of the copy"),
                (sliced(grads=grad([1.0], [1.0], again=[1.0, 2.0])), "slices[0].grads.q.again: expected one value")):
            code, out = self.run_cli(doc)
            self.assertEqual(code, 2, out)
            self.assertIn(message, out)


if __name__ == "__main__":
    unittest.main()
