"""StreamingBottleneck vs NaiveBottleneck: exact report+waterfall parity.

The streaming engine must emit the identical bottleneck report for every
span shape the multi-pass baseline handles — pass splits, wait spans,
clock-free records, out-of-order arrivals, interleaved tracks.
"""
import random
import unittest

from coreglass.timeline_bottleneck import (
    NaiveBottleneck, StreamingBottleneck)

NAN = float("nan")
INF = float("inf")


def _run(cls, spans):
    f = cls()
    f.feed_many(spans)
    report = f.finish()
    waterfall = f.waterfall()
    return report, waterfall


def _parity(case, spans):
    nr, nw = _run(NaiveBottleneck, spans)
    sr, sw = _run(StreamingBottleneck, spans)
    case.assertEqual(sr, nr)
    case.assertEqual(sw, nw)
    return nr


def _corpus(seed=0, tracks=("gpu.0", "cpu.0"), n=400, passes=True,
            waits=True):
    """Seeded mixed corpus: dispatch bursts inside gpu.pass envelopes on
    the same lane, wait/idle spans, clock-free records."""
    rng = random.Random(seed)
    names = ["k.open", "k.close", "mm.quote", "arb.snap", "k.fast"]
    spans, t = [], 10_000_000
    for _ in range(n):
        track = rng.choice(tracks)
        if passes and rng.random() < 0.08:
            t0 = t
            pt = t0 + rng.randint(3_000_000, 50_000_000)
            spans.append((track, "gpu.pass", t0, pt - t0))
            for _ in range(rng.randint(2, 8)):
                d = rng.randint(50_000, 2_000_000)
                spans.append((track, rng.choice(names), t, d))
                t += d + rng.randint(0, 3_000_000)
            t = max(t, pt + rng.randint(1_000, 500_000))
        else:
            if waits and rng.random() < 0.1:
                name = rng.choice(("gpu.wait.lock", "gpu.idle"))
            else:
                name = rng.choice(names)
            d = rng.randint(10_000, 5_000_000)
            spans.append((track, name, t, d))
            t += d + rng.randint(0, 2_000_000)
    return spans


class XrayParityTest(unittest.TestCase):
    """The drop-in claim, tested where it counts: StreamingBottleneck's
    finish() must equal xray._spans_record on the same span list — the
    row schema (`label`, `factor`, `headroom_pct`), the embedded
    waterfall, and the stable tie order all come from xray's caller."""

    def _xray_parity(self, spans, **kw):
        from coreglass import xray
        want = xray._spans_record("metal-xray", "timeline", "bench",
                                  list(spans), **kw)
        for cls in (NaiveBottleneck, StreamingBottleneck):
            f = cls(**{"top": kw["top"]} if "top" in kw else {})
            f.feed_many(spans)
            self.assertEqual(f.finish(), want)
        return want

    def test_report_matches_spans_record(self):
        for seed in (0, 1, 7, 13):
            with self.subTest(seed=seed):
                self._xray_parity(_corpus(seed=seed, n=500,
                                          tracks=("gpu.0", "gpu.1",
                                                  "ane.0", "cpu.0",
                                                  "ssd.0", "nax.0")))

    def test_covered_pass_does_not_set_track_order(self):
        report = self._xray_parity([
            ("gpu.0", "gpu.pass", 0, 1000),
            ("cpu", "prepare", 0, 1000),
            ("gpu.0", "gemm", 0, 1000),
        ])
        self.assertEqual([row["track"] for row in report["timeline"]], ["cpu", "gpu.0"])

    def test_tied_rows_keep_xray_order(self):
        # equal-time rows: passes settle last in the streaming engine,
        # so names once arrived late — order must still match xray's
        spans = [("gpu.0", "gpu.pass", 30_000_000, 8_000_000),
                 ("gpu.0", "gpu.wait", 8_000_000, 8_000_000)]
        want = self._xray_parity(spans)
        labels = [r["label"] for r in want["attribution"]]
        self.assertEqual(labels, ["gpu.pass", "gpu.wait"])
        # a tie at the top limit selects the same rows
        spans = [("t1", f"k{i}", i * 10_000_000, 8_000_000)
                 for i in range(13)]
        want = self._xray_parity(spans)
        self.assertEqual(want["attribution"][-1]["label"], "k11")

    def test_shuffled_arrival_matches_spans_record(self):
        import random as _r
        rng = _r.Random(9)
        for trial in range(6):
            spans = _corpus(seed=trial, n=250)
            rng.shuffle(spans)
            with self.subTest(trial=trial):
                self._xray_parity(spans)


class ParityTest(unittest.TestCase):

    def test_seeded_mixed_parity(self):
        for seed in (0, 1, 7, 13):
            with self.subTest(seed=seed):
                _parity(self, _corpus(seed=seed, n=600))

    def test_small_deterministic(self):
        spans = [
            ("gpu.0", "gpu.pass", 1_000_000, 10_000_000),
            ("gpu.0", "k.a", 1_500_000, 2_000_000),
            ("gpu.0", "k.b", 4_000_000, 1_000_000),
            ("gpu.0", "gpu.wait.x", 6_000_000, 1_000_000),
            ("gpu.1", "k.a", 2_000_000, 3_000_000),
            ("cpu.0", "poll", 1_000_000, 20_000_000),
        ]
        _parity(self, spans)

    def test_fully_covered_pass_dropped(self):
        # pass window entirely inside one dispatch: baseline emits no
        # "gpu.pass outside dispatches" pieces and no pass record at all
        spans = [
            ("gpu.0", "gpu.pass", 1_000_000, 4_000_000),
            ("gpu.0", "k.a", 500_000, 10_000_000),
        ]
        r = _parity(self, spans)
        names = {a["label"] for a in r["attribution"]}
        self.assertNotIn("gpu.pass", names)
        self.assertNotIn("gpu.pass outside dispatches", names)

    def test_fully_uncovered_pass_kept_whole(self):
        # no coverage on the track: pass survives as a "gpu.pass" record
        spans = [
            ("gpu.0", "gpu.pass", 1_000_000, 4_000_000),
            ("gpu.1", "k.a", 500_000, 10_000_000),
        ]
        r = _parity(self, spans)
        names = {a["label"] for a in r["attribution"]}
        self.assertIn("gpu.pass", names)

    def test_pass_pieces_emitted(self):
        spans = [
            ("gpu.0", "gpu.pass", 1_000_000, 10_000_000),
            ("gpu.0", "k.a", 2_000_000, 3_000_000),
        ]
        r = _parity(self, spans)
        names = {a["label"] for a in r["attribution"]}
        self.assertIn("gpu.pass outside dispatches", names)

    def test_overlapping_passes_split_against_dispatches_only(self):
        # The first pass extends the dispatch's merged interval in place.
        # Its uncovered time must not trim the next pass's overlapping span.
        spans = [
            ("gpu.0", "k.a", 1_000_000, 2_000_000),
            ("gpu.0", "gpu.pass", 2_000_000, 5_000_000),
            ("gpu.0", "gpu.pass", 5_000_000, 4_000_000),
        ]
        report = _parity(self, spans)
        self.assertEqual(report["timeline"][0]["spans"], 3)
        self.assertEqual(report["timeline"][0]["busy_ms"], 8.0)
        names = {a["label"] for a in report["attribution"]}
        self.assertIn("gpu.pass", names)
        self.assertIn("gpu.pass outside dispatches", names)

    def test_out_of_order_spans(self):
        spans = _corpus(seed=3, n=300)
        rng = random.Random(9)
        rng.shuffle(spans)
        _parity(self, spans)
        # and a pathological interleave: earlier span after later one
        spans = [("gpu.0", "k.a", 10_000_000, 1_000_000),
                 ("gpu.0", "k.b", 1_000_000, 2_000_000),
                 ("gpu.0", "k.a", 8_000_000, 1_000_000)]
        _parity(self, spans)

    def test_nasty_fields(self):
        spans = [
            ("gpu.0", "k.a", 1_000_000, 2_000_000),
            ("gpu.0", "k.b", NAN, 1_000_000),       # nan start: skipped
            ("gpu.0", "k.c", INF, 1_000_000),       # inf start: skipped
            ("gpu.0", "k.d", 3_000_000, NAN),       # nan dur -> 0
            ("gpu.0", "k.e", 4_000_000, INF),       # inf dur -> 0
            ("gpu.0", "k.f", 5_000_000, -500_000),  # neg dur -> 0
            ("gpu.0", "k.g", 6_000_000, 0),         # zero dur kept
            ("gpu.0", "k.h", 7_000_000, True),      # bool dur: skipped
            ("gpu.0", "k.i", True, 1_000_000),      # bool start: skipped
            ("gpu.0", "k.k", 8_000_000, None),      # None dur -> 0
            ("gpu.0", "k.l", 9_000_000, 1.5e6),     # float dur ok
        ]
        _parity(self, spans)

    def test_wait_spans_excluded_from_coverage(self):
        # a gpu.wait inside the pass window must not count as coverage:
        # the pass pieces should include the wait's time range
        spans = [
            ("gpu.0", "gpu.pass", 1_000_000, 10_000_000),
            ("gpu.0", "gpu.wait.lock", 2_000_000, 3_000_000),
            ("gpu.0", "k.a", 6_000_000, 1_000_000),
        ]
        r = _parity(self, spans)
        outside = [a for a in r["attribution"]
                   if a["label"] == "gpu.pass outside dispatches"]
        self.assertTrue(outside)

    def test_nonfinite_start_coverage_with_pass(self):
        # nan-start dispatch on the pass track: baseline folds it into
        # coverage; streaming tracks it via the covx side record
        spans = [
            ("gpu.0", "gpu.pass", 1_000_000, 10_000_000),
            ("gpu.0", "k.a", NAN, 6_000_000),
            ("gpu.0", "k.b", 3_000_000, 1_000_000),
        ]
        _parity(self, spans)

    def test_feed_equals_feed_many(self):
        spans = _corpus(seed=5, n=200)
        f1 = StreamingBottleneck()
        for s in spans:
            f1.feed(*s)
        f2 = StreamingBottleneck()
        f2.feed_many(spans)
        self.assertEqual(f1.finish(), f2.finish())
        self.assertEqual(f1.waterfall(), f2.waterfall())

    def test_empty(self):
        r = _parity(self, [])
        self.assertIn("the trace holds no timed spans", r["flags"])

    def test_finish_idempotent(self):
        spans = _corpus(seed=2, n=100)
        f = StreamingBottleneck()
        f.feed_many(spans)
        r1 = f.finish()
        self.assertEqual(r1, f.finish())
        self.assertEqual(f.waterfall(), f.waterfall())

    def test_multi_track_interleave(self):
        spans = _corpus(seed=4, n=500,
                        tracks=("gpu.0", "gpu.1", "ane.0", "cpu.0"))
        _parity(self, spans)


if __name__ == "__main__":
    unittest.main()
