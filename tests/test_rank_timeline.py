import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import rank_timeline

LINK = 15e9  # 15 GB/s
PAYLOAD = 1_000_000  # ring all-reduce over 4 ranks -> 1.5 MB/rank -> 100 us floor


def collective(name="ar", start=100.0, end=200.0, **kw):
    return {"kind": "collective", "name": name, "payload_bytes": PAYLOAD,
            "start_us": start, "end_us": end, **kw}


def rank(n, spans):
    return {"rank": n, "spans": spans}


def doc(ranks, **kw):
    return {"schema": rank_timeline.SCHEMA, "link_bytes_per_s": LINK, "ranks": ranks, **kw}


# four ranks, each: 0-100 compute, a collective, 2000-2100 compute
def four_ranks(starts, ends=None):
    ends = ends or [1000.0] * len(starts)
    return doc([rank(i, [{"kind": "compute", "start_us": 0.0, "end_us": s},
                         collective(start=s, end=e),
                         {"kind": "compute", "start_us": e, "end_us": e + 100.0}])
                for i, (s, e) in enumerate(zip(starts, ends))])


class Analyze(unittest.TestCase):
    def test_wire_dominated_collective_is_clean(self):
        report = rank_timeline.analyze(four_ranks([100.0, 102.0, 101.0, 103.0], ends=[205.0] * 4))
        self.assertTrue(report["ok"])
        c = report["collectives"][0]
        self.assertEqual(c["status"], "wire-dominated")
        self.assertEqual(c["arrival_spread_us"], 3.0)
        self.assertAlmostEqual(c["byte_floor_us"], 100.0)  # 1.5 MB at 15 GB/s
        self.assertEqual(c["straggler_rank"], 3)  # the last arrival is named even when the spread is tiny
        self.assertEqual(report["findings"], [])

    def test_late_rank_is_a_stagger_finding(self):
        report = rank_timeline.analyze(four_ranks([100.0, 110.0, 5000.0, 105.0], ends=[900.0, 950.0, 5200.0, 980.0]))
        self.assertFalse(report["ok"])
        c = report["collectives"][0]
        self.assertEqual(c["status"], "stagger-dominated")
        self.assertEqual(c["straggler_rank"], 2)
        self.assertEqual(c["arrival_spread_us"], 4900.0)
        self.assertEqual(c["window_us"], 5100.0)
        self.assertEqual(report["findings"], ["ar: stagger-dominated"])

    def test_a_window_under_the_byte_floor_is_below_bound(self):
        report = rank_timeline.analyze(four_ranks([100.0, 100.0, 100.0, 100.0], ends=[150.0] * 4))
        c = report["collectives"][0]
        self.assertEqual(c["status"], "below-bound")
        self.assertEqual(report["findings"], ["ar: below-bound"])

    def test_a_window_neither_stagger_nor_wire_is_unattributed(self):
        # all ranks arrive together, but the collective takes 10x the byte floor
        report = rank_timeline.analyze(four_ranks([100.0] * 4, ends=[5000.0] * 4))
        c = report["collectives"][0]
        self.assertEqual(c["status"], "unattributed")
        self.assertAlmostEqual(c["unattributed_us"], 4800.0)

    def test_wire_bytes_per_rank_skips_the_ring_model(self):
        spans = [{"kind": "compute", "start_us": 0.0, "end_us": 10.0},
                 {"kind": "collective", "name": "ar", "wire_bytes_per_rank": 1_500_000,
                  "start_us": 10.0, "end_us": 110.0}]
        report = rank_timeline.analyze(doc([rank(0, spans), rank(1, list(spans))]))
        c = report["collectives"][0]
        self.assertEqual(c["traffic_model"], "explicit-wire-bytes")
        self.assertAlmostEqual(c["byte_floor_us"], 100.0)

    def test_a_single_member_collective_has_no_spread(self):
        report = rank_timeline.analyze(doc([rank(0, [{"kind": "compute", "start_us": 0.0, "end_us": 10.0},
                                                    collective(start=10.0, end=120.0)]),
                                           rank(1, [{"kind": "compute", "start_us": 0.0, "end_us": 200.0}])]))
        c = report["collectives"][0]
        self.assertEqual(c["arrival_spread_us"], 0.0)
        self.assertIsNone(c["straggler_rank"])

    def test_per_rank_totals_split_the_classes_and_idle(self):
        report = rank_timeline.analyze(doc([rank(0, [{"kind": "compute", "start_us": 0.0, "end_us": 40.0},
                                                    {"kind": "host_stall", "start_us": 40.0, "end_us": 100.0},
                                                    collective(start=100.0, end=200.0),
                                                    {"kind": "compute", "start_us": 400.0, "end_us": 500.0}]),
                                           rank(1, [{"kind": "compute", "start_us": 0.0, "end_us": 90.0},
                                                    collective(start=90.0, end=200.0)])]))
        totals = report["ranks"][0]["totals_us"]
        self.assertEqual(totals["compute"], 140.0)
        self.assertEqual(totals["host_stall"], 60.0)
        self.assertEqual(totals["collective"], 100.0)
        self.assertEqual(totals["idle"], 200.0)  # the 200-400 us gap
        self.assertEqual(report["trace_span_us"], [0.0, 500.0])

    def test_two_collectives_are_named_and_ordered(self):
        report = rank_timeline.analyze(doc(
            [rank(0, [collective("b", start=0.0, end=50.0), collective("a", start=50.0, end=100.0)]),
             rank(1, [collective("b", start=0.0, end=50.0), collective("a", start=55.0, end=105.0)])]))
        self.assertEqual([c["name"] for c in report["collectives"]], ["a", "b"])


class Refusals(unittest.TestCase):
    def refused(self, d):
        with self.assertRaises(ValueError):
            rank_timeline.analyze(d)

    def test_wrong_schema(self):
        self.refused({"schema": "nope", "ranks": []})
        self.refused([1, 2])

    def test_ranks_must_be_a_nonempty_list(self):
        self.refused(doc([]))
        self.refused(doc({"a": 1}))
        self.refused(doc([rank(0, [])]))  # a trace with no spans at all

    def test_span_shapes(self):
        r = rank(0, [{"kind": "compute", "start_us": 0.0, "end_us": 1.0}])
        self.refused(doc([{**r, "spans": "x"}]))
        self.refused(doc([rank(0, ["x"])]))
        self.refused(doc([rank(0, [{"kind": "spin", "start_us": 0.0, "end_us": 1.0}])]))
        self.refused(doc([rank(0, [{"kind": "compute", "start_us": 1.0, "end_us": 1.0}])]))
        self.refused(doc([rank(0, [{"kind": "compute", "start_us": 2.0, "end_us": 1.0}])]))
        self.refused(doc([rank(0, [{"kind": "compute", "start_us": -1.0, "end_us": 1.0}])]))

    def test_overlapping_or_unordered_spans(self):
        bad = [{"kind": "compute", "start_us": 0.0, "end_us": 10.0},
               {"kind": "compute", "start_us": 5.0, "end_us": 15.0}]
        self.refused(doc([rank(0, bad)]))
        unordered = [{"kind": "compute", "start_us": 10.0, "end_us": 20.0},
                     {"kind": "compute", "start_us": 0.0, "end_us": 5.0}]
        self.refused(doc([rank(0, unordered)]))

    def test_a_rank_is_traced_once(self):
        self.refused(doc([rank(0, [{"kind": "compute", "start_us": 0.0, "end_us": 1.0}]),
                          rank(0, [{"kind": "compute", "start_us": 2.0, "end_us": 3.0}])]))

    def test_collective_spans_carry_the_collective(self):
        self.refused(doc([rank(0, [{"kind": "collective", "payload_bytes": 4,
                                    "start_us": 0.0, "end_us": 1.0}])]))
        self.refused(doc([rank(0, [{"kind": "collective", "name": "", "payload_bytes": 4,
                                    "start_us": 0.0, "end_us": 1.0}])]))
        # exactly one of the two byte keys
        self.refused(doc([rank(0, [{"kind": "collective", "name": "ar", "start_us": 0.0, "end_us": 1.0}])]))
        self.refused(doc([rank(0, [{"kind": "collective", "name": "ar", "payload_bytes": 4,
                                    "wire_bytes_per_rank": 4, "start_us": 0.0, "end_us": 1.0}])]))

    def test_members_agree_on_bytes_and_share_no_rank(self):
        a = collective(start=0.0, end=10.0)
        self.refused(doc([rank(0, [a]), rank(1, [collective(start=0.0, end=10.0, payload_bytes=2 * PAYLOAD)])]))
        # the same rank joining one collective twice: two non-overlapping spans, one rank
        self.refused(doc([rank(0, [collective(start=0.0, end=10.0), collective(start=10.0, end=20.0)])]))
        self.refused(doc([rank(0, [a]), rank(1, [{"kind": "collective", "name": "ar",
                                                  "wire_bytes_per_rank": PAYLOAD,
                                                  "start_us": 0.0, "end_us": 10.0}])]))  # mixed byte keys


class Output(unittest.TestCase):
    def test_xray_omits_only_the_undefined_ratio_for_a_single_member(self):
        solo = collective("solo", start=0.0, end=10.0)
        shared = collective("shared", start=20.0, end=120.0)
        trace = doc([rank(0, [solo, shared]), rank(1, [shared])])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            path.write_text(json.dumps(trace))
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                cli.main(["xray", str(path), "--json"])
        report = json.loads(stdout.getvalue())
        rows = {row["label"]: row for row in report["attribution"]}
        self.assertEqual(rows["solo arrival spread"]["value"], 0.0)
        self.assertIn("no positive modeled byte floor", rows["solo arrival spread"]["note"])
        self.assertNotIn("solo window / byte floor", rows)
        self.assertAlmostEqual(rows["shared window / byte floor"]["value"], 1.5)

    def test_describe_names_ranks_collectives_and_statuses(self):
        text = rank_timeline.describe(rank_timeline.analyze(four_ranks([100.0, 5000.0, 105.0, 110.0],
                                                                       ends=[900.0, 5200.0, 980.0, 950.0])))
        self.assertIn("rank 0: compute", text)
        self.assertIn("stagger-dominated", text)
        self.assertIn("rank 1", text)

    def test_svg_draws_rows_spans_and_the_arrival_band(self):
        report = rank_timeline.analyze(four_ranks([100.0, 110.0, 105.0, 1000.0],
                                                  ends=[900.0, 950.0, 980.0, 1100.0]))
        svg = rank_timeline.render_svg(report)
        self.assertTrue(svg.startswith("<svg") and svg.endswith("</svg>"))
        for i in range(4):
            self.assertIn(f">rank {i}<", svg)
        self.assertIn('fill="#f59e0b"', svg)  # the arrival-spread band
        self.assertIn('fill="#a855f7"', svg)  # collective spans

    def test_svg_without_spread_has_no_band_and_escapes_names(self):
        report = rank_timeline.analyze(doc(
            [rank(0, [collective("a<b", start=0.0, end=100.0)]),
             rank(1, [collective("a<b", start=0.0, end=100.0)])]))
        svg = rank_timeline.render_svg(report)
        self.assertNotIn('opacity="0.18"', svg)  # zero spread: no band (only the legend's own swatch)
        self.assertIn("a&lt;b", svg)             # the collective name is escaped in tooltips
        self.assertNotIn("a<b", svg)

    def test_svg_is_deterministic(self):
        report = rank_timeline.analyze(four_ranks([100.0, 5000.0, 105.0, 110.0],
                                                  ends=[900.0, 5200.0, 980.0, 950.0]))
        self.assertEqual(rank_timeline.render_svg(report), rank_timeline.render_svg(report))

    def test_inspect_reads_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            path.write_text(json.dumps(four_ranks([100.0, 102.0], ends=[200.0, 205.0])))
            report = rank_timeline.inspect(path)
        self.assertEqual(report["schema"], rank_timeline.REPORT_SCHEMA)
        self.assertTrue(report["ok"])


if __name__ == "__main__":
    unittest.main()
