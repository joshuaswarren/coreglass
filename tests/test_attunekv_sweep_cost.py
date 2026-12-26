"""A sweep must read the event once, not once per pair of budgets.

``attunekv.sweep`` scores 16 pairs of budgets on one event. Nothing it reads off
the event depends on those budgets, so the heads, their outputs and the three
retention-score tables are built once and reused; these tests pin that cost and
pin that the numbers are unchanged.
"""

import math
import unittest
from unittest import mock

from coreglass import attunekv as akv

RECOMPUTE = (0.0, 0.05, 0.10, 0.20)
RETENTION = (0.25, 0.50, 0.75, 1.0)
PAIRS = [(b, rho) for b in RECOMPUTE for rho in RETENTION]


class SweepReadsTheEventOnceTests(unittest.TestCase):
    def setUp(self):
        self.event = akv.synthetic_event(seed=3)

    def test_a_sweep_builds_the_heads_and_their_outputs_once(self):
        real_heads, real_output = akv._heads, akv.head_output
        calls = {"heads": 0, "output": 0}

        def counting_heads(event):
            calls["heads"] += 1
            return real_heads(event)

        def counting_output(attention, values):
            calls["output"] += 1
            return real_output(attention, values)

        with mock.patch.object(akv, "_heads", counting_heads), \
                mock.patch.object(akv, "head_output", counting_output):
            rows = akv.sweep(self.event)

        self.assertEqual(len(rows), len(PAIRS))
        heads = len(real_heads(self.event)[0])
        self.assertEqual(calls["heads"], 1)
        self.assertEqual(calls["output"], heads)

    def test_sweep_rows_are_the_per_pair_reports(self):
        rows = akv.sweep(self.event)
        self.assertEqual(len(rows), len(PAIRS))
        for row, (b, rho) in zip(rows, PAIRS):
            report = akv.simulate(self.event, recompute_fraction=b, retention_fraction=rho)
            self.assertEqual(row["recompute_fraction"], b)
            self.assertEqual(row["retention_fraction"], rho)
            self.assertEqual(row["recomputed"], len(report["recompute"]))
            self.assertEqual(row["retained"], len(report["retain"]))
            self.assertEqual(row["retained_fraction"], report["retained_fraction"])
            self.assertEqual(row["retained_bytes"], report["payload"]["retained_bytes"])
            self.assertEqual(row["output_error_mean"], report["removal"]["output_error_mean"])
            self.assertEqual(row["coverage"],
                             report["coverage"]["probe"] if report["coverage"] else None)

    def test_the_removal_numbers_are_the_public_primitives(self):
        attention = [0.1, 0.4, 0.2, 0.1, 0.2]
        values = [[0.0, 0.0], [1.0, 0.0], [0.0, 3.0], [9.0, 9.0], [0.0, 0.0]]
        event = {"schema": akv.EVENT_SCHEMA, "message_positions": [1, 2, 3],
                 "layers": [{"kv_heads": [{"values": values}],
                             "query_heads": [{"kv_head": 0, "attention": attention}]}]}
        report = akv.simulate(event, recompute_fraction=0.34, retention_fraction=0.5)

        expected = akv.joint_removal_error(attention, values, report["evict"])
        self.assertEqual(report["removal"]["output_error_mean"], expected)
        self.assertEqual(report["removal"]["output_error_max"], expected)
        self.assertEqual(report["removal"]["evicted_attention_mean"],
                         math.fsum(attention[i] for i in report["evict"]))

        sensitivity = akv.removal_sensitivity(attention, values)
        self.assertEqual(report["retention_score"], "removal")
        for entry in report["scores"]:
            self.assertEqual(entry["rec"], attention[entry["position"]])
            self.assertEqual(entry["ret"], sensitivity[entry["position"]])

    def test_the_chosen_alternative_and_the_removal_block_agree(self):
        report = akv.simulate(self.event, recompute_fraction=0.2, retention_fraction=0.75)
        chosen = next(a for a in report["alternatives"] if a["score"] == report["retention_score"])
        for key in ("evicted_attention_mean", "evicted_attention_max",
                    "output_error_mean", "output_error_max"):
            self.assertEqual(chosen[key], report["removal"][key])

    def test_an_empty_sweep_never_reads_the_event(self):
        with mock.patch.object(akv, "_heads", side_effect=AssertionError("read the event")):
            self.assertEqual(akv.sweep(self.event, recompute_fractions=()), [])
            self.assertEqual(akv.sweep(self.event, retention_fractions=()), [])

    def test_a_bad_budget_in_a_later_pair_still_raises(self):
        with self.assertRaises(akv.AttuneError):
            akv.sweep(self.event, recompute_fractions=(0.1, 1.5))
        with self.assertRaises(akv.AttuneError):
            akv.sweep(self.event, retention_fractions=(0.5, -0.25))

    def test_simulate_still_refuses_a_foreign_schema_and_an_unknown_score(self):
        with self.assertRaises(akv.AttuneError):
            akv.simulate(dict(self.event, schema="coreglass/other/v1"))
        with self.assertRaises(akv.AttuneError):
            akv.simulate(self.event, retention_score="bogus")

    def test_the_public_primitives_keep_their_contracts(self):
        attention, values = [0.5, 0.5], [[2.0, 2.0], [2.0, 2.0]]
        self.assertEqual(akv.joint_removal_error(attention, values, []), 0.0)
        with self.assertRaises(akv.AttuneError):
            akv.joint_removal_error(attention, values, [9])
        self.assertEqual(akv.removal_sensitivity(attention, values), [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
