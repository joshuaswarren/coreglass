"""Synthetic routing traces; no model weights or inference runtime required."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from coreglass import __main__ as cli
from coreglass import looped_moe, xray


def receipt(*loops, k=2, n=4):
    return {"schema": looped_moe.SCHEMA, "model": "Inkling-2-Mini", "k": k, "num_experts": n,
            "layers": [{"layer": 3, "loops": list(loops)}]}


class LoopedMoETests(unittest.TestCase):
    def test_prefix_union_but_only_adjacent_jaccard(self):
        rows = looped_moe.profile(receipt(
            {"experts": [[0, 1]]}, {"experts": [[2, 3]]},
            {"experts": [[0, 1]]}, {"experts": [[1, 0]]},
        ))
        self.assertEqual([r["loop"] for r in rows], [1, 2, 3, 4])
        self.assertEqual([r["unique_experts"] for r in rows], [2, 4, 4, 4])
        self.assertEqual([r["amplification"] for r in rows], [1, 2, 2, 2])
        self.assertEqual([r["jaccard"] for r in rows], [None, 0, 0, 1])

    def test_mean_of_token_ratios_not_batch_union_or_ratio_of_sums(self):
        rows = looped_moe.profile(receipt(
            {"experts": [[0, 1], [2, 3]]}, {"experts": [[1, 2], [3, 2]]},
        ))
        self.assertEqual(rows[0]["amplification"], 1)
        self.assertEqual(rows[1]["tokens"], 2)
        self.assertEqual(rows[1]["unique_experts"], 2.5)
        self.assertEqual(rows[1]["amplification"], 1.25)
        self.assertAlmostEqual(rows[1]["jaccard"], (1 / 3 + 1) / 2)

    def test_top_one_and_independent_banks(self):
        data = receipt({"experts": [[0]]}, {"experts": [[1]]}, {"experts": [[2]]}, k=1)
        data["layers"].append({"layer": 8, "loops": [{"experts": [[2]]}]})
        rows = looped_moe.profile(data)
        self.assertEqual([r["amplification"] for r in rows], [1, 2, 3, 1])
        self.assertEqual(rows[-1]["layer"], 8)
        self.assertIsNone(rows[-1]["jaccard"])
        self.assertEqual(rows[-1]["selection_entropy_bits"], 0)

    def test_entropy_is_mean_of_token_entropies_in_bits(self):
        rows = looped_moe.profile(receipt(
            {"experts": [[0], [1]], "router_probs": [[1, 0, 0, 0], [0, 1, 0, 0]]},
            {"experts": [[0], [1]], "router_probs": [[0.25] * 4, [0, 0.5, 0.5, 0]]},
            {"experts": [[0], [1]]}, k=1,
        ))
        self.assertEqual([r["h_route_bits"] for r in rows], [0, 1.5, None])
        self.assertEqual([r["selection_entropy_bits"] for r in rows], [1, 1, 1])

    def test_selection_entropy_counts_assignments_within_one_pass(self):
        data = receipt({"experts": [[0, 1], [0, 2]]}, {"experts": [[2, 3], [2, 3]]})
        data["layers"].append({"layer": 4, "loops": [{"experts": [[0, 1], [0, 1]]}]})
        rows = looped_moe.profile(data)
        # Dispatch proportions (1/2, 1/4, 1/4) then (1/2, 1/2).
        self.assertEqual([r["selection_entropy_bits"] for r in rows], [1.5, 1, 1])
        self.assertEqual(rows[-1]["amplification"], 1)

    def test_nonuniform_probabilities_and_roundoff(self):
        data = receipt({"experts": [[0, 1]], "router_probs": [[0.7500003, 0.2500001, 0, 0]]})
        expected = -0.75 * math.log2(0.75) - 0.25 * math.log2(0.25)
        self.assertAlmostEqual(looped_moe.profile(data)[0]["h_route_bits"], expected)

    def test_reject_invalid_receipts_and_ambiguous_banks(self):
        data = receipt({"experts": [[0, 1]]})
        for patch in ({"schema": "other"}, {"k": True}, {"k": 0}, {"k": 5}, {"k": 2.0},
                      {"num_experts": False}, {"model": ""}, {"prov": "made-up"},
                      {"layers": []}, {"layers": [None]}, {"layers": data["layers"] * 2},
                      {"layers": [{"layer": -1, "loops": [{"experts": [[0, 1]]}]}]},
                      {"layers": [{"layer": 0, "loops": []}]}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                looped_moe.profile(data | patch)

    def test_reject_invalid_selections_and_token_count_changes(self):
        for experts in ([], None, [0], [[1]], [[1, 2, 3]], [[1, 1]], [[-1, 1]],
                        [[2, 4]], [[False, 1]], [[1, 2.0]], [[0, 1], [2, 3]]):
            with self.subTest(experts=experts), self.assertRaises(ValueError):
                looped_moe.profile(receipt({"experts": [[0, 1]]}, {"experts": experts}))

    def test_reject_incomplete_or_invalid_distributions(self):
        for probs in (None, [], [[1, 0, 0, 0]] * 2, [[0.5, 0.5]], [[0.2] * 4],
                      [[0] * 4], [[True, 0, 0, 0]], [[-0.1, 0.1, 1, 0]],
                      [[math.nan, 0, 0, 0]], [[math.inf, 0, 0, 0]]):
            with self.subTest(probs=probs), self.assertRaisesRegex(ValueError, "router_probs"):
                looped_moe.profile(receipt({"experts": [[0, 1]], "router_probs": probs}))

    def test_active_neurons_counts_distinct_dispatched_experts_per_loop(self):
        rows = looped_moe.profile(receipt(
            {"experts": [[0, 1], [0, 1]]},          # 2 neurons fired
            {"experts": [[1, 2], [3, 2]]},          # 3 neurons fired
            {"experts": [[0, 1], [1, 0]]},          # 2 neurons fired
        ))
        self.assertEqual([r["active_neurons"] for r in rows], [2, 3, 2])

    def test_k_token_union_sparsity_is_bank_share_left_cold(self):
        # k=2, n=4: one group of two tokens, union {0,1,2,3} covers the bank.
        rows = looped_moe.profile(receipt({"experts": [[0, 1], [2, 3]]}))
        self.assertEqual(rows[0]["k_token_union_sparsity"], 0.0)
        # Same picks overlapping: union {0,1} covers 1/2 → sparsity 1/2.
        rows = looped_moe.profile(receipt({"experts": [[0, 1], [1, 0]]}))
        self.assertEqual(rows[0]["k_token_union_sparsity"], 0.5)

    def test_k_token_union_sparsity_groups_and_partial_tail(self):
        # k=2, n=4, 3 tokens: groups (t0,t1) union 4 → coverage 1.0, tail
        # (t2) union 2 → coverage 0.5; mean 0.75 → sparsity 0.25.
        rows = looped_moe.profile(receipt(
            {"experts": [[0, 1], [2, 3], [0, 1]]}))
        self.assertAlmostEqual(rows[0]["k_token_union_sparsity"], 0.25)
        # k=1: each token's own selection is its union (1 of 4 → 0.75 cold).
        one = looped_moe.profile(receipt({"experts": [[0], [1], [2]]}, k=1))
        self.assertAlmostEqual(one[0]["k_token_union_sparsity"], 0.75)
        # tokens < k: single partial group covers 2/4.
        two = looped_moe.profile(receipt({"experts": [[0, 1]]}, k=2))
        self.assertAlmostEqual(two[0]["k_token_union_sparsity"], 0.5)


class LoopedMoEXrayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "routes.json"
        self.data = receipt({"experts": [[0, 1]]},
                            {"experts": [[1, 2]], "router_probs": [[0.25] * 4]})
        self.data["model"] = "GLM-5.4"
        self.path.write_text(json.dumps(self.data))

    def test_cli_json_and_markdown(self):
        with redirect_stdout(io.StringIO()) as stdout:
            cli.main(["xray", str(self.path), "--json"])
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["tools"], ["coreglass:looped-moe"])
        self.assertEqual(report["skipped"], [])
        rows = {r["label"]: r for r in report["attribution"]}
        self.assertNotIn("GLM-5.4 layer 3 loop 1 Jaccard", rows)
        self.assertNotIn("GLM-5.4 layer 3 loop 1 H_route", rows)
        self.assertIn("loop 1: H_route not captured", xray.markdown(report))
        self.assertEqual(len(report["flags"]), 1)
        prefix = "GLM-5.4 layer 3 loop 2 "
        self.assertEqual(rows[prefix + "U_R / k"]["value"], 1.5)
        self.assertAlmostEqual(rows[prefix + "Jaccard"]["value"], 1 / 3)
        self.assertEqual(rows[prefix + "H_route"]["value"], 2)
        self.assertEqual(rows[prefix + "H_route"]["unit"], "bits")
        # Batch-level counters surface on every loop (union coverage: loop 1
        # fires experts {0,1} → sparsity 1/2; loop 2 fires {1,2} → 1/2).
        self.assertEqual(rows["GLM-5.4 layer 3 loop 1 active neurons"]["value"], 2)
        self.assertEqual(rows["GLM-5.4 layer 3 loop 1 active neurons"]["unit"], "neurons")
        self.assertEqual(rows["GLM-5.4 layer 3 loop 2 active neurons"]["value"], 2)
        self.assertAlmostEqual(
            rows["GLM-5.4 layer 3 loop 1 k-token union sparsity"]["value"], 0.5)
        self.assertEqual(
            rows["GLM-5.4 layer 3 loop 1 k-token union sparsity"]["unit"], "share")
        for row in rows.values():
            self.assertEqual(row["prov"], "modeled")
            self.assertEqual(row["src"], str(self.path))
            self.assertIn("k=2 of 4", row["note"])

    def test_input_and_derived_provenance(self):
        for source, derived in (("measured", "modeled"), ("modeled", "modeled"),
                                ("demo", "demo"), ("replay", "replay")):
            self.path.write_text(json.dumps(self.data | {"prov": source}))
            rows = xray.parse(self.path)["attribution"]
            self.assertEqual({r["prov"] for r in rows}, {derived})
            self.assertTrue(all(f"{source} input" in r["note"] for r in rows))

    def test_invalid_receipt_skipped_without_losing_valid_one(self):
        bad = self.path.with_name("bad.json")
        bad.write_text(json.dumps(receipt({"experts": [[1, 1]]})))
        report = xray.ingest([bad, self.path])
        self.assertEqual(report["tools"], ["coreglass:looped-moe"])
        self.assertIn("duplicate expert", report["skipped"][0]["error"])

    def test_diff_does_not_turn_route_changes_into_latency_regressions(self):
        before = xray.ingest([self.path])
        self.data["layers"][0]["loops"][1] = {
            "experts": [[2, 3]], "router_probs": [[0, 0, 0.5, 0.5]],
        }
        self.path.write_text(json.dumps(self.data))
        diff = xray.diff(before, xray.ingest([self.path]))
        self.assertIsNone(xray.diff_gate(diff))
        self.assertEqual({r["unit"] for r in diff["deltas"]}, {"experts/token", "x", "ratio", "bits"})
        self.assertEqual({r["direction"] for r in diff["deltas"]}, {"changed"})
        self.assertTrue(any(r["label"].endswith("loop 2 U_R / k") and r["delta"] == 0.5
                            for r in diff["deltas"]))
