import io
import json
import math
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from coreglass import __main__ as cli
from coreglass import attunekv as akv


def vectors(rng, count, dim):
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(count)]


def norm(vector):
    return math.sqrt(sum(x * x for x in vector))


def brute_force_output(query, keys, values, drop=()):
    """The head output recomputed from scratch on the rows that survive ``drop``."""
    keep = [i for i in range(len(keys)) if i not in set(drop)]
    attention = akv.softmax_attention(query, [keys[i] for i in keep])
    return akv.head_output(attention, [values[i] for i in keep])


def attention_event(attention, values, messages, **extra):
    """A one-layer, one-head event that gives the probe's attention directly."""
    event = {"schema": akv.EVENT_SCHEMA, "message_positions": list(messages),
             "layers": [{"kv_heads": [{"values": values}],
                         "query_heads": [{"kv_head": 0, "attention": attention}]}]}
    event.update(extra)
    return event


# Five rows: one receiver-owned row, three message rows, then t0.
ATTENTION = [0.1, 0.4, 0.2, 0.1, 0.2]
VALUES = [[0.0, 0.0], [1.0, 0.0], [0.0, 3.0], [9.0, 9.0], [0.0, 0.0]]
MESSAGES = [1, 2, 3]


class AttentionReadTests(unittest.TestCase):
    def test_attention_covers_every_row_and_scales_by_sqrt_dim(self):
        attention = akv.softmax_attention([2.0, 0.0, 0.0, 0.0], [[1.0, 0, 0, 0], [0.0, 0, 0, 0], [-1.0, 0, 0, 0]])
        self.assertAlmostEqual(sum(attention), 1.0, places=12)
        # logits are q.k / sqrt(4) = 1, 0, -1
        total = math.e + 1.0 + 1.0 / math.e
        for got, want in zip(attention, (math.e / total, 1.0 / total, 1.0 / math.e / total)):
            self.assertAlmostEqual(got, want, places=12)

    def test_large_logits_do_not_overflow(self):
        attention = akv.softmax_attention([1000.0], [[1000.0], [0.0]])
        self.assertEqual(attention, [1.0, 0.0])

    def test_head_output_is_the_attention_weighted_value(self):
        self.assertEqual(akv.head_output([0.25, 0.75], [[4.0, 0.0], [0.0, 4.0]]), [1.0, 3.0])

    def test_key_dimension_must_match_the_query(self):
        with self.assertRaises(akv.AttuneError):
            akv.softmax_attention([1.0, 0.0], [[1.0, 0.0, 0.0]])


class RemovalTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.query = [rng.gauss(0.0, 1.0) for _ in range(6)]
        self.keys = vectors(rng, 9, 6)
        self.values = vectors(rng, 9, 6)
        self.attention = akv.softmax_attention(self.query, self.keys)
        self.output = akv.head_output(self.attention, self.values)

    def test_sensitivity_is_the_exact_change_from_removing_one_row(self):
        scores = akv.removal_sensitivity(self.attention, self.values)
        for i in range(len(self.keys)):
            without = brute_force_output(self.query, self.keys, self.values, drop=[i])
            exact = norm([a - b for a, b in zip(without, self.output)])
            self.assertAlmostEqual(scores[i], exact, places=10)

    def test_joint_removal_matches_recomputing_attention_without_the_rows(self):
        for drop in ([2], [0, 5], [1, 3, 4, 8]):
            without = brute_force_output(self.query, self.keys, self.values, drop=drop)
            exact = norm([a - b for a, b in zip(without, self.output)])
            self.assertAlmostEqual(akv.joint_removal_error(self.attention, self.values, drop), exact, places=10)

    def test_joint_removal_is_not_the_sum_of_single_removals(self):
        scores = akv.removal_sensitivity(self.attention, self.values)
        joint = akv.joint_removal_error(self.attention, self.values, [0, 5])
        self.assertNotAlmostEqual(joint, scores[0] + scores[5], places=6)

    def test_removing_nothing_changes_nothing(self):
        self.assertEqual(akv.joint_removal_error(self.attention, self.values, []), 0.0)

    def test_a_row_equal_to_the_output_costs_nothing_to_remove(self):
        scores = akv.removal_sensitivity([0.5, 0.5], [[2.0, 2.0], [2.0, 2.0]])
        self.assertEqual(scores, [0.0, 0.0])

    def test_denominator_is_clamped_when_one_row_takes_all_attention(self):
        scores = akv.removal_sensitivity([1.0, 0.0], [[1.0, 0.0], [0.0, 0.0]])
        self.assertEqual(scores, [0.0, 0.0])          # o equals the attended value
        scores = akv.removal_sensitivity([1.0 - 1e-9, 1e-9], [[1.0, 0.0], [0.0, 0.0]])
        self.assertTrue(math.isfinite(scores[0]))
        self.assertAlmostEqual(scores[0], (1.0 - 1e-9) / akv.DENOMINATOR_CLAMP * 1e-9, places=9)

    def test_drop_position_outside_the_rows_is_refused(self):
        with self.assertRaises(akv.AttuneError):
            akv.joint_removal_error(self.attention, self.values, [9])


class SelectionTests(unittest.TestCase):
    def test_quota_is_a_ceiling(self):
        self.assertEqual(akv.quota(0.10, 31), 4)
        self.assertEqual(akv.quota(0.50, 5), 3)
        self.assertEqual(akv.quota(0.0, 31), 0)
        self.assertEqual(akv.quota(1.0, 31), 31)
        self.assertEqual(akv.quota(0.001, 31), 1)

    def test_quota_ignores_binary_rounding_of_the_product(self):
        self.assertEqual(math.ceil(0.07 * 100), 8)    # 7.000000000000001
        self.assertEqual(akv.quota(0.07, 100), 7)
        self.assertEqual(math.ceil(0.55 * 100), 56)   # 55.00000000000001
        self.assertEqual(akv.quota(0.55, 100), 55)
        self.assertEqual(akv.quota(0.29, 100), 29)    # 28.999999999999996

    def test_quota_refuses_a_fraction_outside_zero_to_one(self):
        for bad in (-0.1, 1.01, float("nan"), "0.5", True):
            with self.assertRaises(akv.AttuneError):
                akv.quota(bad, 10)

    def test_top_positions_break_ties_toward_the_earlier_position(self):
        self.assertEqual(akv.top_positions({7: 1.0, 3: 1.0, 5: 1.0, 9: 2.0}, 2), [3, 9])

    def test_recomputed_rows_are_always_kept(self):
        rec = {0: 0.9, 1: 0.1, 2: 0.1, 3: 0.1}
        ret = {0: 0.0, 1: 0.5, 2: 0.4, 3: 0.3}
        chosen = akv.select(rec, ret, recompute_fraction=0.25, retention_fraction=0.5)
        self.assertEqual(chosen["recompute"], [0])
        self.assertEqual(chosen["retain"], [0, 1, 2])   # 3 of 4: above the nominal 50%
        self.assertEqual(chosen["evict"], [3])

    def test_sets_nest_and_partition_the_messages(self):
        rng = random.Random(3)
        positions = list(range(10, 51))
        for b in (0.0, 0.1, 0.33, 1.0):
            for rho in (0.0, 0.5, 1.0):
                rec = {i: rng.random() for i in positions}
                ret = {i: rng.random() for i in positions}
                chosen = akv.select(rec, ret, recompute_fraction=b, retention_fraction=rho)
                recompute, retain, evict = (set(chosen[k]) for k in ("recompute", "retain", "evict"))
                self.assertLessEqual(recompute, retain)
                self.assertEqual(retain | evict, set(positions))
                self.assertFalse(retain & evict)
                self.assertEqual(len(recompute), akv.quota(b, len(positions)))
                self.assertGreaterEqual(len(retain), akv.quota(rho, len(positions)))
                self.assertLessEqual(len(retain), akv.quota(rho, len(positions)) + len(recompute))

    def test_scores_must_cover_the_same_positions(self):
        with self.assertRaises(akv.AttuneError):
            akv.select({0: 1.0}, {1: 1.0})


class MetricTests(unittest.TestCase):
    def test_coverage_counts_only_attention_on_the_messages(self):
        later = [0.5, 0.2, 0.2, 0.1]                  # row 0 is receiver-owned
        self.assertAlmostEqual(akv.coverage(later, [1], [1, 2, 3]), 0.4)
        self.assertAlmostEqual(akv.coverage(later, [0, 1], [1, 2, 3]), 0.4)   # row 0 is not a message
        self.assertAlmostEqual(akv.coverage(later, [1, 2, 3], [1, 2, 3]), 1.0)
        self.assertEqual(akv.coverage(later, [], [1, 2, 3]), 0.0)

    def test_coverage_is_not_captured_without_attention_on_the_messages(self):
        self.assertIsNone(akv.coverage([1.0, 0.0, 0.0], [1], [1, 2]))

    def test_overlap_is_measured_against_the_reference(self):
        self.assertEqual(akv.overlap([1, 2, 3, 4], [1, 2]), 1.0)
        self.assertEqual(akv.overlap([1], [1, 2]), 0.5)
        self.assertIsNone(akv.overlap([1], []))

    def test_jsd_is_zero_for_equal_and_one_for_disjoint_distributions(self):
        self.assertEqual(akv.jsd2([0.3, 0.7], [0.3, 0.7]), 0.0)
        self.assertAlmostEqual(akv.jsd2([1.0, 0.0], [0.0, 1.0]), 1.0, places=12)

    def test_jsd_is_symmetric_and_matches_a_hand_value(self):
        p, q = [0.5, 0.5], [1.0, 0.0]
        # 0.5*KL(p||m) + 0.5*KL(q||m) with m = (0.75, 0.25), in bits
        want = 0.5 * (0.5 * math.log2(0.5 / 0.75) + 0.5 * math.log2(0.5 / 0.25)) + 0.5 * math.log2(1 / 0.75)
        self.assertAlmostEqual(akv.jsd2(p, q), want, places=12)
        self.assertAlmostEqual(akv.jsd2(q, p), want, places=12)

    def test_jsd_refuses_what_is_not_a_distribution(self):
        for p, q in (([0.5, 0.4], [0.5, 0.5]), ([0.5, 0.5], [1.0]), ([1.5, -0.5], [0.5, 0.5])):
            with self.assertRaises(akv.AttuneError):
                akv.jsd2(p, q)

    def test_mean_jsd_averages_over_steps(self):
        reference = [[1.0, 0.0], [0.5, 0.5]]
        candidate = [[0.0, 1.0], [0.5, 0.5]]
        self.assertAlmostEqual(akv.mean_jsd(reference, candidate), 0.5, places=12)
        with self.assertRaises(akv.AttuneError):
            akv.mean_jsd(reference, candidate[:1])
        with self.assertRaises(akv.AttuneError):
            akv.mean_jsd([], [])

    def test_payload_counts_keys_and_values(self):
        # Llama-3.1-8B: 32 layers, 8 KV heads of 128, BF16 -> 131072 B per position
        self.assertEqual(akv.payload_bytes(1, layers=32, kv_heads=8, head_dim=128), 131072)
        self.assertEqual(akv.payload_bytes(10, layers=2, kv_heads=1, head_dim=4, bytes_per_element=4), 640)
        self.assertEqual(akv.payload_bytes(0, layers=2, kv_heads=1, head_dim=4), 0)

    def test_token_forwards_per_method(self):
        forwards = akv.token_forwards(receiver_owned=40, message=1000, recomputed=100, suffix=5)
        self.assertEqual(forwards, {"dense": 1045, "direct_reuse": 45, "attunekv": 146})

    def test_token_forwards_refuse_impossible_counts(self):
        with self.assertRaises(akv.AttuneError):
            akv.token_forwards(receiver_owned=0, message=10, recomputed=11, suffix=5)
        with self.assertRaises(akv.AttuneError):
            akv.token_forwards(receiver_owned=0, message=10, recomputed=1, suffix=0)


class RopeRemapTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(11)
        self.key = [rng.gauss(0.0, 1.0) for _ in range(8)]
        self.query = [rng.gauss(0.0, 1.0) for _ in range(8)]

    def test_moving_a_key_equals_encoding_it_at_the_new_position(self):
        for layout in ("half", "interleaved"):
            at_sender = akv.rope_remap(self.key, 0, 17, layout=layout)
            moved = akv.rope_remap(at_sender, 17, 230, layout=layout)
            direct = akv.rope_remap(self.key, 0, 230, layout=layout)
            for got, want in zip(moved, direct):
                self.assertAlmostEqual(got, want, places=10)

    def test_the_score_depends_only_on_the_distance_to_the_query(self):
        def score(query_at, key_at):
            q = akv.rope_remap(self.query, 0, query_at)
            k = akv.rope_remap(self.key, 0, key_at)
            return sum(a * b for a, b in zip(q, k))
        self.assertAlmostEqual(score(40, 30), score(260, 250), places=9)
        self.assertNotAlmostEqual(score(40, 30), score(40, 31), places=3)

    def test_an_unmoved_key_scores_as_if_it_sat_at_the_sender_position(self):
        # Without Eq. 9 the receiver reads the key at the wrong distance.
        at_sender = akv.rope_remap(self.key, 0, 17)
        q = akv.rope_remap(self.query, 0, 240)
        right = sum(a * b for a, b in zip(q, akv.rope_remap(self.key, 0, 230)))
        stale = sum(a * b for a, b in zip(q, at_sender))
        self.assertNotAlmostEqual(stale, right, places=3)

    def test_remap_keeps_the_norm_and_is_the_identity_in_place(self):
        moved = akv.rope_remap(self.key, 5, 900)
        self.assertAlmostEqual(norm(moved), norm(self.key), places=10)
        self.assertEqual(akv.rope_remap(self.key, 12, 12), self.key)

    def test_layouts_pair_different_elements(self):
        key = [1.0, 0.0, 0.0, 0.0]
        half = akv.rope_remap(key, 0, 1, layout="half")
        inter = akv.rope_remap(key, 0, 1, layout="interleaved")
        self.assertAlmostEqual(half[2], math.sin(1.0), places=12)     # pair (0, 2)
        self.assertEqual(half[1], 0.0)
        self.assertAlmostEqual(inter[1], math.sin(1.0), places=12)    # pair (0, 1)
        self.assertEqual(inter[2], 0.0)

    def test_first_pair_turns_one_radian_per_position_and_later_pairs_slower(self):
        key = [1.0, 1.0, 0.0, 0.0]
        moved = akv.rope_remap(key, 0, 1, base=10000.0, layout="half")
        self.assertAlmostEqual(moved[0], math.cos(1.0), places=12)
        self.assertAlmostEqual(moved[1], math.cos(0.01), places=12)   # 10000 ** (-2/4)

    def test_bad_key_or_layout_is_refused(self):
        with self.assertRaises(akv.AttuneError):
            akv.rope_remap([1.0, 2.0, 3.0], 0, 1)
        with self.assertRaises(akv.AttuneError):
            akv.rope_remap([1.0, 2.0], 0, 1, layout="pairs")


class SimulateTests(unittest.TestCase):
    def test_hand_checked_event(self):
        # o = 0.4*(1,0) + 0.2*(0,3) + 0.1*(9,9) = (1.3, 1.5)
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES,
                                              recompute_fraction=0.3, retention_fraction=0.5))
        self.assertEqual(report["schema"], akv.SCHEMA)
        self.assertEqual(report["prov"], "modeled")
        self.assertEqual((report["positions"], report["message_positions"]), (5, 3))
        scores = {row["position"]: row for row in report["scores"]}
        self.assertEqual([scores[i]["rec"] for i in MESSAGES], [0.4, 0.2, 0.1])
        self.assertAlmostEqual(scores[1]["ret"], 0.4 / 0.6 * math.hypot(0.3, 1.5), places=12)
        self.assertAlmostEqual(scores[2]["ret"], 0.2 / 0.8 * math.hypot(1.3, 1.5), places=12)
        self.assertAlmostEqual(scores[3]["ret"], 0.1 / 0.9 * math.hypot(7.7, 7.5), places=12)
        # R = top ceil(0.3*3)=1 by attention -> row 1. Top ceil(0.5*3)=2 by removal -> rows 3, 1.
        self.assertEqual(report["recompute"], [1])
        self.assertEqual(report["retain"], [1, 3])
        self.assertEqual(report["evict"], [2])
        self.assertAlmostEqual(report["retained_fraction"], 2 / 3)
        self.assertAlmostEqual(report["removal"]["output_error_mean"], scores[2]["ret"], places=12)
        self.assertAlmostEqual(report["removal"]["evicted_attention_mean"], 0.2)
        self.assertTrue(report["ok"])

    def test_the_low_attention_row_with_a_distinct_value_is_kept_over_a_higher_attention_one(self):
        # Row 3 has the least attention but the value furthest from o: attention alone evicts it.
        removal = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, recompute_fraction=0.0))
        by_attention = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, recompute_fraction=0.0,
                                                    retention_score="attention"))
        self.assertEqual(removal["retain"], [1, 3])
        self.assertEqual(by_attention["retain"], [1, 2])
        self.assertLess(removal["removal"]["output_error_mean"], by_attention["removal"]["output_error_mean"])

    def test_alternatives_report_each_retention_score(self):
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, recompute_fraction=0.0))
        rows = {row["score"]: row for row in report["alternatives"]}
        self.assertEqual(set(rows), set(akv.RETENTION_SCORES))
        self.assertEqual(rows["removal"]["overlap"], 1.0)
        self.assertEqual(rows["removal"]["output_error_mean"], report["removal"]["output_error_mean"])
        self.assertEqual(rows["attention"]["overlap"], 0.5)
        # VATP: a * |v|_1 = 0.4, 0.6, 1.8 -> keeps rows 3 and 2
        self.assertEqual(rows["vatp"]["overlap"], 0.5)
        vatp = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, recompute_fraction=0.0,
                                            retention_score="vatp"))
        self.assertEqual(vatp["retain"], [2, 3])
        self.assertAlmostEqual(vatp["scores"][2]["ret"], 0.1 * 18.0)

    def test_scores_use_attention_over_every_row_not_only_the_messages(self):
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES))
        self.assertAlmostEqual(sum(row["rec"] for row in report["scores"]), 0.7)

    def test_scores_average_over_layers_and_query_heads(self):
        values = [[1.0], [0.0], [0.0]]
        layer = lambda *heads: {"kv_heads": [{"values": values}],
                                "query_heads": [{"attention": a} for a in heads]}
        event = {"schema": akv.EVENT_SCHEMA, "message_positions": [0, 1],
                 "layers": [layer([0.8, 0.2, 0.0], [0.4, 0.2, 0.4]), layer([0.0, 0.2, 0.8], [0.0, 1.0, 0.0])]}
        report = akv.simulate(event)
        self.assertEqual((report["layers"], report["query_heads"]), (2, 2))
        self.assertAlmostEqual(report["scores"][0]["rec"], (0.8 + 0.4) / 4)
        self.assertAlmostEqual(report["scores"][1]["rec"], (0.2 + 0.2 + 0.2 + 1.0) / 4)
        # r_0 per head: 0.8/0.2*|1-0.8|, 0.4/0.6*|1-0.4|, 0, 0
        self.assertAlmostEqual(report["scores"][0]["ret"], (0.8 + 0.4) / 4, places=12)

    def test_query_heads_share_a_kv_head_under_grouped_query_attention(self):
        rng = random.Random(5)
        kv = [{"keys": vectors(rng, 6, 4), "values": vectors(rng, 6, 4)} for _ in range(2)]
        queries = vectors(rng, 4, 4)
        event = {"schema": akv.EVENT_SCHEMA, "message_positions": [1, 2, 3, 4],
                 "layers": [{"kv_heads": kv,
                             "query_heads": [{"kv_head": h // 2, "query": q} for h, q in enumerate(queries)]}]}
        report = akv.simulate(event)
        want = [sum(akv.softmax_attention(q, kv[h // 2]["keys"])[i] for h, q in enumerate(queries)) / 4
                for i in (1, 2, 3, 4)]
        for row, expected in zip(report["scores"], want):
            self.assertAlmostEqual(row["rec"], expected, places=12)
        # 2 KV heads x (4 keys + 4 values) x 2 bytes
        self.assertEqual(report["payload"]["bytes_per_position"], 32)

    def test_query_and_measured_attention_give_the_same_report(self):
        rng = random.Random(9)
        keys, values, query = vectors(rng, 7, 4), vectors(rng, 7, 4), [rng.gauss(0, 1) for _ in range(4)]
        from_query = {"schema": akv.EVENT_SCHEMA, "message_positions": [1, 2, 3, 4, 5],
                      "layers": [{"kv_heads": [{"keys": keys, "values": values}],
                                  "query_heads": [{"query": query}]}]}
        measured = attention_event(akv.softmax_attention(query, keys), values, [1, 2, 3, 4, 5])
        self.assertEqual(akv.simulate(from_query)["scores"], akv.simulate(measured)["scores"])

    def test_defaults_are_ten_percent_recompute_and_half_retention(self):
        report = akv.simulate(akv.synthetic_event(1, message_tokens=40))
        self.assertEqual((report["recompute_fraction"], report["retention_fraction"]), (0.10, 0.50))
        self.assertEqual(len(report["recompute"]), 4)
        self.assertGreaterEqual(len(report["retain"]), 20)
        self.assertLessEqual(len(report["retain"]), 24)

    def test_arguments_override_the_event(self):
        event = attention_event(ATTENTION, VALUES, MESSAGES, recompute_fraction=0.3, retention_fraction=0.5)
        report = akv.simulate(event, recompute_fraction=0.0, retention_fraction=1.0, retention_score="vatp")
        self.assertEqual(report["recompute"], [])
        self.assertEqual(report["retain"], MESSAGES)
        self.assertEqual(report["retention_score"], "vatp")
        self.assertEqual(report["removal"]["output_error_max"], 0.0)

    def test_evicting_everything_is_measured_not_refused(self):
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES),
                              recompute_fraction=0.0, retention_fraction=0.0)
        self.assertEqual(report["retain"], [])
        self.assertAlmostEqual(report["removal"]["evicted_attention_mean"], 0.7)
        # The survivors are rows 0 and 4, both zero vectors: the output moves from (1.3, 1.5) to 0.
        self.assertAlmostEqual(report["removal"]["output_error_mean"], math.hypot(1.3, 1.5), places=12)
        self.assertIsNone(report["alternatives"][0]["overlap"])
        self.assertIn("no kept set", akv.describe(report))

    def test_payload_uses_the_model_shape_when_given(self):
        report = akv.simulate(attention_event(
            ATTENTION, VALUES, MESSAGES, recompute_fraction=0.0,
            model={"layers": 32, "kv_heads": 8, "head_dim": 128}))
        self.assertEqual(report["payload"], {"bytes_per_position": 131072, "transferred_bytes": 393216,
                                             "retained_bytes": 262144, "saved_bytes": 131072})

    def test_payload_defaults_to_the_events_own_cache(self):
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, recompute_fraction=0.0))
        self.assertEqual(report["payload"]["bytes_per_position"], 8)   # 2 keys + 2 values, BF16
        self.assertEqual(report["payload"]["saved_bytes"], 8)

    def test_coverage_and_token_forwards_are_absent_unless_captured(self):
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES))
        self.assertIsNone(report["coverage"])
        self.assertIsNone(report["token_forwards"])
        text = akv.describe(report)
        self.assertIn("later-attention coverage: not captured", text)
        self.assertIn("token forwards: not captured", text)

    def test_coverage_against_oracle_and_random(self):
        later = [0.3, 0.1, 0.4, 0.2, 0.0]             # later decoding reads row 2 most
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, later_attention=later,
                                              recompute_fraction=0.3))
        cover = report["coverage"]
        self.assertEqual(cover["positions"], 1)
        self.assertAlmostEqual(cover["probe"], 0.1 / 0.7)       # the probe picked row 1
        self.assertAlmostEqual(cover["oracle"], 0.4 / 0.7)      # hindsight picks row 2
        self.assertAlmostEqual(cover["random_expected"], 1 / 3)
        self.assertEqual([f["rule"] for f in report["findings"]], [akv.RULE_PROBE_BELOW_RANDOM])
        self.assertFalse(report["ok"])

    def test_a_probe_that_matches_later_attention_is_clean(self):
        later = [0.3, 0.4, 0.2, 0.1, 0.0]
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, later_attention=later,
                                              recompute_fraction=0.3))
        self.assertEqual(report["coverage"]["probe"], report["coverage"]["oracle"])
        self.assertTrue(report["ok"])

    def test_full_or_empty_recomputation_is_never_below_random(self):
        later = [0.3, 0.0, 0.4, 0.3, 0.0]
        for b in (0.0, 1.0):
            report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, later_attention=later,
                                                  recompute_fraction=b))
            self.assertTrue(report["ok"], b)

    def test_coverage_without_later_attention_on_the_messages(self):
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES,
                                              later_attention=[1.0, 0.0, 0.0, 0.0, 0.0]))
        self.assertIsNone(report["coverage"]["probe"])
        self.assertTrue(report["ok"])
        self.assertIn("receive no later attention", akv.describe(report))

    def test_token_forwards_follow_the_recomputed_count(self):
        report = akv.simulate(attention_event(ATTENTION, VALUES, MESSAGES, recompute_fraction=0.5,
                                              tokens={"receiver_owned": 1, "suffix": 5}))
        self.assertEqual(report["token_forwards"], {"dense": 9, "direct_reuse": 6, "attunekv": 9})

    def test_report_is_strict_json(self):
        report = akv.simulate(akv.synthetic_event(2))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)


class MalformedEventTests(unittest.TestCase):
    def check(self, fragment, **changes):
        event = attention_event(ATTENTION, VALUES, MESSAGES)
        event.update(changes)
        with self.assertRaises(akv.AttuneError) as cm:
            akv.simulate(event)
        self.assertIn(fragment, str(cm.exception))

    def test_schema_and_shape(self):
        self.check("unsupported event schema", schema="coreglass/kv-cert-telemetry/v1")
        self.check("non-empty 'layers'", layers=[])
        self.check("non-empty 'message_positions'", message_positions=[])
        with self.assertRaises(akv.AttuneError):
            akv.simulate([])

    def test_message_positions(self):
        self.check("outside the 5 rows", message_positions=[1, 5])
        self.check("repeats a position", message_positions=[1, 1])
        self.check("whole number", message_positions=[1.5])
        self.check("must be >= 0", message_positions=[-1])

    def test_budgets_and_score(self):
        self.check("between 0 and 1", recompute_fraction=1.5)
        self.check("between 0 and 1", retention_fraction=-0.1)
        self.check("must be a number", retention_fraction=None)
        self.check("retention_score", retention_score="caote")
        self.check("retention_score", retention_score=["removal"])

    def test_attention_must_be_a_distribution_over_every_row(self):
        def with_attention(attention):
            return attention_event(attention, VALUES, MESSAGES)["layers"]
        self.check("sums to", layers=with_attention([0.1, 0.5, 0.3, 0.1, 0.5]))
        # Renormalized over the three messages only: the wrong softmax domain.
        self.check("expected 5", layers=with_attention([0.5, 0.3, 0.2]))
        self.check("negative probability", layers=with_attention([-0.1, 0.5, 0.3, 0.1, 0.2]))
        self.check("must be finite", layers=with_attention([float("nan"), 0.5, 0.3, 0.1, 0.1]))

    def test_heads(self):
        self.check("needs 'query' or 'attention'",
                   layers=[{"kv_heads": [{"values": VALUES}], "query_heads": [{"kv_head": 0}]}])
        self.check("has no keys",
                   layers=[{"kv_heads": [{"values": VALUES}], "query_heads": [{"query": [1.0, 0.0]}]}])
        self.check("the layer has 1 KV heads",
                   layers=[{"kv_heads": [{"values": VALUES}], "query_heads": [{"kv_head": 1, "attention": ATTENTION}]}])
        self.check("expected 5",
                   layers=[{"kv_heads": [{"values": VALUES, "keys": VALUES[:4]}],
                            "query_heads": [{"attention": ATTENTION}]}])
        self.check("expected 2",
                   layers=[{"kv_heads": [{"values": VALUES[:4] + [[0.0]]}],
                            "query_heads": [{"attention": ATTENTION}]}])
        one = {"kv_heads": [{"values": VALUES}], "query_heads": [{"attention": ATTENTION}]}
        two = {"kv_heads": [{"values": VALUES}], "query_heads": [{"attention": ATTENTION}] * 2}
        self.check("layer 0 has 1", layers=[one, two])

    def test_optional_blocks(self):
        self.check("expected 5", later_attention=[0.5, 0.5])
        self.check("negative value", later_attention=[0.5, -0.5, 0.0, 0.0, 0.0])
        self.check("'tokens' must be an object", tokens=5)
        self.check("suffix", tokens={"receiver_owned": 4})
        self.check("'model' must be an object", model=8)
        self.check("head_dim", model={"layers": 2, "kv_heads": 1})


class SweepAndDemoTests(unittest.TestCase):
    def test_synthetic_event_is_seeded(self):
        self.assertEqual(akv.synthetic_event(4), akv.synthetic_event(4))
        self.assertNotEqual(akv.synthetic_event(4), akv.synthetic_event(5))

    def test_synthetic_event_layout(self):
        event = akv.synthetic_event(0, receiver_tokens=3, message_tokens=6, layers=1,
                                    query_heads=4, kv_heads=2, head_dim=4)
        self.assertEqual(event["message_positions"], [3, 4, 5, 6, 7, 8])
        layer = event["layers"][0]
        self.assertEqual(len(layer["kv_heads"][0]["keys"]), 10)      # 3 + 6 + t0
        self.assertEqual([h["kv_head"] for h in layer["query_heads"]], [0, 0, 1, 1])
        self.assertAlmostEqual(sum(event["later_attention"]), 1.0, places=9)
        report = akv.simulate(event)
        self.assertEqual(report["prov"], "demo")
        self.assertIn("attunekv (demo)", akv.describe(report))

    def test_synthetic_event_refuses_heads_that_do_not_group(self):
        with self.assertRaises(akv.AttuneError):
            akv.synthetic_event(0, query_heads=4, kv_heads=3)
        with self.assertRaises(akv.AttuneError):
            akv.synthetic_event(0, message_tokens=0)

    def test_sweep_has_one_row_per_budget_pair(self):
        table = akv.sweep(akv.synthetic_event(3), recompute_fractions=(0.0, 0.2),
                          retention_fractions=(0.25, 0.5, 1.0))
        self.assertEqual([(r["recompute_fraction"], r["retention_fraction"]) for r in table],
                         [(0.0, 0.25), (0.0, 0.5), (0.0, 1.0), (0.2, 0.25), (0.2, 0.5), (0.2, 1.0)])

    def test_keeping_more_never_costs_more_output_change_or_fewer_bytes(self):
        for seed in range(5):
            table = akv.sweep(akv.synthetic_event(seed), recompute_fractions=(0.1,),
                              retention_fractions=(0.0, 0.25, 0.5, 0.75, 1.0))
            kept = [row["retained"] for row in table]
            self.assertEqual(kept, sorted(kept))
            self.assertEqual([row["retained_bytes"] for row in table],
                             [k * table[-1]["retained_bytes"] // 32 for k in kept])
            self.assertEqual(table[-1]["retained_fraction"], 1.0)
            self.assertEqual(table[-1]["output_error_mean"], 0.0)
            self.assertGreater(table[0]["output_error_mean"], 0.0)

    def test_recomputing_more_forwards_more_tokens_and_covers_more(self):
        table = akv.sweep(akv.synthetic_event(6), recompute_fractions=(0.0, 0.1, 0.5, 1.0),
                          retention_fractions=(0.5,))
        self.assertEqual([row["token_forwards"] for row in table], [14, 18, 30, 46])
        cover = [row["coverage"] for row in table]
        self.assertEqual(cover, sorted(cover))
        self.assertEqual((cover[0], cover[-1]), (0.0, 1.0))

    def test_removal_ranking_beats_random_eviction_on_the_demo_events(self):
        # Mean output change of the removal ranking against 20 random kept sets of the same size.
        wins = 0
        for seed in range(10):
            event = akv.synthetic_event(seed)
            report = akv.simulate(event, recompute_fraction=0.0)
            heads = akv._heads(event)[0]
            rng = random.Random(seed)
            messages = event["message_positions"]
            randoms = []
            for _ in range(20):
                evict = rng.sample(messages, len(report["evict"]))
                randoms.append(sum(akv.joint_removal_error(a, v, evict) for a, v in heads) / len(heads))
            wins += report["removal"]["output_error_mean"] < sum(randoms) / len(randoms)
        self.assertEqual(wins, 10)


class CliTests(unittest.TestCase):
    def path(self, tmp, doc):
        path = Path(tmp) / "event.json"
        path.write_text(json.dumps(doc))
        return path

    def run_cli(self, *argv):
        out = io.StringIO()
        code = 0
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            try:
                cli.main(["attunekv", *argv])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue()

    def test_clean_event_exits_zero(self):
        with TemporaryDirectory() as tmp:
            code, out = self.run_cli(str(self.path(tmp, attention_event(ATTENTION, VALUES, MESSAGES))))
        self.assertEqual(code, 0)
        self.assertIn("recompute 1 (b=0.1), keep 2 = 66.7% (rho=0.5, score removal), evict 1", out)

    def test_finding_exits_one(self):
        event = attention_event(ATTENTION, VALUES, MESSAGES, later_attention=[0.3, 0.1, 0.4, 0.2, 0.0])
        with TemporaryDirectory() as tmp:
            code, out = self.run_cli(str(self.path(tmp, event)))
        self.assertEqual(code, 1)
        self.assertIn(akv.RULE_PROBE_BELOW_RANDOM, out)

    def test_json_output_and_overrides(self):
        with TemporaryDirectory() as tmp:
            path = self.path(tmp, attention_event(ATTENTION, VALUES, MESSAGES))
            code, out = self.run_cli(str(path), "--json", "--recompute", "0", "--retention", "1",
                                     "--score", "attention")
            report = json.loads(out)
            self.assertEqual(report["file"], str(path))
        self.assertEqual(code, 0)
        self.assertEqual(report["schema"], akv.SCHEMA)
        self.assertEqual((report["recompute"], report["retain"]), ([], MESSAGES))
        self.assertEqual(report["retention_score"], "attention")

    def test_demo_and_sweep(self):
        code, out = self.run_cli("--demo", "3", "--sweep", "--json")
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["prov"], "demo")
        self.assertNotIn("file", report)
        self.assertEqual(len(report["sweep"]), 16)
        code, out = self.run_cli("--demo", "3", "--sweep")
        self.assertIn("b=0.1 rho=0.5: recompute 4, keep", out)

    def test_emit_writes_the_report(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "report.json"
            self.run_cli("--demo", "0", "--emit", str(target))
            self.assertEqual(json.loads(target.read_text())["schema"], akv.SCHEMA)

    def test_usage_errors_exit_two(self):
        with TemporaryDirectory() as tmp:
            event = self.path(tmp, attention_event(ATTENTION, VALUES, MESSAGES))
            self.assertEqual(self.run_cli()[0], 2)                           # neither file nor demo
            self.assertEqual(self.run_cli(str(event), "--demo", "1")[0], 2)  # both
            self.assertEqual(self.run_cli(str(event), "--recompute", "2")[0], 2)
            self.assertEqual(self.run_cli(str(Path(tmp) / "missing.json"))[0], 2)
            (Path(tmp) / "bad.json").write_text("{")
            self.assertEqual(self.run_cli(str(Path(tmp) / "bad.json"))[0], 2)
            self.assertEqual(self.run_cli(str(self.path(tmp, {"layers": []})))[0], 2)


if __name__ == "__main__":
    unittest.main()
