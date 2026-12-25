import unittest
from unittest import mock

from coreglass import baselines


def _rows(n_yes=3, n_no=1):
    return [
        {"id": f"r{i}", "label": "yes", "score": 0.9, "text": "the model answers well"}
        for i in range(n_yes)
    ] + [
        {"id": f"n{i}", "label": "no", "score": 0.2, "text": "the model fails badly"}
        for i in range(n_no)
    ]


class MajorityBaseline(unittest.TestCase):
    def test_majority_accuracy(self):
        result = baselines.majority_baseline(_rows())
        self.assertEqual(result["majority_label"], "yes")
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["always_yes"], 0.75)

    def test_empty_rows(self):
        result = baselines.majority_baseline([])
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["n"], 0)

    def test_bool_score_is_not_a_label(self):
        self.assertIsNone(baselines._label({"label": True}))


class KnnBaseline(unittest.TestCase):
    def test_separable_features_score_one(self):
        rows = [
            {"label": "a", "x": 0.0, "y": 0.0},
            {"label": "a", "x": 0.1, "y": 0.1},
            {"label": "b", "x": 10.0, "y": 10.0},
            {"label": "b", "x": 10.1, "y": 10.1},
        ]
        result = baselines.knn_baseline(rows)
        self.assertEqual(result["accuracy"], 1.0)

    def test_the_outcome_is_never_a_feature(self):
        # score is the label's source here: as a feature it would make the floor perfect with no signal.
        rows = [{"id": f"s{i}", "score": score} for i, score in enumerate([0, 0, 1, 1])]
        result = baselines.knn_baseline(rows)
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["skipped"], 4)
        labelled = [{"label": "a", "score": 0.0, "x": 0.0}, {"label": "a", "score": 0.0, "x": 0.1},
                    {"label": "b", "score": 1.0, "x": 0.05}, {"label": "b", "score": 1.0, "x": 0.06}]
        self.assertEqual(baselines._features(labelled[0]), [0.0])
        self.assertLess(baselines.knn_baseline(labelled)["accuracy"], 1.0)

    def test_rows_without_features_are_skipped(self):
        result = baselines.knn_baseline([{"label": "a"}, {"label": "b"}])
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["skipped"], 2)


class WordgramBaseline(unittest.TestCase):
    def test_unigram_floor(self):
        # Each label has its own marker word; leave-one-out voting on the
        # shared marker must recover the label (the shared word "answer"
        # alone is label-ambiguous, so it is not enough).
        rows = [
            {"label": "good", "text": "good correct answer now"},
            {"label": "good", "text": "good correct answer always"},
            {"label": "bad", "text": "bad wrong answer now"},
            {"label": "bad", "text": "bad wrong answer always"},
        ]
        result = baselines.wordgram_baseline(rows, n=1)
        self.assertEqual(result["accuracy"], 1.0)

    def test_unigram_ambiguous_words_cannot_beat_majority(self):
        # Every gram ("shared", "answer") appears under both labels, so the
        # word-gram vote carries no label signal: the floor cannot exceed the
        # majority baseline. The model must beat this floor to claim a win.
        rows = [
            {"label": "good", "text": "shared answer one"},
            {"label": "bad", "text": "shared answer two"},
            {"label": "good", "text": "shared answer three"},
        ]
        result = baselines.wordgram_baseline(rows, n=1)
        self.assertLessEqual(result["accuracy"], baselines.majority_baseline(rows)["accuracy"])

    def test_the_backoff_majority_comes_from_the_training_fold(self):
        # The only training row has the other label and no shared word: leave-one-out must score 0.
        rows = [{"label": "A", "text": "red apple"}, {"label": "B", "text": "blue sky"}]
        for n in (1, 2):
            self.assertEqual(baselines.wordgram_baseline(rows, n=n)["accuracy"], 0.0)
        same = [{"label": "A", "text": "red apple"}, {"label": "A", "text": "blue sky"}]
        self.assertEqual(baselines.wordgram_baseline(same, n=1)["accuracy"], 1.0)

    def test_bad_n_raises(self):
        with self.assertRaises(ValueError):
            baselines.wordgram_baseline(_rows(), n=3)


class ContaminationAudit(unittest.TestCase):
    def test_exact_duplicate_across_ids_fails(self):
        records = [{"id": "a", "text": "same text"}, {"id": "b", "text": "same text"}]
        result = baselines.contamination_audit(records)
        self.assertFalse(result["ok"])
        self.assertEqual(result["exact_duplicates"][0]["ids"], ["a", "b"])

    def test_same_id_twice_is_not_a_finding(self):
        records = [{"id": "a", "text": "same text"}, {"id": "a", "text": "same text"}]
        self.assertTrue(baselines.contamination_audit(records)["ok"])

    def test_near_duplicate_across_ids_fails(self):
        words = " ".join(f"w{i}" for i in range(60))
        records = [
            {"id": "a", "text": words},
            {"id": "b", "text": words + " extra"},
            {"id": "c", "text": "totally unrelated content with no shared words here"},
        ]
        result = baselines.contamination_audit(records)
        self.assertFalse(result["ok"])
        self.assertEqual(result["near_duplicates"][0]["ids"], ["a", "b"])
        self.assertGreaterEqual(result["near_duplicates"][0]["jaccard"], 0.8)

    def test_distinct_records_pass(self):
        records = [
            {"id": "a", "text": "alpha bravo charlie delta echo foxtrot"},
            {"id": "b", "text": "golf hotel india juliet kilo lima mike"},
        ]
        self.assertTrue(baselines.contamination_audit(records)["ok"])

    def test_records_without_text_are_skipped(self):
        records = [{"id": "a", "text": ""}, {"id": "b", "text": "real text here now"}]
        result = baselines.contamination_audit(records)
        self.assertEqual(result["skipped"], 1)
        self.assertTrue(result["ok"])

    def test_a_long_shared_prefix_is_judged_on_the_full_records(self):
        # 519 shared words, then 1,024 words of each record's own: full 8-gram Jaccard is 512/2560 = 0.2,
        # though the first 512 shingles of each are identical.
        prefix = [f"p{i}" for i in range(519)]
        records = [{"id": tag, "text": " ".join(prefix + [f"{tag}{i}" for i in range(1024)])} for tag in "ab"]
        result = baselines.contamination_audit(records)
        self.assertTrue(result["ok"], result["findings"])
        self.assertTrue(result["complete"])
        self.assertEqual(result["near_duplicates"], [])

    def test_a_long_near_duplicate_is_still_found(self):
        words = [f"w{i}" for i in range(2000)]
        records = [{"id": "a", "text": " ".join(words)}, {"id": "b", "text": " ".join(words + ["tail"])}]
        result = baselines.contamination_audit(records)
        self.assertFalse(result["ok"])
        self.assertEqual(result["near_duplicates"][0]["ids"], ["a", "b"])

    def test_too_many_candidate_pairs_is_incomplete_not_clean(self):
        # Five records that share every band would make 10 pairs; a budget of 3 cannot hold them.
        records = [{"id": f"r{i}", "text": f"one two three four five six seven eight x{i}"} for i in range(5)]
        with mock.patch.object(baselines, "MAX_CANDIDATE_PAIRS", 3), \
                mock.patch.object(baselines, "_minhash", lambda shingles: (0,) * baselines._NUM_HASHES):
            result = baselines.contamination_audit(records)
        self.assertFalse(result["complete"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["near_duplicates"], [])
        self.assertTrue(any("audit incomplete" in f for f in result["findings"]))

    def test_more_records_than_the_limit_is_refused_not_truncated(self):
        # The first 100,000 records passing says nothing about the ones that were left out.
        records = [{"id": f"r{i}", "text": f"unique text number {i}"} for i in range(3)]
        with mock.patch.object(baselines, "MAX_RECORDS", 2), self.assertRaises(ValueError) as refused:
            baselines.contamination_audit(records)
        self.assertIn("3 records, more than the limit of 2", str(refused.exception))

    def test_an_audit_at_the_record_limit_is_whole(self):
        records = [{"id": f"r{i}", "text": f"unique text number {i}"} for i in range(2)]
        with mock.patch.object(baselines, "MAX_RECORDS", 2):
            result = baselines.contamination_audit(records)
        self.assertEqual((result["n_records"], result["ok"], result["complete"]), (2, True, True))


class BaselineAudit(unittest.TestCase):
    def test_full_audit_shape(self):
        result = baselines.baseline_audit(_rows())
        self.assertEqual(result["schema"], "coreglass/baseline-audit/v1")
        self.assertIn("majority", result)
        self.assertIn("knn", result)
        self.assertIn("wordgram", result)
        self.assertIn("contamination", result)

    def test_unlabelled_rows_fail(self):
        result = baselines.baseline_audit([{"id": "x", "text": "no label here"}])
        self.assertFalse(result["ok"])
        self.assertTrue(any("no label-bearing" in f for f in result["findings"]))

    def test_duplicate_text_in_rows_fails_audit(self):
        result = baselines.baseline_audit([
            {"id": "a", "label": "yes", "score": 0.9, "text": "identical answer text"},
            {"id": "b", "label": "yes", "score": 0.9, "text": "identical answer text"},
        ])
        self.assertFalse(result["ok"])
        self.assertTrue(result["contamination"]["exact_duplicates"])
