import unittest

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

    def test_truncation_is_reported(self):
        records = [{"id": f"r{i}", "text": f"unique text number {i}"} for i in range(3)]
        self.assertFalse(baselines.contamination_audit(records, )["truncated"])
        big = [{"id": f"r{i}", "text": f"unique text number {i}"} for i in range(2)]
        result = baselines.contamination_audit(big)
        self.assertEqual(result["n_records"], 2)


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
