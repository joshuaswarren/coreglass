"""The prefix-salt audit fails closed when base_salt is absent: salts that
cannot be checked against the keyed derivation are a named finding, not a
silent pass. Pins the fail-open (a forged salts map used to audit clean) and
the behaviors around it. Pure receipt validators; no GPU, no network."""

from __future__ import annotations

import importlib
import pathlib
import unittest

spec = importlib.util.spec_from_file_location(
    "dory2", pathlib.Path(__file__).resolve().parent.parent / "coreglass" / "dory2.py")
d2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d2)

_FORGED = {"depths": [2, 4], "salts": {"2": "deadbeef", "4": "cafef00d"}}


class BaseSaltMissing(unittest.TestCase):
    def test_forged_salts_without_base_salt_are_named(self):
        rules = [f["rule"] for f in d2.validate_prefix_salts(_FORGED)["findings"]]
        self.assertIn(d2.RULE_BASE_SALT_MISSING, rules)

    def test_true_derivation_passes_clean(self):
        salt = d2.salt_for_depth("s3cret", 2)
        receipt = {"base_salt": "s3cret", "depths": [2], "salts": {"2": salt}}
        self.assertEqual(d2.validate_prefix_salts(receipt)["findings"], [])

    def test_a_wrong_derivation_is_still_caught(self):
        receipt = {"base_salt": "s3cret", "depths": [2], "salts": {"2": "deadbeef"}}
        rules = [f["rule"] for f in d2.validate_prefix_salts(receipt)["findings"]]
        self.assertEqual(rules, [d2.RULE_DEPTH_UNSALTED])

    def test_the_empty_receipt_rule_is_unchanged(self):
        rules = [f["rule"] for f in d2.validate_prefix_salts({})["findings"]]
        self.assertEqual(rules, [d2.RULE_RECEIPT_EMPTY])

    def test_replays_are_judged_alongside_the_missing_salt(self):
        salt = d2.salt_for_depth("s3cret", 2)
        receipt = {"depths": [2], "salts": {"2": salt},
                   "replays": [{"taken_at_depth": 2, "served_at_depth": 4}]}
        rules = [f["rule"] for f in d2.validate_prefix_salts(receipt)["findings"]]
        self.assertIn(d2.RULE_BASE_SALT_MISSING, rules)
        self.assertIn(d2.RULE_CROSS_DEPTH_REUSE, rules)

    def test_a_base_salt_only_receipt_still_audits_replays(self):
        receipt = {"base_salt": "s3cret",
                   "replays": [{"taken_at_depth": 2, "served_at_depth": 4}]}
        rules = [f["rule"] for f in d2.validate_prefix_salts(receipt)["findings"]]
        self.assertEqual(rules, [d2.RULE_CROSS_DEPTH_REUSE])


if __name__ == "__main__":
    unittest.main()
