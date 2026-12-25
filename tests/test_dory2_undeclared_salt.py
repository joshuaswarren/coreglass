"""The prefix-salt audit fails closed on a salts entry at a depth the receipt
never declares: nothing audits such an entry, so a forged salt map passed
clean beside the declared depths - and a salts-only receipt produced no
findings at all. Pure receipt validators; no GPU, no network."""

from __future__ import annotations

import importlib
import pathlib
import unittest

spec = importlib.util.spec_from_file_location(
    "dory2", pathlib.Path(__file__).resolve().parent.parent / "coreglass" / "dory2.py")
d2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d2)


class UndeclaredSalt(unittest.TestCase):
    def test_a_salt_at_an_undeclared_depth_is_named(self):
        salt = d2.salt_for_depth("s3cret", 2)
        receipt = {"base_salt": "s3cret", "depths": [2],
                   "salts": {"2": salt, "9": "forged"}}
        rules = [f["rule"] for f in d2.validate_prefix_salts(receipt)["findings"]]
        self.assertEqual(rules, [d2.RULE_UNDECLARED_SALT])

    def test_a_salts_only_receipt_does_not_pass_clean(self):
        rules = [f["rule"] for f in
                 d2.validate_prefix_salts({"salts": {"9": "forged"}})["findings"]]
        self.assertEqual(rules, [d2.RULE_UNDECLARED_SALT])

    def test_a_non_numeric_salts_key_is_undeclared(self):
        receipt = {"depths": [2], "salts": {"2": "deadbeef", "abc": "x"}}
        rules = [f["rule"] for f in d2.validate_prefix_salts(receipt)["findings"]]
        self.assertIn(d2.RULE_UNDECLARED_SALT, rules)
        self.assertIn(d2.RULE_BASE_SALT_MISSING, rules)

    def test_every_declared_salt_still_audits_clean(self):
        salts = {str(d): d2.salt_for_depth("s3cret", d) for d in (2, 4)}
        receipt = {"base_salt": "s3cret", "depths": [2, 4], "salts": salts}
        self.assertEqual(d2.validate_prefix_salts(receipt)["findings"], [])


if __name__ == "__main__":
    unittest.main()
