"""Torn log lines must not kill the ingest or poison its numbers.

ingest.float() used to raise on torn matches ("1.23.45"), admit nan/inf
("nan", "1e400"), and IndexError on a short power-tsv row; every one of
those killed or corrupted a whole run. The helpers now skip the bad bits
whole, and these tests pin that behavior.
"""
import math
import unittest

from coreglass.ingest import _finite, _finite_row


class TornFloatsTest(unittest.TestCase):
    def test_finite_rejects_torn_multi_dot_numbers(self):
        self.assertIsNone(_finite("1.23.45"))
        self.assertIsNone(_finite("."))
        self.assertIsNone(_finite(".."))

    def test_finite_rejects_nonfinite_poison(self):
        self.assertIsNone(_finite("nan"))
        self.assertIsNone(_finite("inf"))
        self.assertIsNone(_finite("1e400"))  # parses to inf, not a crash

    def test_finite_accepts_plain_numbers(self):
        self.assertEqual(_finite("12.5"), 12.5)
        self.assertEqual(_finite("0"), 0.0)
        self.assertEqual(_finite("1e3"), 1000.0)

    def test_finite_row_skips_short_and_torn_rows(self):
        self.assertIsNone(_finite_row("12.5"))          # one column: torn write
        self.assertIsNone(_finite_row("1.2 nan"))       # poison token in a column
        self.assertIsNone(_finite_row("1.2 3.4.5 5"))   # torn token among good ones
        self.assertEqual(_finite_row("1.0 2.0 3.0"), [1.0, 2.0, 3.0])

    def test_finite_row_roundtrip_is_all_finite(self):
        row = _finite_row("1 2 3 1e400")
        self.assertTrue(row is None or all(math.isfinite(v) for v in row))


if __name__ == "__main__":
    unittest.main()
