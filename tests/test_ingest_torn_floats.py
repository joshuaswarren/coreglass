"""Torn log lines must not kill the ingest or poison its numbers.

ingest.float() used to raise on torn matches ("1.23.45"), admit nan/inf
("nan", "1e400"), and IndexError on a short power-tsv row; every one of
those killed or corrupted a whole run. The helpers now skip the bad bits
whole, and these tests pin that behavior.
"""
import math

from coreglass.ingest import _finite, _finite_row


def test_finite_rejects_torn_multi_dot_numbers():
    assert _finite("1.23.45") is None
    assert _finite(".") is None
    assert _finite("..") is None


def test_finite_rejects_nonfinite_poison():
    assert _finite("nan") is None
    assert _finite("inf") is None
    assert _finite("1e400") is None  # parses to inf, not a crash


def test_finite_accepts_plain_numbers():
    assert _finite("12.5") == 12.5
    assert _finite("0") == 0.0
    assert _finite("1e3") == 1000.0


def test_finite_row_skips_short_and_torn_rows():
    assert _finite_row("12.5") is None          # one column: torn write
    assert _finite_row("1.2 nan") is None       # poison token in a column
    assert _finite_row("1.2 3.4.5 5") is None   # torn token among good ones
    assert _finite_row("1.0 2.0 3.0") == [1.0, 2.0, 3.0]


def test_finite_row_roundtrip_is_all_finite():
    row = _finite_row("1 2 3 1e400")
    assert row is None or all(math.isfinite(v) for v in row)
