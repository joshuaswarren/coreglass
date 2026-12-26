"""`float_audit` classification parity: LUT + Counter path vs a straight per-element classifier.

The optimized `_classify_counts` / `_audit_segment` precompute per-value tables and tally
distinct values with `collections.Counter`; the reference below re-derives every count and
every subnormal run from the raw bits, element by element. Any change that alters results
fails here.
"""

import random

from coreglass import float_audit

COUNTS = float_audit._COUNTS


def _reference_counts(f16, elems):
    """The original per-element classifier, kept verbatim as the reference."""
    c = {k: 0 for k in COUNTS}
    for b in elems:
        s = b >> 15
        if f16:
            e, m = (b >> 10) & 0x1F, b & 0x3FF
        else:
            e, m = (b >> 7) & 0xFF, b & 0x7F
        if e == 0:
            if m == 0:
                c["zero_neg" if s else "zero_pos"] += 1
            else:
                c["sub_neg" if s else "sub_pos"] += 1
                if m == 1:
                    c["sub_min"] += 1
        elif e == (0x1F if f16 else 0xFF):
            c["nan" if m else "inf"] += 1
        else:
            c["normal"] += 1
            if e == 30 if f16 else e >= 253:
                c["high"] += 1
    return c


def _reference_segment(f16, elems):
    """Reference segment row: counts + prefix/suffix/longest subnormal run."""
    seg = float_audit._new_row()
    c = _reference_counts(f16, elems)
    seg["sub"] = c["sub_pos"] + c["sub_neg"]
    seg["sub_min"] = c["sub_min"]
    seg["normal"], seg["high"] = c["normal"], c["high"]
    seg["inf"], seg["nan"] = c["inf"], c["nan"]
    seg["len"] = len(elems)
    seg["nonzero"] = seg["len"] - c["zero_pos"] - c["zero_neg"]
    if seg["sub"] == seg["len"]:
        seg["pre"] = seg["suf"] = seg["run"] = seg["len"]
    elif seg["sub"]:
        cur = 0
        for i, b in enumerate(elems):
            if not float_audit._is_sub(f16, b):
                break
            cur += 1
        seg["pre"] = cur
        cur = 0
        for b in elems:
            cur = cur + 1 if float_audit._is_sub(f16, b) else 0
            if cur > seg["run"]:
                seg["run"] = cur
        seg["suf"] = cur
    return seg


def _sample(rng):
    vals = []
    for _ in range(rng.randrange(0, 4000)):
        r = rng.random()
        if r < 0.08:
            vals.append(rng.randrange(0, 4))
        elif r < 0.28:
            vals.append(rng.randrange(1 << 16))
        elif r < 0.38:
            vals.append(rng.choice([0x0001, 0x8001, 0x0080, 0x7C00, 0xFC00, 0x7E00, 0xFF80, 0x8000, 0]))
        elif r < 0.5:
            vals.append(0)
        else:
            vals.append(rng.choice([rng.randrange(0x0400, 0x7BFF), rng.randrange(0x0080, 0x7F80)]))
    return tuple(vals)


def test_classify_counts_matches_reference():
    rng = random.Random(206)
    for f16 in (True, False):
        for _ in range(20):
            elems = _sample(rng)
            counts = {k: 0 for k in COUNTS}
            assert float_audit._classify_counts(f16, elems) == _reference_counts(f16, elems)
            assert float_audit._audit_segment(f16, elems, counts) == _reference_segment(f16, elems)


def test_all_subnormal_and_all_normal_extremes():
    for f16 in (True, False):
        lo, hi = (0x0001, 0x03FF) if f16 else (0x0001, 0x007F)
        for elems in (tuple(range(lo, hi)), tuple(range(0x0400, 0x7BFF)) if f16 else tuple(range(0x0080, 0x7F80))):
            counts = {k: 0 for k in COUNTS}
            assert float_audit._audit_segment(f16, elems, counts) == _reference_segment(f16, elems)


def test_counts_sum_invariant():
    rng = random.Random(2061)
    for f16 in (True, False):
        for _ in range(10):
            elems = _sample(rng)
            c = float_audit._classify_counts(f16, elems)
            assert c["zero_pos"] + c["zero_neg"] + c["sub_pos"] + c["sub_neg"] + \
                c["normal"] + c["inf"] + c["nan"] == len(elems)
