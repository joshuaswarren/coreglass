"""requant-audit: were quantized codes written twice, with no record of it? (Workbook #332)

A silent requantization decodes stored codes and writes them again, in another format or with another
scale, and nothing records it. The label still says 8-bit. Three checks, each on what was stored:

* ``lattice``: codes that came from fewer bits sit on a coarse lattice. In a group that uses m codes over a
  span of S, the chance that no two used codes are closer than g, if the codes were placed at random, is
  ``C(S - (m-1)(g-1) - 1, m-2) / C(S-1, m-2)``. Real data clumps, so its codes are closer together than
  random ones and the test is conservative. Fisher's method combines the groups of a tensor.
* ``comb``: a rescale within the same width leaves empty codes (finer scale) or codes that hold two old
  ones (coarser scale). A code counts as empty only between two codes that each hold at least
  ``ln(codes tested / alpha)`` elements, so the chance of one such code anywhere in the tensor is below
  alpha. It needs that many elements per code and says so when a tensor has fewer.
* ``ledger``: a sealed unit (a full KV page, a finished tensor) keeps its format, scale and digest from one
  checkpoint to the next unless the receipt declares an event for it. This check is exact.

A coarse lattice proves how few bits the codes hold. It does not prove who rewrote them: a QAT export or a
table of evenly spaced values leaves the same lattice. A tensor that declares its requantization is
reported and not failed.

Model files are read too:

* GGUF: the lattice check reads the Q8_0, Q4_K, IQ4_XS and IQ4_NL tensors. It finds Q8_0 codes that came from
  Q4_K or from the IQ4 table, and Q4_K or IQ4 codes that came from 2 or 3 bits. ``resident_bytes`` compares the
  weights an engine holds after loading with the bytes of the file's tensors.
* safetensors with EXL3 tensors: the bits each trellis holds, from its shape, against the labels the converter
  wrote beside the file.
* ``before``: an earlier copy of either kind. Every tensor is a sealed unit of the ledger, so a tensor of
  another type or shape, or of other bytes, is a finding. Only this sees a rewrite at the same width.

Standard library only.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import statistics
import struct
import threading
from collections import Counter
from itertools import pairwise
from pathlib import Path

from . import float_audit, gguf_audit
from .bench_receipt import _keys, _text, _unique

SCHEMA = "coreglass/requant-receipt/v1"
REPORT_SCHEMA = "coreglass/requant-audit/v1"
ALPHA = 1e-6
UNEVEN_RATIO = 1.5    # a code that holds two old codes holds 2x a neighbour that holds one
UNEVEN_NEEDED = 3     # one tall code is the mode of an honest histogram
GGUF_BLOCKS = 1024
EVENTS = ("requant", "evict")
# What an engine can repack a tensor to as it loads, to hold fewer bytes than the file.
REPACKS = (("F32", "F16"), ("F32", "BF16"), ("F16", "Q8_0"), ("BF16", "Q8_0"), ("Q8_0", "Q6_K"), ("Q8_0", "Q4_0"),
           ("Q6_K", "Q4_K"), ("Q5_K", "Q4_K"))
GROUP = 32            # codes that share one scale in Q8_0, Q4_K, IQ4_XS and IQ4_NL
EXL3_HEADS = ("lm_head", "head")  # the output layer: `head_bits` is its label, and `bits` leaves it out
IQ4_TABLE = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)  # kvalues_iq4nl, ggml-quants.c
KNOWN_SHARE = 0.9     # of the coarse groups must fit a known table for the finding to name it


def _roundf(x):
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


# What Q8_0 makes of 32 values of the IQ4 table: the largest one used goes to 127, under either sign of the scale.
IQ4_IN_Q8_0 = tuple(frozenset(sign * _roundf(v * 127 / abs(top)) for v in IQ4_TABLE if abs(v) <= abs(top))
                    for top in IQ4_TABLE for sign in (1, -1))
_IQ4_IN_Q8_0_MASKS = tuple(functools.reduce(int.__or__, (1 << (c + 128) for c in s), 0) for s in IQ4_IN_Q8_0)
# Keep only maximal masks, sorted largest-first, plus their union for a 1-op reject.
_IQ4_IN_Q8_0_MAXIMAL = tuple(sorted(
    (m for m in set(_IQ4_IN_Q8_0_MASKS)
     if not any(m != other and (m & other) == m for other in _IQ4_IN_Q8_0_MASKS)),
    key=int.bit_count,
    reverse=True,
))
_IQ4_IN_Q8_0_UNION = functools.reduce(int.__or__, _IQ4_IN_Q8_0_MAXIMAL, 0)
_S8_BIT = tuple(1 << (b ^ 0x80) for b in range(256))
_NIB_PAIR_BIT = tuple((1 << (b & 15)) | (1 << (16 + (b >> 4))) for b in range(256))
_BYTE_POS = tuple(tuple(i for i in range(8) if (b >> i) & 1) for b in range(256))
_BYTE_POS_HI = tuple(tuple(i + 8 for i in range(8) if (b >> i) & 1) for b in range(256))
_INT_TYPE_SET = {int}
_LGAMMA_FACT = [math.lgamma(k + 1) for k in range(256)]
_LGAMMA_LOCK = threading.Lock()
_BULK_READ_MAX_BYTES = 4 * 1024 * 1024


def _ensure_lgamma(limit):
    if limit >= len(_LGAMMA_FACT):
        # Extend under a lock and re-read the length inside it: two callers
        # that both pass the outer check must not append overlapping ranges.
        with _LGAMMA_LOCK:
            _LGAMMA_FACT.extend(
                math.lgamma(k + 1) for k in range(len(_LGAMMA_FACT), limit + 1))
    return _LGAMMA_FACT


def _nibbles(raw):
    return [b & 15 for b in raw], [b >> 4 for b in raw]


def _split(raw):
    """32 codes in 16 bytes: codes 0 to 15 are in the low 4 bits and codes 16 to 31 in the high 4."""
    low, high = _nibbles(raw)
    return low + high


def _q8_0_codes(raw):
    """block_q8_0: an f16 scale, then 32 int8 codes."""
    return [list(struct.unpack_from("<32b", raw, 2))]


def _q4_k_codes(raw):
    """block_q4_K: f16 d and dmin, 12 bytes of 6-bit scales and mins, then 8 sub-blocks of 32 codes.

    Two sub-blocks share 32 bytes: the first is in the low 4 bits of each byte and the second in the high 4.
    """
    return [codes for at in range(16, 144, 32) for codes in _nibbles(raw[at:at + 32])]


def _iq4_xs_codes(raw):
    """block_iq4_xs: f16 d, 6 bytes of 6-bit scales, then 8 sub-blocks of 32 codes, each a place in IQ4_TABLE."""
    return [_split(raw[at:at + 16]) for at in range(8, 136, 16)]


def _iq4_nl_codes(raw):
    """block_iq4_nl: an f16 scale, then 32 codes, each a place in IQ4_TABLE."""
    return [_split(raw[2:18])]


# ggml type -> (bits of one code, groups of GROUP codes in one block of the file, value of each code if not even)
GGUF_CODES = {8: (8, _q8_0_codes, None), 12: (4, _q4_k_codes, None), 20: (4, _iq4_nl_codes, IQ4_TABLE),
              23: (4, _iq4_xs_codes, IQ4_TABLE)}


def _log_comb(n, k):
    lg = _LGAMMA_FACT
    if n >= len(lg):
        lg = _ensure_lgamma(n)
    return lg[n] - lg[k] - lg[n - k]


@functools.cache
def _spread(points, inner, gap):
    """Ways to keep the first and last of `points` and `inner` of those between, each `gap` or more from the next."""
    ways = [[1] + [0] * (inner + 1)] + [[0] * (inner + 2) for _ in points[1:]]
    for j in range(1, len(points)):
        for i in range(j):
            if points[j] - points[i] >= gap:
                for kept in range(inner + 1):
                    ways[j][kept + 1] += ways[i][kept]
    return ways[-1][inner + 1]


@functools.lru_cache(maxsize=16384)
def _lattice_plain_mask_coarse(mask):
    n = mask.bit_count()
    m = mask
    lsb = m & -m
    first = lsb.bit_length() - 1
    prev = first
    m ^= lsb
    gaps = []
    append = gaps.append
    min_gap = 1 << 30
    max_gap = 0
    while m:
        lsb = m & -m
        pos = lsb.bit_length() - 1
        g = pos - prev
        append(g)
        if g < min_gap:
            min_gap = g
        if g > max_gap:
            max_gap = g
        prev = pos
        m ^= lsb
    span = prev - first
    gap = min_gap
    inner = n - 2
    lg = _LGAMMA_FACT
    n1 = span - 1
    if n1 >= len(lg):
        lg = _ensure_lgamma(n1)
    n2 = span - (n - 1) * (gap - 1) - 1
    score = (lg[n1] - lg[inner] - lg[n1 - inner]) - (lg[n2] - lg[inner] - lg[n2 - inner])
    limit = 2 * gap
    if max_gap < limit:
        single_cnt = n - 1
        single_sum = span
    else:
        single_sum = 0
        single_cnt = 0
        for g in gaps:
            if g < limit:
                single_sum += g
                single_cnt += 1
    return score, gap, 1 + round(span * single_cnt / single_sum), n


def _lattice_plain_mask(mask):
    n = mask.bit_count()
    if n < 3:
        if n < 2:
            return 0.0, None, None, n
        return 0.0, mask.bit_length() - (mask & -mask).bit_length(), None, 2
    if mask & (mask >> 1):
        return 0.0, 1, None, n
    return _lattice_plain_mask_coarse(mask)


@functools.lru_cache(maxsize=65536)
def _lattice_4bit_plain(mask):
    return _lattice_plain_mask_coarse(mask)


@functools.lru_cache(maxsize=65536)
def _lattice_table_mask(mask, table):
    idxs = _BYTE_POS[mask & 0xFF] + _BYTE_POS_HI[mask >> 8]
    n = len(idxs)
    if n < 2:
        return 0.0, None, None, n
    points = table[idxs[0]:idxs[-1] + 1]
    used = [table[c] for c in idxs]
    gaps = [b - a for a, b in pairwise(used)]
    gap = min(gaps)
    if n < 3 or gap < 2:
        return 0.0, gap, None, n
    span = used[-1] - used[0]
    inner = n - 2
    if len(points) - 2 == inner:
        score = 0.0
    else:
        score = _log_comb(len(points) - 2, inner) - math.log(_spread(points, inner, gap))
    limit = 2 * gap
    single_sum = 0
    single_cnt = 0
    for g in gaps:
        if g < limit:
            single_sum += g
            single_cnt += 1
    return score, gap, 1 + round(span * single_cnt / single_sum), n


def _decode_q8_0_masks(raw, offsets):
    s8 = _S8_BIT
    full_out, half_out = [], []
    f_app, h_app = full_out.append, half_out.append
    for off in offsets:
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = raw[off + 2:off + 18]
        m0 = (s8[b0] | s8[b1] | s8[b2] | s8[b3] | s8[b4] | s8[b5] | s8[b6] | s8[b7] |
              s8[b8] | s8[b9] | s8[b10] | s8[b11] | s8[b12] | s8[b13] | s8[b14] | s8[b15])
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = raw[off + 18:off + 34]
        m1 = (s8[b0] | s8[b1] | s8[b2] | s8[b3] | s8[b4] | s8[b5] | s8[b6] | s8[b7] |
              s8[b8] | s8[b9] | s8[b10] | s8[b11] | s8[b12] | s8[b13] | s8[b14] | s8[b15])
        f_app(m0 | m1)
        h_app(m0)
        h_app(m1)
    return full_out, half_out


def _decode_q4_k_masks(raw, offsets):
    npb = _NIB_PAIR_BIT
    full_out, half_out = [], []
    f_app, h_app = full_out.append, half_out.append
    for off in offsets:
        for rel in (16, 48, 80, 112):
            at = off + rel
            b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = raw[at:at + 16]
            p0 = (npb[b0] | npb[b1] | npb[b2] | npb[b3] | npb[b4] | npb[b5] | npb[b6] | npb[b7] |
                  npb[b8] | npb[b9] | npb[b10] | npb[b11] | npb[b12] | npb[b13] | npb[b14] | npb[b15])
            b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = raw[at + 16:at + 32]
            p1 = (npb[b0] | npb[b1] | npb[b2] | npb[b3] | npb[b4] | npb[b5] | npb[b6] | npb[b7] |
                  npb[b8] | npb[b9] | npb[b10] | npb[b11] | npb[b12] | npb[b13] | npb[b14] | npb[b15])
            lo0, hi0 = p0 & 0xFFFF, p0 >> 16
            lo1, hi1 = p1 & 0xFFFF, p1 >> 16
            f_app(lo0 | lo1)
            f_app(hi0 | hi1)
            h_app(lo0)
            h_app(lo1)
            h_app(hi0)
            h_app(hi1)
    return full_out, half_out


def _decode_iq4_xs_masks(raw, offsets):
    npb = _NIB_PAIR_BIT
    full_out, half_out = [], []
    f_app, h_app = full_out.append, half_out.append
    for off in offsets:
        for rel in (8, 24, 40, 56, 72, 88, 104, 120):
            at = off + rel
            b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = raw[at:at + 16]
            p = (npb[b0] | npb[b1] | npb[b2] | npb[b3] | npb[b4] | npb[b5] | npb[b6] | npb[b7] |
                 npb[b8] | npb[b9] | npb[b10] | npb[b11] | npb[b12] | npb[b13] | npb[b14] | npb[b15])
            m0, m1 = p & 0xFFFF, p >> 16
            f_app(m0 | m1)
            h_app(m0)
            h_app(m1)
    return full_out, half_out


def _decode_iq4_nl_masks(raw, offsets):
    npb = _NIB_PAIR_BIT
    full_out, half_out = [], []
    f_app, h_app = full_out.append, half_out.append
    for off in offsets:
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = raw[off + 2:off + 18]
        p = (npb[b0] | npb[b1] | npb[b2] | npb[b3] | npb[b4] | npb[b5] | npb[b6] | npb[b7] |
             npb[b8] | npb[b9] | npb[b10] | npb[b11] | npb[b12] | npb[b13] | npb[b14] | npb[b15])
        m0, m1 = p & 0xFFFF, p >> 16
        f_app(m0 | m1)
        h_app(m0)
        h_app(m1)
    return full_out, half_out


_GGUF_MASK_DECODERS = {
    8: (_q8_0_codes, _decode_q8_0_masks),
    12: (_q4_k_codes, _decode_q4_k_masks),
    20: (_iq4_nl_codes, _decode_iq4_nl_masks),
    23: (_iq4_xs_codes, _decode_iq4_xs_masks),
}


def lattice(codes, table=None):
    """(-ln p, smallest gap, lattice points, codes used) of one group. p is 1 below three used codes or at gap 1.

    The lattice points are the used codes and the ones skipped between them. One step is the mean of the gaps
    below twice the smallest, because a step that is not a whole number of codes leaves gaps of two sizes.
    `table` holds the value of each code where the values are not evenly spaced. The gaps are then between values,
    and the chance is counted over the table values between the two outermost used ones.
    """
    used_set = set(codes)
    n = len(used_set)
    if n < 3:
        if n < 2:
            return 0.0, None, None, n
        a, b = sorted(used_set)
        return 0.0, (table[b] - table[a]) if table else (b - a), None, 2
    used = sorted(used_set)
    if table:
        points = tuple(table[used[0]:used[-1] + 1])
        used = [table[c] for c in used]
        gaps = [b - a for a, b in pairwise(used)]
        gap = min(gaps)
        if gap < 2:
            return 0.0, gap, None, n
        span = used[-1] - used[0]
        inner = n - 2
        score = _log_comb(len(points) - 2, inner) - math.log(_spread(points, inner, gap))
    else:
        span = used[-1] - used[0]
        if span == n - 1:
            return 0.0, 1, None, n
        prev = used[0]
        gaps = []
        gap = span
        for u in used[1:]:
            g = u - prev
            if g < 2:
                return 0.0, g, None, n
            gaps.append(g)
            if g < gap:
                gap = g
            prev = u
        inner = n - 2
        score = _log_comb(span - 1, inner) - _log_comb(span - (n - 1) * (gap - 1) - 1, inner)
    limit = 2 * gap
    single_sum = 0
    single_cnt = 0
    for g in gaps:
        if g < limit:
            single_sum += g
            single_cnt += 1
    return score, gap, 1 + round(span * single_cnt / single_sum), n


def log_fisher(total, groups):
    """ln of the chance that `groups` independent p-values give sum(-ln p) of `total` or more (Fisher's method)."""
    if total <= 0 or not groups:
        return 0.0
    log_total = math.log(total)
    lg = _LGAMMA_FACT
    if groups > len(lg):
        lg = _ensure_lgamma(groups)
    # k * log_total - lgamma(k + 1) is concave in k with maximum near k = int(total).
    peak = groups - 1 if total >= groups - 1 else int(total)
    top = peak * log_total - lg[peak]
    if peak > 0:
        left = (peak - 1) * log_total - lg[peak - 1]
        if left > top:
            peak -= 1
            top = left
    if peak + 1 < groups:
        right = (peak + 1) * log_total - lg[peak + 1]
        if right > top:
            peak += 1
            top = right
    # Terms below top - 746 underflow exp() to 0.0 and leave math.fsum() unchanged.
    cutoff = top - 746.0
    exp_terms = [1.0]
    k = peak - 1
    while k >= 0:
        t = k * log_total - lg[k]
        if t < cutoff:
            break
        exp_terms.append(math.exp(t - top))
        k -= 1
    k = peak + 1
    while k < groups:
        t = k * log_total - lg[k]
        if t < cutoff:
            break
        exp_terms.append(math.exp(t - top))
        k += 1
    return min(0.0, -total + top + math.log(math.fsum(exp_terms)))


def _n(count, noun):
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _log10(ln_p):
    return round(ln_p / math.log(10), 2)


def _chance(log10_p):
    """Display an approximate probability without rounding it to a power of ten or underflowing."""
    if log10_p > -2:
        return f"{10**log10_p:.2g}"
    exponent = math.floor(log10_p)
    mantissa = f"{10**(log10_p - exponent):.2g}"
    return f"1e{exponent + 1}" if mantissa == "10" else f"{mantissa}e{exponent}"


def _lattice_summary(n_groups, scores, coarse_gaps, coarse_points, max_used, alpha):
    ln_p = log_fisher(math.fsum(scores), n_groups)
    return {
        "groups": n_groups,
        "coarse_groups": len(coarse_gaps),
        "codes_used_max": max_used,
        "log10_p": _log10(ln_p),
        "caught": ln_p <= math.log(alpha),
        "source": None,
        "source_bits": math.ceil(math.log2(statistics.median_high(coarse_points))) if coarse_points else None,
        "gap": statistics.median_high(coarse_gaps) if coarse_gaps else None,
    }


def _lattice_report(groups, alpha, table=None, known=()):
    """Lattice evidence over the groups of one tensor.

    `known` names tables of values that are not evenly spaced: (name, bits, sets of codes that a group of them
    leaves). A table is the source when KNOWN_SHARE of the coarse groups fit one of its sets.
    """
    rows = [lattice(g, table) for g in groups]
    scores = [r[0] for r in rows if r[0]]
    coarse_gaps = [gap for score, gap, _points, _used in rows if score > 0]
    coarse_points = [points for score, _gap, points, _used in rows if score > 0]
    report = _lattice_summary(len(rows), scores, coarse_gaps, coarse_points, max(r[3] for r in rows), alpha)
    for name, bits, sets in known if report["caught"] else ():
        used = [frozenset(g) for g, row in zip(groups, rows, strict=True) if row[0] > 0]
        if sum(any(u <= s for s in sets) for u in used) >= KNOWN_SHARE * len(used):
            report.update(source=name, source_bits=bits)
    return report


def _lattice_report_masks(masks, alpha, table=None, bits=8, known_masks=()):
    scores = []
    coarse_gaps = []
    coarse_points = []
    coarse_masks = []
    s_app = scores.append
    g_app = coarse_gaps.append
    p_app = coarse_points.append
    m_app = coarse_masks.append
    max_used = 0
    if table is None:
        eval_mask = _lattice_4bit_plain if bits == 4 else _lattice_plain_mask_coarse
        for m in masks:
            n = m.bit_count()
            if n > max_used:
                max_used = n
            if n >= 3 and not (m & (m >> 1)):
                score, gap, points, _ = eval_mask(m)
                if score:
                    s_app(score)
                if score > 0:
                    g_app(gap)
                    p_app(points)
                    m_app(m)
    else:
        for m in masks:
            n = m.bit_count()
            if n > max_used:
                max_used = n
            # A contiguous run of set bits (all table entries between endpoints used) always has score == +0.0.
            if n >= 3 and ((m + (m & -m)) & m):
                score, gap, points, _ = _lattice_table_mask(m, table)
                if score:
                    s_app(score)
                if score > 0:
                    g_app(gap)
                    p_app(points)
                    m_app(m)
    report = _lattice_summary(len(masks), scores, coarse_gaps, coarse_points, max_used, alpha)
    if report["caught"] and known_masks:
        threshold = KNOWN_SHARE * len(coarse_masks)
        for name, src_bits, union_sm, set_masks in known_masks:
            cache = {}
            matched = 0
            for m in coarse_masks:
                ok = cache.get(m)
                if ok is None:
                    if (m & union_sm) != m:
                        ok = False
                    else:
                        ok = False
                        for sm in set_masks:
                            if (m & sm) == m:
                                ok = True
                                break
                    cache[m] = ok
                if ok:
                    matched += 1
            if matched >= threshold:
                report.update(source=name, source_bits=src_bits)
    return report


def _chernoff(count, mean):
    """Exponent of the Chernoff bound on a Poisson count of `mean` being as far away as `count`."""
    return mean - count + (count * math.log(count / mean) if count else 0.0)


def _comb(hist, need, zero):
    """(codes that could be tested, empty codes, uneven codes) inside the used range of one histogram."""
    if len(hist) < 2:
        return 0, [], []
    if need <= 0:
        tested, holes, odd = 0, [], []
        for code in range(min(hist) + 1, max(hist)):
            here, low, high = hist.get(code, 0), *sorted((hist.get(code - 1, 0), hist.get(code + 1, 0)))
            tested += low >= need
            if not here:
                holes += [code] * (low >= need)
            elif (here * UNEVEN_RATIO <= low and _chernoff(here, low) >= need) or (
                    code != zero and here >= UNEVEN_RATIO * high > 0 and _chernoff(here, high) >= need):
                odd.append(code)
        return tested, holes, odd if len(odd) >= UNEVEN_NEEDED else []
    max_c = max(hist.values())
    if max_c < need and (max_c < UNEVEN_RATIO or _chernoff(max_c, 1) < need):
        return 0, [], []
    lo, hi = min(hist), max(hist)
    if hi - lo <= 1:
        return 0, [], []
    tested, holes, odd = 0, [], []
    hget = hist.get
    ratio = UNEVEN_RATIO
    for code, here in hist.items():
        if here >= need and not hget(code + 1, 0) and hget(code + 2, 0) >= need:
            tested += 1
            holes.append(code + 1)
        if here > 0 and lo < code < hi:
            a = hget(code - 1, 0)
            b = hget(code + 1, 0)
            if a <= b:
                low, high = a, b
            else:
                low, high = b, a
            if low >= need:
                tested += 1
            if (here * ratio <= low and _chernoff(here, low) >= need) or (
                    code != zero and here >= ratio * high > 0 and _chernoff(here, high) >= need):
                odd.append(code)
    if holes:
        holes.sort()
    if len(odd) >= UNEVEN_NEEDED:
        odd.sort()
    else:
        odd = []
    return tested, holes, odd


def _comb_report(groups, alpha, zero):
    """Empty and uneven codes in the histogram of each group, or of all groups pooled when no group shows any.

    Empty: no element, and `need` or more in each neighbour. Uneven: UNEVEN_RATIO above both neighbours or below
    both, further than chance allows; UNEVEN_NEEDED in one histogram, because an honest one has a mode.
    """
    hists = [Counter(g) for g in groups]
    pooled = Counter()
    for g in groups:
        pooled.update(g)
    inside = sum(max(0, max(h) - min(h) - 1) for h in (*hists, pooled))
    if not inside:
        return {"codes_tested": 0, "need": None, "empty": 0, "uneven": 0, "period": None}
    need = math.log(inside) - math.log(alpha)
    rows = [_comb(h, need, zero) for h in hists]
    if not any(holes or odd for _, holes, odd in rows):
        rows.append(_comb(pooled, need, zero))
    spacing = [b - a for _, holes, _ in rows for a, b in pairwise(holes)]
    return {"codes_tested": sum(r[0] for r in rows), "need": math.ceil(need), "empty": sum(len(r[1]) for r in rows),
            "uneven": sum(len(r[2]) for r in rows),
            "period": statistics.median_high(spacing) if spacing else None}  # codes from one empty code to the next


def _codes(row, where):
    bits = row["bits"]
    if type(bits) is not int or not 1 <= bits <= 16:
        raise ValueError(f"{where}.bits: expected a whole number from 1 to 16")
    groups = row["groups"]
    if not isinstance(groups, list) or not groups or not all(isinstance(g, list) and g for g in groups):
        raise ValueError(f"{where}.groups: expected a non-empty list of non-empty lists of codes")
    low = high = None
    for g in groups:
        if set(map(type, g)) != _INT_TYPE_SET:
            raise ValueError(f"{where}.groups: codes are whole numbers")
        g_low, g_high = min(g), max(g)
        if low is None or g_low < low:
            low = g_low
        if high is None or g_high > high:
            high = g_high
    if high - low >= 1 << bits:
        raise ValueError(f"{where}.groups: codes run from {low} to {high}, more than {bits} bits hold")
    return groups


def _build_audit_result(name, bits, elements, lat, cmb, declared, table):
    report = {"name": name, "bits": bits, "elements": elements, "declared": declared,
              "lattice": lat, "comb": cmb}
    found = {}
    if lat["caught"]:
        source = f"the {lat['source']} table leaves" if lat["source"] else f"a {lat['source_bits']}-bit source leaves"
        found["coarse-lattice"] = (
            f"{'table values of the ' if table else ''}used codes are {lat['gap']} or more apart in "
            f"{lat['coarse_groups']} of {_n(lat['groups'], 'group')} (chance ≈ {_chance(lat['log10_p'])}), "
            f"as {source} them; the label says {bits} bits")
    if cmb and cmb["empty"]:
        every = cmb["period"]
        found["empty-codes"] = f"{_n(cmb['empty'], 'empty code')} between codes that each hold {cmb['need']} or more"
        if every and every > 1:
            ratio = every / (every - 1)
            found["empty-codes"] += f", one every {every} codes, as a rescale by about {ratio:.3g} leaves them"
    if cmb and cmb["uneven"]:
        found["uneven-codes"] = (f"{_n(cmb['uneven'], 'code')} hold {UNEVEN_RATIO:g}x both neighbours or more, or that "
                                 "much less than both, as a rescale to a coarser scale leaves them")
    return report, [{"kind": kind, "tensor": name, "declared": declared is not None,
                     "detail": f"{name}: {detail}" + (f" (declared: {declared})" if declared else "")}
                    for kind, detail in found.items()]


def audit_codes(name, bits, groups, *, alpha=ALPHA, zero=0, declared=None, comb=True, table=None, known=()):
    """One tensor's report and its findings. `groups` are the quantization groups, each a list of codes."""
    lat = _lattice_report(groups, alpha, table, known)
    cmb = _comb_report(groups, alpha, zero) if comb else None
    return _build_audit_result(name, bits, sum(len(g) for g in groups), lat, cmb, declared, table)


def _units(point, where):
    """{id: sealed, format, scale, zero, digest} at one checkpoint. A unit is sealed unless it says otherwise."""
    _keys(point, where, ("id", "units"), ("label",))
    if not isinstance(point["units"], list):
        raise ValueError(f"{where}.units: expected a list")
    units = {}
    for k, unit in enumerate(point["units"]):
        at = f"{where}.units[{k}]"
        _keys(unit, at, ("id", "format"), ("digest", "scale", "zero", "sealed"))
        for key in set(unit) & {"id", "digest", "format"}:
            _text(unit[key], f"{at}.{key}")
        if type(unit.get("sealed", True)) is not bool:
            raise ValueError(f"{at}.sealed: expected true or false")
        if unit["id"] in units:
            raise ValueError(f"{where}.units: ids must be unique")
        units[unit["id"]] = {"sealed": unit.get("sealed", True), "format": unit["format"], "scale": unit.get("scale"),
                             "zero": unit.get("zero"), "digest": unit.get("digest")}
    return units


def audit_ledger(ledger, *, files=False):
    """Sealed units that changed or went missing between checkpoints with no event that declares it.

    `files` words the findings for two copies of a model file, where a unit is a tensor and no event exists.
    """
    _keys(ledger, "ledger", ("checkpoints",), ("events",))
    points = _unique(ledger["checkpoints"], "ledger.checkpoints")
    if len(points) < 2:
        raise ValueError("ledger.checkpoints: a change needs 2 or more checkpoints")
    events = {}
    if not isinstance(ledger.get("events", []), list):
        raise ValueError("ledger.events: expected a list")
    for i, event in enumerate(ledger.get("events", [])):
        where = f"ledger.events[{i}]"
        _keys(event, where, ("checkpoint", "unit", "kind"), ("note",))
        for key in ("checkpoint", "unit"):
            _text(event[key], f"{where}.{key}")
        if event["kind"] not in EVENTS:
            raise ValueError(f"{where}.kind: expected one of {', '.join(EVENTS)}")
        if event["checkpoint"] not in {p["id"] for p in points[1:]}:
            raise ValueError(f"{where}.checkpoint: {event['checkpoint']!r} is not a checkpoint after the first")
        if events.setdefault((event["checkpoint"], event["unit"]), event["kind"]) != event["kind"]:
            raise ValueError(f"{where}: two kinds of event for one unit at one checkpoint")
    states = [_units(point, f"ledger.checkpoints[{i}]") for i, point in enumerate(points)]
    findings, sealed, blind, declared, used = [], set(), set(), 0, set()
    for point, before, after in zip(points[1:], states, states[1:], strict=False):
        at = f"at {point['id']}" + (f" ({_text(point['label'], 'label')})" if "label" in point else "")
        for name, old in before.items():
            if not old["sealed"]:
                continue
            sealed.add(name)
            new, kind = after.get(name), events.get((point["id"], name))
            if new is None:
                changes, cover, finding = ["is gone"], "evict", "silent-drop"
            else:
                changes = [f"{key} {old[key]!r} -> {new[key]!r}" for key in ("format", "scale", "zero", "sealed")
                           if old[key] != new[key]]
                if None in (old["digest"], new["digest"]):
                    blind.add(name)
                elif not changes and old["digest"] != new["digest"]:
                    changes = ["other bytes under the same type and shape" if files else
                               "codes rewritten under the same format and scale"]
                cover, finding = "requant", "silent-requant"
            if not changes:
                continue
            if kind == cover:
                declared += 1
                used.add((point["id"], name))
            else:
                findings.append({"kind": finding, "unit": name, "checkpoint": point["id"], "declared": False,
                                 "detail": f"{name}: {'; '.join(changes)} since the earlier copy" if files else
                                           f"{name} {at}: {'; '.join(changes)}, and no {cover} event declares it"})
    silent = len(findings)
    findings += [{"kind": "event-without-change", "unit": unit, "checkpoint": point, "declared": False,
                  "detail": f"{unit} at {point}: a {kind} event is declared, and the sealed unit did not change so"}
                 for (point, unit), kind in events.items() if (point, unit) not in used]
    return {"checkpoints": len(points), "sealed_units": len(sealed), "without_digest": len(blind),
            "declared_changes": declared, "silent_changes": silent}, findings


def check(doc, *, alpha=ALPHA):
    _keys(doc, "receipt", ("schema",), ("source", "tensors", "ledger"))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    if "tensors" not in doc and "ledger" not in doc:
        raise ValueError("receipt: give tensors, a ledger, or both")
    if "source" in doc:
        _text(doc["source"], "source")
    tensors, findings, ledger = [], [], None
    for i, row in enumerate(_unique(doc["tensors"], "tensors") if "tensors" in doc else []):
        where = f"tensors[{i}]"
        _keys(row, where, ("id", "bits", "groups"), ("zero", "requant"))
        if type(row.get("zero", 0)) is not int:
            raise ValueError(f"{where}.zero: expected the whole code that stands for 0.0")
        declared = _text(row["requant"], f"{where}.requant") if "requant" in row else None
        report, found = audit_codes(row["id"], row["bits"], _codes(row, where), alpha=alpha, zero=row.get("zero", 0),
                                    declared=declared)
        tensors.append(report)
        findings += found
    if "ledger" in doc:
        ledger, found = audit_ledger(doc["ledger"])
        findings += found
    return _report(doc.get("source"), tensors, ledger, findings, alpha)


def _report(source, tensors, ledger, findings, alpha, **extra):
    return {"schema": REPORT_SCHEMA, "prov": "measured", "source": source, "alpha": alpha, "tensors": tensors,
            "ledger": ledger, **extra, "findings": findings, "ok": not any(not f["declared"] for f in findings)}


def _resident(header, resident_bytes):
    """Bytes of the file's tensors against the weight bytes an engine holds, and what each repack would save."""
    if type(resident_bytes) is not int or resident_bytes < 1:
        raise ValueError("resident bytes: expected a whole number above 0")
    by_type = Counter()
    for t in header["tensors"]:
        size = _gguf_bytes(header, t)
        by_type[gguf_audit.type_name(t["type"])] += size
    counts = Counter(gguf_audit.type_name(t["type"]) for t in header["tensors"])
    bpw = {name: size * 8 / block for name, block, size in gguf_audit.TYPES.values()}
    short = max(0, sum(by_type.values()) - resident_bytes)
    repacks = [{"from": a, "to": b, "tensors": counts[a], "saved_bytes": round(by_type[a] * (1 - bpw[b] / bpw[a]))}
               for a, b in REPACKS if by_type[a]]
    report = {"file_bytes": sum(by_type.values()), "resident_bytes": resident_bytes, "short_bytes": short,
              "repacks": sorted(repacks, key=lambda r: abs(r["saved_bytes"] - short)) if short else []}
    if not short:
        return report, []
    detail = (f"the engine holds {_mib(resident_bytes)} of weights and the file's tensors are "
              f"{_mib(report['file_bytes'])}: {_mib(short)} were left out or repacked to fewer bits")
    if report["repacks"]:
        near = report["repacks"][0]
        detail += (f". Of the repacks of one type, {near['from']} to {near['to']} on {_n(near['tensors'], 'tensor')} "
                   f"comes closest: it saves {_mib(near['saved_bytes'])}")
    return report, [{"kind": "resident-below-file", "declared": False, "detail": detail}]


def _mib(count):
    return f"{count / 2 ** 20:,.1f} MiB"


def _gguf(path):
    """The header of each file of the model."""
    try:
        return gguf_audit.read_gguf_model(path)
    except gguf_audit.GgufError as exc:
        raise ValueError(str(exc)) from exc


def _gguf_bytes(header, t):
    if t["type"] not in gguf_audit.TYPES:
        raise ValueError(f"{header['path']}: {t['name']} has type {t['type']}, whose size is not known")
    _name, block, size = gguf_audit.TYPES[t["type"]]
    return -(-math.prod(t["ne"]) // block) * size


def audit_gguf(path, *, blocks=GGUF_BLOCKS, alpha=ALPHA, resident_bytes=None, before=None):
    """Lattice check of the Q8_0, Q4_K and IQ4_XS tensors of a GGUF file, on `blocks` evenly spaced blocks of each.

    All three keep one scale for 32 codes. The formats that llama.cpp requantizes from keep one for 32 codes
    (Q4_0, Q4_K, Q5_K, IQ4_XS) or for 16 (Q2_K, Q3_K, Q6_K), so every 32 codes are tested whole and in halves.

    `resident_bytes` is the size of the weights an engine holds after it loaded this file. An engine that repacks
    tensors to fewer bits as it loads holds less than the file's tensors. `before` is an earlier copy of the file.
    """
    if type(blocks) is not int or blocks < 1:
        raise ValueError("blocks: expected a whole number above 0")
    parts = _gguf(path)
    tensors, findings, skipped = [], [], Counter()
    known_q8 = (("IQ4", 4, _IQ4_IN_Q8_0_UNION, _IQ4_IN_Q8_0_MAXIMAL),)
    for header in parts:
        data_start = header["data_start"]
        with open(header["path"], "rb") as fh:
            for t in header["tensors"]:
                kind = gguf_audit.type_name(t["type"])
                bits, read, table = GGUF_CODES.get(t["type"], (None, None, None))
                block, size = gguf_audit.TYPES[t["type"]][1:] if read else (1, 0)
                count = math.prod(t["ne"]) // block
                if not read or not count:
                    skipped[kind] += 1
                    continue
                take = min(-(-blocks * GROUP // block), count)
                base_off = data_start + t["offset"]
                span = ((take - 1) * count // take + 1) * size
                mask_pair = _GGUF_MASK_DECODERS.get(t["type"])
                mask_decode = mask_pair[1] if mask_pair is not None and mask_pair[0] is read else None
                if mask_decode is not None:
                    if span <= 2 * take * size and span <= _BULK_READ_MAX_BYTES:
                        fh.seek(base_off)
                        raw_all = fh.read(span)
                        if len(raw_all) != span:
                            raise ValueError(f"{header['path']}: {t['name']} ends before its data does")
                        offsets = range(0, span, size) if take == count else (
                            (k * count // take) * size for k in range(take)
                        )
                        full_masks, half_masks = mask_decode(raw_all, offsets)
                    else:
                        chunks = bytearray(take * size)
                        mv = memoryview(chunks)
                        for k in range(take):
                            fh.seek(base_off + (k * count // take) * size)
                            raw = fh.read(size)
                            if len(raw) != size:
                                raise ValueError(f"{header['path']}: {t['name']} ends before its data does")
                            mv[k * size:(k + 1) * size] = raw
                        full_masks, half_masks = mask_decode(chunks, range(0, take * size, size))
                    elements = len(full_masks) * GROUP
                    known_masks = known_q8 if bits == 8 else ()
                    best = None
                    for part, masks in ((GROUP, full_masks), (GROUP // 2, half_masks)):
                        lat = _lattice_report_masks(masks, alpha / 2, table=table, bits=bits,
                                                    known_masks=known_masks)
                        report, found = _build_audit_result(t["name"], bits, elements, lat, None, None, table)
                        report["group_size"] = part
                        if best is None or report["lattice"]["log10_p"] < best[0]["lattice"]["log10_p"]:
                            best = report, found
                    n_blocks = len(full_masks)
                else:
                    groups = []
                    for k in range(take):
                        fh.seek(base_off + (k * count // take) * size)
                        raw = fh.read(size)
                        if len(raw) != size:
                            raise ValueError(f"{header['path']}: {t['name']} ends before its data does")
                        groups += read(raw)
                    best = None
                    for part in (GROUP, GROUP // 2):
                        pieces = [g[i:i + part] for g in groups for i in range(0, GROUP, part)]
                        report, found = audit_codes(t["name"], bits, pieces, alpha=alpha / 2, comb=False, table=table,
                                                    known=(("IQ4", 4, IQ4_IN_Q8_0),) if bits == 8 else ())
                        report["group_size"] = part
                        if best is None or report["lattice"]["log10_p"] < best[0]["lattice"]["log10_p"]:
                            best = report, found
                    n_blocks = len(groups)
                report, found = best
                report.update(type=kind, blocks=n_blocks, blocks_total=count * block // GROUP)
                tensors.append(report)
                findings += found
    resident = None
    if resident_bytes is not None:
        resident, found = _resident({**parts[0], "tensors": [t for header in parts for t in header["tensors"]]}, resident_bytes)
        findings += found
    ledger, found = _against(before, path)
    return _report(str(path), tensors, ledger, findings + found, alpha, format="gguf", resident=resident,
                   not_audited=dict(sorted(skipped.items())))


def _safetensors(path):
    """(directory, {tensor: file, start, size, dtype, shape}, tensors in two files) of a safetensors file or a
    directory of them.

    Real models repeat a few tensors in two files. exllamav3 loads the copy it lists last, so a copy with the same
    dtype and shape is accepted, and the last file by name is the one read. A copy of another shape is refused.
    """
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"{path}: no .safetensors file in the directory")
    index, twice = {}, 0
    for file in files:
        try:
            data_start, tensors = float_audit.safetensors_header(file)
            room = file.stat().st_size - data_start
        except (float_audit.AuditError, OSError) as exc:
            raise ValueError(str(exc)) from exc
        for name, t in tensors.items():
            shape, span = t["shape"], t["data_offsets"]
            if not isinstance(t["dtype"], str) or not isinstance(shape, list) or any(
                    type(n) is not int or n < 0 for n in shape):
                raise ValueError(f"{file.name}: {name}: expected a dtype and a shape of whole numbers")
            if not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span) or not (
                    0 <= span[0] <= span[1] <= room):
                raise ValueError(f"{file.name}: {name}: its bytes {span!r} are not inside the file")
            if name in index:
                if (index[name]["dtype"], index[name]["shape"]) != (t["dtype"], shape):
                    raise ValueError(f"{path}: {name} is in two files with different shapes")
                twice += 1
            index[name] = {"file": file, "start": data_start + span[0], "size": span[1] - span[0],
                           "dtype": t["dtype"], "shape": shape}
    return (path if path.is_dir() else path.parent), index, twice


def _exl3_bits(t):
    """Bits per weight of an EXL3 trellis: int16 [in / 16, out / 16, 16 * bits]. None for any other tensor."""
    if t["dtype"] != "I16" or len(t["shape"]) != 3 or not all(t["shape"]):
        return None
    bits = t["shape"][2] / 16
    return int(bits) if bits.is_integer() else bits


def _label(root, name):
    try:
        doc = json.loads((root / name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ValueError(f"{root / name}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{root / name}: expected an object")
    return doc


def _number(value):
    # a JSON integer too large for a float raises OverflowError from math.isfinite, not False: a label that
    # says 10**400 bits is not a number, and must leave the audit unlabelled instead of crashing it
    try:
        return value if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def _exl3(root, index):
    """(summary, findings) of the EXL3 tensors: the bits each trellis holds, against the labels beside the file.

    The converter writes two labels. quantization_config.json lists the bits of each tensor of the main model
    under `tensor_storage`; it leaves out the tensors of a side model, so a trellis that is not listed is counted
    and not failed. `bits` is the mean of the main model without the output layer, rounded to 0.01, and
    `head_bits` is the output layer, which is the tensor named in EXL3_HEADS. A trellis that was written again
    with fewer bits disagrees with the first label. If that label was written again too, the mean disagrees with
    `bits` once it rounds to a lower hundredth.

    The mean is taken over the listed tensors. With no `tensor_storage` the tensors of a side model cannot be told
    apart, so the mean of all of them is compared with the lowest of `bits`, `mtp_bits` and `vision_bits`.

    The codes of a trellis are states of a decoder and not levels of a weight, and the weights are stored rotated.
    No lattice test applies to them, and a trellis that was written again with the same bits shows only in `before`.
    """
    stored = {name[:-len(".trellis")]: (_exl3_bits(t), 256 * t["shape"][0] * t["shape"][1])
              for name, t in index.items() if name.endswith(".trellis") and _exl3_bits(t)}
    if not stored:
        return None, []
    source = "quantization_config.json"
    label = _label(root, source)
    if not label:
        source = "config.json"
        label = _label(root, source).get("quantization_config")
        if label is None:
            label = {}
    if not isinstance(label, dict):
        raise ValueError(f"{root / source}: quantization_config: expected an object")
    storage = label.get("tensor_storage")
    if not isinstance(storage, dict | None):
        raise ValueError(f"{root / source}: quantization_config: expected an object under tensor_storage")
    found = []

    def note(key, detail):
        found.append({"kind": "bits-not-as-labelled", "tensor": key, "declared": False,
                      "detail": (f"{key}: " if key else "") + detail})

    for key, row in (storage or {}).items():
        if not isinstance(row, dict):
            raise ValueError(f"{root / source}: tensor_storage.{key}: expected an object")
        said = _number(row.get("bits_per_weight"))
        if row.get("quant_format") != "exl3" or said is None:
            continue
        if key not in stored:
            note(key, f"{source} says EXL3 at {said:g} bits, and the file has no trellis for it")
        elif stored[key][0] != said:
            note(key, f"the trellis holds {stored[key][0]:g} bits per weight, and {source} says {said:g}")
    head = [bits for key, (bits, _count) in stored.items() if key in EXL3_HEADS]
    body = [row for key, row in stored.items()
            if key not in EXL3_HEADS and (storage is None or isinstance(storage.get(key), dict))]
    mean = math.fsum(bits * count for bits, count in body) / sum(count for _, count in body) if body else None
    rates = [_number(label.get(key)) for key in ("bits", "mtp_bits", "vision_bits")]
    said = rates[0] if storage is not None else min((r for r in rates if r is not None), default=None)
    said_head = _number(label.get("head_bits"))
    if None not in (mean, said) and round(mean, 2) < said:
        note(None, f"the trellises hold {mean:.2f} bits per weight without the output layer, and the label says "
                   f"{said:g}")
    if head and said_head is not None and min(head) < said_head:
        note(None, f"the output layer holds {min(head):g} bits per weight, and the label says {said_head:g}")
    summary = {"tensors": len(stored), "elements": sum(count for _, count in stored.values()),
               "by_bits": {f"{bits:g}": n for bits, n in sorted(Counter(b for b, _ in stored.values()).items())},
               "bits_mean": None if mean is None else round(mean, 4), "bits_label": rates[0],
               "head_bits": min(head, default=None), "head_bits_label": said_head,
               "tensors_labelled": None if storage is None else sum(
                   1 for key in stored if isinstance(storage.get(key), dict))}
    return summary, found


def audit_safetensors(path, *, alpha=ALPHA, before=None):
    """The EXL3 tensors of a safetensors file, or of a directory of them, against the labels beside them."""
    root, index, twice = _safetensors(path)
    exl3, findings = _exl3(root, index)
    part = {name.rpartition(".")[0] for name in index if name.endswith(".trellis") and _exl3_bits(index[name])}
    other = Counter(t["dtype"] for name, t in index.items() if name.rpartition(".")[0] not in part)
    ledger, found = _against(before, path)
    return _report(str(path), [], ledger, findings + found, alpha, format="safetensors", exl3=exl3,
                   in_two_files=twice, not_audited=dict(sorted(other.items())))


def _sha256(fh, start, size, where):
    fh.seek(start)
    digest = hashlib.sha256()
    while size:
        chunk = fh.read(min(size, 1 << 20))
        if not chunk:
            raise ValueError(f"{where} ends before its data does")
        digest.update(chunk)
        size -= len(chunk)
    return digest.hexdigest()


def kind_of(path):
    """'gguf', 'safetensors' or 'receipt'."""
    path = Path(path)
    if path.is_dir() or path.suffix == ".safetensors":
        return "safetensors"
    with open(path, "rb") as fh:
        return "gguf" if fh.read(4) == b"GGUF" else "receipt"


def seal(path):
    """The sealed units of a model file: each tensor with its type and shape as the format and the SHA-256 of
    its bytes as the digest."""
    units = []
    if kind_of(path) == "gguf":
        for header in _gguf(path):
            with open(header["path"], "rb") as fh:
                for t in header["tensors"]:
                    where = f"{header['path']}: {t['name']}"
                    units.append({"id": t["name"], "format": f"{gguf_audit.type_name(t['type'])} {_by(_trimmed(t['ne']))}",
                                  "digest": _sha256(fh, header["data_start"] + t["offset"], _gguf_bytes(header, t), where)})
        return units
    by_file = {}
    for name, t in _safetensors(path)[1].items():
        by_file.setdefault(t["file"], []).append((name, t))
    for file, rows in by_file.items():
        with open(file, "rb") as fh:
            for name, t in rows:
                bits = _exl3_bits(t) if name.endswith(".trellis") else None
                units.append({"id": name, "format": (f"EXL3 {bits:g} bits, " if bits else "")
                              + f"{t['dtype']} {_by(t['shape'])}",
                              "digest": _sha256(fh, t["start"], t["size"], f"{file}: {name}")})
    return units


def _by(shape):
    return "x".join(str(n) for n in shape) or "scalar"


def _trimmed(ne):
    """GGUF dims without trailing ones: llama-quantize writes [1024, 3072, 1, 1] for a tensor of [1024, 3072]."""
    ne = list(ne)
    while len(ne) > 1 and ne[-1] == 1:
        ne.pop()
    return ne


def _against(before, after):
    """(ledger report, findings) of a model file against an earlier copy of it. Every tensor is a sealed unit and
    no event is declared, so each tensor that changed or is gone is a finding."""
    if before is None:
        return None, []
    if kind_of(before) != kind_of(after) or kind_of(before) == "receipt":
        raise ValueError(f"before: {before} and {after} are not both GGUF files or both safetensors")
    if Path(before).samefile(after):
        raise ValueError("before: expected an earlier copy, and this is the same file")
    return audit_ledger({"checkpoints": [{"id": "before", "units": seal(before)},
                                         {"id": "after", "units": seal(after)}]}, files=True)


def inspect(path, *, blocks=GGUF_BLOCKS, alpha=ALPHA, resident_bytes=None, before=None):
    if not isinstance(alpha, float) or not 0 < alpha < 1:
        raise ValueError("alpha: expected a number between 0 and 1")
    kind = kind_of(path)
    if kind == "gguf":
        return audit_gguf(path, blocks=blocks, alpha=alpha, resident_bytes=resident_bytes, before=before)
    if resident_bytes is not None:
        raise ValueError("resident bytes are compared with a GGUF file, and this is a "
                         + ("receipt" if kind == "receipt" else "safetensors model"))
    if kind == "safetensors":
        return audit_safetensors(path, alpha=alpha, before=before)
    if before is not None:
        raise ValueError("before: expected two model files, and this is a receipt")
    return check(json.loads(Path(path).read_text(encoding="utf-8")), alpha=alpha)


def describe(report):
    lines, tensors = [], report["tensors"]
    if tensors:
        lines.append(f"{_n(len(tensors), 'tensor')}, {sum(t['elements'] for t in tensors)} codes read: "
                     f"{sum(t['lattice']['caught'] for t in tensors)} on a coarse lattice")
        untested = sum(1 for t in tensors if t["comb"] and not t["comb"]["codes_tested"])
        if untested:
            lines.append(f"  empty and uneven codes not tested in {_n(untested, 'tensor')}: too few elements per code")
    if exl := report.get("exl3"):
        lines.append(f"{_n(exl['tensors'], 'EXL3 tensor')}: "
                     + ", ".join(f"{n} at {bits} bits" for bits, n in exl["by_bits"].items()))
        for what, held, said in (("without the output layer", exl["bits_mean"], exl["bits_label"]),
                                 ("in the output layer", exl["head_bits"], exl["head_bits_label"])):
            if held is not None:
                lines.append(f"  {held:.4g} bits per weight {what}, "
                             + ("no label" if said is None else f"label {said:g}"))
        if exl["tensors_labelled"] is None:
            lines.append("  no quantization_config.json beside the file: the bits of each tensor are not compared")
        elif exl["tensors_labelled"] < exl["tensors"]:
            lines.append(f"  quantization_config.json lists {exl['tensors_labelled']} of them: the bits of the "
                         "others are not compared")
    elif report.get("format") == "safetensors":
        lines.append("no EXL3 tensor in the file")
    if report.get("in_two_files"):
        lines.append(f"  {_n(report['in_two_files'], 'tensor')} in two files with one shape: the last file by name "
                     "is read")
    if report.get("not_audited"):
        rest = ", ".join(_n(n, f"{name} tensor") for name, n in report["not_audited"].items())
        lines.append(f"  not EXL3: {rest}" if report.get("format") == "safetensors" else
                     f"  codes not read: {rest} (Q8_0, Q4_K, IQ4_XS and IQ4_NL are read)")
    if res := report.get("resident"):
        lines.append(f"weights: {_mib(res['resident_bytes'])} held by the engine, "
                     f"{_mib(res['file_bytes'])} in the file")
        lines += [f"  {r['from']} to {r['to']} on {_n(r['tensors'], 'tensor')} would save {_mib(r['saved_bytes'])}"
                  for r in res["repacks"]]
    if led := report["ledger"]:
        lines.append(f"ledger: {_n(led['sealed_units'], 'sealed unit')} over {led['checkpoints']} checkpoints, "
                     f"{_n(led['declared_changes'], 'declared change')}, {led['silent_changes']} silent")
        if led["without_digest"]:
            lines.append(f"  no digest for {_n(led['without_digest'], 'unit')}: only format and scale are compared")
    if not lines:
        lines.append("no tensor whose codes are read")
    return "\n".join(lines + [f"  {'DECLARED' if f['declared'] else 'FINDING'} {f['kind']}: {f['detail']}"
                              for f in report["findings"]])
