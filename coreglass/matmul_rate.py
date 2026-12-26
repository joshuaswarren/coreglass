"""How fast quantized matmuls ran, and which dispatches have no measured time, from an omarchy-mlx GPU profile.

A profile record holds no matrix shape. It holds ``n`` (rows x outputs), the workgroup counts and the size of the first
five buffers: input, weights, scales, biases, output. These bound the shape of a prefill matmul:

- the outputs N divide the ``n`` of every dispatch that binds the same weights;
- the workgroup counts are ceil(N / tile) and ceil(rows / tile), and a kernel has one power-of-two tile;
- the inputs K are a multiple of the quantization group, and N x K weights and scales fill their buffers, apart from the
  rounding of the allocator;
- rows x K inputs fit the input buffer. It can be larger, so this is only an upper limit;
- a one-row matmul that binds the same weights has K inputs and N outputs in its buffers, which limits both.

A matmul takes 2 x n x K FLOP, so the K that remain give the lowest and the highest rate. A one-row (decode) matmul reads
each weight once, so its buffer sizes give the memory bandwidth it used. Nothing is guessed: a dispatch that no shape fits
is left out and counted."""

import math
import re
from collections import Counter, defaultdict, namedtuple
from functools import lru_cache

# ns is the span's time. gap_ns is None, except for the first dispatch of a submission: the time since the submission
# before it ended (0 for the first submission).
Dispatch = namedtuple("Dispatch", "kernel n groups binds ns gap_ns")
_TILES = tuple(1 << i for i in range(2, 9))  # 4 to 256 rows or outputs for each workgroup
_QUANT_GROUPS = (32, 64, 128)
_QUANT_RE = re.compile(r"Q([2-8])(?:G(\d+))?")
_FUSED = re.compile(r"Swiglu|Multi")  # more than one weight matrix, so some are past the fifth buffer
_MANY_ROWS = re.compile(r"Batch|Rows|Outgate|Top1|Greedy|6C|Epi")  # or another order of the buffers
_MISSING = object()


def allocated(size):
    """The smallest and the largest request that omarchy-mlx's allocator rounds to ``size`` bytes. Another size is an
    exact range (a mapped file, a part of a buffer)."""
    if size > 1 << 20:
        octave = 1 << (size - 1).bit_length() - 1
        step = octave // 8
    else:
        step = 4096
    return (size - step + 1, size) if size % step == 0 else (size, size)


@lru_cache(maxsize=4096)
def _quant(kernel):
    """(bits, possible quantization groups) of a prefill kernel. A name without them is 4-bit with groups of 64."""
    if "fp" in kernel.lower():  # NVFP4, MXFP4, MXFP8: no scale and bias for each group
        return None
    named = _QUANT_RE.search(kernel)
    if not named:
        return 4, (64,)
    return int(named[1]), (int(named[2]),) if named[2] else _QUANT_GROUPS


@lru_cache(maxsize=4096)
def _prefill_kernel_info(kernel):
    """Cached classification for a kernel name in prefill: False if not QmmPrefill, else (usable_name, quant, elem_bytes)."""
    if not kernel.startswith("QmmPrefill"):
        return False
    quant = _quant(kernel)
    usable_name = (not _FUSED.search(kernel)) and (quant is not None)
    return usable_name, quant, 4 if "X32" in kernel else 2


@lru_cache(maxsize=4096)
def _one_row_kernel_kind(kernel):
    """Cached one-row decode classification for a kernel name.

    0: not a one-row decode kernel
    1: plain one-row (bounds inputs + outputs; 1 weight matrix)
    2: SwiGLU one-row (bounds inputs only; 2 weight matrices)
    3: Multi one-row (bounds inputs + outputs; not bounded by weight_bytes)
    4: Multi + SwiGLU one-row (bounds inputs only; not bounded by weight_bytes)
    """
    if not kernel.startswith("QmmVec") or "fp" in kernel.lower() or _MANY_ROWS.search(kernel):
        return 0
    has_swiglu = "Swiglu" in kernel
    if "Multi" in kernel:
        return 4 if has_swiglu else 3
    return 2 if has_swiglu else 1


def _elements_for_sizes(w_size, s_size, quant):
    """[(quantization group, fewest, most)] weights that fit both the weight and the scale buffer."""
    bits, groups = quant
    (w_lo, w_hi), (s_lo, s_hi) = allocated(w_size), allocated(s_size)
    found = []
    for group in groups:  # 16-bit scales, one for each group
        lo, hi = max(-(-w_lo * 8 // bits), -(-s_lo * group // 2)), min(w_hi * 8 // bits, s_hi * group // 2)
        if lo <= hi:
            found.append((group, lo, hi))
    return found


def _elements(binds, quant):
    """[(quantization group, fewest, most)] weights that fit both the weight and the scale buffer."""
    return _elements_for_sizes(binds[1][2], binds[2][2], quant)


@lru_cache(maxsize=1024)
def _divisors(n):
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return tuple(sorted({*small, *(n // d for d in small)}))


def _is_one_row(d):
    return _one_row_kernel_kind(d.kernel) != 0 and len(d.binds) == 5


def _limits(dispatches, wanted=None):
    """{weights binding: [most inputs, most outputs]} from the one-row matmuls, with 16-bit inputs and outputs."""
    found = {}
    kcache = {}
    kind_of = _one_row_kernel_kind
    if wanted is not None:
        # Fast path: in real profiles each weight buffer id has one (offset, size).
        # Map unique buf_ids directly to (off, sz, wkey, limit_list) to avoid per-dispatch tuple allocation.
        by_id = {}
        multi_id = {}
        for wkey in wanted:
            bid = wkey[0]
            if len(wkey) != 3:
                if bid in by_id:
                    _, _, prev_key, _ = by_id.pop(bid)
                    multi_id[bid] = {prev_key: None, wkey: None}
                else:
                    multi_id.setdefault(bid, {})[wkey] = None
            elif bid in multi_id:
                multi_id[bid][wkey] = None
            elif bid in by_id:
                _, _, prev_key, _ = by_id.pop(bid)
                multi_id[bid] = {prev_key: None, wkey: None}
            else:
                by_id[bid] = (wkey[1], wkey[2], wkey, None)
        for d in dispatches:
            k = d[0]
            try:
                kind = kcache[k]
            except KeyError:
                kind = kcache[k] = kind_of(k)
            if not kind:
                continue
            binds = d[3]
            if len(binds) != 5:
                continue
            wbind = binds[1]
            bid = wbind[0]
            try:
                off, sz, wkey, limit = by_id[bid]
                if len(wbind) != 3 or wbind[1] != off or wbind[2] != sz:
                    continue
                if limit is None:
                    limit = found[wkey] = [math.inf, math.inf]
                    by_id[bid] = (off, sz, wkey, limit)
            except KeyError:
                if not multi_id or bid not in multi_id:
                    continue
                wkey = tuple(wbind)
                if wkey not in multi_id[bid]:
                    continue
                limit = found.get(wkey)
                if limit is None:
                    limit = found[wkey] = [math.inf, math.inf]
            in_cap = binds[0][2] // 2
            if in_cap < limit[0]:
                limit[0] = in_cap
            if kind & 1:  # non-Swiglu: fifth buffer is the output, not a second weight matrix
                out_cap = binds[4][2] // 2
                if out_cap < limit[1]:
                    limit[1] = out_cap
        return found

    for d in dispatches:
        k = d[0]
        try:
            kind = kcache[k]
        except KeyError:
            kind = kcache[k] = kind_of(k)
        if not kind:
            continue
        binds = d[3]
        if len(binds) != 5:
            continue
        wbind = binds[1]
        wkey = (wbind[0], wbind[1], wbind[2]) if len(wbind) == 3 else tuple(wbind)
        limit = found.get(wkey)
        if limit is None:
            limit = found[wkey] = [math.inf, math.inf]
        in_cap = binds[0][2] // 2
        if in_cap < limit[0]:
            limit[0] = in_cap
        if kind & 1:  # non-Swiglu: fifth buffer is the output, not a second weight matrix
            out_cap = binds[4][2] // 2
            if out_cap < limit[1]:
                limit[1] = out_cap
    return found


def _shapes_from_bounds(w_size, s_size, quant, width, gcd_n, most_inputs, most_outputs):
    elements = _elements_for_sizes(w_size, s_size, quant)
    found = []
    for outputs in _divisors(gcd_n):
        if outputs > most_outputs:
            break
        for group, lo, hi in elements:
            k_lo = -(-lo // outputs)
            k_lo = -(-k_lo // group) * group
            k_hi = min(hi // outputs, math.floor(outputs * width + 1e-6), most_inputs) // group * group
            if k_lo <= k_hi:
                found.append((outputs, k_lo, k_hi))
    return found


def _shapes(calls, most_inputs, most_outputs):
    """Every (N, lowest K, highest K) that the buffers of these calls allow; they all bind the same weights."""
    # K <= N x (input bytes / (n x bytes of one input))
    width = min(c.binds[0][2] / (c.n * (4 if "X32" in c.kernel else 2)) for c in calls)
    gcd_n = math.gcd(*{c.n for c in calls})
    return _shapes_from_bounds(calls[0].binds[1][2], calls[0].binds[2][2], _quant(calls[0].kernel),
                               width, gcd_n, most_inputs, most_outputs)


@lru_cache(maxsize=4096)
def _tiles_frozenset(n, gx, gy, gz, outputs):
    rows, rest = divmod(n // outputs, gz)
    if rest:
        return frozenset()
    widths = [a for a in _TILES if -(-outputs // a) == gx]
    if not widths:
        return frozenset()
    return frozenset((a, b) for b in _TILES if -(-rows // b) == gy for a in widths)


def _tiles_of(call, outputs):
    """The (outputs, rows) tiles that give this call's workgroup counts."""
    gx, gy, gz = call.groups
    return set(_tiles_frozenset(call.n, gx, gy, gz, outputs))


def _range(lo, hi):
    return str(lo) if lo == hi else f"{lo}..{hi}"


def prefill(dispatches):
    """(rows, left out) for the prefill matmuls. A row is one shape: its label, calls, ns, kernels and lowest and highest
    FLOP. ``left out`` is {kernel: ns} of the ones without a shape.

    Equal grids for one kernel and element count constrain tiles once per matrix. Buffer bounds still use every call,
    and timings are summed in dispatch order within each matrix."""
    left_d = {}
    by_weights = {}  # mkey -> [calls, kernels, distinct_n, constraints, width, first_quant, wkey, s_size]
    pcache = {}
    info_of = _prefill_kernel_info
    for d in dispatches:
        k = d[0]
        try:
            info = pcache[k]
        except KeyError:
            info = pcache[k] = info_of(k)
        if info is False:
            continue
        ns = d[4]
        if ns <= 0:
            continue
        n = d[1]
        groups = d[2]
        binds = d[3]
        if (info[0] and len(binds) == 5 and n > 0
                and (groups[0] > 0 and groups[1] > 0 and groups[2] > 0 if len(groups) == 3
                     else all(g > 0 for g in groups))
                and binds[0][2] > 0 and binds[1][2] > 0 and binds[2][2] > 0
                and binds[3][2] > 0 and binds[4][2] > 0
                and 2 * n <= binds[4][2]):
            wb = binds[1]
            s_size = binds[2][2]
            if len(wb) == 3:
                mkey = (wb[0], wb[1], wb[2], s_size)
            else:
                mkey = (tuple(wb), s_size)
            cg = groups if type(groups) is tuple else tuple(groups)
            w_val = binds[0][2] / (n * info[2])
            try:
                entry = by_weights[mkey]
                entry[0].append(d)
                ckey = (k, n, cg)
                if ckey not in entry[3]:
                    entry[3].add(ckey)
                    entry[1].add(k)
                    entry[2].add(n)
                if w_val < entry[4]:
                    entry[4] = w_val
            except KeyError:
                wkey = (wb[0], wb[1], wb[2]) if len(wb) == 3 else mkey[0]
                by_weights[mkey] = [[d], {k}, {n}, {(k, n, cg)}, w_val, info[1], wkey, s_size]
        else:
            left_d[k] = left_d.get(k, 0) + ns
    if not by_weights:
        return [], Counter(left_d)
    wanted = {entry[6] for entry in by_weights.values()}
    limits = _limits(dispatches, wanted)
    matrices = []  # (calls, kernel_names, {(N, K range): {kernel: tiles that fit all of its calls}})
    solve_cache = {}
    inf_pair = (math.inf, math.inf)
    for calls, kernels_in_calls, distinct_n, constraints, width, first_quant, wkey, s_size in by_weights.values():
        w_size = wkey[2]
        most_inputs, most_outputs = limits.get(wkey, inf_pair)
        gcd_n = math.gcd(*distinct_n)
        c_keys = frozenset(constraints)
        solve_key = (first_quant, w_size, s_size, most_inputs, most_outputs, gcd_n, width, c_keys)
        fits = solve_cache.get(solve_key)
        if fits is None:
            fits = {}
            c_list = tuple(constraints)
            for shape in _shapes_from_bounds(w_size, s_size, first_quant, width, gcd_n, most_inputs, most_outputs):
                out_n = shape[0]
                tiles = {}
                for ck, cn, (gx, gy, gz) in c_list:
                    allowed = _tiles_frozenset(cn, gx, gy, gz, out_n)
                    if not allowed:
                        break
                    prev = tiles.get(ck)
                    if prev is not None:
                        allowed = prev & allowed
                        if not allowed:
                            break
                    tiles[ck] = allowed
                else:
                    fits[shape] = tiles
            solve_cache[solve_key] = fits
        matrices.append((calls, kernels_in_calls, fits))
    # a kernel has one tile: keep the tiles that every matrix it reads allows, then the shapes that allow such a tile
    tiles = {}
    for _, kernels_in_calls, fits in matrices:
        for kernel in kernels_in_calls:
            allowed = set().union(*(t[kernel] for t in fits.values()))
            prev = tiles.get(kernel)
            tiles[kernel] = allowed if prev is None else (prev & allowed)
    rows = {}  # label -> [calls, ns, low_flop, high_flop, kernels_dict]
    for calls, _, fits in matrices:
        shapes = [s for s, t in fits.items() if all(t[k] & tiles[k] for k in t)]
        if not shapes:
            for c in calls:
                ck = c.kernel
                left_d[ck] = left_d.get(ck, 0) + c.ns
            continue
        min_n = min(s[0] for s in shapes)
        max_n = max(s[0] for s in shapes)
        min_k = min(s[1] for s in shapes)
        max_k = max(s[2] for s in shapes)
        sizes = f"{_range(min_k, max_k)} in, {_range(min_n, max_n)} out"
        by_elements = {}
        for ck, cn, _, _, cns, _ in calls:
            try:
                acc, low_flop, high_flop = by_elements[cn]
            except KeyError:
                label = f"{_range(cn // max_n, cn // min_n)} rows, {sizes}"
                acc = rows.get(label)
                if acc is None:
                    acc = rows[label] = [0, 0, 0, 0, {}]
                low_flop, high_flop = 2 * cn * min_k, 2 * cn * max_k
                by_elements[cn] = (acc, low_flop, high_flop)
            acc[0] += 1
            acc[1] += cns
            acc[2] += low_flop
            acc[3] += high_flop
            kd = acc[4]
            kd[ck] = kd.get(ck, 0) + cns
    out_rows = [
        {"label": label, "calls": acc[0], "ns": acc[1], "flop": [acc[2], acc[3]], "kernels": Counter(acc[4])}
        for label, acc in rows.items()
    ]
    out_rows.sort(key=lambda r: -r["ns"])
    return out_rows, Counter(left_d)


def _weight_bytes_from_sizes(kind, s1, s2, s3, s4):
    if not 0 < s2 == s3 < s1:
        return None
    # a fused SwiGLU reads two matrices of one shape; the fifth buffer is the weights of the second
    if kind == 2 and s4 != s1:
        return None
    w_lo, w_hi = allocated(s1)
    sc_lo, sc_hi = allocated(s2)
    return kind * (w_lo + 2 * sc_lo), kind * (w_hi + 2 * sc_hi)


def weight_bytes(d):
    """The fewest and the most bytes of weights, scales and biases that a one-row matmul reads, or None."""
    kind = _one_row_kernel_kind(d.kernel)
    if kind not in (1, 2):
        return None
    binds = d.binds
    if len(binds) != 5:
        return None
    return _weight_bytes_from_sizes(kind, binds[1][2], binds[2][2], binds[3][2], binds[4][2])


def decode(dispatches):
    """(rows, left out) for the one-row matmuls, by kernel and size of the weights."""
    rows = {}  # (kernel, hi) -> [label, calls, ns, lo_sum, hi_sum]
    left_d = {}
    kcache = {}  # kernel -> -1 (not QmmVec), 0/3/4 (QmmVec not bounded), 1 (single), 2 (SwiGLU)
    slots = {}  # (kernel, s1, s2, s3, s4) -> (row_acc, lo, hi) | None
    kind_of = _one_row_kernel_kind
    for d in dispatches:
        k = d[0]
        try:
            kind = kcache[k]
        except KeyError:
            kind = kcache[k] = kind_of(k) if k.startswith("QmmVec") else -1
        if kind == -1:
            continue
        ns = d[4]
        if ns <= 0:
            continue
        if kind not in (1, 2):
            left_d[k] = left_d.get(k, 0) + ns
            continue
        binds = d[3]
        if len(binds) != 5:
            left_d[k] = left_d.get(k, 0) + ns
            continue
        skey = (k, binds[1][2], binds[2][2], binds[3][2], binds[4][2])
        try:
            slot = slots[skey]
        except KeyError:
            read = _weight_bytes_from_sizes(kind, skey[1], skey[2], skey[3], skey[4])
            if read is None:
                slot = slots[skey] = None
            else:
                lo, hi = read
                rkey = (k, hi)
                acc = rows.get(rkey)
                if acc is None:
                    acc = rows[rkey] = [f"{k}, {hi / 2 ** 20:.4g} MiB", 0, 0, 0, 0]
                slot = slots[skey] = (acc, lo, hi)
        if slot is None:
            left_d[k] = left_d.get(k, 0) + ns
        else:
            acc, lo, hi = slot
            acc[1] += 1
            acc[2] += ns
            acc[3] += lo
            acc[4] += hi
    out_rows = [
        {"label": acc[0], "calls": acc[1], "ns": acc[2], "bytes": [acc[3], acc[4]]}
        for acc in rows.values()
    ]
    out_rows.sort(key=lambda r: -r["ns"])
    return out_rows, Counter(left_d)


def _work(d):
    binds = d.binds
    if len(binds) == 5:
        sizes = (binds[0][2], binds[1][2], binds[2][2], binds[3][2], binds[4][2])
    else:
        sizes = tuple(b[2] for b in binds)
    return d.kernel, d.n, d.groups, sizes


def untimed(dispatches):
    """The dispatches whose start and end tick are equal, by kernel: calls, the gaps before them in ns, the fewest weight
    bytes that one of them reads (0 when unknown) and the ns of timed calls of the same size. The largest reads come
    first."""
    rows, order = {}, {}
    by_kernel = {}  # k -> {(n, groups): {sizes_tuple: bucket_list}}
    for d in dispatches:
        if d[4] > 0:
            continue
        k, n, groups, binds, _, gap_ns = d
        row = rows.get(k)
        if row is None:
            row = rows[k] = {"kernel": k, "calls": 0, "gaps": [], "bytes": 0, "timed": []}
            order[k] = []
            by_kernel[k] = {}
        row["calls"] += 1
        sizes = ((binds[0][2], binds[1][2], binds[2][2], binds[3][2], binds[4][2])
                 if len(binds) == 5 else tuple(b[2] for b in binds))
        ng = (n, groups)
        sub_k = by_kernel[k]
        sub = sub_k.get(ng)
        if sub is None:
            bucket = []
            sub_k[ng] = {sizes: bucket}
            order[k].append(bucket)
        elif sizes not in sub:
            bucket = sub[sizes] = []
            order[k].append(bucket)
        wb = weight_bytes(d)
        if wb is not None and wb[0] > row["bytes"]:
            row["bytes"] = wb[0]
        if gap_ns is not None:
            row["gaps"].append(gap_ns)
    if not rows:
        return []
    bk_get = by_kernel.get
    for d in dispatches:
        sub_k = bk_get(d[0])
        if sub_k is not None:
            ns = d[4]
            if ns > 0:
                sub = sub_k.get((d[1], d[2]))
                if sub is not None:
                    binds = d[3]
                    sizes = ((binds[0][2], binds[1][2], binds[2][2], binds[3][2], binds[4][2])
                             if len(binds) == 5 else tuple(b[2] for b in binds))
                    bucket = sub.get(sizes)
                    if bucket is not None:
                        bucket.append(ns)
    for k, row in rows.items():
        timed = row["timed"]
        for bucket in order[k]:
            timed.extend(bucket)
    return sorted(rows.values(), key=lambda r: (-r["bytes"], -r["calls"], r["kernel"]))
