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

# ns is the span's time. gap_ns is None, except for the first dispatch of a submission: the time since the submission
# before it ended (0 for the first submission).
Dispatch = namedtuple("Dispatch", "kernel n groups binds ns gap_ns")
_TILES = tuple(1 << i for i in range(2, 9))  # 4 to 256 rows or outputs for each workgroup
_QUANT_GROUPS = (32, 64, 128)
_FUSED = re.compile(r"Swiglu|Multi")  # more than one weight matrix, so some are past the fifth buffer
_MANY_ROWS = re.compile(r"Batch|Rows|Outgate|Top1|Greedy|6C|Epi")  # or another order of the buffers


def allocated(size):
    """The smallest and the largest request that omarchy-mlx's allocator rounds to ``size`` bytes. Another size is an
    exact range (a mapped file, a part of a buffer)."""
    if size > 1 << 20:
        octave = 1 << (size - 1).bit_length() - 1
        step = octave // 8
    else:
        step = 4096
    return (size - step + 1, size) if size % step == 0 else (size, size)


def _quant(kernel):
    """(bits, possible quantization groups) of a prefill kernel. A name without them is 4-bit with groups of 64."""
    if "fp" in kernel.lower():  # NVFP4, MXFP4, MXFP8: no scale and bias for each group
        return None
    named = re.search(r"Q([2-8])(?:G(\d+))?", kernel)
    if not named:
        return 4, (64,)
    return int(named[1]), (int(named[2]),) if named[2] else _QUANT_GROUPS


def _elements(binds, quant):
    """[(quantization group, fewest, most)] weights that fit both the weight and the scale buffer."""
    bits, groups = quant
    (w_lo, w_hi), (s_lo, s_hi) = allocated(binds[1][2]), allocated(binds[2][2])
    found = []
    for group in groups:  # 16-bit scales, one for each group
        lo, hi = max(-(-w_lo * 8 // bits), -(-s_lo * group // 2)), min(w_hi * 8 // bits, s_hi * group // 2)
        if lo <= hi:
            found.append((group, lo, hi))
    return found


def _divisors(n):
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return sorted({*small, *(n // d for d in small)})


def _is_one_row(d):
    return (d.kernel.startswith("QmmVec") and "fp" not in d.kernel.lower() and not _MANY_ROWS.search(d.kernel)
            and len(d.binds) == 5)


def _limits(dispatches):
    """{weights binding: [most inputs, most outputs]} from the one-row matmuls, with 16-bit inputs and outputs."""
    found = {}
    for d in dispatches:
        if _is_one_row(d):
            limit = found.setdefault(tuple(d.binds[1]), [math.inf, math.inf])
            limit[0] = min(limit[0], d.binds[0][2] // 2)
            if "Swiglu" not in d.kernel:  # its fifth buffer is the second weight matrix
                limit[1] = min(limit[1], d.binds[4][2] // 2)
    return found


def _shapes(calls, most_inputs, most_outputs):
    """Every (N, lowest K, highest K) that the buffers of these calls allow; they all bind the same weights."""
    elements = _elements(calls[0].binds, _quant(calls[0].kernel))
    # K <= N x (input bytes / (n x bytes of one input))
    width = min(c.binds[0][2] / (c.n * (4 if "X32" in c.kernel else 2)) for c in calls)
    found = []
    for outputs in _divisors(math.gcd(*(c.n for c in calls))):
        if outputs > most_outputs:
            break
        for group, lo, hi in elements:
            k_lo = -(-lo // outputs)
            k_lo = -(-k_lo // group) * group
            k_hi = min(hi // outputs, math.floor(outputs * width + 1e-6), most_inputs) // group * group
            if k_lo <= k_hi:
                found.append((outputs, k_lo, k_hi))
    return found


def _tiles_of(call, outputs):
    """The (outputs, rows) tiles that give this call's workgroup counts."""
    gx, gy, gz = call.groups
    rows, rest = divmod(call.n // outputs, gz)
    if rest:
        return set()
    widths = [a for a in _TILES if -(-outputs // a) == gx]
    return {(a, b) for b in _TILES if -(-rows // b) == gy for a in widths}


def _range(lo, hi):
    return str(lo) if lo == hi else f"{lo}..{hi}"


def prefill(dispatches):
    """(rows, left out) for the prefill matmuls. A row is one shape: its label, calls, ns, kernels and lowest and highest
    FLOP. ``left out`` is {kernel: ns} of the ones without a shape.

    Equal grids for one kernel and element count constrain tiles once per matrix. Buffer bounds still use every call,
    and timings are summed in dispatch order within each matrix."""
    left, by_weights = Counter(), defaultdict(list)
    for d in dispatches:
        if not d.kernel.startswith("QmmPrefill") or d.ns <= 0:
            continue
        usable = (not _FUSED.search(d.kernel) and _quant(d.kernel) and len(d.binds) == 5 and d.n > 0
                  and all(g > 0 for g in d.groups) and all(b[2] > 0 for b in d.binds) and 2 * d.n <= d.binds[4][2])
        if usable:
            by_weights[tuple(d.binds[1]), d.binds[2][2]].append(d)
        else:
            left[d.kernel] += d.ns
    limits = _limits(dispatches)
    matrices = []  # [calls, {(N, K range): {kernel: tiles that fit all of its calls}}]
    for calls in by_weights.values():
        constraints = {(c.kernel, c.n, tuple(c.groups)): c for c in calls}.values()
        fits = {}
        for shape in _shapes(calls, *limits.get(tuple(calls[0].binds[1]), (math.inf, math.inf))):
            tiles = {}
            for c in constraints:
                allowed = _tiles_of(c, shape[0])
                if c.kernel in tiles:
                    allowed &= tiles[c.kernel]
                if not allowed:
                    break
                tiles[c.kernel] = allowed
            else:
                fits[shape] = tiles
        matrices.append([calls, fits])
    # a kernel has one tile: keep the tiles that every matrix it reads allows, then the shapes that allow such a tile
    tiles = {}
    for calls, fits in matrices:
        for kernel in {c.kernel for c in calls}:
            allowed = set().union(*(t[kernel] for t in fits.values()))
            tiles[kernel] = tiles.get(kernel, allowed) & allowed
    rows = {}
    for calls, fits in matrices:
        shapes = [s for s, t in fits.items() if all(t[k] & tiles[k] for k in t)]
        if not shapes:
            for c in calls:
                left[c.kernel] += c.ns
            continue
        min_n, max_n = min(s[0] for s in shapes), max(s[0] for s in shapes)
        min_k, max_k = min(s[1] for s in shapes), max(s[2] for s in shapes)
        sizes = f"{_range(min_k, max_k)} in, {_range(min_n, max_n)} out"
        by_elements = {}
        for c in calls:
            if c.n not in by_elements:
                label = f"{_range(c.n // max_n, c.n // min_n)} rows, {sizes}"
                row = rows.setdefault(label, {"label": label, "calls": 0, "ns": 0, "flop": [0, 0], "kernels": Counter()})
                by_elements[c.n] = row, 2 * c.n * min_k, 2 * c.n * max_k
            row, low_flop, high_flop = by_elements[c.n]
            row["calls"] += 1
            row["ns"] += c.ns
            row["kernels"][c.kernel] += c.ns
            row["flop"][0] += low_flop
            row["flop"][1] += high_flop
    return sorted(rows.values(), key=lambda r: -r["ns"]), left


def weight_bytes(d):
    """The fewest and the most bytes of weights, scales and biases that a one-row matmul reads, or None."""
    if not _is_one_row(d) or "Multi" in d.kernel:
        return None
    sizes = [b[2] for b in d.binds]
    if not 0 < sizes[2] == sizes[3] < sizes[1]:
        return None
    # a fused SwiGLU reads two matrices of one shape; the fifth buffer is the weights of the second
    matrices = 2 if "Swiglu" in d.kernel else 1
    if matrices == 2 and sizes[4] != sizes[1]:
        return None
    lo, hi = zip(*(allocated(s) for s in sizes[1:4]))
    return matrices * sum(lo), matrices * sum(hi)


def decode(dispatches):
    """(rows, left out) for the one-row matmuls, by kernel and size of the weights."""
    rows, left = {}, Counter()
    for d in dispatches:
        if not d.kernel.startswith("QmmVec") or d.ns <= 0:
            continue
        read = weight_bytes(d)
        if not read:
            left[d.kernel] += d.ns
            continue
        row = rows.setdefault((d.kernel, read[1]), {"label": f"{d.kernel}, {read[1] / 2 ** 20:.4g} MiB", "calls": 0,
                                                    "ns": 0, "bytes": [0, 0]})
        row["calls"] += 1
        row["ns"] += d.ns
        row["bytes"][0] += read[0]
        row["bytes"][1] += read[1]
    return sorted(rows.values(), key=lambda r: -r["ns"]), left


def _work(d):
    return d.kernel, d.n, d.groups, tuple(b[2] for b in d.binds)


def untimed(dispatches):
    """The dispatches whose start and end tick are equal, by kernel: calls, the gaps before them in ns, the fewest weight
    bytes that one of them reads (0 when unknown) and the ns of timed calls of the same size. The largest reads come
    first."""
    rows, timed = {}, defaultdict(list)
    for d in dispatches:
        if d.ns > 0:
            timed[_work(d)].append(d.ns)
    for d in dispatches:
        if d.ns > 0:
            continue
        row = rows.setdefault(d.kernel, {"kernel": d.kernel, "calls": 0, "gaps": [], "bytes": 0, "timed": []})
        row["calls"] += 1
        row["timed"] += timed.pop(_work(d), [])
        row["bytes"] = max(row["bytes"], (weight_bytes(d) or (0, 0))[0])
        if d.gap_ns is not None:
            row["gaps"].append(d.gap_ns)
    return sorted(rows.values(), key=lambda r: (-r["bytes"], -r["calls"], r["kernel"]))
