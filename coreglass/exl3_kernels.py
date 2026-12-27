"""omarchy-mlx's EXL3 GEMV and fused sandwich RMSNorm: read rate, grid size and A/B benches.

**EXL3 GEMV.** Each workgroup makes 128 outputs and reads its part of the packed weights (the trellis) over all inputs.
omarchy-mlx runs it in three ways:

- a single pass;
- K-slabs (``MLX_OMARCHY_EXL3_KSLAB_MB``): a chain of dispatches over ranges of the inputs. Each dispatch binds the whole
  trellis and reads only its slab, so the chain is one read;
- K-split (``MLX_OMARCHY_EXL3_MR_KSPLIT``): more workgroups, each with a range of the inputs, then a small reduce pass.

K-slabs avoid a loss of bandwidth that turboderp-org/exllamav3#813 measured on RDNA4 under ROCm: 620.6 GB/s at 600.0 MiB
and 539.4 GB/s at 606.2 MiB.

**Sandwich RMSNorm.** One dispatch does the norm after a sub-layer, the residual add and the norm before the next one. It
has one workgroup for each row, so a decode step runs it on one workgroup.

A GPU profile does not record the length of a slab chain. ``gemv`` counts chains from the order of the dispatches, and
gives a range when the order leaves it open."""

import json
import math
import re
import statistics
from collections import Counter

from . import roofline
from .matmul_rate import allocated

WAYS = {"Exl3GemvMrF32": "single pass", "Exl3GemvMrKslabF32": "K-slabs", "Exl3GemvMrKsplitF32": "K-split"}
SPLIT_REDUCE = "Exl3GemvMrKsplitReduceF32"
SANDWICH = "RmsNormSandwichBF16"
OUTPUTS_PER_GROUP = 128
STEP = {"at": 600 << 20, "below": 620.6, "above": 539.4,
        "source": "exllamav3 #813, a Radeon AI PRO R9700 under ROCm"}
UNCACHED = 128 << 20  # weights above this size are in no cache of the GPUs that coreglass has a profile of

# Compute units, Xe-cores or SMs: a workgroup runs on one of them (on two compute units in RDNA's WGP mode).
# amd.com product pages; Intel Arc Pro B60 datasheet; RTX 5060 Ti: 4608 CUDA cores, 128 in an SM.
_CORES = ((r"\brx 9070 xt\b", 64), (r"\brx 9070\b(?! (?:xt|gre)\b)", 56), (r"\barc pro b60\b", 20), (r"\brtx 5060 ti\b", 36))


def _plain(device):
    return re.sub(r"\s+", " ", re.sub(r"\((?:r|tm)\)", "", str(device or "").lower()))


def cores(device):
    """The number of compute units of the GPU that a driver names, or None. Apple's names leave it open."""
    return next((count for pattern, count in _CORES if re.search(pattern, _plain(device))), None)


def bandwidth(device):
    """(measured read bandwidth in GB/s, GPU name) from the roofline profile of this GPU, or None."""
    for key in roofline.profiles():
        profile = roofline.load_profile(key)
        if re.search(rf"\b{re.escape(_plain(profile['name']))}\b(?! (?:xt|gre|ti|super)\b)", _plain(device)):
            return profile["BW"] / 1e9, profile["name"]
    return None


def slabs(size, inputs, setting):
    """The number of dispatches for a trellis of ``size`` bytes: exl3_kslab.h's plan for one value of the switch."""
    if setting == "auto":
        trigger, target = 600 << 20, 512 << 20
    elif re.fullmatch(r"[1-9]\d*", str(setting)) and int(setting) <= 1 << 20:
        trigger = target = int(setting) << 20
    else:
        return 1
    blocks = inputs // OUTPUTS_PER_GROUP
    if blocks < 2 or size <= trigger:
        return 1
    fit = max(1, target // -(-size // blocks))
    return 1 if fit >= blocks else -(-blocks // fit)


# --- a GPU profile ----------------------------------------------------------


def _runs(positions, dispatches):
    """The K-slab dispatches at ``positions``, split where another dispatch or another output comes between."""
    runs = []
    for at in positions:
        if runs and at == runs[-1][-1] + 1 and dispatches[at].binds[4] == dispatches[at - 1].binds[4]:
            runs[-1].append(at)
        else:
            runs.append([at])
    return runs


def _chains(runs, dispatches):
    """(fewest, most) GEMVs in these runs of slabs, or None if they form none. Every chain on one trellis is equally long.

    A run is one chain, or several with nothing between them. A new submission can start inside a chain."""
    parts = []
    for run in runs:
        starts = [i for i, at in enumerate(run) if i == 0 or dispatches[at].gap_ns is not None]
        parts += [end - start for start, end in zip(starts, [*starts[1:], len(run)], strict=True)]
    length = math.gcd(*parts)
    if length < 2:  # a submission starts inside a chain
        length = math.gcd(*map(len, runs))
    return (len(runs), sum(map(len, runs)) // length) if length > 1 else None


def _row_count(d):
    """Rows of input, from the size of the output, or None when the allocator's rounding leaves it open."""
    outputs = d.groups[0] * OUTPUTS_PER_GROUP
    lo, hi = allocated(d.binds[4][2])
    fits = [rows for rows in range(1, 5) if lo <= 4 * rows * outputs * d.groups[1] <= hi]
    return fits[0] if len(fits) == 1 else None


def gemv(dispatches):
    """(rows, ns left out) of the EXL3 GEMVs of a profile, the longest time first.

    A row is one trellis read in one way: outputs, input rows, trellis bytes [lo, hi], calls [lo, hi], dispatches, ns and
    workgroups for each dispatch. A call with a dispatch that has no measured time is left out."""
    groups, left = {}, 0
    for at, d in enumerate(dispatches):
        if d.kernel not in WAYS:
            continue
        if len(d.binds) < 5 or min(d.groups) < 1 or d.binds[1][2] <= 0:
            left += d.ns
        else:
            groups.setdefault((d.kernel, d.groups, *d.binds[1]), []).append(at)
    rows = []
    for (kernel, grid, _, _, size), positions in groups.items():
        way = WAYS[kernel]
        calls = _runs(positions, dispatches) if way == "K-slabs" else [[at] for at in positions]
        if way == "K-split":  # the reduce pass follows
            calls = [[at, *range(at + 1, min(at + 2, len(dispatches)))] for (at,) in calls]
            left += sum(dispatches[c[0]].ns for c in calls if dispatches[c[-1]].kernel != SPLIT_REDUCE)
            calls = [c for c in calls if dispatches[c[-1]].kernel == SPLIT_REDUCE]
        # Split once: looking up each call in the timed list was quadratic
        # when a long profile repeatedly read the same trellis.
        timed, untimed = [], []
        for call in calls:
            (timed if min(dispatches[at].ns for at in call) > 0 else untimed).append(call)
        left += sum(dispatches[at].ns for c in untimed for at in c)
        count = (len(timed), len(timed)) if way != "K-slabs" else _chains(timed, dispatches) if timed else None
        ns = sum(dispatches[at].ns for c in timed for at in c)
        if not timed or count is None:
            left += ns
            continue
        inputs = {_row_count(dispatches[c[0]]) for c in timed}
        rows.append({"way": way, "outputs": grid[0] * OUTPUTS_PER_GROUP, "bytes": allocated(size),
                     "rows": inputs.pop() if len(inputs) == 1 else None, "calls": count,
                     "dispatches": sum(map(len, timed)), "ns": ns, "workgroups": math.prod(grid)})
    return sorted(rows, key=lambda r: -r["ns"]), left


def sandwich(dispatches):
    """[{rows, width, calls, ns}] of the fused norms, the longest time first. Calls without a measured time do not count."""
    found = {}
    for d in dispatches:
        rows = d.groups[0]
        if d.kernel != SANDWICH or d.ns <= 0 or not 0 < rows < 65535 or d.n % rows:
            continue
        row = found.setdefault((rows, d.n // rows), [0, 0])
        row[0], row[1] = row[0] + 1, row[1] + d.ns
    return sorted(({"rows": rows, "width": width, "calls": calls, "ns": ns} for (rows, width), (calls, ns) in found.items()),
                  key=lambda r: -r["ns"])


def starved(dispatches, count):
    """(share of the GPU time in dispatches with fewer than ``count`` workgroups, {(kernel, workgroups): ns} of them)."""
    total, few = 0, Counter()
    for d in dispatches:
        total += d.ns
        if 0 < (size := math.prod(d.groups)) < count:
            few[d.kernel, size] += d.ns
    return (sum(few.values()) / total if total else 0.0), few


# --- the A/B benches --------------------------------------------------------


def _finite_time(v):
    """A sample time we can judge; a JSON whole number past the float range raises
    OverflowError inside math.isfinite instead of failing the check."""
    if type(v) not in (int, float):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _arms(row, where):
    """Median of the samples of arm A and arm B in us. The saved medians are not trusted."""
    samples = row.get("samples_us")
    out = []
    for arm in "AB":
        values = samples.get(arm) if isinstance(samples, dict) else None
        if not isinstance(values, list) or not values or any(not _finite_time(v) or v <= 0 for v in values):
            raise ValueError(f"{where}: samples_us.{arm} must be a list of times above 0")
        out.append(statistics.median(values))
    return out


def _bench_rows(doc):
    rows = doc.get("rows")
    if not isinstance(rows, list) or not rows or any(not isinstance(r, dict) for r in rows):
        raise ValueError("rows must be a non-empty list of objects")
    return rows


def _differences(row, where):
    count = row.get("bit_diffs")
    if type(count) is not int or count < 0:
        raise ValueError(f"{where}: bit_diffs must be a whole number of 0 or more")
    return [f"{where}: the arms returned different bits ({count} values), so their times do not compare"] if count else []


def slab_bench(doc):
    """(shapes, step, findings) of scripts/exl3_kslab_ab_bench.py.

    A shape that the switch leaves in one pass is a control: both arms run the same dispatch, so its difference is noise.
    ``step`` tests what K-slabs are for: the single-pass GB/s of the smallest slabbed shape and of the largest control
    with the same inputs and bits."""
    shapes, findings = [], []
    for i, row in enumerate(_bench_rows(doc)):
        shape = re.fullmatch(r"(\d+)x(\d+)x([1-8])", str(row.get("shape")))
        if not shape or not all(int(v) for v in shape.groups()):
            raise ValueError(f"rows[{i}]: shape must be INPUTSxOUTPUTSxBITS, got {row.get('shape')!r}")
        inputs, outputs, bits = map(int, shape.groups())
        size = inputs * outputs * bits // 8
        single, slab = _arms(row, f"rows[{i}]")
        findings += _differences(row, row["shape"])
        shapes.append({"inputs": inputs, "outputs": outputs, "bits": bits, "bytes": size, "single_us": single, "slab_us": slab,
                       "slabs": slabs(size, inputs, doc.get("slab_mb")), "change_pct": 100 * (slab / single - 1)})
    controls, slabbed = ([s for s in shapes if (s["slabs"] > 1) == want] for want in (False, True))
    noise = max((abs(s["change_pct"]) for s in controls), default=None)
    if not slabbed and slabs(1 << 40, 1 << 20, doc.get("slab_mb")) == 1:
        findings.append(f"slab_mb is {json.dumps(doc.get('slab_mb'))}, which leaves K-slabs off, so nothing was compared")
    elif not slabbed:
        findings.append("no shape is large enough for more than one slab, so nothing was compared")
    elif noise is None:
        findings.append("no control shape, so the noise of this run is not known")
    pairs = [(above["bytes"] - below["bytes"], below, above) for above in slabbed for below in controls
             if (above["inputs"], above["bits"]) == (below["inputs"], below["bits"])]
    step = min(pairs, key=lambda p: p[0])[1:] if pairs else None
    for s in slabbed:
        s["verdict"] = ("noise not known" if noise is None else "within the noise" if abs(s["change_pct"]) <= noise else
                        "faster" if s["change_pct"] < 0 else "slower")
    return {"shapes": shapes, "noise_pct": noise, "step": step, "findings": findings}


def norm_bench(doc):
    """(rows, findings) of scripts/rms_norm_sandwich_ab_bench.py: us for each sub-layer boundary, separate and fused."""
    out, findings = [], []
    for i, row in enumerate(_bench_rows(doc)):
        rows, width = row.get("rows"), row.get("dims")
        if any(type(v) is not int or v < 1 for v in (rows, width)):
            raise ValueError(f"rows[{i}]: rows and dims must be whole numbers above 0")
        separate, fused = _arms(row, f"rows[{i}]")
        findings += _differences(row, f"{rows} x {width}")
        out.append({"rows": rows, "width": width, "separate_us": separate, "fused_us": fused,
                    "change_pct": 100 * (fused / separate - 1)})
    findings += [f"{r['rows']} x {r['width']}: the fused norm is {r['change_pct']:.1f}% slower than the separate ops"
                 for r in out if r["change_pct"] > 0]
    return out, findings
