"""GPU time of each op in a llama.cpp Vulkan run, from ggml-vulkan's perf logger.

``GGML_VK_PERF_LOGGER=1`` writes a GPU timestamp after every op. It prints one report for each graph to stderr, or for
every N graphs with ``GGML_VK_PERF_LOGGER_FREQUENCY=N``::

    Vulkan Timings:
    MUL_MAT_VEC q4_K m=3584 n=1 k=3584: 56 x 117.005 us = 6552.28 us (219.549 GFLOPS/s)
    RMS_NORM_MUL RMS_NORM(3584,1,1,1): 57 x 107.543 us = 6129.96 us
    Total time: 34266.8 us.

- A time runs from the end of the op before to the end of this op, with a full barrier between them. It includes any
  wait between two command buffers.
- A matmul line has the type of the matrix, its outputs m and inputs k, and the rows n of the other operand. For
  ``MUL_MAT_ID`` n is the number of experts that one row uses, and ``batch`` the number of rows.
- A fused op has the name of the fusion in front.
- With ``GGML_VK_PERF_LOGGER_CONCURRENT=1`` one line can time several ops that ran together, separated by commas. Such
  a line has no rate here.

Standard library only; no llama.cpp code.
"""

import re
from collections import namedtuple
from functools import lru_cache

from .gguf_audit import TYPES

_DECIMAL = r"\d+(?:\.\d+)?(?:e[+-]?\d+)?"
_ROW_TAIL = re.compile(rf"(\d+) x {_DECIMAL} us = ({_DECIMAL}) us(?: \(({_DECIMAL}) GFLOPS/s\))?")
_TOTAL = re.compile(rf"^Total time: ({_DECIMAL}) us\.$")
_DEVICE = re.compile(r"^ggml_vulkan: \d+ = (.+?) \([^()]*\) \| uma: ", re.MULTILINE)
_NEXT_OP = re.compile(r", (?=[A-Z][A-Z0-9_]+(?:[ (,]|$))")  # the shapes in a name have commas too
_MATMUL = re.compile(r"(?:^| )MUL_MAT(_ID)?(?:_VEC)? (\S+) m=(\d+) n=(\d+) k=(\d+)(?: n_expert=\d+)?(?: batch=(\d+))?$")
_SHAPE = re.compile(r"\(| dst\(| \S+ m=| K=| M=")  # where the name of an op ends and its shape starts
_BYTES = {name.lower(): size / block for name, block, size in TYPES.values()}  # of one element

Op = namedtuple("Op", "name calls us gflops")  # us is the time of all calls
# rows of the input, and matrices that each row goes through (the experts it uses)
Matmul = namedtuple("Matmul", "type inputs outputs rows matrices batch")


def parse(text):
    """{"reports": [([Op], printed total in us or None)], "devices": [name]}, or None without a report."""
    if "Vulkan Timings:" not in text and "ggml_vulkan:" not in text:
        return None
    reports = []
    ops = None  # the open report

    @lru_cache(maxsize=2048)
    def op_name(raw):
        # Decode's successive graphs repeat long shape descriptors. Keep the
        # shared names within this capture, not in a process-global cache.
        return " ".join(raw.split())

    for line in text.splitlines():
        line = line.strip()
        if line == "Vulkan Timings:":
            ops = []
            reports.append([ops, None])
        elif ops is not None:
            if line.startswith("Total time:") and (total := _TOTAL.match(line)):
                reports[-1][1], ops = float(total[1]), None
                continue
            # Only the numeric tail is a grammar; the descriptor can itself
            # contain colons. The tail cannot, so take the rightmost delimiter.
            name, _, tail = line.rpartition(": ")
            if name and (row := _ROW_TAIL.fullmatch(tail)) and (calls := int(row[1])):
                ops.append(Op(op_name(name), calls, float(row[2]), float(row[3]) if row[3] else None))
    reports = [(ops, total) for ops, total in reports if ops]
    return {"reports": reports, "devices": sorted(set(_DEVICE.findall(text)))} if reports else None


def merged(reports):
    """One Op for each name, over all reports, the longest time first. A rate is not merged: it follows from the shape."""
    found = {}
    for ops, _ in reports:
        for op in ops:
            calls, us = found.get(op.name, (0, 0.0))
            found[op.name] = calls + op.calls, us + op.us
    return sorted((Op(name, calls, us, None) for name, (calls, us) in found.items()), key=lambda op: (-op.us, op.name))


def lost(reports):
    """us that the totals hold and the lines do not: a line is missing, or another thread's output is mixed in."""
    gaps = [total - sum(op.us for op in ops) for ops, total in reports if total is not None]
    totals = [total for _, total in reports if total is not None]
    return sum(gap for gap, total in zip(gaps, totals, strict=True) if abs(gap) > 1e-4 * total)  # six digits are printed


def members(op):
    """The ops that a line times together."""
    return _NEXT_OP.split(op.name)


def kind(op):
    """The name of an op without its shape."""
    names = [_SHAPE.split(name)[0] for name in members(op)]
    return names[0] if len(names) == 1 else f"{names[0]} and {len(names) - 1} more at once"


def matmul(op):
    """The shape of a line that times one matmul, or None."""
    found = _MATMUL.search(op.name)
    if not found or len(members(op)) > 1:
        return None
    outputs, n, inputs, batch = int(found[3]), int(found[4]), int(found[5]), int(found[6] or 1)
    rows, matrices, batch = (batch, n, 1) if found[1] else (n, 1, batch)
    return Matmul(found[2], inputs, outputs, rows, matrices, batch)


def flop(shape):
    """FLOP of one call, as ggml-vulkan counts them for the GFLOPS/s that it prints."""
    return shape.outputs * shape.rows * shape.matrices * shape.batch * (2 * shape.inputs - 1)


def matrix_bytes(shape):
    """Bytes of the matrix that a one-row matmul reads once, or None for more rows or a type of unknown size."""
    size = _BYTES.get(shape.type.lower())
    if size is None or shape.rows * shape.batch > 1:
        return None
    return shape.matrices * shape.outputs * shape.inputs * size
