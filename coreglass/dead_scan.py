"""Dead-row scan over local safetensors weights (`coreglass dead-scan`).

Clean-room transfer (2026-12-22 audit, aktor-lab/weight-xray, MIT): a
*dead neuron* is a weight row whose every element is bit-exact zero —
`+0.0` or `-0.0`.  The upstream suite found whole expert blocks of a
release candidate collapsed to dead rows (up to 75% of one layer) while
a three-year model chronology read 0.0000%, so a nonzero dead fraction
is a real corruption signal, not noise.

Rules transferred and kept honest:

* Rows are classified from **raw bits**, never `x == 0.0`: a row that is
  entirely `-0.0` is still dead, and the `pos`/`neg` split is reported —
  a `-0.0`-heavy collapse is the packed-quant re-encode signature the
  upstream audit documented.
* `near-zero` is a separate metric (row RMS < ``near_rms``): the
  decayed-but-alive plateau is reported, never folded into dead counts.
* Dtypes whose elements are not plain floats (`FP8`, `I8`, quant packs)
  are listed under ``not_measurable`` — never counted as 0% dead, the
  same honesty rule weight-xray applies to EXL3/FITQ.
* Non-2-D tensors are skipped (a dead row is a 2-D fan-out concept;
  biases and norms are not scored).
* Aggregate percentages are **row-weighted** (total dead rows / total
  rows), not a mean of per-tensor percentages.

Findings: every tensor with ``dead_rows / rows >= fail_pct`` produces a
``dead-rows`` finding and a nonzero exit; ``--near-fail-pct`` optionally
fails on the near-zero plateau too.

Report schema: ``coreglass/dead-scan/v1``.  Exit 1 on findings.
"""

from __future__ import annotations

import array
import math
import struct
from pathlib import Path
from typing import Any

from .float_audit import CHUNK_BYTES, AuditError, safetensors_header

SCHEMA = "coreglass/dead-scan/v1"

DEFAULT_NEAR_RMS = 1e-4
DEFAULT_FAIL_PCT = 0.0
LIST_MAX = 64

RULE_DEAD_ROWS = "dead-rows"
RULE_NEAR_ZERO = "near-zero-plateau"

# dtype -> bytes per element for scannable plain-float dtypes
_FLOAT_BYTES = {"BF16": 2, "F16": 2, "F32": 4}

# Elements decoded from the start of a row before anything else is tried. An
# ordinary weight row is settled inside this probe; see _scan_prefix.
_PROBE_ELEMS = 16
# Elements decoded per step for a row the probe did not settle.
_STEP_ELEMS = 4096
# Rows narrower than this have no prefix worth stopping at: the per-row
# bookkeeping costs more than decoding the whole chunk at once (measured
# crossover between 4 and 8 columns, tools/bench_dead_scan.py).
_PREFIX_MIN_COLS = 8


class ScanError(AuditError):
    """Malformed safetensors input or invalid scan arguments."""


def _float(value: Any, name: str, *, minimum: float = 0.0,
           maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScanError(f"{name} must be a number, got {value!r}")
    x = float(value)
    if not math.isfinite(x):
        raise ScanError(f"{name} must be finite, got {value!r}")
    if x < minimum:
        raise ScanError(f"{name} must be >= {minimum}, got {x}")
    if maximum is not None and x > maximum:
        raise ScanError(f"{name} must be <= {maximum}, got {x}")
    return x


def _decode(buf: bytes, dtype: str) -> list[float]:
    """Decode a byte chunk to floats (row RMS needs values, not bits)."""
    if dtype == "BF16":
        # A BF16 word widened to 32 bits is exactly the F32 with the same
        # bits, so the shift runs on a C array instead of one struct.pack
        # call per element. The bytes out are the same, element for element.
        words = array.array("H", buf)
        widened = array.array("I", [w << 16 for w in words])
        return struct.unpack(f"<{len(widened)}f", widened.tobytes())
    if dtype == "F16":
        return list(struct.unpack(f"<{len(buf) // 2}e", buf))
    return list(struct.unpack(f"<{len(buf) // 4}f", buf))


def _scan_tensor(f, begin: int, end: int, dtype: str, rows: int,
                 cols: int, near_rms: float) -> dict[str, Any]:
    """Stream one 2-D tensor -> per-row dead / near-zero counts."""
    scan = _scan_full if cols < _PREFIX_MIN_COLS else _scan_prefix
    return scan(f, begin, end, dtype, rows, cols, near_rms)


def _scan_full(f, begin: int, end: int, dtype: str, rows: int,
               cols: int, near_rms: float) -> dict[str, Any]:
    """Decode every element of every row. The reference for _scan_prefix."""
    f.seek(begin)
    left = end - begin
    out = {"rows": rows, "cols": cols,
           "dead_rows": 0, "dead_pos_rows": 0, "dead_neg_rows": 0,
           "near_zero_rows": 0, "rows_done": 0}
    cur_bits: list[int] = []
    cur_sum_sq = 0.0
    cur_elems = 0
    while left > 0:
        n = min(left, CHUNK_BYTES)
        buf = f.read(n)
        if len(buf) != n:
            raise ScanError("short read inside tensor data")
        left -= n
        if dtype in ("BF16", "F16"):
            bits = struct.unpack(f"<{n // 2}H", buf)
        else:
            bits = struct.unpack(f"<{n // 4}I", buf)
        vals = _decode(buf, dtype)
        i = 0
        while i < len(bits):
            k = min(cols - cur_elems, len(bits) - i)
            cur_bits.extend(bits[i:i + k])
            for v in vals[i:i + k]:
                cur_sum_sq += v * v
            cur_elems += k
            i += k
            if cur_elems == cols:
                out["rows_done"] += 1
                if all(b == 0 or b == (0x8000 if dtype != "F32" else 0x80000000)
                       for b in cur_bits):
                    out["dead_rows"] += 1
                    if any(b != 0 for b in cur_bits):
                        out["dead_neg_rows"] += 1
                    else:
                        out["dead_pos_rows"] += 1
                elif math.sqrt(cur_sum_sq / cols) < near_rms:
                    out["near_zero_rows"] += 1
                cur_bits = []
                cur_sum_sq = 0.0
                cur_elems = 0
    if cur_elems:
        raise ScanError("truncated tensor data (row left open)")
    if out["rows_done"] != rows:
        raise ScanError(f"expected {rows} rows, scanned {out['rows_done']}")
    return out


def _scan_prefix(f, begin: int, end: int, dtype: str, rows: int,
                 cols: int, near_rms: float) -> dict[str, Any]:
    """Same counts as _scan_full, decoding only as much of a row as decides it.

    A row is dead when every element is +0.0 or -0.0, and near-zero when
    ``sqrt(sum_sq / cols) < near_rms``. The sum of squares is accumulated
    left to right and never decreases, and division and sqrt are monotone,
    so once a prefix holds a nonzero element and already reaches ``near_rms``
    the row is neither, whatever follows. Such a row is "live" and the rest
    of it is read but not decoded. A row that stays undecided is decoded to
    its end with the same arithmetic in the same order, so every count
    equals a full decode of every element. A NaN keeps the sum NaN, which
    reaches no threshold: the row is decoded to its end and counted as
    neither, as before.
    """
    f.seek(begin)
    left = end - begin
    width = _FLOAT_BYTES[dtype]
    code = "I" if width == 4 else "H"
    neg_zero = 0x80000000 if width == 4 else 0x8000
    row_bytes = cols * width
    probe, step = _PROBE_ELEMS * width, _STEP_ELEMS * width
    out = {"rows": rows, "cols": cols,
           "dead_rows": 0, "dead_pos_rows": 0, "dead_neg_rows": 0,
           "near_zero_rows": 0, "rows_done": 0}
    done = 0            # bytes of the current row already passed
    sum_sq = 0.0
    live = False        # settled: neither dead nor near-zero
    all_zero = True     # every element so far is +0.0 or -0.0
    neg_seen = False    # ... and at least one of them is -0.0
    while left > 0:
        n = min(left, CHUNK_BYTES)
        buf = f.read(n)
        if len(buf) != n:
            raise ScanError("short read inside tensor data")
        left -= n
        pos = 0
        while pos < n:
            take = min(row_bytes - done, n - pos)
            at, stop = pos, pos + take
            size = probe if done == 0 else step
            while at < stop and not live:
                upto = min(at + size, stop)
                # A window of zero bytes is all +0.0: it adds 0.0 to the sum
                # and leaves both zero flags alone, so it is skipped undecoded.
                if size == step and buf.count(0, at, upto) == upto - at:
                    at = upto
                    continue
                piece = buf[at:upto]
                at = upto
                size = step
                for v in _decode(piece, dtype):
                    sum_sq += v * v
                if all_zero:
                    for b in struct.unpack(f"<{len(piece) // width}{code}", piece):
                        if b == neg_zero:
                            neg_seen = True
                        elif b:
                            all_zero = False
                            break
                live = not all_zero and math.sqrt(sum_sq / cols) >= near_rms
            pos = stop
            done += take
            if done == row_bytes:
                out["rows_done"] += 1
                if live:
                    pass
                elif all_zero:
                    out["dead_rows"] += 1
                    out["dead_neg_rows" if neg_seen else "dead_pos_rows"] += 1
                elif math.sqrt(sum_sq / cols) < near_rms:
                    out["near_zero_rows"] += 1
                done, sum_sq, live, all_zero, neg_seen = 0, 0.0, False, True, False
    if done:
        raise ScanError("truncated tensor data (row left open)")
    if out["rows_done"] != rows:
        raise ScanError(f"expected {rows} rows, scanned {out['rows_done']}")
    return out


def scan(path, *, near_rms: float = DEFAULT_NEAR_RMS,
         fail_pct: float = DEFAULT_FAIL_PCT,
         near_fail_pct: float | None = None) -> dict[str, Any]:
    """``coreglass/dead-scan/v1`` over a .safetensors file or model dir."""
    near_rms = _float(near_rms, "near_rms")
    fail_pct = _float(fail_pct, "fail_pct", maximum=100.0)
    if near_fail_pct is not None:
        near_fail_pct = _float(near_fail_pct, "near_fail_pct", maximum=100.0)

    p = Path(path)
    if p.is_dir():
        shards = sorted(x for x in p.iterdir() if x.suffix == ".safetensors")
        if not shards:
            raise ScanError(f"no .safetensors files in {p}")
    elif p.is_file() and p.suffix == ".safetensors":
        shards = [p]
    else:
        raise ScanError(f"need a .safetensors file or model directory: {p}")

    tensors: list[dict[str, Any]] = []
    not_measurable: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for sh in shards:
        data_start, meta = safetensors_header(sh)
        with sh.open("rb") as f:
            for name in sorted(meta):
                t = meta[name]
                dtype, shape = t["dtype"], t["shape"]
                begin, end = (o + data_start for o in t["data_offsets"])
                entry = {"name": name, "shard": sh.name, "dtype": dtype,
                         "shape": shape}
                if dtype not in _FLOAT_BYTES:
                    entry["reason"] = "dtype-not-measurable"
                    not_measurable.append(entry)
                    continue
                if len(shape) != 2:
                    entry["reason"] = "not-2d"
                    skipped.append(entry)
                    continue
                rows, cols = shape
                if 0 in (rows, cols):
                    entry["reason"] = "empty"
                    skipped.append(entry)
                    continue
                if end - begin != rows * cols * _FLOAT_BYTES[dtype]:
                    raise ScanError(
                        f"{sh.name}:{name}: data_offsets length "
                        f"{end - begin} != {rows * cols} x "
                        f"{_FLOAT_BYTES[dtype]} bytes")
                row = _scan_tensor(f, begin, end, dtype, rows, cols, near_rms)
                row["dead_pct"] = 100.0 * row["dead_rows"] / rows
                row["near_zero_pct"] = 100.0 * row["near_zero_rows"] / rows
                entry.update(row)
                tensors.append(entry)

    total_rows = sum(t["rows"] for t in tensors)
    dead_rows = sum(t["dead_rows"] for t in tensors)
    near_rows = sum(t["near_zero_rows"] for t in tensors)
    findings: list[dict[str, Any]] = []
    for t in tensors:
        if t["dead_rows"] > 0 and t["dead_pct"] >= fail_pct:
            findings.append({
                "rule": RULE_DEAD_ROWS, "tensor": f"{t['shard']}:{t['name']}",
                "detail": f"{t['dead_rows']}/{t['rows']} rows dead "
                          f"({t['dead_pct']:.4f}%, +0.0 rows "
                          f"{t['dead_pos_rows']}, -0.0 rows "
                          f"{t['dead_neg_rows']})"})
        if (near_fail_pct is not None and t["near_zero_rows"] > 0
                and t["near_zero_pct"] >= near_fail_pct):
            findings.append({
                "rule": RULE_NEAR_ZERO, "tensor": f"{t['shard']}:{t['name']}",
                "detail": f"{t['near_zero_rows']}/{t['rows']} rows below "
                          f"rms {near_rms} ({t['near_zero_pct']:.4f}%) >= "
                          f"near-zero bar {near_fail_pct}%"})

    return {
        "schema": SCHEMA,
        "near_rms": near_rms,
        "fail_pct": fail_pct,
        "near_fail_pct": near_fail_pct,
        "tensors": tensors,
        "not_measurable": not_measurable,
        "skipped": skipped,
        "totals": {
            "tensors_scanned": len(tensors),
            "rows": total_rows,
            "dead_rows": dead_rows,
            "dead_pos_rows": sum(t["dead_pos_rows"] for t in tensors),
            "dead_neg_rows": sum(t["dead_neg_rows"] for t in tensors),
            "dead_pct": 100.0 * dead_rows / total_rows if total_rows else 0.0,
            "near_zero_rows": near_rows,
            "near_zero_pct":
                100.0 * near_rows / total_rows if total_rows else 0.0,
        },
        "findings": findings,
        "ok": not findings,
    }


def inspect(path, **kw) -> dict[str, Any]:
    report = scan(path, **kw)
    report["file"] = str(path)
    return report


def describe(report: dict[str, Any]) -> str:
    lines: list[str] = []
    for t in report["tensors"]:
        dead = f"dead {t['dead_pct']:.4f}% ({t['dead_rows']}/{t['rows']})"
        near = f"near-zero {t['near_zero_pct']:.2f}%"
        mark = "DEAD" if t["dead_rows"] else ""
        lines.append(f"{t['shard']}:{t['name']} {t['shape']}: "
                     f"{dead}, {near} {mark}".rstrip())
    tot = report["totals"]
    lines.append(f"total: {tot['dead_rows']}/{tot['rows']} rows dead "
                 f"({tot['dead_pct']:.4f}%; +0.0 {tot['dead_pos_rows']}, "
                 f"-0.0 {tot['dead_neg_rows']}), near-zero "
                 f"{tot['near_zero_rows']} ({tot['near_zero_pct']:.2f}%)")
    if report["not_measurable"]:
        lines.append(f"not measurable (quant/non-float dtype): "
                     f"{len(report['not_measurable'])} tensor(s) — "
                     "not counted as 0% dead")
    for f in report["findings"]:
        lines.append(f"  {f['rule']}: {f['detail']}")
    if not report["tensors"] and not report["not_measurable"]:
        lines.append("dead-scan: no 2-D float tensors found")
    return "\n".join(lines)
