"""WB #287 / #16341 Weight X-Ray Range Health: zero-download tensor-slice probes.

Probes remote safetensors weights over HTTP byte-Range requests only: the
container header and a handful of tensor row slices are fetched, never the
weights. Slice decoders are IEEE-754 sign-aware, so +0.0 and -0.0 both count
as dead elements. Checks: dead output-channel rows, MoE router health
(starvation / skew / duplicate experts via strided multi-expert sampling),
1+w-aware RMSNorm gamma, outlier channel spikes, and UMA vram_fit across the
64/96/128 GB budgets with declared hybrid-SSM recurrent state. Declared
constants live at the top so a workbook receipt can pin different bounds.
"""

from __future__ import annotations

import json
import math
import struct
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from . import airgap

RANGE_HEALTH_SCHEMA = "coreglass/range-health/v1"

DEFAULT_MAX_PROBE_BYTES = 4 * 1024 * 1024  # of all tensor slices of one file, and the longest header
UMA_BUDGETS_GB = (64, 96, 128)
SSM_STATE_BYTES_PER_LAYER = (
    256 * 1024 * 1024
)  # declared: recurrent state per hybrid layer
ROUTER_MAX_EXPERT_SAMPLES = 64  # strided cosine sampling cap
ROUTER_SKEW_RATIO = 8.0  # max expert norm / median norm
ROUTER_DUPLICATE_COSINE = 0.999
OUTLIER_CHANNEL_RATIO = 32.0  # channel abs-max / median abs-max
GAMMA_MIN_EFFECTIVE = 0.0  # 1 + w must stay positive
MAX_ROW_PROBES_PER_TENSOR = 32

_DTYPE_SIZES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}


class RangeUnsupported(RuntimeError):
    """The server ignored the Range header (fetch callable contract)."""


Fetch = Callable[[str, int, int], bytes]


def http_fetch_range(url: str, start: int, end: int) -> bytes:
    """Fetch exactly bytes [start, end] with an HTTP Range request (zero-download contract).

    Refused up front in air-gapped mode (`coreglass.airgap`), before the request is made."""
    airgap.guard(url)
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    want = end - start + 1
    with airgap.open(request, timeout=60) as response:
        if response.status != 206:
            # a 200 answer here would have downloaded the whole file
            raise RangeUnsupported(
                f"server returned {response.status} instead of a 206 partial response"
            )
        # A 206 answers THIS window: Content-Range must say bytes <start>- so a
        # proxy answering from the wrong offset cannot be misread as real rows.
        content_range = response.headers.get("Content-Range", "")
        if not content_range.startswith(f"bytes {start}-"):
            raise RangeUnsupported(
                f"Content-Range {content_range!r} does not start at the requested byte {start}"
            )
        # a hostile 206 that sends more than the requested window is truncated to it:
        # the byte cap and the slice arithmetic both assume exact windows
        return response.read(want)[:want]


def _decode(dtype: str, blob: bytes) -> list[float]:
    count = len(blob) // _DTYPE_SIZES[dtype]
    if dtype == "F32":
        return list(struct.unpack(f"<{count}f", blob[: count * 4]))
    if dtype == "F64":
        return list(struct.unpack(f"<{count}d", blob[: count * 8]))
    if dtype == "F16":
        return list(struct.unpack(f"<{count}e", blob[: count * 2]))
    if dtype == "BF16":
        words = struct.unpack(f"<{count}H", blob[: count * 2])
        return list(
            struct.unpack(
                f"<{count}f", struct.pack(f"<{count}I", *(word << 16 for word in words))
            )
        )
    raise ValueError(f"unsupported dtype for range health: {dtype}")


# The tests import the decoder under a public name.
decode_elements = _decode


def dead_rows(
    blob: bytes, row_len: int, row_count: int, dtype: str = "F32"
) -> tuple[int, int]:
    """Count rows whose every element is IEEE zero with either sign bit."""
    values = _decode(dtype, blob)
    dead = 0
    for r in range(row_count):
        row = values[r * row_len : (r + 1) * row_len]
        if row and all(
            value == 0.0 for value in row
        ):  # +0.0 and -0.0 both compare equal to 0.0
            dead += 1
    return dead, row_count


def _row_norms(rows: list[list[float]]) -> list[float]:
    return [math.sqrt(sum(value * value for value in row)) for row in rows]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def check_router(
    name: str,
    blob: bytes,
    experts: int,
    width: int,
    dtype: str = "F32",
    indices: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """MoE router health over expert rows: starvation, skew and duplicate experts.

    Cosine sampling is strided so wide routers cost a bounded number of comparisons.
    `experts` is the number of rows in `blob`; `indices` maps row r to its
    original expert position in the real router (defaults to 0..experts-1),
    so strided or truncated sampling still reports true expert ids.
    """
    values = _decode(dtype, blob)
    rows = [values[e * width : (e + 1) * width] for e in range(experts)]
    norms = _row_norms(rows)
    indices = list(indices) if indices is not None else list(range(experts))
    if len(indices) != experts:
        raise ValueError("indices length must match the fetched row count")
    findings: list[dict[str, Any]] = []
    starved = [e for e, norm in enumerate(norms) if norm == 0.0]
    if starved:
        findings.append(
            {
                "kind": "router_starvation",
                "tensor": name,
                "experts": starved[:16],
                "count": len(starved),
                "detail": "zero-norm expert rows can never be routed to",
            }
        )
    live = [norm for norm in norms if norm > 0.0]
    if live:
        median = sorted(live)[len(live) // 2]
        if median > 0.0 and max(live) / median > ROUTER_SKEW_RATIO:
            findings.append(
                {
                    "kind": "router_skew",
                    "tensor": name,
                    "max_over_median": round(max(live) / median, 3),
                    "detail": "one expert dominates routing mass",
                }
            )
    stride = math.ceil(experts / ROUTER_MAX_EXPERT_SAMPLES)
    sample_rows = rows if stride == 1 else rows[::stride]
    sample_idx = indices if stride == 1 else indices[::stride]
    worst = 0.0
    worst_pair: tuple[int, int] | None = None
    for i in range(len(sample_rows)):
        for j in range(i + 1, len(sample_rows)):
            cos = _cosine(sample_rows[i], sample_rows[j])
            if cos > worst:
                worst, worst_pair = cos, (sample_idx[i], sample_idx[j])
    if worst_pair is not None and worst >= ROUTER_DUPLICATE_COSINE:
        findings.append(
            {
                "kind": "router_duplicate",
                "tensor": name,
                "experts": list(worst_pair),
                "cosine": round(worst, 6),
                "detail": "two experts route on effectively identical weights",
            }
        )
    return findings


def check_rmsnorm_gamma(
    name: str, blob: bytes, width: int, dtype: str = "F32"
) -> list[dict[str, Any]]:
    """1+w-aware RMSNorm gamma check: the effective scale is 1 + gamma, not gamma."""
    values = _decode(dtype, blob)[:width]
    findings: list[dict[str, Any]] = []
    effective = [1.0 + value for value in values]
    # The effective scale is 1+w: stored gamma 0 is the HEALTHY center, and
    # only effective 0 (stored w == -1 everywhere) means the norm kills the
    # stream. Collapse is judged on effective, like the sign-flip check below.
    if effective and all(value == 0.0 for value in effective):
        findings.append(
            {
                "kind": "gamma_all_zero",
                "tensor": name,
                "detail": "effective scale 1+w collapsed to zero: the norm kills every channel",
            }
        )
    minimum = min(effective) if effective else None
    if minimum is not None and minimum <= GAMMA_MIN_EFFECTIVE:
        findings.append(
            {
                "kind": "gamma_sign_flip",
                "tensor": name,
                "effective_min": minimum,
                "detail": "1+w is non-positive: the channel inverts or kills the stream",
            }
        )
    return findings


def check_outlier_channels(
    name: str, blob: bytes, rows: int, width: int, dtype: str = "F32"
) -> list[dict[str, Any]]:
    """Flag output channels whose abs-max dwarfs the median channel."""
    values = _decode(dtype, blob)
    peaks = [
        max((abs(values[r * width + c]) for r in range(rows)), default=0.0)
        for c in range(width)
    ]
    live = sorted(peaks)
    median = live[len(live) // 2] if live else 0.0
    if median <= 0.0:
        return []
    findings: list[dict[str, Any]] = []
    flagged = [
        c for c, peak in enumerate(peaks) if peak > OUTLIER_CHANNEL_RATIO * median
    ]
    for channel in flagged[:16]:
        findings.append(
            {
                "kind": "outlier_channel",
                "tensor": name,
                "channel": channel,
                "peak_over_median": round(peaks[channel] / median, 3),
            }
        )
    return findings


def vram_fit(total_weight_bytes: int, ssm_layer_count: int = 0) -> dict[str, Any]:
    """UMA fit across the declared budgets with hybrid-SSM recurrent state added.

    SSM state is a declared per-layer constant, not a measurement: the workbook
    pins it in receipts, and the header alone cannot know sequence length.
    """
    ssm_bytes = ssm_layer_count * SSM_STATE_BYTES_PER_LAYER
    needed = total_weight_bytes + ssm_bytes
    # equal-to-budget is a non-fit: the OS and app need headroom beside the weights
    fits = {str(budget): needed < budget * 2**30 for budget in UMA_BUDGETS_GB}
    return {
        "weight_gib": round(total_weight_bytes / 2**30, 2),
        "ssm_state_gib": round(ssm_bytes / 2**30, 2),
        "needed_gib": round(needed / 2**30, 2),
        "fits_gb": fits,
        "ssm_layers": ssm_layer_count,
    }


def _header_and_total(
    url: str, fetch: Fetch, max_bytes: int
) -> tuple[dict[str, Any], int, int]:
    head = fetch(url, 0, 7)
    if len(head) != 8:
        raise RangeUnsupported(f"expected 8 header-length bytes, got {len(head)}")
    (header_len,) = struct.unpack("<Q", head)
    if header_len > max_bytes:
        # A hostile or corrupt length is refused before the header is fetched:
        # the byte cap holds for the header too, not just the row slices.
        raise RangeUnsupported(
            f"safetensors header of {header_len} bytes exceeds the probe budget of {max_bytes}"
        )
    header_blob = fetch(url, 8, 8 + header_len - 1)
    data_base = (
        8 + header_len
    )  # safetensors data_offsets are relative to the data section
    return json.loads(header_blob), data_base, data_base


def probe(
    url: str, fetch: Fetch | None = None, max_probe_bytes: int = DEFAULT_MAX_PROBE_BYTES
) -> dict[str, Any]:
    """Probe one safetensors URL with byte-capped Range slices; never fetch whole tensors."""
    calls = {"count": 0}
    real_fetch = fetch or http_fetch_range

    def counting_fetch(target: str, start: int, end: int) -> bytes:
        calls["count"] += 1
        # Enforced here, not just in http_fetch_range, so a custom fetch cannot
        # smuggle an oversized body past the budget: every slice is truncated
        # to its exact requested window.
        return real_fetch(target, start, end)[: end - start + 1]

    fetch = counting_fetch
    findings: list[dict[str, Any]] = []
    try:
        header, data_base, prefix = _header_and_total(url, fetch, max_probe_bytes)
    except RangeUnsupported as exc:
        return {
            "schema": RANGE_HEALTH_SCHEMA,
            "url": url,
            "ok": False,
            "probe": {"requests": calls["count"], "bytes_fetched": 0},
            "findings": [{"kind": "range_unsupported", "detail": str(exc)}],
        }
    total = prefix
    tensors: dict[str, dict[str, Any]] = {}
    ssm_layers = 0
    for name, entry in header.items():
        if not isinstance(entry, dict) or "data_offsets" not in entry:
            continue  # __metadata__ and friends
        offsets = entry["data_offsets"]
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            continue  # malformed entry: not a probeable tensor
        start, end = offsets
        total = max(total, data_base + end)
        tensors[name] = entry
        lowered = name.lower()
        if ("ssm" in lowered or "conv" in lowered) and len(entry.get("shape", [])) >= 3:
            ssm_layers += 1
    fetched = prefix

    budget, readable, unread, partly = max_probe_bytes, 0, 0, 0
    for name, entry in tensors.items():
        dtype, shape = entry.get("dtype"), entry.get("shape", [])
        if dtype not in _DTYPE_SIZES or not shape:
            continue
        start, _end = entry["data_offsets"]
        start += data_base  # container offsets are data-relative; Range positions are file-relative
        element = _DTYPE_SIZES[dtype]
        width = shape[-1]
        row_count = math.prod(shape[:-1]) if len(shape) > 1 else 1
        row_bytes = width * element
        if row_bytes == 0 or row_count == 0:
            continue
        readable += 1
        lowered = name.lower()
        step = max(1, row_count // MAX_ROW_PROBES_PER_TENSOR)
        sampled = list(range(0, row_count, step))[:MAX_ROW_PROBES_PER_TENSOR]
        rows_bytes: list[bytes] = []
        for row in sampled:
            if row_bytes > budget:
                break
            try:
                blob = fetch(
                    url, start + row * row_bytes, start + (row + 1) * row_bytes - 1
                )
            except RangeUnsupported:
                raise
            except airgap.AirGapBlocked:
                raise  # a refusal is not a probe finding: air-gapped mode refuses the whole run
            except Exception as exc:  # noqa: BLE001 — a failed row fetch is a probe finding, and ends the probe: ok is False
                return {
                    "schema": RANGE_HEALTH_SCHEMA,
                    "url": url,
                    "ok": False,
                    "probe": {"requests": calls["count"], "bytes_fetched": fetched},
                    "findings": [
                        {"kind": "row_fetch_failed", "tensor": name, "detail": str(exc)}
                    ],
                }
            fetched += len(blob)
            budget -= len(blob)
            rows_bytes.append(blob)
        if not rows_bytes:
            unread += 1
            continue
        partly += len(rows_bytes) < len(sampled)
        row_total = len(rows_bytes)
        flattened = b"".join(rows_bytes)
        try:
            if "router" in lowered or "gate" in lowered:
                fetched_idx = sampled[:row_total]
                findings.extend(
                    check_router(
                        name, flattened, row_total, width, dtype, indices=fetched_idx
                    )
                )
            if "norm" in lowered and len(shape) == 1:
                findings.extend(check_rmsnorm_gamma(name, flattened, width, dtype))
            if (
                lowered.endswith(".weight")
                and "norm" not in lowered
                and len(shape) == 2
            ):
                findings.extend(
                    check_outlier_channels(name, flattened, row_total, width, dtype)
                )
            if "norm" not in lowered:  # norm rows are gamma: zero-centered is healthy
                dead, seen = dead_rows(flattened, width, row_total, dtype)
            else:
                dead, seen = 0, 0
            if dead:
                findings.append(
                    {
                        "kind": "dead_neuron_rows",
                        "tensor": name,
                        "dead_rows": dead,
                        "rows_probed": seen,
                        "detail": "all-±0.0 output channels compute nothing",
                    }
                )
        except ValueError as exc:
            findings.append(
                {"kind": "decode_error", "tensor": name, "detail": str(exc)}
            )

    if unread or partly:
        findings.append(
            {
                "kind": "tensors_not_read",
                "detail": f"of {readable} tensors, {unread} were not read and {partly} only in part: the budget "
                f"for this file is {max_probe_bytes / 2**20:g} MiB",
            }
        )
    report: dict[str, Any] = {
        "schema": RANGE_HEALTH_SCHEMA,
        "url": url,
        "ok": True,
        "total_bytes": total,
        "tensor_count": len(tensors),
        "probe": {"requests": calls["count"], "bytes_fetched": fetched},
        "findings": findings,
        "vram_fit": vram_fit(total, ssm_layers),
    }
    return report


def run(
    urls: list[str], max_probe_bytes: int = DEFAULT_MAX_PROBE_BYTES
) -> tuple[dict[str, Any], str]:
    """Probe every URL; ok is False when any probe failed outright."""
    reports = []
    for url in urls:
        try:
            reports.append(probe(url, max_probe_bytes=max_probe_bytes))
        # AirGapBlocked (a RuntimeError) passes through on purpose: air-gapped mode refuses the
        # probe instead of reporting it as one failed URL among others.
        except (OSError, ValueError, json.JSONDecodeError, RangeUnsupported) as exc:
            reports.append(
                {
                    "schema": RANGE_HEALTH_SCHEMA,
                    "url": url,
                    "ok": False,
                    "findings": [{"kind": "probe_error", "detail": str(exc)}],
                }
            )
    ok = all(report["ok"] for report in reports)
    doc = {
        "schema": RANGE_HEALTH_SCHEMA,
        "ok": ok,
        "probes": reports,
        "probe_count": len(reports),
    }
    return doc, json.dumps(doc, indent=2, sort_keys=True) + "\n"
