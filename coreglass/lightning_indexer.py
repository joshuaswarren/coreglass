"""Modeled DSA Lightning Indexer prefill share. Not a measured kernel.

The score is ReLU(q·k) over a declared 4-head, head_dim-128 indexer.
Prefill share is that score's roofline floor divided by the floor of the
score plus a declared top-k follow-up on the same heads. Device rates come
from the bundled profiles. Nothing here was timed on GB10, Apple Silicon,
Arc B60, or RX 9070.
"""

from __future__ import annotations

import math

from . import roofline

SCHEMA = "coreglass/lightning-indexer/v1"
HEADS = 4
HEAD_DIM = 128
TOP_K = 2048
CONTEXTS = (32768, 65536, 131072, 262144)
# m5-max is the Apple Silicon calibration shipped in this repo, not every Apple chip.
DEVICES = ("gb10", "m5-max", "b60", "rx9070")
_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}


def _dtype_bytes(profile: dict) -> int:
    dtype = profile.get("tensor_gemm_dtype")
    try:
        return _DTYPE_BYTES[dtype]
    except KeyError:
        raise ValueError(f"profile dtype {dtype!r} has no indexer byte width") from None


def indexer_cost(context: int, *, top_k: int = TOP_K) -> dict:
    """FLOPs and bytes for ReLU(q·k) and the declared top-k follow-up."""
    if type(context) is not int or context < 1:
        raise ValueError("context must be a positive integer")
    if type(top_k) is not int or top_k < 1 or top_k > context:
        raise ValueError("top_k must be an integer in 1..context")
    pairs = context * context
    selected = context * top_k
    qk_flops = 2 * HEADS * HEAD_DIM * pairs
    relu_flops = HEADS * pairs
    sparse_flops = 2 * HEADS * HEAD_DIM * selected
    return {
        "qk_flops": qk_flops,
        "relu_flops": relu_flops,
        "indexer_flops": qk_flops + relu_flops,
        "sparse_flops": sparse_flops,
        "elements_q": context * HEADS * HEAD_DIM,
        "elements_k": context * HEADS * HEAD_DIM,
        "elements_sparse_k": selected * HEADS * HEAD_DIM,
    }


def prefill_share(profile: dict, context: int, *, top_k: int = TOP_K) -> dict:
    """One device, one context. Share is a modeled time fraction, not a benchmark."""
    if not isinstance(profile, dict):
        raise TypeError("expected a profile object")
    cost = indexer_cost(context, top_k=top_k)
    width = _dtype_bytes(profile)
    indexer_bytes = width * (cost["elements_q"] + cost["elements_k"])
    sparse_bytes = width * (cost["elements_q"] + cost["elements_sparse_k"])
    indexer = roofline.calculate(profile, cost["indexer_flops"], indexer_bytes)
    sparse = roofline.calculate(profile, cost["sparse_flops"], sparse_bytes)
    total = indexer["floor_ms"] + sparse["floor_ms"]
    if total <= 0 or not math.isfinite(total):
        raise ValueError("prefill floors are not a finite positive time")
    share = indexer["floor_ms"] / total
    return {
        "device": profile.get("name"),
        "context": context,
        "top_k": top_k,
        "indexer_flops": cost["indexer_flops"],
        "indexer_bytes": indexer_bytes,
        "indexer_bound": indexer["bound"],
        "indexer_floor_ms": indexer["floor_ms"],
        "sparse_floor_ms": sparse["floor_ms"],
        "relu_qk_prefill_share": share,
    }


def profile_sweep(devices: tuple[str, ...] = DEVICES, contexts: tuple[int, ...] = CONTEXTS, *, top_k: int = TOP_K) -> dict:
    """The 32K..256K sweep on the four named calibrations."""
    if not devices or not contexts:
        raise ValueError("devices and contexts are required")
    rows = []
    for key in devices:
        loaded = roofline.load_profile(key)
        for context in contexts:
            row = prefill_share(loaded, context, top_k=top_k)
            row["profile"] = key
            rows.append(row)
    return {
        "schema": SCHEMA,
        "prov": "modeled",
        "score": "relu_qk",
        "shape": {"heads": HEADS, "head_dim": HEAD_DIM},
        "top_k": top_k,
        "contexts": list(contexts),
        "assumptions": [
            "ReLU(q·k) FLOPs are 2·heads·head_dim·N² for the dot plus heads·N² for ReLU.",
            "Traffic reads Q and K once. The N² score matrix is not written.",
            "The follow-up attends the declared top-k keys with the same 4 heads.",
            "Share is indexer floor / (indexer floor + follow-up floor) from the bundled F and BW.",
            "m5-max is the Apple Silicon calibration in this repo, not a blend of every Apple chip.",
            "No row was measured on hardware.",
        ],
        "rows": rows,
    }
