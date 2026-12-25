"""Looped MoE routing telemetry for ``coreglass xray routes.json``.

A layer is one shared expert bank. Loops are in execution order; row t in
*every* loop is the same token occurrence, not a vocabulary ID. Export only
routed experts, excluding always-on shared experts. For example::

    {"schema": "coreglass/looped-moe/v1", "model": "Inkling-2-Mini",
     "prov": "demo", "k": 2, "num_experts": 4,
     "layers": [{"layer": 3, "loops": [
       {"experts": [[0, 1], [2, 3]],
        "router_probs": [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]]},
       {"experts": [[1, 2], [3, 2]]}
     ]}]}

At loop R, U_R is the cardinality of the union of a token's first R
selections. Jaccard compares just R-1 and R. Take the token mean *after*
computing each metric. Neither is a measurement of traffic or latency.

Two counters describe batch-level expert pressure per loop: active_neurons
counts distinct routed experts with at least one dispatch, and
k_token_union_sparsity is 1 minus the mean union coverage of consecutive
non-overlapping k-token groups — the share of the expert bank a k-token
batch leaves cold (the last group may be smaller when k does not divide
the token count).

Optional router_probs are full, normalized pre-top-k distributions in
expert ID order. H_route is the mean token Shannon entropy in bits, not
the entropy of the mean distribution. Selection entropy measures the
spread of actual dispatches across experts, even on ID-only captures.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from typing import Any

SCHEMA = "coreglass/looped-moe/v1"


def _rows(value: Any, name: str) -> list:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    return value


def _objects(value: Any, name: str) -> list[dict]:
    rows = _rows(value, name)
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{name} must contain objects")
    return rows


def _entropy(weights: Iterable[float], total: float) -> float:
    return math.fsum(p * -math.log2(p) for w in weights if (p := w / total) > 0)


def _router_entropy(probs: Any, tokens: int, num_experts: int) -> float:
    if not isinstance(probs, list) or len(probs) != tokens:
        raise ValueError("router_probs must contain one distribution per token")
    bits = 0.0
    for row in probs:
        if not isinstance(row, list) or len(row) != num_experts:
            raise ValueError("router_probs must cover all num_experts, not just top-k")
        if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in row):
            raise ValueError("router_probs must be finite probabilities in [0, 1]")
        total = math.fsum(row)
        if not math.isclose(total, 1.0, abs_tol=1e-5):
            raise ValueError("router_probs must sum to 1 per token")
        bits += _entropy(row, total)
    return bits / tokens


def _selection(ids: Any, k: int, num_experts: int) -> set[int]:
    if not isinstance(ids, list) or len(ids) != k:
        raise ValueError(f"expected exactly k={k} routed experts per token")
    if any(type(i) is not int or not 0 <= i < num_experts for i in ids):
        raise ValueError(f"expert IDs must be integers in [0, {num_experts})")
    selected = set(ids)
    if len(selected) != k:
        raise ValueError("duplicate expert ID within one top-k selection")
    return selected


def _k_token_union_sparsity(selections: list[set[int]], k: int, num_experts: int) -> float:
    """1 − mean |∪ selections| / num_experts over consecutive non-overlapping
    k-token groups; the share of the bank a k-token batch leaves cold."""
    coverage = []
    for i in range(0, len(selections), k):
        union: set[int] = set()
        for sel in selections[i : i + k]:
            union |= sel
        coverage.append(len(union) / num_experts)
    return 1.0 - math.fsum(coverage) / len(coverage)


def _layer_profile(layer: int, loops: list, k: int, num_experts: int) -> list[dict]:
    seen: list[set[int]] = []
    previous: list[set[int]] = []
    rows = []
    for r, loop in enumerate(loops, 1):
        experts = _rows(loop.get("experts"), "experts")
        tokens = len(experts)
        if r == 1:
            seen = [set() for _ in experts]
        elif tokens != len(seen):
            raise ValueError(f"layer {layer} loop {r}: token count changed between loops")

        current = []
        counts: Counter[int] = Counter()
        unique = 0
        overlap = 0.0
        for t, ids in enumerate(experts):
            selected = _selection(ids, k, num_experts)
            current.append(selected)
            counts.update(selected)
            seen[t].update(selected)
            unique += len(seen[t])
            if previous:
                common = len(previous[t] & selected)
                overlap += common / (2 * k - common)
        previous = current
        rows.append({
            "layer": layer, "loop": r, "tokens": tokens,
            "unique_experts": unique / tokens,
            "amplification": unique / (tokens * k),
            "active_neurons": len(set().union(*current)),
            "k_token_union_sparsity": _k_token_union_sparsity(current, k, num_experts),
            "jaccard": overlap / tokens if r > 1 else None,
            "h_route_bits": (_router_entropy(loop["router_probs"], tokens, num_experts)
                             if "router_probs" in loop else None),
            "selection_entropy_bits": _entropy(counts.values(), tokens * k),
        })
    return rows


def profile(receipt: dict) -> list[dict]:
    """Return one row per shared layer and loop, with one-based loop numbers."""
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    if "model" in receipt:
        model = receipt["model"]
        if not isinstance(model, str) or not model.strip() or not model.isprintable():
            raise ValueError("model must be a non-empty printable string")
    if "prov" in receipt and receipt["prov"] not in ("measured", "replay", "modeled", "demo"):
        raise ValueError("invalid routing provenance")
    k, n = receipt.get("k"), receipt.get("num_experts")
    if type(k) is not int or type(n) is not int or not 1 <= k <= n:
        raise ValueError("expected integers 1 <= k <= num_experts")
    rows = []
    layers = set()
    for entry in _objects(receipt.get("layers"), "layers"):
        layer = entry.get("layer")
        if type(layer) is not int or layer < 0 or layer in layers:
            raise ValueError("layer IDs must be distinct non-negative integers")
        layers.add(layer)
        rows.extend(_layer_profile(layer, _objects(entry.get("loops"), "loops"), k, n))
    return rows
