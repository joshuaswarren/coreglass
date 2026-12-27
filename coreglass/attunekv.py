"""AttuneKV receiver-aware KV handoff: scores, selection, metrics and a simulator.

Workbook #327. Reference implementation of arXiv:2612.37607, "AttuneKV:
Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference", written
from the paper's equations. Standard library only: it runs on receipts and
toy caches, not on a model.

When a receiver imports a sender's KV cache, it decides which message positions
to recompute and which to keep. AttuneKV forwards one receiver-owned suffix
token ``t0`` and reads both decisions off its attention:

- Eq. 1/4: ``a_i = softmax_j(q.k_j / sqrt(d_h))_i`` over every position the
  token sees, and ``o = sum_i a_i v_i``.
- Eq. 3/5: removal sensitivity ``r_i = a_i / (1 - a_i) * ||v_i - o||_2``, the
  exact size of the change in ``o`` when row ``i`` alone is removed. The
  denominator is clamped to ``1e-6`` (Appendix C.3).
- Eq. 6: ``s_rec`` and ``s_ret`` are the means of ``a_i`` and ``r_i`` over all
  layers and query heads.
- Eq. 7: ``R = Top_ceil(b|M|)(s_rec)`` is recomputed and
  ``U = Top_ceil(rho|M|)(s_ret) | R`` is kept, both within the message
  positions ``M``. Defaults ``b = 0.10``, ``rho = 0.50``.
- Eq. 8: mean base-2 Jensen-Shannon divergence over decoding steps.
- Eq. 9: ``k(p') = Rot(p') Rot(p)^-1 k(p)`` moves a rotary key to its receiver
  position. Values are not rotated.

Input event (``coreglass/attunekv-event/v1``). Rows are the positions ``t0``
sees, in causal order, and should include ``t0`` itself::

    {
      "schema": "coreglass/attunekv-event/v1",
      "message_positions": [2, 3, 4, 5],
      "recompute_fraction": 0.10,
      "retention_fraction": 0.50,
      "layers": [
        {"kv_heads": [{"keys": [[...], ...], "values": [[...], ...]}],
         "query_heads": [{"kv_head": 0, "query": [...]},
                         {"kv_head": 0, "attention": [...]}]}
      ],
      "later_attention": [...],
      "tokens": {"receiver_owned": 40, "suffix": 5},
      "model": {"layers": 32, "kv_heads": 8, "head_dim": 128, "bytes_per_element": 2}
    }

A query head gives either its ``query`` (attention is then computed from the
keys) or its measured ``attention`` over all rows. ``kv_head`` is the
grouped-query mapping ``g(h)``. ``later_attention``, ``tokens`` and ``model``
are optional; what they feed is ``None`` in the report when they are absent or
null. A measured row may miss a sum of 1 by up to 0.01, which 16-bit attention
needs; neuralsplice's ``xkv.attune`` has the same limit.

Output schema ``coreglass/attunekv/v1``. Every number is computed from the
event (``prov: modeled``) or from a seeded toy cache (``prov: demo``). The
module predicts no latency and no task quality.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA = "coreglass/attunekv/v1"
EVENT_SCHEMA = "coreglass/attunekv-event/v1"

DEFAULT_RECOMPUTE_FRACTION = 0.10
DEFAULT_RETENTION_FRACTION = 0.50
DENOMINATOR_CLAMP = 1e-6            # max(1 - a_i, 1e-6), Appendix C.3
BF16_BYTES = 2
ATTENTION_SUM_TOLERANCE = 1e-6
MEASURED_SUM_TOLERANCE = 1e-2       # a measured row in BF16 or FP16 sums to 1 within a few 1e-3
RETENTION_SCORES = ("removal", "attention", "vatp")

RULE_PROBE_BELOW_RANDOM = "probe-below-random"


class AttuneError(ValueError):
    """Malformed AttuneKV event or invalid arguments."""


# ---------------------------------------------------------------- validation

def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AttuneError(f"{name} must be a number, got {value!r}")
    try:
        x = float(value)
    except OverflowError:  # a JSON integer has no size limit
        x = math.inf
    if not math.isfinite(x):
        raise AttuneError(f"{name} must be finite, got {str(value)[:40]}")
    return x


def _count(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AttuneError(f"{name} must be a whole number, got {value!r}")
    if value < minimum:
        raise AttuneError(f"{name} must be >= {minimum}, got {value}")
    return value


def _fraction(value: Any, name: str) -> float:
    x = _number(value, name)
    if not 0.0 <= x <= 1.0:
        raise AttuneError(f"{name} must be between 0 and 1, got {x}")
    return x


def _vector(value: Any, name: str, *, dim: int | None = None) -> list[float]:
    if not isinstance(value, (list, tuple)) or not value:
        raise AttuneError(f"{name} must be a non-empty list of numbers")
    out = [_number(x, f"{name}[{i}]") for i, x in enumerate(value)]
    if dim is not None and len(out) != dim:
        raise AttuneError(f"{name} has {len(out)} elements, expected {dim}")
    return out


def _rows(value: Any, name: str, *, count: int | None = None, dim: int | None = None) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise AttuneError(f"{name} must be a non-empty list of vectors")
    if count is not None and len(value) != count:
        raise AttuneError(f"{name} has {len(value)} rows, expected {count}")
    dim = dim if dim is not None else (len(value[0]) if isinstance(value[0], (list, tuple)) else None)
    return [_vector(row, f"{name}[{i}]", dim=dim) for i, row in enumerate(value)]


def _probabilities(value: Any, name: str, *, count: int | None = None,
                   tolerance: float = ATTENTION_SUM_TOLERANCE) -> list[float]:
    probs = _vector(value, name, dim=count)
    if any(p < 0.0 for p in probs):
        raise AttuneError(f"{name} has a negative probability")
    total = math.fsum(probs)
    if abs(total - 1.0) > tolerance:
        raise AttuneError(f"{name} sums to {total:.9g}, expected 1: give attention over every "
                          "position the token sees, not renormalized over the messages")
    return probs


# ------------------------------------------------------------ attention read

def softmax_attention(query: Sequence[float], keys: Sequence[Sequence[float]]) -> list[float]:
    """Eq. 1/4: attention of one query over every key row, scaled by ``sqrt(d_h)``."""
    query = _vector(query, "query")
    keys = _rows(keys, "keys", dim=len(query))
    scale = math.sqrt(len(query))
    logits = [math.fsum(q * k for q, k in zip(query, key)) / scale for key in keys]
    top = max(logits)
    weights = [math.exp(x - top) for x in logits]
    total = math.fsum(weights)
    return [w / total for w in weights]


def head_output(attention: Sequence[float], values: Sequence[Sequence[float]]) -> list[float]:
    """Eq. 1/4: ``o = sum_i a_i v_i``."""
    if len(attention) != len(values):
        raise AttuneError(f"attention has {len(attention)} rows, values have {len(values)}")
    return [math.fsum(a * v[c] for a, v in zip(attention, values)) for c in range(len(values[0]))]


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b)))


def _removal_sensitivity(attention: Sequence[float], values: Sequence[Sequence[float]],
                         output: Sequence[float]) -> list[float]:
    """Eq. 3/5 with the head output already in hand."""
    return [a / max(1.0 - a, DENOMINATOR_CLAMP) * _distance(v, output)
            for a, v in zip(attention, values)]


def removal_sensitivity(attention: Sequence[float], values: Sequence[Sequence[float]]) -> list[float]:
    """Eq. 3/5: ``r_i = a_i / max(1 - a_i, 1e-6) * ||v_i - o||_2`` for every row."""
    return _removal_sensitivity(attention, values, head_output(attention, values))


def _joint_removal_error(attention: Sequence[float], values: Sequence[Sequence[float]],
                         drop: Sequence[int], output: Sequence[float]) -> float:
    """Section 2.2 with the head output and the drop set already in hand."""
    mass = math.fsum(attention[i] for i in drop)
    shift = [math.fsum(attention[i] * (output[c] - values[i][c]) for i in drop)
             for c in range(len(output))]
    return math.sqrt(math.fsum(x * x for x in shift)) / max(1.0 - mass, DENOMINATOR_CLAMP)


def joint_removal_error(attention: Sequence[float], values: Sequence[Sequence[float]],
                        drop: Iterable[int]) -> float:
    """Size of the change in ``o`` when every row in ``drop`` is removed at once.

    Section 2.2: the change is ``sum_{i in E} a_i (o - v_i) / (1 - sum_{i in E} a_i)``
    for a fixed query and fixed surviving rows. For one row it equals ``r_i``.
    """
    drop = sorted(set(drop))
    if not drop:
        return 0.0
    for i in drop:
        if not 0 <= i < len(attention):
            raise AttuneError(f"drop position {i} is outside the {len(attention)} rows")
    return _joint_removal_error(attention, values, drop, head_output(attention, values))


# ----------------------------------------------------------------- selection

def quota(fraction: float, count: int) -> int:
    """``ceil(fraction * count)`` of Eq. 7.

    The product is rounded to nine decimals first, so that ``0.07 * 100`` selects
    7 positions and not the 8 that its binary value 7.000000000000001 gives.
    """
    fraction = _fraction(fraction, "fraction")
    count = _count(count, "count")
    return math.ceil(round(fraction * count, 9))


def top_positions(scores: dict[int, float], count: int) -> list[int]:
    """The ``count`` highest-scoring positions; a tie goes to the earlier position."""
    count = _count(count, "count")
    ranked = sorted(scores, key=lambda i: (-scores[i], i))
    return sorted(ranked[:count])


def select(rec_scores: dict[int, float], ret_scores: dict[int, float], *,
           recompute_fraction: float = DEFAULT_RECOMPUTE_FRACTION,
           retention_fraction: float = DEFAULT_RETENTION_FRACTION) -> dict[str, list[int]]:
    """Eq. 7: the recomputed set ``R``, the kept set ``U`` (which holds ``R``) and the rest."""
    if set(rec_scores) != set(ret_scores):
        raise AttuneError("recomputation and retention scores cover different positions")
    n = len(rec_scores)
    recompute = top_positions(rec_scores, quota(recompute_fraction, n))
    retain = sorted(set(top_positions(ret_scores, quota(retention_fraction, n))) | set(recompute))
    kept = set(retain)
    return {"recompute": recompute, "retain": retain,
            "evict": sorted(i for i in rec_scores if i not in kept)}


# ------------------------------------------------------------------- metrics

def coverage(later_attention: Sequence[float], selected: Iterable[int],
             message_positions: Iterable[int]) -> float | None:
    """Appendix A.1: share of later attention on the messages that falls on ``selected``.

    Attention to positions outside the messages is not in the denominator.
    ``None`` when the messages receive no later attention at all.
    """
    messages = set(message_positions)
    total = math.fsum(later_attention[i] for i in messages)
    if total <= 0.0:
        return None
    return math.fsum(later_attention[i] for i in set(selected) & messages) / total


def overlap(selected: Iterable[int], reference: Iterable[int]) -> float | None:
    """Share of ``reference`` that ``selected`` also holds; ``None`` for an empty reference."""
    reference = set(reference)
    if not reference:
        return None
    return len(set(selected) & reference) / len(reference)


def jsd2(p: Sequence[float], q: Sequence[float]) -> float:
    """Base-2 Jensen-Shannon divergence of two distributions (0 identical, 1 disjoint)."""
    p = _probabilities(p, "p")
    q = _probabilities(q, "q", count=len(p))
    total = 0.0
    for a, b in zip(p, q):
        mid = (a + b) / 2.0
        if a > 0.0:
            total += 0.5 * a * math.log2(a / mid)
        if b > 0.0:
            total += 0.5 * b * math.log2(b / mid)
    return max(0.0, total)


def mean_jsd(reference: Sequence[Sequence[float]], candidate: Sequence[Sequence[float]]) -> float:
    """Eq. 8: ``J_H``, the mean of :func:`jsd2` over ``H`` decoding steps."""
    if not reference or len(reference) != len(candidate):
        raise AttuneError(f"{len(reference)} reference steps against {len(candidate)} candidate steps")
    return math.fsum(jsd2(p, q) for p, q in zip(reference, candidate)) / len(reference)


def rope_remap(key: Sequence[float], source: int, target: int, *,
               base: float = 10000.0, layout: str = "half") -> list[float]:
    """Eq. 9: move a rotary key from position ``source`` to position ``target``.

    ``Rot(p') Rot(p)^-1`` is a rotation by ``(p' - p) * theta_j`` in each pair,
    with ``theta_j = base ** (-2j / d)``. ``layout`` names the pairing:
    ``half`` pairs element ``j`` with ``j + d/2`` (Llama and Qwen in
    Transformers), ``interleaved`` pairs ``2j`` with ``2j + 1``.
    """
    key = _vector(key, "key")
    d = len(key)
    if d % 2:
        raise AttuneError(f"a rotary key needs an even dimension, got {d}")
    if layout not in ("half", "interleaved"):
        raise AttuneError(f"layout must be 'half' or 'interleaved', got {layout!r}")
    half = d // 2
    out = list(key)
    for j in range(half):
        lo, hi = (j, j + half) if layout == "half" else (2 * j, 2 * j + 1)
        angle = (target - source) * base ** (-2.0 * j / d)
        cos, sin = math.cos(angle), math.sin(angle)
        out[lo] = key[lo] * cos - key[hi] * sin
        out[hi] = key[hi] * cos + key[lo] * sin
    return out


def payload_bytes(positions: int, *, layers: int, kv_heads: int, head_dim: int,
                  bytes_per_element: int = BF16_BYTES) -> int:
    """Bytes of keys plus values for ``positions`` message rows (BF16 by default)."""
    return (_count(positions, "positions") * _count(layers, "layers", minimum=1)
            * _count(kv_heads, "kv_heads", minimum=1) * _count(head_dim, "head_dim", minimum=1)
            * 2 * _count(bytes_per_element, "bytes_per_element", minimum=1))


def token_forwards(*, receiver_owned: int, message: int, recomputed: int, suffix: int) -> dict[str, int]:
    """Tokens the receiver forwards before its first output token, per method.

    Dense prefill forwards everything. Direct reuse skips the messages. AttuneKV
    adds the one probe token and the recomputed positions, then rebuilds the
    whole suffix (Section 3.3). These are token counts and not a latency model.
    """
    receiver_owned = _count(receiver_owned, "receiver_owned")
    message = _count(message, "message")
    recomputed = _count(recomputed, "recomputed")
    suffix = _count(suffix, "suffix", minimum=1)
    if recomputed > message:
        raise AttuneError(f"{recomputed} recomputed positions out of {message} message positions")
    return {"dense": receiver_owned + message + suffix,
            "direct_reuse": receiver_owned + suffix,
            "attunekv": receiver_owned + 1 + recomputed + suffix}


# ----------------------------------------------------------------- simulator

def _heads(event: dict[str, Any]) -> tuple[list[tuple[list[float], list[list[float]]]], int, int, int]:
    """Every (layer, query head) as ``(attention, values)``; plus rows, query heads, elements per row."""
    layers = event.get("layers")
    if not isinstance(layers, list) or not layers:
        raise AttuneError("event needs a non-empty 'layers' list")
    heads: list[tuple[list[float], list[list[float]]]] = []
    rows: int | None = None
    query_heads: int | None = None
    elements = 0
    for li, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise AttuneError(f"layers[{li}] must be an object")
        raw_kv, raw_q = layer.get("kv_heads"), layer.get("query_heads")
        if not isinstance(raw_kv, list) or not raw_kv or not isinstance(raw_q, list) or not raw_q:
            raise AttuneError(f"layers[{li}] needs non-empty 'kv_heads' and 'query_heads' lists")
        if query_heads is None:
            query_heads = len(raw_q)
        elif len(raw_q) != query_heads:
            raise AttuneError(f"layers[{li}] has {len(raw_q)} query heads, layer 0 has {query_heads}")
        kv: list[tuple[list[list[float]] | None, list[list[float]]]] = []
        for ki, head in enumerate(raw_kv):
            name = f"layers[{li}].kv_heads[{ki}]"
            if not isinstance(head, dict):
                raise AttuneError(f"{name} must be an object")
            values = _rows(head.get("values"), f"{name}.values", count=rows)
            rows = len(values)
            keys = _rows(head["keys"], f"{name}.keys", count=rows) if "keys" in head else None
            elements += len((keys or values)[0]) + len(values[0])  # without keys, as wide as the values
            kv.append((keys, values))
        for hi, head in enumerate(raw_q):
            name = f"layers[{li}].query_heads[{hi}]"
            if not isinstance(head, dict):
                raise AttuneError(f"{name} must be an object")
            g = _count(head.get("kv_head", 0), f"{name}.kv_head")
            if g >= len(kv):
                raise AttuneError(f"{name}.kv_head is {g}, the layer has {len(kv)} KV heads")
            keys, values = kv[g]
            if "attention" in head:
                attention = _probabilities(head["attention"], f"{name}.attention", count=rows,
                                           tolerance=MEASURED_SUM_TOLERANCE)
            elif "query" in head:
                if keys is None:
                    raise AttuneError(f"{name} gives a query, but KV head {g} has no keys")
                attention = softmax_attention(_vector(head["query"], f"{name}.query", dim=len(keys[0])), keys)
            else:
                raise AttuneError(f"{name} needs 'query' or 'attention'")
            heads.append((attention, values))
    assert rows is not None and query_heads is not None
    return heads, rows, query_heads, elements


def _message_positions(event: dict[str, Any], rows: int) -> list[int]:
    raw = event.get("message_positions")
    if not isinstance(raw, list) or not raw:
        raise AttuneError("event needs a non-empty 'message_positions' list")
    positions = [_count(p, f"message_positions[{i}]") for i, p in enumerate(raw)]
    if len(set(positions)) != len(positions):
        raise AttuneError("message_positions repeats a position")
    if max(positions) >= rows:
        raise AttuneError(f"message position {max(positions)} is outside the {rows} rows")
    return sorted(positions)


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _retention_scores(kind: str, heads: Sequence[tuple[list[float], list[list[float]]]],
                      messages: Sequence[int],
                      outputs: Sequence[Sequence[float]] | None = None) -> dict[int, float]:
    """Mean over all layers and query heads of one per-head retention score.

    ``outputs`` are the per-head outputs of Eq. 1/4, one per head, when the
    caller already has them; the removal score then costs no extra pass.
    """
    per_head: list[list[float]] = []
    for index, (attention, values) in enumerate(heads):
        if kind == "removal":
            if outputs is None:
                per_head.append(removal_sensitivity(attention, values))
            else:
                per_head.append(_removal_sensitivity(attention, values, outputs[index]))
        elif kind == "attention":
            per_head.append(list(attention))
        else:  # VATP (Guo et al., 2024, arXiv:2406.12335): attention times the L1 norm of the value
            per_head.append([a * math.fsum(abs(x) for x in v) for a, v in zip(attention, values)])
    return {i: _mean([scores[i] for scores in per_head]) for i in messages}


def _removal_summary(heads: Sequence[tuple[list[float], list[list[float]]]],
                     evict: Sequence[int],
                     outputs: Sequence[Sequence[float]] | None = None) -> dict[str, Any]:
    """What evicting ``evict`` costs, with the per-head outputs reused when given."""
    drop = sorted(set(evict))
    errors = []
    for index, (attention, values) in enumerate(heads):
        if not drop:
            errors.append(0.0)
            continue
        for i in drop:
            if not 0 <= i < len(attention):
                raise AttuneError(f"drop position {i} is outside the {len(attention)} rows")
        output = head_output(attention, values) if outputs is None else outputs[index]
        errors.append(_joint_removal_error(attention, values, drop, output))
    masses = [math.fsum(attention[i] for i in evict) for attention, _ in heads]
    return {"evicted_attention_mean": _mean(masses), "evicted_attention_max": max(masses),
            "output_error_mean": _mean(errors), "output_error_max": max(errors)}


def simulate(event: dict[str, Any], *, recompute_fraction: float | None = None,
             retention_fraction: float | None = None, retention_score: str | None = None) -> dict[str, Any]:
    """Run one AttuneKV handoff decision on an event and measure it.

    The keyword arguments override the event's own budgets and retention score.
    The removal numbers describe the probe token's attention read on the
    transferred cache, before any recomputation.
    """
    return _simulate_prepared(_prepare(event), recompute_fraction=recompute_fraction,
                              retention_fraction=retention_fraction, retention_score=retention_score)


@dataclass(frozen=True)
class _Prepared:
    """Everything a decision reads off the event, before any budget is applied.

    None of it depends on ``recompute_fraction`` or ``retention_fraction``, so a
    sweep reads the event once instead of once per pair of budgets.
    """

    event: dict[str, Any]
    heads: list[tuple[list[float], list[list[float]]]]
    outputs: list[list[float]]
    rows: int
    query_heads: int
    elements: int
    messages: list[int]
    rec: dict[int, float]
    by_kind: dict[str, dict[int, float]]


def _prepare(event: dict[str, Any]) -> _Prepared:
    """Read the event once: its heads, their outputs and the three score tables."""
    if not isinstance(event, dict):
        raise AttuneError("event must be a JSON object")
    schema = event.get("schema")
    if schema != EVENT_SCHEMA:
        raise AttuneError(f"unsupported event schema {schema!r}, expected {EVENT_SCHEMA!r}")
    heads, rows, query_heads, elements = _heads(event)
    messages = _message_positions(event, rows)
    outputs = [head_output(attention, values) for attention, values in heads]
    rec = {i: _mean([attention[i] for attention, _ in heads]) for i in messages}
    by_kind = {name: _retention_scores(name, heads, messages, outputs=outputs)
               for name in RETENTION_SCORES}
    return _Prepared(event=event, heads=heads, outputs=outputs, rows=rows, query_heads=query_heads,
                     elements=elements, messages=messages, rec=rec, by_kind=by_kind)


def _simulate_prepared(prepared: _Prepared, *, recompute_fraction: float | None = None,
                       retention_fraction: float | None = None,
                       retention_score: str | None = None) -> dict[str, Any]:
    """One decision on an event that has already been read."""
    event, heads, outputs = prepared.event, prepared.heads, prepared.outputs
    messages, rec, by_kind = prepared.messages, prepared.rec, prepared.by_kind
    rows, query_heads, elements = prepared.rows, prepared.query_heads, prepared.elements

    b = _fraction(recompute_fraction if recompute_fraction is not None
                  else event.get("recompute_fraction", DEFAULT_RECOMPUTE_FRACTION), "recompute_fraction")
    rho = _fraction(retention_fraction if retention_fraction is not None
                    else event.get("retention_fraction", DEFAULT_RETENTION_FRACTION), "retention_fraction")
    kind = retention_score if retention_score is not None else event.get("retention_score", "removal")
    if not isinstance(kind, str) or kind not in by_kind:
        raise AttuneError(f"retention_score must be one of {', '.join(RETENTION_SCORES)}, got {kind!r}")
    chosen = select(rec, by_kind[kind], recompute_fraction=b, retention_fraction=rho)
    n = len(messages)
    findings: list[dict[str, Any]] = []

    alternatives = []
    chosen_summary: dict[str, Any] | None = None
    for name in RETENTION_SCORES:
        other = select(rec, by_kind[name], recompute_fraction=b, retention_fraction=rho)
        summary = _removal_summary(heads, other["evict"], outputs=outputs)
        if name == kind:      # the same selection as ``chosen``: one summary serves both
            chosen_summary = summary
        alternatives.append({"score": name, "retained": len(other["retain"]),
                             "overlap": overlap(other["retain"], chosen["retain"]),
                             **summary})

    cover = None
    if event.get("later_attention") is not None:
        later = _vector(event["later_attention"], "later_attention", dim=rows)
        if any(x < 0.0 for x in later):
            raise AttuneError("later_attention has a negative value")
        k = len(chosen["recompute"])
        oracle = top_positions({i: later[i] for i in messages}, k)
        cover = {"positions": k, "probe": coverage(later, chosen["recompute"], messages),
                 "oracle": coverage(later, oracle, messages), "random_expected": k / n}
        if cover["probe"] is not None and cover["probe"] < cover["random_expected"]:
            findings.append({
                "rule": RULE_PROBE_BELOW_RANDOM,
                "detail": f"the {k} recomputed positions cover {cover['probe']:.1%} of later attention "
                          f"on the messages, below the {cover['random_expected']:.1%} of a random choice"})

    model = event.get("model")
    if model is None:       # the event's own cache: K and V elements of every row, as BF16
        payload = {"bytes_per_position": elements * BF16_BYTES}
    else:
        if not isinstance(model, dict):
            raise AttuneError("'model' must be an object")
        payload = {"bytes_per_position": payload_bytes(
            1, layers=model.get("layers"), kv_heads=model.get("kv_heads"),
            head_dim=model.get("head_dim"), bytes_per_element=model.get("bytes_per_element", BF16_BYTES))}
    payload["transferred_bytes"] = payload["bytes_per_position"] * n
    payload["retained_bytes"] = payload["bytes_per_position"] * len(chosen["retain"])
    payload["saved_bytes"] = payload["transferred_bytes"] - payload["retained_bytes"]

    forwards = None
    if event.get("tokens") is not None:
        tokens = event["tokens"]
        if not isinstance(tokens, dict):
            raise AttuneError("'tokens' must be an object")
        forwards = token_forwards(receiver_owned=tokens.get("receiver_owned"), message=n,
                                  recomputed=len(chosen["recompute"]), suffix=tokens.get("suffix"))

    return {
        "schema": SCHEMA,
        "prov": "demo" if event.get("prov") == "demo" else "modeled",
        "positions": rows, "message_positions": n,
        "layers": len(event["layers"]), "query_heads": query_heads,
        "recompute_fraction": b, "retention_fraction": rho, "retention_score": kind,
        **chosen,
        "recomputed_fraction": len(chosen["recompute"]) / n,
        "retained_fraction": len(chosen["retain"]) / n,
        "scores": [{"position": i, "rec": rec[i], "ret": by_kind[kind][i]} for i in messages],
        "removal": (dict(chosen_summary) if chosen_summary is not None
                    else _removal_summary(heads, chosen["evict"], outputs=outputs)),
        "alternatives": alternatives,
        "coverage": cover,
        "payload": payload,
        "token_forwards": forwards,
        "findings": findings,
        "ok": not findings,
    }


def sweep(event: dict[str, Any], *, recompute_fractions: Sequence[float] = (0.0, 0.05, 0.10, 0.20),
          retention_fractions: Sequence[float] = (0.25, 0.50, 0.75, 1.0),
          retention_score: str | None = None) -> list[dict[str, Any]]:
    """One row per pair of budgets: what each setting recomputes, keeps and costs."""
    table = []
    prepared: _Prepared | None = None
    for b in recompute_fractions:
        for rho in retention_fractions:
            if prepared is None:      # nothing below depends on the budgets
                prepared = _prepare(event)
            report = _simulate_prepared(prepared, recompute_fraction=b, retention_fraction=rho,
                                        retention_score=retention_score)
            table.append({
                "recompute_fraction": report["recompute_fraction"],
                "retention_fraction": report["retention_fraction"],
                "recomputed": len(report["recompute"]), "retained": len(report["retain"]),
                "retained_fraction": report["retained_fraction"],
                "retained_bytes": report["payload"]["retained_bytes"],
                "output_error_mean": report["removal"]["output_error_mean"],
                "coverage": report["coverage"]["probe"] if report["coverage"] else None,
                "token_forwards": report["token_forwards"]["attunekv"] if report["token_forwards"] else None})
    return table


def synthetic_event(seed: int = 0, *, receiver_tokens: int = 8, message_tokens: int = 32,
                    layers: int = 2, query_heads: int = 4, kv_heads: int = 2, head_dim: int = 8,
                    suffix_tokens: int = 5) -> dict[str, Any]:
    """A seeded toy handoff event with Gaussian keys, values and queries (``prov: demo``).

    The receiver-owned rows come first, then the messages, then ``t0``. Later
    attention is the mean attention of each probe query plus unit noise over
    the same keys. It stands in for decoding steps and measures nothing.
    """
    for name, value in (("receiver_tokens", receiver_tokens), ("message_tokens", message_tokens),
                        ("layers", layers), ("query_heads", query_heads), ("kv_heads", kv_heads),
                        ("head_dim", head_dim), ("suffix_tokens", suffix_tokens)):
        _count(value, name, minimum=0 if name == "receiver_tokens" else 1)
    if query_heads % kv_heads:
        raise AttuneError(f"{query_heads} query heads do not divide into {kv_heads} KV heads")
    rng = random.Random(seed)
    rows = receiver_tokens + message_tokens + 1

    def gauss(count: int) -> list[float]:
        return [rng.gauss(0.0, 1.0) for _ in range(count)]

    later = [0.0] * rows
    out_layers = []
    for _ in range(layers):
        kv = [{"keys": [gauss(head_dim) for _ in range(rows)],
               "values": [gauss(head_dim) for _ in range(rows)]} for _ in range(kv_heads)]
        heads = []
        for h in range(query_heads):
            g = h // (query_heads // kv_heads)
            query = [2.0 * x for x in gauss(head_dim)]
            heads.append({"kv_head": g, "query": query})
            noisy = [q + rng.gauss(0.0, 1.0) for q in query]
            for i, a in enumerate(softmax_attention(noisy, kv[g]["keys"])):
                later[i] += a / (layers * query_heads)
        out_layers.append({"kv_heads": kv, "query_heads": heads})
    return {"schema": EVENT_SCHEMA, "prov": "demo",
            "message_positions": list(range(receiver_tokens, receiver_tokens + message_tokens)),
            "recompute_fraction": DEFAULT_RECOMPUTE_FRACTION,
            "retention_fraction": DEFAULT_RETENTION_FRACTION,
            "layers": out_layers, "later_attention": later,
            "tokens": {"receiver_owned": receiver_tokens, "suffix": suffix_tokens}}


# ---------------------------------------------------------- measured handoffs

HANDOFF_KEYS = frozenset({"case", "layout", "arm", "kl", "top1", "gold", "same"})
HANDOFF_BASELINE, HANDOFF_EVERYTHING = "full_prefill", "recompute_all"
HANDOFF_CONTROLS = {"default": "random_recompute", "keep50": "keep50_random"}  # arm: the same arm with a random choice
SPLICE_TOLERANCE = 1e-6


def handoff_arms(records: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """(one row per layout and arm, findings) of the JSON lines that neuralsplice's ``tools/attune_hf.py`` writes.

    Each line compares one handoff with the same receiver after a full prefill. The tool appends to its file, so a
    case that ran twice counts once, with its last line. Arms are compared on the cases they share.
    """
    runs: dict[tuple[str, str], dict[Any, dict[str, Any]]] = {}
    for i, record in enumerate(records):
        for key in ("kl", "top1"):
            _number(record.get(key), f"line {i + 1} {key}")
        for key in ("gold", "same"):
            if not isinstance(record.get(key), bool):
                raise AttuneError(f"line {i + 1} {key} must be true or false, got {record.get(key)!r}")
        runs.setdefault((str(record["layout"]), str(record["arm"])), {})[record["case"]] = record
    arms, findings = [], []
    for (layout, arm), cases in runs.items():
        got = list(cases.values())
        arms.append({"layout": layout, "arm": arm, "cases": len(got), "kl": _mean([r["kl"] for r in got]),
                     "top1": _mean([r["top1"] for r in got]), "changed": sum(not r["same"] for r in got),
                     "right": sum(r["gold"] for r in got)})
        if arm == HANDOFF_EVERYTHING and max(abs(r["kl"]) for r in got) > SPLICE_TOLERANCE:
            findings.append(f"{layout}: recomputing the whole message does not give the full prefill "
                            f"(KL up to {max(abs(r['kl']) for r in got):.3g}), so the splice is wrong and no arm counts")
        baseline = runs.get((layout, HANDOFF_BASELINE), {})
        if missing := len(baseline.keys() - cases.keys()):
            findings.append(f"{layout}, {arm}: {missing} of {len(baseline)} cases are missing")
        control = runs.get((layout, HANDOFF_CONTROLS.get(arm, "")), {})
        if shared := cases.keys() & control.keys():
            chosen, random_kl = (_mean([side[c]["kl"] for c in shared]) for side in (cases, control))
            if chosen >= random_kl:
                findings.append(f"{layout}, {arm}: mean KL {chosen:.4g} is not below the {random_kl:.4g} of a random "
                                f"choice ({HANDOFF_CONTROLS[arm]}, {len(shared)} cases)")
    return arms, findings


def inspect(path: str | Path | None = None, *, demo: int | None = None, with_sweep: bool = False,
            **overrides: Any) -> dict[str, Any]:
    """Run :func:`simulate` on an event JSON file, or on the toy event of seed ``demo``.

    ``with_sweep`` adds the :func:`sweep` table under ``sweep``. Other keyword
    arguments go to :func:`simulate`.
    """
    if (path is None) == (demo is None):
        raise AttuneError("give an event file or a demo seed, and not both")
    if path is None:
        event = synthetic_event(demo)
    else:
        try:
            event = json.loads(Path(path).read_text())
        except json.JSONDecodeError as exc:
            raise AttuneError(f"{path}: invalid JSON ({exc}). A handoff event is one JSON object; coreglass xray "
                              "reads the JSON lines of a measured handoff") from exc
    report = simulate(event, **overrides)
    if path is not None:
        report["file"] = str(path)
    if with_sweep:
        report["sweep"] = sweep(event, retention_score=overrides.get("retention_score"))
    return report


def describe(report: dict[str, Any]) -> str:
    """The decision and its cost in a few lines for the terminal."""
    n = report["message_positions"]
    removal, payload = report["removal"], report["payload"]
    lines = [
        f"attunekv ({report['prov']}): {n} message positions of {report['positions']}, "
        f"{report['layers']} layers x {report['query_heads']} query heads",
        f"recompute {len(report['recompute'])} (b={report['recompute_fraction']:g}), "
        f"keep {len(report['retain'])} = {report['retained_fraction']:.1%} "
        f"(rho={report['retention_fraction']:g}, score {report['retention_score']}), "
        f"evict {len(report['evict'])}",
        f"evicted rows hold {removal['evicted_attention_mean']:.2%} of the probe's attention; "
        f"output change {removal['output_error_mean']:.4g} mean, {removal['output_error_max']:.4g} max",
        f"message KV {payload['retained_bytes']} B of {payload['transferred_bytes']} B "
        f"({payload['saved_bytes']} B freed)",
    ]
    cover = report["coverage"]
    if cover is None:
        lines.append("later-attention coverage: not captured")
    elif cover["probe"] is None:
        lines.append("later-attention coverage: the messages receive no later attention")
    else:
        lines.append(f"later-attention coverage of the {cover['positions']} recomputed positions: "
                     f"{cover['probe']:.1%} (oracle {cover['oracle']:.1%}, "
                     f"random {cover['random_expected']:.1%})")
    forwards = report["token_forwards"]
    if forwards is None:
        lines.append("token forwards: not captured")
    else:
        lines.append(f"token forwards before the first output token: {forwards['attunekv']} "
                     f"(dense {forwards['dense']}, direct reuse {forwards['direct_reuse']})")
    for row in report["alternatives"]:
        if row["score"] != report["retention_score"]:
            shared = "no kept set" if row["overlap"] is None else f"{row['overlap']:.1%} of the kept set shared"
            lines.append(f"with the {row['score']} score: output change "
                         f"{row['output_error_mean']:.4g} mean, {shared}")
    for row in report.get("sweep", ()):
        line = (f"b={row['recompute_fraction']:g} rho={row['retention_fraction']:g}: "
                f"recompute {row['recomputed']}, keep {row['retained']} "
                f"({row['retained_fraction']:.1%}, {row['retained_bytes']} B), "
                f"output change {row['output_error_mean']:.4g}")
        if row["coverage"] is not None:
            line += f", coverage {row['coverage']:.1%}"
        if row["token_forwards"] is not None:
            line += f", {row['token_forwards']} token forwards"
        lines.append(line)
    lines += [f"{f['rule']}: {f['detail']}" for f in report["findings"]]
    return "\n".join(lines)
