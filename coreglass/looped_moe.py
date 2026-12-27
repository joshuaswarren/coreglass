"""looped-moe: comparisons for a looped-MoE candidate against its baseline (WB #374 direction).

A loop win is only real when both sides are measured the same way. Three checks, all fail-closed
(a bad input is a named refusal, never a guessed verdict):

1. **Graph-baseline comparison guard.** An ASD candidate against an SRP baseline is flagged:
   the regimes differ, so execution overhead may differ between the sides and the delta is
   not attributable to the loop count alone. Only ``asd``/``srp`` are known names - anything
   else is refused.
2. **Prefill amortization accounting.** The prompt prefill is priced per prompt token
   (``prefill_s / prompt_tokens``), the loop-count runs are priced at their decode rate, and
   both sides carry both numbers so a bare decode rate cannot hide the prefill. (No generated-
   token count exists in the schema, so the loop count is NOT used as one; loop_count is the
   number of loop executions recorded in the receipt.)
3. **Loop-count NLL monotonicity.** NLL must cover exactly loop counts ``1..K``, where ``K``
   is the candidate's timed ``loop_count``. The series must be monotonically non-increasing:
   a loop count that makes the loss worse is a named finding, and a single recorded count
   is unmeasurable rather than silently fine.
"""

import json
import math
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .repeatability import _number

SCHEMA = "coreglass/looped-moe-compare/v1"  # the compare report; NOT the xray routing schema
ROUTING_SCHEMA = "coreglass/looped-moe/v1"  # `coreglass xray` routing records, unchanged on main

# The routing-metric surface (profile/ROUTING_SCHEMA) below serves the pre-existing
# `coreglass xray` looped-moe route; the compare command above is new.
#
# A routing record (ROUTING_SCHEMA) looks like::
#
#     {"schema": "coreglass/looped-moe/v1", "model": "Inkling-2-Mini",
#      "prov": "demo", "k": 2, "num_experts": 4,
#      "layers": [{"layer": 3, "loops": [
#        {"experts": [[0, 1], [2, 3]],
#         "router_probs": [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]]},
#        {"experts": [[1, 2], [3, 2]]}
#      ]}]}

REGIMES = ("asd", "srp")
REGIME_NAMES = {"asd": "ASD (Aggressive Speculative Decoding)",
                "srp": "SRP (Shift-Residual Parallel decoding)"}  # per arXiv 2612.35519
EXPECTED = ('expected {"baseline": RUN, "candidate": RUN, "prompt_tokens": N} with RUN = {"name": NAME, '
            '"execution": "asd"|"srp", "prefill_s": S, "decode_s_per_token": R, "loop_count": K, '
            '"nll_by_loop": {1: nll, ...} (candidate)}')


def _regime(value, where):
    if value not in REGIMES:
        raise ValueError(f"{where}: execution must be one of {', '.join(REGIMES)}, got {value!r}")
    return value


def _count(value, where):
    """A whole number of loops or prompts: at least 1, no bools, no fractions.

    The float range is the bound: a larger whole number overflows every
    downstream division and is refused by name, same class as cg#320.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where}: expected a whole number >= 1, got {value!r}")
    if value > sys.float_info.max:
        raise ValueError(f"{where}: {value!r} exceeds the float range")
    return value


def _run(doc, where, *, nll_required):
    if not isinstance(doc, dict):
        raise ValueError(f"{where}: expected an object, got {doc!r}")
    run = {
        "name": _name(doc.get("name"), f"{where} name"),
        "execution": _regime(doc.get("execution"), f"{where} execution"),
        "prefill_s": _number(doc.get("prefill_s"), f"{where} prefill_s"),
        "decode_s_per_token": _number(doc.get("decode_s_per_token"), f"{where} decode_s_per_token"),
        "loop_count": _count(doc.get("loop_count"), f"{where} loop_count"),
    }
    if run["prefill_s"] < 0:
        raise ValueError(f"{where} prefill_s: must be >= 0")
    if run["decode_s_per_token"] <= 0:
        raise ValueError(f"{where} decode_s_per_token: must be > 0")
    if nll_required:
        series = _nll(doc.get("nll_by_loop"), f"{where} nll_by_loop")
        # _nll already checked that the keys are exactly 1 through len(series).
        # A monotone prefix says nothing about the loop count we actually timed.
        if len(series) != run["loop_count"]:
            raise ValueError(f"{where} nll_by_loop: expected loop counts 1..{run['loop_count']} "
                             f"to match loop_count, got 1..{len(series)}")
        run["nll_by_loop"] = series
    return run


def _name(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: expected a name, got {value!r}")
    return value


def _nll(by_loop, where):
    """{loop_count: nll} with consecutive whole-number keys from 1 and finite values."""
    if not isinstance(by_loop, dict) or not by_loop:
        raise ValueError(f"{where}: expected a non-empty object of loop count -> nll")
    counts, out = [], {}
    for key, value in by_loop.items():
        if isinstance(key, str):  # json.loads makes every object key a string
            try:
                key = int(key)
            except ValueError:
                raise ValueError(f"{where}: loop count {key!r} is not a whole number") from None
        k = _count(key, f"{where} loop count")
        counts.append(k)
        out[k] = _number(value, f"{where}[{k}]")
    if sorted(counts) != list(range(1, len(counts) + 1)):
        raise ValueError(f"{where}: loop counts must be consecutive from 1, got {sorted(counts)}")
    return out


def amortized_prefill(run, prompt_tokens):
    """Prefill seconds per prompt token: the prefill runs once per prompt."""
    return run["prefill_s"] / prompt_tokens


def _priced(run, prompt_tokens):
    prefill = amortized_prefill(run, prompt_tokens)
    return {"name": run["name"], "execution": run["execution"],
            "prefill_s_per_prompt_token": round(prefill, 9),
            "decode_s_per_token": run["decode_s_per_token"]}


def _monotonicity(nll_by_loop):
    """Findings for the loop-count NLL series: gaps are refused at parse time, so this
    judges direction; a single count is unmeasurable rather than silently fine."""
    findings, counts = [], sorted(nll_by_loop)
    if len(counts) < 2:
        findings.append(f"only loop count {counts[0]} recorded: NLL monotonicity is unmeasurable")
        return findings
    for prev, cur in zip(counts, counts[1:]):
        delta = nll_by_loop[cur] - nll_by_loop[prev]
        if delta > 1e-9:
            findings.append(f"NLL increased from loop {prev} to loop {cur}: "
                            f"{nll_by_loop[prev]:.6f} -> {nll_by_loop[cur]:.6f} (+{delta:.6f}) "
                            "- the extra loop makes the loss worse")
    return findings


def _parse(doc):
    if not isinstance(doc, dict) or "baseline" not in doc or "candidate" not in doc:
        raise ValueError(EXPECTED)
    prompt_tokens = _count(doc.get("prompt_tokens"), "prompt_tokens")
    baseline = _run(doc["baseline"], "baseline", nll_required=False)
    candidate = _run(doc["candidate"], "candidate", nll_required=True)
    return prompt_tokens, baseline, candidate


def inspect(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    prompt_tokens, baseline, candidate = _parse(doc)
    findings = []
    if baseline["execution"] != candidate["execution"]:
        findings.append(
            f"execution regimes differ: candidate {REGIME_NAMES[candidate['execution']]} vs baseline "
            f"{REGIME_NAMES[baseline['execution']]} - the regimes differ, so execution overhead may "
            "differ between the sides and the delta is not attributable to the loop count alone; "
            "re-measure the baseline under the candidate's regime")
    nll_findings = _monotonicity(candidate["nll_by_loop"])
    findings.extend(nll_findings)
    return {
        "schema": SCHEMA,
        "prompt_tokens": prompt_tokens,
        "baseline": _priced(baseline, prompt_tokens),
        "candidate": _priced(candidate, prompt_tokens),
        "nll_by_loop": candidate["nll_by_loop"],
        "nll_monotonicity": "non-increasing" if not nll_findings else "violated",
        "findings": findings,
        "ok": not findings,
    }


def describe(report):
    lines = [f"looped-MoE comparison at {report['prompt_tokens']} prompt tokens: "
             f"{report['baseline']['name']} -> {report['candidate']['name']}"]
    for arm in ("baseline", "candidate"):
        side = report[arm]
        lines.append(f"{side['name']} [{REGIME_NAMES[side['execution']]}]: "
                     f"prefill {side['prefill_s_per_prompt_token']:.9f} s/prompt-tok, "
                     f"decode {side['decode_s_per_token']:.9f} s/tok")
    nll = " ".join(f"{k}:{v:.4f}" for k, v in report["nll_by_loop"].items())
    lines.append(f"NLL by loop count: {nll} ({report['nll_monotonicity']})")
    for finding in report["findings"]:
        lines.append(f"FINDING: {finding}")
    if report["ok"]:
        lines.append("no findings: regimes match, prefill priced, NLL non-increasing")
    return "\n".join(lines)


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
    if not isinstance(receipt, dict) or receipt.get("schema") != ROUTING_SCHEMA:
        raise ValueError(f"expected {ROUTING_SCHEMA}")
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
