"""Parity checkers for Workbook #217 (ArtRL GDN lane).

`logprob_parity` — the generator-vs-trainer logprob drift gate. An ArtRL
step scores the rollout engine's per-token logprobs against the trainer's:
the two sides compute the same quantity through different code paths, so a
numerical break (torch.compile Inductor RoPE applied with the wrong base,
a fused gated-delta-net gate drifted from the eager recurrence) shows up
as logprob deltas past a few nats while aggregate loss still looks fine.
Threshold: a step is flagged past `tol_nats` (default 5); the report
carries max |delta_logp| and the share of steps over it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

DEFAULT_TOL_NATS = 5.0

# A logprob record is {"step"/"i"/"token": int, "logp"/"logprob": float}
# or a bare float in a JSON list — the two shapes ArtRL dumps land in.
_STEP_KEYS = ("step", "i", "token", "position")
_LOGP_KEYS = ("logp", "logprob", "log_p")


def _logp(record) -> float:
    if isinstance(record, (int, float)):
        return float(record)
    for k in _LOGP_KEYS:
        if k in record:
            return float(record[k])
    raise KeyError(f"no logprob field in record: {record!r:.120}")


def _step(record, i: int) -> int:
    if isinstance(record, dict):
        for k in _STEP_KEYS:
            if k in record:
                return int(record[k])
    return i


def load_logprob_records(path) -> list:
    """JSON or JSONL logprob records from `path`."""
    text = Path(path).read_text()
    try:
        d = json.loads(text)
        if isinstance(d, dict):
            for k in ("records", "steps", "logprobs", "data"):
                if k in d:
                    d = d[k]
                    break
        if isinstance(d, list):
            return d
        raise ValueError("top level is not a record list")
    except json.JSONDecodeError:
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def logprob_parity(gen_records, ref_records,
                   tol_nats: float = DEFAULT_TOL_NATS,
                   worst_k: int = 8) -> dict:
    """Pair generator and trainer per-step logprobs by position and score
    the drift. `gen_records`/`ref_records` are record sequences (or paths).
    Non-finite deltas count as over-tolerance — a NaN on either side is
    exactly the drift this gate exists for."""
    if isinstance(gen_records, (str, Path)):
        gen_records = load_logprob_records(gen_records)
    if isinstance(ref_records, (str, Path)):
        ref_records = load_logprob_records(ref_records)
    findings = []
    n = min(len(gen_records), len(ref_records))
    if n == 0:
        findings.append("no paired records — parity cannot be certified on an empty set")
    elif len(gen_records) != len(ref_records):
        findings.append(
            f"record count differs: generator {len(gen_records)} vs "
            f"trainer {len(ref_records)} — paired on the first {n}")
    deltas = []
    n_over = 0
    max_abs = 0.0
    for i in range(n):
        g, r = _logp(gen_records[i]), _logp(ref_records[i])
        d = g - r
        ad = abs(d)
        over = not math.isfinite(d) or ad > tol_nats
        if over:
            n_over += 1
        if math.isfinite(ad) and ad > max_abs:
            max_abs = ad
        elif not math.isfinite(ad):
            max_abs = math.inf
        deltas.append({"i": i, "step": _step(gen_records[i], i),
                       "gen": g, "ref": r, "delta": d})
    odd = [d for d in deltas if not math.isfinite(d["delta"])]
    if odd:
        findings.append(f"{len(odd)} of {n} steps have a logprob that is not finite, the first at step {odd[0]['step']}: "
                        f"generator {odd[0]['gen']}, trainer {odd[0]['ref']}")
    worst = sorted(deltas,
                   key=lambda d: abs(d["delta"]) if math.isfinite(d["delta"])
                                 else math.inf,
                   reverse=True)[:worst_k]
    return {
        "schema": "coreglass/logprob-parity/v1",
        "ok": n_over == 0 and not findings,
        "n": n,
        "tol_nats": tol_nats,
        "n_over": n_over,
        "frac_over": (n_over / n) if n else 0.0,
        "max_abs_delta_nats": max_abs,
        "worst": worst,
        "findings": findings,
    }


def strict(value):
    """The report for JSON, which has no NaN and no infinity: null in their place. A finding names them."""
    if isinstance(value, dict):
        return {k: strict(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strict(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value
