"""looped-moe: comparisons for a looped-MoE candidate against its baseline (WB #374 direction).

A loop win is only real when both sides are measured the same way. Three checks, all fail-closed
(a bad input is a named refusal, never a guessed verdict):

1. **Graph-baseline comparison guard.** A graph-captured accelerated-static-dispatch (ASD)
   candidate compared against a single-run-pipelined ungraphed (SRP) baseline reads as a win
   that is baseline inflation: graph capture removes launch overhead the baseline still pays.
   The regimes must match, and only ``asd``/``srp`` are known names - anything else is refused.
2. **Prefill amortization accounting.** The loop reuses one prefill across ``loop_count``
   generated tokens, so the prefill cost per token is ``prefill_s / (prompt_tokens * loop_count)``.
   The report prices both sides that way instead of quoting a bare decode rate that hides the
   prefill.
3. **Loop-count NLL monotonicity.** NLL recorded at loop counts ``1..K`` (consecutive, no gaps)
   must be monotonically non-increasing: a loop count that makes the loss worse is a named
   finding, and a single recorded count is unmeasurable rather than silently fine.
"""

import json
from pathlib import Path

from .repeatability import _number

SCHEMA = "coreglass/looped-moe/v1"
REGIMES = ("asd", "srp")
REGIME_NAMES = {"asd": "ASD (graph-captured accelerated static dispatch)",
                "srp": "SRP (single-run pipelined, ungraphed)"}
EXPECTED = ('expected {"baseline": RUN, "candidate": RUN, "prompt_tokens": N} with RUN = {"name": NAME, '
            '"execution": "asd"|"srp", "prefill_s": S, "decode_s_per_token": R, "loop_count": K, '
            '"nll_by_loop": {1: nll, ...} (candidate)}')


def _regime(value, where):
    if value not in REGIMES:
        raise ValueError(f"{where}: execution must be one of {', '.join(REGIMES)}, got {value!r}")
    return value


def _count(value, where):
    """A whole number of loops or prompts: at least 1, no bools, no fractions."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where}: expected a whole number >= 1, got {value!r}")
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
        run["nll_by_loop"] = _nll(doc.get("nll_by_loop"), f"{where} nll_by_loop")
    return run


def _name(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: expected a name, got {value!r}")
    return value


def _nll(by_loop, where):
    """{loop_count: nll} with consecutive whole-number keys from 1 and finite values."""
    if not isinstance(by_loop, dict) or not by_loop:
        raise ValueError(f"{where}: expected a non-empty object of loop count -> nll")
    counts = []
    for key, value in by_loop.items():
        if isinstance(key, str):  # json.loads makes every object key a string
            try:
                key = int(key)
            except ValueError:
                raise ValueError(f"{where}: loop count {key!r} is not a whole number") from None
        k = _count(key, f"{where} loop count")
        counts.append(k)
        _number(value, f"{where}[{k}]")
    if sorted(counts) != list(range(1, len(counts) + 1)):
        raise ValueError(f"{where}: loop counts must be consecutive from 1, got {sorted(counts)}")
    return {k: by_loop[k] for k in sorted(counts)}


def amortized_prefill(run, prompt_tokens):
    """Prefill seconds per generated token once the loop count is accounted for."""
    return run["prefill_s"] / (prompt_tokens * run["loop_count"])


def _priced(run, prompt_tokens):
    amortized = amortized_prefill(run, prompt_tokens)
    return {"name": run["name"], "execution": run["execution"],
            "prefill_s_per_token_amortized": round(amortized, 9),
            "effective_s_per_token": round(run["decode_s_per_token"] + amortized, 9)}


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
            f"{REGIME_NAMES[baseline['execution']]} - graph capture removes launch overhead the "
            "baseline still pays, so the delta is baseline inflation, not a loop win; re-measure the "
            "baseline under the candidate's regime")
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
                     f"prefill amortized {side['prefill_s_per_token_amortized']:.9f} s/tok, "
                     f"effective {side['effective_s_per_token']:.9f} s/tok")
    nll = " ".join(f"{k}:{v:.4f}" for k, v in report["nll_by_loop"].items())
    lines.append(f"NLL by loop count: {nll} ({report['nll_monotonicity']})")
    for finding in report["findings"]:
        lines.append(f"FINDING: {finding}")
    if report["ok"]:
        lines.append("no findings: regimes match, prefill amortized, NLL non-increasing")
    return "\n".join(lines)
