"""spec-tau: does a speculative-decode average hide the acceptance bands where drafting loses? (Workbook #355/Neutrino-2)

A drafter is usually reported by one acceptance figure or one end-to-end speedup. Both are means, and a
mean over speculative rounds is pooled over very different regimes: a round where the target keeps every
draft commits `width + 1` tokens for one verify, while a round where it keeps none pays the same verify
for a single token. On a workload that mixes prompts a drafter handles well with ones it does not, the
good band can hide the band where every draft is wasted.

This report stratifies each round by its realized per-token acceptance ``tau = accepted / offered`` and,
when the plain arm's speed is in the receipt, checks each band against plain decode instead of trusting
the pooled figure. A band whose committed tokens per millisecond falls below plain decode is a finding:
more drafting there is slower than not drafting at all. A band without rounds is listed as "no rounds" and
is not a finding: a drafter that always lands in the top band has nothing to fix. The receipt then says
nothing about drafting at that acceptance, good or bad.

A round costs the time to propose its drafts and the time to verify them. Both are required, because
without ``draft_ms`` every band looks faster than it ran and a losing band can pass. Write 0 when the
drafts are free or when ``verify_ms`` already covers the whole round.

The strata are fixed bands, not chosen from the data: tau in [0, .5), [.5, .8), [.8, .95), [.95, 1].
``samples`` on a receipt row lets one row stand for many identical rounds (a bench report compressed to
counts).
"""

from math import isfinite

from .repeatability import _number

SCHEMA = "coreglass/spec-tau/v1"
EXPECTED = ('expected {"rounds": [{"offered": N, "accepted": N, "draft_ms": MS, "verify_ms": MS}], '
            '"plain_tokens": N, "plain_ms": MS}')

# Fixed acceptance bands. The top band starts at the same 95% the deep-draft gates in
# omarchy-mlx and neuralsplice use: drafting deeper only pays when nearly every token is kept.
BANDS = ((0.0, 0.5, "rejected"), (0.5, 0.8, "weak"), (0.8, 0.95, "good"), (0.95, 1.0, "near-perfect"))

# A band covering less of the traffic than this cannot hide a loss in the pooled mean.
HIDE_FRACTION = 0.2


class SpecTauError(ValueError):
    """The receipt cannot be read."""


def _int(value, where, least=0):
    number = _number(value, where)
    if int(number) != number or number < least:
        raise SpecTauError(f"{where}: expected a whole number {least} or more, got {value!r}")
    return int(number)


def _ms(value, where, zero=False):
    number = _number(value, where)
    if not isfinite(number) or number < 0 or (number == 0 and not zero):
        raise SpecTauError(f"{where}: expected a {'time of 0 or more' if zero else 'positive time'} in ms, got {value!r}")
    return number


def _band(tau):
    for lo, hi, name in BANDS:
        if lo <= tau < hi or (tau == 1.0 and hi == 1.0):
            return name
    raise SpecTauError(f"tau {tau} is outside 0 to 1")  # unreachable: callers bound tau to [0, 1]


def _parse(doc):
    if not isinstance(doc, dict) or not isinstance(doc.get("rounds"), list) or not doc["rounds"]:
        raise SpecTauError(EXPECTED)
    rounds = []
    for i, entry in enumerate(doc["rounds"]):
        where = f"rounds[{i}]"
        if not isinstance(entry, dict):
            raise SpecTauError(f"{where}: {EXPECTED}")
        offered = _int(entry.get("offered"), f"{where} offered", least=1)
        accepted = _int(entry.get("accepted"), f"{where} accepted")
        if accepted > offered:
            raise SpecTauError(f"{where}: accepted {accepted} exceeds offered {offered}")
        if entry.get("draft_ms") is None:
            raise SpecTauError(f"{where}: no draft_ms, the time to propose the drafts; without it every band looks "
                               f"faster than it ran. Write 0 if they are free or verify_ms covers the whole round")
        draft_ms = _ms(entry["draft_ms"], f"{where} draft_ms", zero=True)
        verify_ms = _ms(entry.get("verify_ms"), f"{where} verify_ms")
        samples = _int(entry.get("samples", 1), f"{where} samples", least=1)
        # Each round commits its accepted drafts plus the anchor token the target was
        # certain of. `committed` lets a producer that already accounts differently override.
        committed = _int(entry.get("committed", accepted + 1), f"{where} committed", least=1)
        # A round cannot commit fewer tokens than it accepted, nor more than the drafts
        # it was offered plus the one token the target was certain of — a committed
        # outside that range is a fabricated count, and an inflated one would let a
        # losing band report the win this report exists to check.
        if committed < accepted or committed > offered + 1:
            raise SpecTauError(f"{where}: committed {committed} is impossible for a round "
                               f"that offered {offered} and accepted {accepted}")
        rounds.append({"offered": offered, "accepted": accepted, "ms": draft_ms + verify_ms,
                       "samples": samples, "committed": committed,
                       "tau": accepted / offered})
    baseline = None
    if doc.get("plain_ms") is not None or doc.get("plain_tokens") is not None:
        plain_tokens = _int(doc.get("plain_tokens"), "plain_tokens", least=1)
        plain_ms = _ms(doc.get("plain_ms"), "plain_ms")
        baseline = {"tokens": plain_tokens, "ms": plain_ms, "tok_per_ms": plain_tokens / plain_ms}
    return rounds, baseline


def inspect(path):
    """A spec-tau receipt -> stratified report; exit 1 on findings through the CLI."""
    import json
    from pathlib import Path

    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpecTauError(f"{path}: {exc}")
    rounds, baseline = _parse(doc)

    strata = []
    for lo, hi, name in BANDS:
        rows = [r for r in rounds if _band(r["tau"]) == name]
        if not rows:
            strata.append({"band": name, "range": [lo, hi], "samples": 0})
            continue
        samples = sum(r["samples"] for r in rows)
        offered = sum(r["offered"] * r["samples"] for r in rows)
        accepted = sum(r["accepted"] * r["samples"] for r in rows)
        committed = sum(r["committed"] * r["samples"] for r in rows)
        ms = sum(r["ms"] * r["samples"] for r in rows)
        tok_per_ms = committed / ms
        strata.append({"band": name, "range": [lo, hi], "samples": samples,
                       "offered": offered, "accepted": accepted, "committed": committed,
                       "ms": round(ms, 6), "tau": round(accepted / offered, 6),
                       "tok_per_ms": round(tok_per_ms, 6),
                       "gain_vs_plain": (round(tok_per_ms / baseline["tok_per_ms"], 6)
                                         if baseline else None)})

    total_samples = sum(r["samples"] for r in rounds)
    total_committed = sum(r["committed"] * r["samples"] for r in rounds)
    total_ms = sum(r["ms"] * r["samples"] for r in rounds)
    pooled_tok_per_ms = total_committed / total_ms
    pooled = {"samples": total_samples, "committed": total_committed, "ms": round(total_ms, 6),
              "tok_per_ms": round(pooled_tok_per_ms, 6),
              "gain_vs_plain": (round(pooled_tok_per_ms / baseline["tok_per_ms"], 6)
                                if baseline else None)}

    findings = []
    if baseline is not None:
        pooled_gain = pooled["gain_vs_plain"]
        for stratum in strata:
            if not stratum["samples"]:
                continue
            if stratum["gain_vs_plain"] < 1.0:
                share = stratum["samples"] / total_samples
                kind = "mean-hides-loss" if pooled_gain >= 1.0 and share >= HIDE_FRACTION \
                    else "losing-stratum"
                findings.append({"kind": kind, "band": stratum["band"],
                                 "detail": f"{stratum['band']} acceptance ({stratum['tau']:.0%} of drafts kept, "
                                           f"{share:.0%} of rounds) commits {stratum['tok_per_ms']:.3f} tokens/ms "
                                           f"vs plain {baseline['tok_per_ms']:.3f}: drafting loses "
                                           f"{(1 - stratum['gain_vs_plain']) * 100:.1f}% there"
                                           + (", but the pooled figure still claims a win" if kind == "mean-hides-loss"
                                              else "")})
        if pooled_gain < 1.0:
            findings.append({"kind": "pooled-loss", "detail": f"over all {total_samples} rounds the draft arm "
                                                              f"commits {pooled_tok_per_ms:.3f} tokens/ms vs plain "
                                                              f"{baseline['tok_per_ms']:.3f}: it does not pay at all"})
    else:
        findings.append({"kind": "no-baseline",
                         "detail": "no plain_tokens/plain_ms in the receipt: strata are reported, but whether "
                                   "drafting pays anywhere cannot be checked"})

    return {"schema": SCHEMA, "prov": doc.get("prov", "measured"), "strata": strata, "pooled": pooled,
            "baseline": baseline, "findings": findings, "ok": not findings}


def describe(report):
    lines = ["spec-tau: acceptance-stratified speculative-decode report"]
    for s in report["strata"]:
        lo, hi = s["range"]
        if not s["samples"]:
            lines.append(f"  {s['band']} (tau {lo}-{hi}): no rounds")
            continue
        gain = " not captured" if s["gain_vs_plain"] is None else f" {s['gain_vs_plain']:.3f}x plain"
        lines.append(f"  {s['band']} (tau {lo}-{hi}): {s['samples']} rounds, kept {s['accepted']}/{s['offered']}, "
                     f"{s['tok_per_ms']:.3f} tokens/ms{gain}")
    pooled_gain = " not captured" if report["pooled"]["gain_vs_plain"] is None \
        else f" ({report['pooled']['gain_vs_plain']:.3f}x plain)"
    lines.append(f"  pooled: {report['pooled']['committed']} tokens in {report['pooled']['ms']:.0f} ms, "
                 f"{report['pooled']['tok_per_ms']:.3f} tokens/ms{pooled_gain}")
    lines += [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]]
    if not report["findings"]:
        lines.append("  no findings")
    return "\n".join(lines)
