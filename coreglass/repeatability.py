"""Repeat-run statistics (Workbook #295): is a difference larger than the noise?

* ``spc``: an I-MR control chart over one series of repeat runs. Sigma comes
  from the mean moving range, so the 3-sigma threshold is measured, not chosen.
  Western Electric rules 1-4 and the moving-range limit flag unstable series.
* ``abab``: runs two commands on the same load as A B A B ... and summarizes the
  paired gains. A always runs first in a pair, so steady drift alone makes every
  pair favor the same arm. Each B run is therefore compared with the A run before
  it and the A run after it; drift has opposite signs in the two comparisons.
* ``race-audit``: decides from ABAB receipts whether B's win holds. Each load
  needs a Wilson 95% win-rate interval clear of the decision threshold and few
  enough flips. The load is the unit of evidence across loads.

Each tool has a negative control: known-bad input that it must reject, plus one
honest case that it must pass.
"""

from __future__ import annotations

import math
import os
import random
import re
import shlex
import signal
import statistics
import subprocess
import time
from itertools import pairwise

SPC_SCHEMA = "coreglass/spc/v1"
ABAB_SCHEMA = "coreglass/abab/v1"
RACE_SCHEMA = "coreglass/race-audit/v1"
DIVERGE_SCHEMA = "coreglass/race-diverge/v1"
CONTROL_SCHEMA = "coreglass/negative-control/v1"
ABAB_STOP_SCHEMA = "coreglass/abab-stop/v1"
SELFTEST_SCHEMA = "coreglass/abab-selftest/v1"

D2 = 1.128  # mean moving range of two normal draws, in sigma
D4 = 3.267  # upper 3-sigma limit of the moving range, in mean ranges
SIGMA_LIMIT = 3.0
# Below 8 points one spike inflates the moving range enough to hide itself
# inside 3 sigma, and rule 4 has no full window.
MIN_POINTS = 8
# Equal noisy arms win a load by chance in 3.6% of 4-pair series, more than the
# 2.5% that a 95% interval allows. From 5 pairs on the rate stays near 2.5% or lower.
MIN_PAIRS = 5
MIN_LOADS = 4  # also the fewest all-win loads whose Wilson interval clears 0.5
DEFAULT_PAIRS = 8
DEFAULT_THRESHOLD = 0.5
DEFAULT_FLIP_BUDGET = 0.25

Z95 = statistics.NormalDist().inv_cdf(0.975)
# Two-sided 95% Student t for 1..30 degrees of freedom. Larger samples use the
# last entry, which is slightly wide.
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
       2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)

# rule, points needed, window, zone edge in sigma, meaning
WE_RULES = (
    ("we1", 1, 1, SIGMA_LIMIT, "1 point beyond 3 sigma"),
    ("we2", 2, 3, 2.0, "2 of 3 points beyond 2 sigma on one side"),
    ("we3", 4, 5, 1.0, "4 of 5 points beyond 1 sigma on one side"),
    ("we4", 8, 8, 0.0, "8 points in a row on one side of the center line"),
)


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:  # JSON integers have no limit
        raise ValueError(f"{where}: the number is too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return number


# --- I-MR control chart ---------------------------------------------------


def spc(doc, baseline=None):
    """`coreglass/spc/v1` for a list of numbers or ``{"values": [...]}``.

    ``baseline`` sets the limits from the first N points only, so a later shift
    cannot widen the limits that judge it.
    """
    if isinstance(doc, list):
        doc = {"values": doc}
    if not isinstance(doc, dict) or not isinstance(doc.get("values"), list):
        raise ValueError('expected a JSON list of numbers or {"values": [...]}')
    values = [_number(v, f"values[{i}]") for i, v in enumerate(doc["values"])]
    base_n = len(values) if baseline is None else baseline
    if not MIN_POINTS <= base_n <= len(values):
        raise ValueError(f"the limits need {MIN_POINTS} or more points from the series; "
                         f"got {base_n} of {len(values)}")
    moves = [abs(b - a) for a, b in pairwise(values)]
    mr_bar = statistics.fmean(moves[:base_n - 1])
    sigma = mr_bar / D2
    # A flat baseline is its own center: a rounded mean would flag every point.
    center = statistics.fmean(values[:base_n]) if sigma else values[0]
    z = [(v - center) / sigma if sigma else math.copysign(math.inf, v - center) if v != center else 0.0
         for v in values]

    findings = []
    for i, value in enumerate(values):
        side = 1 if z[i] > 0 else -1
        for rule, need, window, edge, meaning in WE_RULES:
            recent = z[max(0, i - window + 1):i + 1]
            if z[i] * side > edge and sum(p * side > edge for p in recent) >= need:
                findings.append({"kind": rule, "index": i, "value": value,
                                 "side": "high" if side > 0 else "low", "detail": meaning})
        if i and moves[i - 1] > D4 * mr_bar:
            findings.append({"kind": "mr", "index": i, "value": value,
                             "side": "high" if value > values[i - 1] else "low",
                             "detail": "jump from the previous point exceeds the moving-range limit"})
    band = SIGMA_LIMIT * sigma
    return {"schema": SPC_SCHEMA, "metric": doc.get("metric"), "n": len(values), "baseline_n": base_n,
            "center": center, "mr_bar": mr_bar, "sigma": sigma, "ucl": center + band, "lcl": center - band,
            "mr_ucl": D4 * mr_bar,
            "threshold": {"sigmas": SIGMA_LIMIT, "abs": band,
                          "pct": 100 * band / abs(center) if center else None} if sigma else None,
            "values": values, "z": [p if math.isfinite(p) else None for p in z],
            "findings": findings, "ok": not findings}


# --- ABAB runner and paired summary ---------------------------------------


def _parse_abab(doc):
    """Validated ``(better, {load: pairs})`` of an ABAB document."""
    if not isinstance(doc, dict) or not isinstance(doc.get("loads"), list) or not doc["loads"]:
        raise ValueError('expected {"better": "higher"|"lower", "loads": [{"load": NAME, "pairs": [[a, b], ...]}]}')
    if doc.get("better") not in ("higher", "lower"):
        raise ValueError(f'"better" must be "higher" or "lower", got {doc.get("better")!r}')
    loads = {}
    for i, row in enumerate(doc["loads"]):
        name = row.get("load") if isinstance(row, dict) else None
        if not isinstance(name, str) or not isinstance(row.get("pairs"), list):
            raise ValueError(f'loads[{i}]: expected {{"load": NAME, "pairs": [[a, b], ...]}}')
        if name in loads:
            raise ValueError(f"load {name!r} appears twice; put its repeats in one pairs list")
        if len(row["pairs"]) < MIN_PAIRS:
            raise ValueError(f"load {name!r}: need {MIN_PAIRS} or more pairs, got {len(row['pairs'])}")
        pairs = []
        for j, pair in enumerate(row["pairs"]):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"load {name!r} pairs[{j}]: expected [a, b]")
            pairs.append([_number(v, f"load {name!r} pairs[{j}]") for v in pair])
        loads[name] = pairs
    return doc["better"], loads


def _gains(pairs, better):
    """B's gains over the A run before it and the A run after it; positive is better."""
    sign = 1 if better == "higher" else -1
    before = [sign * (b - a) for a, b in pairs]
    after = [sign * (b - a) for (_, b), (a, _) in pairwise(pairs)]
    return before, after


def _mean_ci(gains):
    mean, stdev = statistics.fmean(gains), statistics.stdev(gains)
    half = T95[min(len(gains) - 1, len(T95)) - 1] * stdev / math.sqrt(len(gains))
    return {"n": len(gains), "mean": mean, "stdev": stdev, "ci95": [mean - half, mean + half]}


def _side(ci):
    """1 when the interval is above zero, -1 when below, 0 when it holds zero."""
    return (ci[0] > 0) - (ci[1] < 0)


def abab(doc, prov="replay"):
    """`coreglass/abab/v1`: paired-gain summary of recorded ABAB samples."""
    better, loads = _parse_abab(doc)
    rows = []
    for name, pairs in loads.items():
        before, after = map(_mean_ci, _gains(pairs, better))
        a_mean = statistics.fmean(a for a, _ in pairs)
        gain = (before["mean"] + after["mean"]) / 2
        sides = _side(before["ci95"]), _side(after["ci95"])
        rows.append({"load": name, "pairs": pairs, "a_mean": a_mean,
                     "b_mean": statistics.fmean(b for _, b in pairs),
                     "gain": gain, "gain_pct": 100 * gain / abs(a_mean) if a_mean else None,
                     "gain_vs_previous_a": before, "gain_vs_next_a": after,
                     "drift_per_run": (before["mean"] - after["mean"]) / 2 * (1 if better == "higher" else -1),
                     "verdict": {(1, 1): "b-better", (-1, -1): "b-worse",
                                 (1, -1): "drift", (-1, 1): "drift"}.get(sides, "noise")})
    return {"schema": ABAB_SCHEMA, "prov": prov, "order": "ABAB", "metric": doc.get("metric"),
            "better": better, "arms": doc.get("arms"), "warmup": doc.get("warmup"), "loads": rows}


def _sample(cmd, pattern, timeout):
    """One run of a shell command: its wall seconds, or the last number ``pattern`` captures."""
    start = time.perf_counter()
    with subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors="replace", start_new_session=True) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except BaseException as exc:
            os.killpg(proc.pid, signal.SIGKILL)
            if isinstance(exc, subprocess.TimeoutExpired):
                raise ValueError(f"timed out after {timeout:g} s: {cmd}") from None
            raise
    wall = time.perf_counter() - start
    if proc.returncode:
        raise ValueError(f"exit code {proc.returncode}: {cmd}\n{err.strip()[-400:]}")
    if pattern is None:
        return wall
    found = pattern.findall(f"{out}\n{err}")
    if not found:
        raise ValueError(f"no match for {pattern.pattern!r} in the output of: {cmd}")
    return _number(float(found[-1]), f"metric of {cmd}")


def run_abab(cmd_a, cmd_b, loads, *, pairs=DEFAULT_PAIRS, warmup=1, metric="wall_s", regex=None,
             better="lower", timeout=600.0):
    """Run A B A B ... on each load and return the measured `coreglass/abab/v1` receipt.

    One failed, timed-out or unparsable run raises ValueError: a partial series
    never becomes a receipt.
    """
    if ("{load}" in cmd_a) != ("{load}" in cmd_b):
        raise ValueError("{load} must be in both commands or in neither, or the arms run different loads")
    if len(loads) > 1 and "{load}" not in cmd_a:
        raise ValueError("more than one load needs {load} in both commands")
    if len(set(loads)) != len(loads):
        raise ValueError("each load must be named once")
    if pairs < MIN_PAIRS:
        raise ValueError(f"need {MIN_PAIRS} or more pairs, got {pairs}")
    try:
        pattern = re.compile(regex) if regex is not None else None
    except re.error as exc:
        raise ValueError(f"bad metric regex: {exc}") from None
    if pattern is not None and pattern.groups != 1:
        raise ValueError("the metric regex needs exactly one capture group")

    rows = []
    for load in loads:
        arms = [cmd.replace("{load}", shlex.quote(load)) for cmd in (cmd_a, cmd_b)]
        for _ in range(warmup):
            for cmd in arms:
                _sample(cmd, pattern, timeout)
        rows.append({"load": load, "pairs": [[_sample(cmd, pattern, timeout) for cmd in arms]
                                             for _ in range(pairs)]})
    return abab({"metric": metric, "better": better, "arms": {"a": cmd_a, "b": cmd_b},
                 "warmup": warmup, "loads": rows}, prov="measured")


POWER = 0.8  # the prospective pair count clears this power for the observed effect


def _pairs_needed(gains, power=POWER):
    """Prospective ABAB pairs for the observed effect, normal approximation of the two-sample t.

    ``gains`` are the paired gains of one load; the same numbers the CI judges. The count is
    per arm (A and B each), so a run that needs n pairs measures 2*n samples in total.
    """
    mean, stdev = statistics.fmean(gains), statistics.stdev(gains)
    if mean <= 0 or stdev <= 0:
        return None
    d = mean / stdev
    return math.ceil(2 * (Z95 + statistics.NormalDist().inv_cdf(power)) ** 2 / (d * d))


def abab_stop(doc, max_pairs=16):
    """`coreglass/abab-stop/v1`: did this ABAB series already decide, at the fewest pairs?

    The RSI-1 benchmark loop measures pairs one at a time; most of its cost is runs no gate
    ever needed. Every load here must say ``b-better`` in both comparisons (what `abab` needs
    for the verdict), and the observed effect must need no more than ``max_pairs`` for 0.8
    power. The receipt carries the exact pair count to run, so the next iteration stops at
    that size instead of the default 8 per load: on a 4-load benchmark that is 32 runs
    instead of 64. A series that cannot decide — a load that races, an effect that needs more
    pairs than the budget — says so and keeps the benchmark honest. ``max_pairs`` never goes
    below ``MIN_PAIRS``, so a stopped series stays a full `race-audit` and `race-diverge` input.
    """
    if max_pairs < MIN_PAIRS:
        raise ValueError(f"max_pairs must be at least MIN_PAIRS ({MIN_PAIRS}), got {max_pairs}")
    better, loads = _parse_abab(doc)
    rows, findings = [], []
    stop_at = MIN_PAIRS
    for name, pairs in loads.items():
        before, after = _gains(pairs, better)
        sides = _side(_mean_ci(before)["ci95"]), _side(_mean_ci(after)["ci95"])
        gains = before + after
        if sides != (1, 1):
            verdict = {(1, -1): "drift", (-1, 1): "drift", (-1, -1): "b-worse"}.get(sides, "noise")
            rows.append({"load": name, "verdict": verdict, "stop": False})
            findings.append({"kind": "load-not-decided", "load": name,
                             "detail": f"{verdict}: keep running or stop the benchmark, a claim of "
                                       f"b-better is not available at {len(pairs)} pairs"})
            continue
        need = _pairs_needed(gains)
        if need is None:
            stop = False
            rows.append({"load": name, "verdict": "b-better", "stop": False})
            findings.append({"kind": "power-unmeasurable", "load": name,
                             "detail": f"a zero-effect or zero-noise load cannot size its own run: "
                                       f"run the full budget ({max_pairs} pairs)"})
        elif need <= max_pairs:
            stop = True
            stop_at = max(stop_at, need)
            rows.append({"load": name, "verdict": "b-better", "stop": True,
                         "pairs_needed": need})
        else:
            stop = False
            rows.append({"load": name, "verdict": "b-better", "stop": False,
                         "pairs_needed": need})
            findings.append({"kind": "effect-too-small", "load": name,
                             "detail": f"{need} pairs for 0.8 power at this effect and noise, "
                                       f"over the {max_pairs}-pair budget"})
    stop = bool(rows) and all(r["stop"] for r in rows) and not findings
    runs_full = 2 * sum(max_pairs for _ in rows)
    runs_stop = 2 * len(rows) * stop_at
    return {"schema": ABAB_STOP_SCHEMA, "prov": "replay", "order": "ABAB", "metric": doc.get("metric"),
            "better": better, "arms": doc.get("arms"), "warmup": doc.get("warmup"),
            "max_pairs": max_pairs, "stop": stop, "pairs_per_load": stop_at,
            "runs_full_budget": runs_full, "runs_stopped": runs_stop,
            "runs_saved_pct": round(100 * (1 - runs_stop / runs_full)) if runs_full else None,
            "loads": rows, "findings": findings, "ok": not findings}


# --- Wilson race audit ----------------------------------------------------


def wilson(wins, n, z=Z95):
    """Wilson score interval of a win rate. ``wins`` may hold half wins for ties."""
    p = wins / n
    denom = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, mid - half), min(1.0, mid + half)]


def _scores(pairs, better):
    """Per B run: 1 beats both neighboring A runs, 0 loses to both, a tie or a split is between."""
    before, after = _gains(pairs, better)
    return [((x > 0) - (x < 0) + (y > 0) - (y < 0) + 2) / 4
            for x, y in zip(before, after + before[-1:])]  # the last B has one neighbor


def _decide(ci, threshold):
    return "accept" if ci[0] > threshold else "reject" if ci[1] < threshold else "race"


def race_audit(docs, threshold=DEFAULT_THRESHOLD, flip_budget=DEFAULT_FLIP_BUDGET):
    """`coreglass/race-audit/v1`: does B, the pick, win stably across the loads of ``docs``?"""
    if not 0 < threshold < 1:
        raise ValueError("the decision threshold must be between 0 and 1")
    if not 0 <= flip_budget <= 0.5:
        raise ValueError("the flip budget must be between 0 and 0.5")
    loads, setups = {}, []
    for doc in docs:
        better, parsed = _parse_abab(doc)
        repeated = loads.keys() & parsed.keys()
        if repeated:
            raise ValueError(f"load {min(repeated)!r} is in more than one receipt; a repeat is not a new load")
        loads.update(parsed)
        setups.append((better, doc.get("metric"), doc.get("arms")))
    if not setups or any(s != setups[0] for s in setups):
        raise ValueError("the receipts must share one metric, direction and pair of arms")

    rows, findings = [], []
    for name, pairs in loads.items():
        scores = _scores(pairs, setups[0][0])
        n, wins = len(scores), sum(scores)
        flips = min(sum(s < 0.5 for s in scores), sum(s > 0.5 for s in scores))
        ci = wilson(wins, n)
        decision = _decide(ci, threshold)
        rows.append({"load": name, "n": n, "wins": wins, "win_rate": wins / n, "ci95": ci,
                     "flips": flips, "flip_rate": flips / n, "decision": decision})
        span = f"win rate {wins / n:.2f}, 95% interval {ci[0]:.2f}-{ci[1]:.2f}"
        if decision == "race":
            findings.append({"kind": "race", "load": name,
                             "detail": f"{span} crosses {threshold:g}; run more pairs before a decision"})
        elif decision == "reject":
            findings.append({"kind": "rejected", "load": name,
                             "detail": f"{span} is below {threshold:g}: B stably misses the bar here"})
        if flips / n > flip_budget:
            findings.append({"kind": "flips", "load": name,
                             "detail": f"{flips} of {n} runs reverse the winner; budget {flip_budget:g}"})

    ci = wilson(sum({"accept": 1, "race": 0.5, "reject": 0}[r["decision"]] for r in rows), len(rows))
    across = _decide(ci, threshold)
    if len(rows) < MIN_LOADS:
        findings.append({"kind": "too-few-loads", "load": None,
                         "detail": f"{len(rows)} of {MIN_LOADS} loads: a signal, not evidence"})
    elif across == "race":
        findings.append({"kind": "multi-load-race", "load": None,
                         "detail": f"95% interval of loads won {ci[0]:.2f}-{ci[1]:.2f} crosses {threshold:g}"})
    decision = ("accept" if not findings else
                "reject" if across == "reject" and len(rows) >= MIN_LOADS else "race")
    return {"schema": RACE_SCHEMA, "metric": setups[0][1], "better": setups[0][0], "arms": setups[0][2],
            "threshold": threshold, "flip_budget": flip_budget, "loads": rows, "loads_won_ci95": ci,
            "decision": decision, "findings": findings, "ok": not findings}


# --- isolated race against whole decode ------------------------------------


def _gain_pct(row):
    """``(gain, low, high)`` in percent of A. The interval covers both neighbor comparisons."""
    if not row["a_mean"]:
        raise ValueError(f"load {row['load']!r}: the mean of A is zero")
    scale = 100 / abs(row["a_mean"])
    before, after = row["gain_vs_previous_a"]["ci95"], row["gain_vs_next_a"]["ci95"]
    return row["gain"] * scale, min(before[0], after[0]) * scale, max(before[1], after[1]) * scale


def _saved(pct, better):
    """Share of the time that a gain of ``pct`` percent saves."""
    if better == "lower":
        return pct / 100
    if pct <= -100:
        raise ValueError("a throughput loss of 100% or more")
    return 1 - 1 / (1 + pct / 100)


def divergence(isolated, decode, share=None):
    """`coreglass/race-diverge/v1`: does a kernel's isolated win show in the whole decode?

    ``share`` is the kernel's part of the decode time, from a profile. With it, the isolated
    change predicts a decode change, and the two are compared in size and not only in sign. A
    share is a rough number, so only less than half of the predicted change counts as a miss.
    """
    if share is not None and not 0 < share <= 1:
        raise ValueError("the share must be above 0 and at most 1")
    iso, whole = abab(isolated), abab(decode)
    rows, findings = [], []
    for a in iso["loads"]:
        gain, low, high = _gain_pct(a)
        predicted = None
        if share is not None:
            predicted = []
            for value in (gain, low, high):
                saved = share * _saved(value, iso["better"])
                if saved >= 1:
                    raise ValueError(f"load {a['load']!r}: the isolated interval is too wide to predict from")
                predicted.append(100 * (saved if whole["better"] == "lower" else 1 / (1 - saved) - 1))
        for b in whole["loads"]:
            got, got_low, got_high = _gain_pct(b)
            one, two = _side((low, high)), _side((got_low, got_high))
            if not one:
                verdict, why = "isolated-unclear", "the isolated race shows no difference"
            elif two == -one:
                verdict, why = "reversed", "the whole decode moves the other way"
            elif predicted and (got_high < predicted[1] / 2 if one > 0 else got_low > predicted[2] / 2):
                verdict = "shrinks"
                why = f"the isolated result predicts {predicted[0]:+.2f}% here, and the decode shows less than half of it"
            elif two == one:
                verdict, why = "transfers", "both move the same way"
            else:
                verdict = "not-shown"
                why = ("the decode runs are too noisy to show a change of the predicted size" if predicted else
                       "the decode shows no difference; give --share to tell a missing gain from a small one")
            rows.append({"isolated": a["load"], "decode": b["load"], "isolated_gain_pct": gain,
                         "isolated_ci95_pct": [low, high], "decode_gain_pct": got,
                         "decode_ci95_pct": [got_low, got_high],
                         "predicted_decode_gain_pct": predicted[0] if predicted else None,
                         "verdict": verdict, "why": why})
            if verdict in ("reversed", "shrinks"):
                findings.append({"kind": verdict, "load": b["load"],
                                 "detail": f"{a['load']} {gain:+.2f}% alone, {got:+.2f}% in {b['load']} "
                                           f"({got_low:+.2f} to {got_high:+.2f}): {why}"})
    return {"schema": DIVERGE_SCHEMA, "share": share,
            "metrics": {"isolated": isolated.get("metric"), "decode": decode.get("metric")},
            "rows": rows, "findings": findings,
            "ok": all(r["verdict"] == "transfers" for r in rows)}


# --- negative controls ----------------------------------------------------


def _control_doc(*series):
    return {"better": "higher", "loads": [{"load": f"load-{i}", "pairs": pairs}
                                          for i, pairs in enumerate(series)]}


def _controls(tool):
    """``(case, expected outcome, report)`` per control. "ok" marks the honest case."""
    wins = [[100.0 + i % 3, 110.0 + i % 2] for i in range(8)]
    coin = [[100.0, 103.0], [100.0, 97.0]] * 4
    drift = [[100.0 + 2 * i, 101.0 + 2 * i] for i in range(8)]
    if tool == "spc":
        steady = [101.0, 99.0] * 4  # center 100, sigma 1.77
        return [(name, expected, spc(base + tail, baseline=8)) for name, expected, base, tail in (
            ("steady series", "ok", steady, steady),
            ("one spike", "we1", steady, [106.0]),
            ("two far points", "we2", steady, [104.0, 100.0, 104.0]),
            ("four shifted points", "we3", steady, [102.0, 102.0, 100.0, 102.0, 102.0]),
            ("small lasting shift", "we4", steady, [100.5] * 8),
            ("jump inside the limits", "mr", steady, [96.0, 104.0]),
            ("shift off a flat baseline", "we1", [100.0] * 8, [100.1]))]
    if tool == "abab":
        return [("clear gain", "b-better", abab(_control_doc(wins))),
                ("clear loss", "b-worse", abab(_control_doc([p[::-1] for p in wins]))),
                ("coin flip", "noise", abab(_control_doc(coin))),
                ("steady drift, equal arms", "drift", abab(_control_doc(drift)))]
    if tool == "moe-prune-audit":
        from . import moe_prune_audit as mpa  # local: the module imports _number from here

        def arm(name, home, *cells):
            return {"arm": name, "home": home, "cells": list(cells)}

        def cell(domain, prompts, solved, **extra):
            return {"domain": domain, "prompts": prompts, "solved": solved, **extra}

        def receipt(*arms, model="control cartridge", calibration=None):
            out = {"model": model, "prov": "demo", "domains": ["sql", "math", "rust"], "arms": list(arms)}
            if calibration is not None:
                out["calibration"] = calibration
            return out
        clean = receipt(arm("cartridge", "sql",
                            cell("sql", 24, 20, think_loop=1),
                            cell("math", 24, 17, think_loop=1),
                            cell("rust", 16, 12, think_loop=1)))
        loops = receipt(arm("cartridge", "sql",
                            cell("sql", 24, 20, think_loop=1),
                            cell("math", 24, 17, think_loop=20),
                            cell("rust", 16, 12, think_loop=1)))
        drop = receipt(arm("cartridge", "sql",
                           cell("sql", 24, 20),
                           cell("math", 24, 0, chance=25),
                           cell("rust", 16, 12)))
        offset = receipt(arm("cartridge", "sql",
                             cell("sql", 60, 43, solved_cal=56),
                             cell("math", 60, 40, solved_cal=44),
                             cell("rust", 16, 12)),
                         calibration={"donor_prompts": 20, "method": "mean donor logit offset", "shipped": True})
        uncounted = receipt(arm("cartridge", "sql",
                                cell("sql", 24, 20),
                                cell("math", 24, 17),
                                cell("rust", 16, 12)),
                            calibration={"donor_prompts": 20, "method": "mean donor logit offset", "shipped": False})
        return [("clean cartridge", "ok", mpa.analyze(clean)),
                ("OOD <think> loops", "ood-think-loop", mpa.analyze(loops)),
                ("off-diagonal collapse to chance", "off-diagonal-drop", mpa.analyze(drop)),
                ("at-chance off-domain score", "at-chance", mpa.analyze(drop)),
                ("calibration-dependent headline", "calibration-dependent", mpa.analyze(offset)),
                ("no <think> counts recorded", "think-unmeasured", mpa.analyze(uncounted)),
                ("calibration declared, never measured", "cal-unmeasured", mpa.analyze(uncounted))]
    mostly = ([[100.0, 110.0]] * 7 + [[100.0, 90.0]] * 3) * 4
    return [("clear gain on four loads", "ok", race_audit([_control_doc(wins, wins, wins, wins)])),
            ("coin flip on one load", "race", race_audit([_control_doc(wins, wins, wins, coin)])),
            ("steady drift, equal arms", "race", race_audit([_control_doc(drift, drift, drift, drift)])),
            ("loss on one load", "rejected",
             race_audit([_control_doc(wins, wins, wins, [p[::-1] for p in wins])])),
            ("30% flips", "flips", race_audit([_control_doc(wins, wins, wins, mostly)])),
            ("two loads", "too-few-loads", race_audit([_control_doc(wins, wins)]))]


def negative_control(tool):
    """`coreglass/negative-control/v1`: run the tool's known-bad and honest inputs through it."""
    cases = []
    for name, expected, report in _controls(tool):
        if tool == "abab":
            got = [row["verdict"] for row in report["loads"]]
        else:
            got = sorted({f["kind"] for f in report["findings"]}) or ["ok"]
        cases.append({"case": name, "expected": expected, "got": got, "gate_caught": expected in got})
    return {"schema": CONTROL_SCHEMA, "tool": tool, "cases": cases, "ok": all(c["gate_caught"] for c in cases)}


# --- planted-error selftest -----------------------------------------------

def _with_b(doc, fn, only_load=None):
    """The same receipt with B's numbers passed through `fn` (on `only_load`, or every load)."""
    loads = []
    for entry in doc["loads"]:
        mutate = only_load is None or entry["load"] == only_load
        loads.append({"load": entry["load"], "pairs": [[a, fn(b) if mutate else b]
                                                       for a, b in entry["pairs"]]})
    return {**doc, "loads": loads}


def _race_kinds(report):
    return sorted({f["kind"] for f in report["findings"]}) or ["ok"]


def abab_selftest(seed=20261224):
    """``coreglass/abab-selftest/v1``: plant errors in an honest run and check the gates find them (Workbook #355).

    ``--negative-control`` replays fixed synthetic cases. This selftest instead takes a real-shaped honest
    run — a seeded B that is genuinely 8% better with per-run noise — and writes fresh errors into it:
    B-regressions at several magnitudes, one confined to a single load, and an equal-arm drift confound.
    Each planted copy goes through the real ``abab`` and ``race_audit`` code, so a regression that a gate
    change silently stopped catching fails here. The unplanted copy must stay clean in the same run.
    """
    rng = random.Random(seed)
    loads = [{"load": f"load-{i}", "pairs": [[round(100.0 + rng.uniform(-2, 2), 3),
                                              round(108.0 + rng.uniform(-2, 2), 3)]
                                             for _ in range(8)]}
             for i in range(4)]
    honest = {"better": "higher", "metric": "tok_per_s", "loads": loads}

    cases = []
    race = race_audit([honest])
    cases.append({"case": "honest run (no planted error)", "planted": None, "tool": "race-audit",
                  "expected": "ok", "got": _race_kinds(race)})

    for drop, where, expected in ((0.15, None, "rejected"), (0.20, "load-3", "rejected"),
                                  (0.05, None, "ok")):
        planted = _with_b(honest, lambda b, d=drop: round(b * (1 - d), 3), only_load=where)
        scope = where or "every load"
        r = race_audit([planted])
        cases.append({"case": f"planted -{drop:.0%} B on {scope}", "planted": {"loss_pct": drop * 100,
                                                                               "load": where},
                      "tool": "race-audit", "expected": expected, "got": _race_kinds(r)})
        a = abab(planted)
        verdicts = sorted({row["verdict"] for row in a["loads"]})
        # A planted regression that does not flip the ordering is expected to stay "b-better":
        # the gate judges which arm won, not what B's numbers were before planting.
        expected_abab = "b-worse" if expected == "rejected" else "b-better"
        cases.append({"case": f"planted -{drop:.0%} B on {scope} (abab)", "planted": {"loss_pct": drop * 100,
                                                                                      "load": where},
                      "tool": "abab", "expected": expected_abab, "got": verdicts})
        if expected == "ok":
            # Clean means that no load says otherwise. A load too close to call is honest here.
            cases[-1]["allowed"] = ["b-better", "noise"]

    # Equal-arm drift: B's edge is real but tiny next to a +8%/run trend, so the paired
    # comparison must say drift, not a win. A verdict of "b-better" here would be the gate
    # crediting drift to the candidate.
    drifted = {"better": "higher", "metric": "tok_per_s",
               "loads": [{"load": entry["load"],
                          "pairs": [[round(100.0 + 8 * i + rng.uniform(-0.5, 0.5), 3),
                                     round(101.0 + 8 * i + rng.uniform(-0.5, 0.5), 3)]
                                    for i, _ in enumerate(entry["pairs"])]}
                         for entry in honest["loads"]]}
    cases.append({"case": "planted equal-arm drift +8/run", "planted": {"drift_per_run": 8},
                  "tool": "race-audit", "expected": "race", "got": _race_kinds(race_audit([drifted]))})
    a = abab(drifted)
    cases.append({"case": "planted equal-arm drift +8/run (abab)", "planted": {"drift_per_run": 8},
                  "tool": "abab", "expected": "drift",
                  "got": sorted({row["verdict"] for row in a["loads"]})})

    for case in cases:
        case["gate_caught"] = case["expected"] in case["got"] and set(case["got"]) <= set(case.get("allowed", case["got"]))
    return {"schema": SELFTEST_SCHEMA, "tool": "abab", "seed": seed, "cases": cases,
            "ok": all(c["gate_caught"] for c in cases)}


def _selftest_text(r):
    lines = [f"abab selftest (seed {r['seed']}): {'ok' if r['ok'] else 'FAILED'} — planted errors through "
             f"the real abab and race-audit code"]
    for c in r["cases"]:
        planted = c["planted"] or {}
        what = ", ".join(f"{k}={v}" for k, v in planted.items()) or "none"
        lines.append(f"  {c['case']} [{c['tool']}, planted: {what}]: expected {c['expected']}, "
                     f"got {', '.join(c['got'])}, gate_caught: {str(c['gate_caught']).lower()}")
    return lines


# --- text -----------------------------------------------------------------


def _spc_text(r):
    unit = f" {r['metric']}" if r["metric"] else ""
    lines = [f"spc: {r['n']} points, limits from the first {r['baseline_n']}",
             f"  center {r['center']:.6g}{unit}, sigma {r['sigma']:.4g}, limits {r['lcl']:.6g} to {r['ucl']:.6g}"]
    if r["threshold"]:
        pct = f" ({r['threshold']['pct']:.2f}%)" if r["threshold"]["pct"] is not None else ""
        lines.append(f"  a new run differs from this center only beyond {r['threshold']['abs']:.4g}{unit}{pct}")
    else:
        lines.append("  noise threshold: not measurable, the baseline has zero spread")
    lines += [f"  FINDING {f['kind']} at point {f['index']} ({f['value']:.6g}, {f['side']}): {f['detail']}"
              for f in r["findings"]]
    return lines


def _abab_text(r):
    lines = [f"abab: {r['metric'] or 'metric'}, {r['better']} is better, {r['prov']}"]
    for row in r["loads"]:
        pct = f" ({row['gain_pct']:+.2f}%)" if row["gain_pct"] is not None else ""
        lines.append(f"  {row['load']}: {row['verdict']}, {len(row['pairs'])} pairs, A {row['a_mean']:.6g}, "
                     f"B {row['b_mean']:.6g}, gain {row['gain']:+.4g}{pct}")
        for label, key in (("previous", "gain_vs_previous_a"), ("next", "gain_vs_next_a")):
            lo, hi = row[key]["ci95"]
            lines.append(f"    vs {label} A: {row[key]['mean']:+.4g}, 95% interval {lo:+.4g} to {hi:+.4g}")
        lines.append(f"    drift per run: {row['drift_per_run']:+.4g}")
    return lines


def _race_text(r):
    lines = [f"race-audit: {r['decision']}, {len(r['loads'])} loads, threshold {r['threshold']:g}, "
             f"flip budget {r['flip_budget']:g}"]
    lines += [f"  {row['load']}: {row['decision']}, B wins {row['wins']:g} of {row['n']}, "
              f"95% interval {row['ci95'][0]:.2f}-{row['ci95'][1]:.2f}, {row['flips']} flips" for row in r["loads"]]
    lines += [f"  FINDING {f['kind']}{' on ' + f['load'] if f['load'] else ''}: {f['detail']}"
              for f in r["findings"]]
    return lines


def _diverge_text(r):
    share = f", kernel share {100 * r['share']:g}%" if r["share"] is not None else ""
    lines = [f"race-diverge: {'the isolated result holds' if r['ok'] else 'not confirmed in the whole decode'}{share}"]
    for row in r["rows"]:
        a, b = row["isolated_ci95_pct"], row["decode_ci95_pct"]
        predicted = row["predicted_decode_gain_pct"]
        lines.append(f"  {row['isolated']} -> {row['decode']}: {row['verdict']}, "
                     f"alone {row['isolated_gain_pct']:+.2f}% ({a[0]:+.2f} to {a[1]:+.2f}), "
                     f"decode {row['decode_gain_pct']:+.2f}% ({b[0]:+.2f} to {b[1]:+.2f})"
                     + (f", predicted {predicted:+.2f}%" if predicted is not None else ""))
        lines.append(f"    {row['why']}")
    return lines


def _control_text(r):
    return [f"negative control for {r['tool']}: {'ok' if r['ok'] else 'FAILED'}"] + [
        f"  {c['case']}: expected {c['expected']}, got {', '.join(c['got'])}, "
        f"gate_caught: {str(c['gate_caught']).lower()}" for c in r["cases"]]


def _abab_stop_text(r):
    lines = [f"abab-stop: {'stop' if r['stop'] else 'keep running'}, {r['pairs_per_load']} pairs per load, "
             f"{r['runs_full_budget']} runs at the full budget vs {r['runs_stopped']} stopped"
             + (f" ({r['runs_saved_pct']}% saved)" if r["runs_saved_pct"] else "")]
    for row in r["loads"]:
        need = f", needs {row['pairs_needed']} pairs" if row.get("pairs_needed") is not None else ""
        lines.append(f"  {row['load']}: {row['verdict']}, stop: {str(row['stop']).lower()}{need}")
    lines += [f"  FINDING {f['kind']}{' on ' + f['load'] if f['load'] else ''}: {f['detail']}"
              for f in r["findings"]]
    return lines


def text(report):
    lines = {SPC_SCHEMA: _spc_text, ABAB_SCHEMA: _abab_text, RACE_SCHEMA: _race_text,
             DIVERGE_SCHEMA: _diverge_text, ABAB_STOP_SCHEMA: _abab_stop_text,
             CONTROL_SCHEMA: _control_text, SELFTEST_SCHEMA: _selftest_text}[report["schema"]](report)
    if report.get("findings") == [] and report["schema"] != DIVERGE_SCHEMA:
        lines.append("  no findings")
    return "\n".join(lines)
