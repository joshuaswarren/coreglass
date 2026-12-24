"""Training and eval health checks over one JSON receipt (`coreglass train-health`, Workbook #303/#304).

The receipt holds one or more of these sections:

* ``run``: goodput is active time / wall time. Achieved compute is ``6 * N * D`` FLOPs for N active
  parameters and D tokens, an estimate that leaves attention out. MFU divides it by the hardware peak.
* ``checkpoint_losses``: per-document loss at successive checkpoints. A document that drops 5% or more
  beyond its category median in one step was probably in the training data read during that step.
* ``responses``: how many responses open ``<think>`` and never close it, and how many of those are
  summarized-thinking heartbeats (WB #354) — a periodic refresh that the sampler cut, not a template
  failure. A counter, not a gate.
* ``scores``: is a score change larger than the spread of repeat runs of the reference model?

Clean-room: written from the published definitions, standard library only.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from .repeatability import T95, _number

SCHEMA = "coreglass/train-health/v1"
DROP_ALERT = 0.05
MIN_CATEGORY = 3  # with one or two documents, the median hides the drop it should reveal
HEARTBEAT_MIN_PAIRS = 2  # one closed pair is a plain answer with thinking; two or more is the heartbeat rhythm
_COMPUTE = ("tokens", "active_params", "gpus", "peak_flops_per_gpu")
_TAG = re.compile(r"</?think>")


def _expect(value, kind, where, what):
    if not isinstance(value, kind):
        raise ValueError(f"{where}: expected {what}")  # noqa: TRY004 - the CLI reports ValueError as bad input
    return value


def _object(doc, where):
    return _expect(doc, dict, where, "an object")


def _rows(doc, key, where):
    rows = _object(doc, where).get(key)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{where}.{key}: expected a non-empty list")
    return rows


def _positive(value, where):
    if _number(value, where) <= 0:
        raise ValueError(f"{where}: expected a number above 0, got {value!r}")
    return float(value)


def goodput(run):
    _object(run, "run")
    wall, active = (_positive(run.get(k), f"run.{k}") for k in ("wall_s", "active_s"))
    if active > wall:
        raise ValueError(f"run.active_s ({active:g}) is longer than run.wall_s ({wall:g})")
    out = {"goodput": active / wall, "flops_per_gpu_wall": None, "flops_per_gpu_active": None,
           "mfu_wall": None, "mfu_active": None, "findings": []}
    if any(k in run for k in _COMPUTE):
        tokens, params, gpus, peak = (_positive(run.get(k), f"run.{k}") for k in _COMPUTE)
        per_gpu = 6 * params * tokens / gpus
        for name, seconds in (("wall", wall), ("active", active)):
            out[f"flops_per_gpu_{name}"] = per_gpu / seconds
            out[f"mfu_{name}"] = per_gpu / seconds / peak
        if out["mfu_active"] > 1:
            out["findings"].append({
                "kind": "mfu-over-peak",
                "detail": f"MFU {out['mfu_active']:.1%} is above the hardware peak, so an input is wrong; "
                          "for a mixture of experts, active_params is not the total parameter count"})
    return out


def loss_drops(doc):
    names, categories, losses = [], defaultdict(list), []
    for i, row in enumerate(_rows(doc, "docs", "checkpoint_losses")):
        where = f"checkpoint_losses.docs[{i}]"
        name, category = (_expect(_object(row, where).get(key), str, f"{where}.{key}", "a string")
                          for key in ("id", "category"))
        names.append(name)
        categories[category].append(i)
        losses.append([None if v is None else _positive(v, f"{where}.losses[{k}]")
                       for k, v in enumerate(_rows(row, "losses", where))])
    if len(set(names)) < len(names):
        raise ValueError("checkpoint_losses.docs: document ids must be unique")
    if len({len(row) for row in losses}) > 1:
        raise ValueError("checkpoint_losses.docs: every document needs one loss per checkpoint; use null for a gap")
    # Consecutive checkpoints only: the drop fades again within a few checkpoints.
    steps = [[None if None in pair else pair[1] / pair[0] - 1 for pair in pairwise(row)] for row in losses]

    findings, compared, not_measured = [], 0, set()
    for category, members in categories.items():
        for step in range(len(steps[0])):
            change = {i: steps[i][step] for i in members if steps[i][step] is not None}
            if len(change) < MIN_CATEGORY:
                not_measured.add(category)
                continue
            compared += len(change)
            # shortcut: contamination of half a category moves this median and hides itself; then use a clean control set
            median = statistics.median(change.values())
            for i, value in change.items():
                if value - median <= -DROP_ALERT + 1e-9:
                    findings.append({
                        "kind": "loss-drop", "doc": names[i], "category": category, "checkpoint": step + 1,
                        "change_pct": 100 * value, "category_median_pct": 100 * median,
                        "excess_pct": 100 * (value - median),
                        "detail": f"{names[i]} ({category}) changed {value:+.1%} at checkpoint {step + 1}, its category "
                                  f"{median:+.1%}; check the training data for overlapping text"})
    if not compared:
        raise ValueError(f"checkpoint_losses: nothing to compare; a category needs {MIN_CATEGORY} or more documents "
                         "with losses at two consecutive checkpoints")
    return {"docs": len(names), "checkpoints": len(losses[0]), "compared": compared,
            "not_measured": sorted(not_measured), "findings": findings}


def think_closure(doc):
    """WB #354 probe: a summarized-thinking heartbeat masquerades as unclosed thinking.

    A summarizing engine reopens ``<think>`` per periodic segment refresh, and a
    sampler window or token cap can cut the response before the last heartbeat closes.
    The text then ends on an open tag — the unclosed counter reads it as a template
    failure, which it is not. Two or more closed ``<think>…</think>`` pairs behind a
    trailing open is that rhythm (one closed pair is a plain answer with thinking), so
    the probe counts such texts in ``heartbeat`` and reports the unclosed rate both
    ways. A counter, not a gate."""
    rows = _rows(doc, "texts", "responses")
    in_prompt = _expect(doc.get("think_in_prompt", False), bool, "responses.think_in_prompt", "true or false")
    thinking = unclosed = at_limit = heartbeat = 0
    for i, row in enumerate(rows):
        row = {"text": row} if isinstance(row, str) else _object(row, f"responses.texts[{i}]")
        tags = _TAG.findall(_expect(row.get("text"), str, f"responses.texts[{i}].text", "a string"))
        if tags[:1] == ["</think>"] and not in_prompt:
            raise ValueError(f"responses.texts[{i}] closes a think tag that it did not open. If the chat template "
                             "opens it, set think_in_prompt to true")
        if in_prompt or tags:
            thinking += 1
            if tags[-1:] != ["</think>"]:
                unclosed += 1
                at_limit += row.get("finish_reason") == "length"
                heartbeat += (tags.count("</think>") >= HEARTBEAT_MIN_PAIRS
                              and row.get("finish_reason") == "length")
    real = unclosed - heartbeat
    return {"responses": len(rows), "thinking": thinking, "unclosed": unclosed, "unclosed_at_limit": at_limit,
            "heartbeat": heartbeat, "unclosed_excluding_heartbeat": real,
            "rate": unclosed / thinking if thinking else None,
            "rate_excluding_heartbeat": real / thinking if thinking else None, "findings": []}


def noise_floor(doc):
    ref, cand = ([_number(v, f"scores.{key}[{i}]") for i, v in enumerate(_rows(doc, key, "scores"))]
                 for key in ("reference", "candidate"))
    if doc.get("better") not in ("higher", "lower"):
        raise ValueError(f'scores.better must be "higher" or "lower", got {doc.get("better")!r}')
    if len(ref) < 2:
        raise ValueError("scores.reference: need 2 or more runs of the unchanged model to measure its noise")
    sigma = statistics.stdev(ref)
    delta = statistics.fmean(cand) - statistics.fmean(ref)
    # 95% interval for a difference of means, with the candidate's run noise taken from the reference.
    floor = T95[min(len(ref) - 1, len(T95)) - 1] * sigma * math.sqrt(1 / len(ref) + 1 / len(cand))
    findings = []
    if not sigma:
        verdict = "not-measured"
        findings.append({"kind": "noise-not-measured",
                         "detail": "all reference runs scored the same, so they do not show the run-to-run noise"})
    elif abs(delta) <= floor:
        verdict = "inside-noise"
        findings.append({"kind": verdict,
                         "detail": f"a change of {delta:+.4g} is within the noise floor of {floor:.4g}. It shows neither "
                                   "a gain nor that nothing was lost; more reference runs lower the floor"})
    elif (delta > 0) == (doc["better"] == "higher"):
        verdict = "better"
    else:
        verdict = "worse"
        findings.append({"kind": verdict, "detail": f"a change of {delta:+.4g} is a real loss: the noise floor is "
                                                    f"{floor:.4g}"})
    return {"metric": doc.get("metric"), "better": doc["better"], "reference_runs": len(ref),
            "candidate_runs": len(cand), "reference_mean": statistics.fmean(ref), "reference_stdev": sigma,
            "reference_range": max(ref) - min(ref), "delta": delta, "floor": floor if sigma else None,
            "verdict": verdict, "findings": findings}


SECTIONS = {"run": goodput, "checkpoint_losses": loss_drops, "responses": think_closure, "scores": noise_floor}


def inspect(path):
    doc = _object(json.loads(Path(path).read_text(encoding="utf-8")), "receipt")
    unknown = set(doc) - set(SECTIONS) - {"schema"}
    if unknown or not set(doc) & set(SECTIONS):
        raise ValueError(f"expected one or more of the sections {', '.join(SECTIONS)}; "
                         f"got {', '.join(sorted(doc)) or 'none'}")
    report = {"schema": SCHEMA, **{name: check(doc[name]) for name, check in SECTIONS.items() if name in doc}}
    report["ok"] = not any(report[name]["findings"] for name in SECTIONS if name in report)
    return report


def describe(report):
    lines = []
    if r := report.get("run"):
        line = f"goodput {r['goodput']:.1%}"
        if r["mfu_wall"] is not None:
            line += (f"; {r['flops_per_gpu_active'] / 1e12:.4g} TFLOP/s per GPU active, MFU {r['mfu_active']:.1%} active, "
                     f"{r['mfu_wall']:.1%} wall (6ND estimate)")
        lines.append(line)
    if r := report.get("checkpoint_losses"):
        lines.append(f"loss drops: {len(r['findings']) or 'none'} in {r['compared']} comparisons, "
                     f"{r['docs']} documents, {r['checkpoints']} checkpoints")
        if r["not_measured"]:
            lines.append(f"  not fully measured, under {MIN_CATEGORY} documents at a step: {', '.join(r['not_measured'])}")
    if r := report.get("responses"):
        lines.append("unclosed <think>: not measured, no response opens one" if r["rate"] is None else
                     f"unclosed <think>: {r['unclosed']} of {r['thinking']} ({r['rate']:.1%}), "
                     f"{r['unclosed_at_limit']} of them cut off at the token limit")
        if r["heartbeat"]:
            lines.append(f"  {r['heartbeat']} of the unclosed are summarized-thinking heartbeats "
                         f"(WB #354): {r['rate_excluding_heartbeat']:.1%} excluding them")
    if r := report.get("scores"):
        floor = "not measured" if r["floor"] is None else f"{r['floor']:.4g}"
        lines.append(f"{r['metric'] or 'score'}: {r['verdict']}, change {r['delta']:+.4g}, noise floor {floor} from "
                     f"{r['reference_runs']} reference runs")
    lines += [f"  FINDING {f['kind']}: {f['detail']}" for name in SECTIONS if name in report
              for f in report[name]["findings"]]
    return "\n".join(lines)
