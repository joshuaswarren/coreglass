"""batch-parity: does a stream decode the same in a mixed batch as it does alone? (Workbook #332)

A mixed batch is one whose members change while it runs: a stream joins while others decode, a stream
finishes and leaves, a long prompt is prefilled among decoders. Each change is a boundary for the streams
that keep decoding, and it is where a batched engine breaks: a freed slot keeps stale state, pages are
repacked, a cache is written again in another format.

The receipt gives each stream twice, alone and in a batch, as token ids and optionally the logprob of each
token, and the batch step of each token. The gate:

* compares tokens exactly, and logprobs against a tolerance when one is given. No tolerance is assumed.
* places each token: at a boundary (the other members of the batch changed at this token, or the stream
  entered a batch that was already running), in a steady batch, or alone in the batch.
* reports the largest logprob change in each of the three places. Up to the first token that differs, both
  runs have the same context, so every change there is the engine's.
* refuses to pass a receipt in which no stream decoded across a join, or none across a leave.
* counts the times a stream that decoded alone got company, and the times it was left alone again. An engine
  that runs a lone stream on another path (speculative decode, a one-row kernel) switches paths there.

A second solo run of a stream (``again``) is the control: when two solo runs differ, a difference in the
batch says nothing about batching. Standard library only.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

from .bench_receipt import _keys, _text, _unique
from .repeatability import _number

SCHEMA = "coreglass/batch-parity/v1"
REPORT_SCHEMA = "coreglass/batch-parity-report/v1"
PLACES = ("boundary", "steady", "alone")


def _n(count, noun):
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _run(row, where):
    """(tokens, logprobs or None) of one run. A logprob that is not finite stays in as NaN or infinity."""
    tokens, logprobs = row["tokens"], row.get("logprobs")
    if not isinstance(tokens, list) or not tokens or any(type(t) is not int for t in tokens):
        raise ValueError(f"{where}.tokens: expected a non-empty list of token ids")
    if logprobs is not None and (not isinstance(logprobs, list) or len(logprobs) != len(tokens)
                                 or any(type(x) not in (int, float) for x in logprobs)):
        raise ValueError(f"{where}.logprobs: expected one number for each token")
    return tokens, logprobs


def compare(solo, batch, tol):
    """(first difference or None, logprob change of each token before the first token that differs).

    A difference is {"kind": token|length|logprob, "index": i, ...}. A change that is not finite is None, and it
    is a difference under any tolerance.
    """
    (a_tokens, a_lp), (b_tokens, b_lp) = solo, batch
    shared = min(len(a_tokens), len(b_tokens))
    same = next((i for i in range(shared) if a_tokens[i] != b_tokens[i]), shared)
    changes = [abs(b_lp[i] - a_lp[i]) for i in range(same)] if a_lp is not None and b_lp is not None else []
    changes = [c if math.isfinite(c) else None for c in changes]
    for i, change in enumerate(changes):
        if change is None or (tol is not None and change > tol):
            return {"kind": "logprob", "index": i, "change": change}, changes
    if same < shared:
        return {"kind": "token", "index": same, "solo": a_tokens[same], "batch": b_tokens[same]}, changes
    if len(a_tokens) != len(b_tokens):
        return {"kind": "length", "index": shared, "solo": len(a_tokens), "batch": len(b_tokens)}, changes
    return None, changes


def _steps(row, where, count):
    """Batch step of each token: `steps`, or one token per step from `start`."""
    if ("steps" in row) == ("start" in row):
        raise ValueError(f"{where}: give start, or steps for a stream that does not make one token per step")
    steps = row.get("steps")
    if "start" in row:
        steps = [row["start"] + i for i in range(count)] if type(row["start"]) is int else None
    if (not isinstance(steps, list) or len(steps) != count or any(type(s) is not int for s in steps) or steps[0] < 0
            or sorted(steps) != steps):
        raise ValueError(f"{where}: expected a whole start of 0 or more, or one rising step for each token")
    joined = row.get("joined", steps[0])
    if type(joined) is not int or not 0 <= joined <= steps[0]:
        raise ValueError(f"{where}.joined: expected a whole step from 0 to the stream's first token")
    return steps, joined


def place(me, steps, spans):
    """Where each token of `me` falls, and one more entry for the step after its last token.

    Each entry is (place, joined, left, others): the streams that joined or left the batch at this token, and how
    many others are in it. At the first token, `joined` lists the streams that were already running.
    """
    out, before = [], None
    for i, step in enumerate([*steps, steps[-1] + 1]):
        now = {o for o, (first, last) in spans.items() if o != me and first <= step <= last}
        if i == 0:
            joined, left = sorted(o for o in now if spans[o][0] < spans[me][0]), []
        else:
            joined, left = sorted(now - before), sorted(before - now)
        out.append(("boundary" if joined or left else "steady" if now else "alone", joined, left, len(now)))
        before = now
    return out


def _where(places, index, steps):
    kind, joined, left, _ = places[index]
    if kind == "alone":
        return "with no other stream in the batch: the two runs differ without batching"
    if kind == "boundary":
        if index == 0:
            return f"as it entered a running batch ({', '.join(joined)})"
        return "as " + " and ".join(f"{', '.join(names)} {verb}" for names, verb in ((joined, "joined"), (left, "left"))
                                    if names)
    last = max((i for i in range(index) if places[i][0] == "boundary"), default=None)
    if last is None:
        return "in a batch whose members had not changed since it started"
    return f"{_n(index - last, 'token')} after the batch last changed, at step {steps[last]}"


def _what(diff):
    if diff["kind"] == "token":
        return f"token {diff['index']} differs (solo {diff['solo']}, batch {diff['batch']})"
    if diff["kind"] == "length":
        return f"{_n(diff['batch'], 'token')} in the batch and {diff['solo']} alone, the same up to there"
    if diff["change"] is None:
        return f"the logprob of token {diff['index']} is not a finite number"
    return f"the logprob of token {diff['index']} moves by {diff['change']:.3g} nats"


def check(doc, *, tol=None):
    _keys(doc, "receipt", ("schema", "engine", "solo", "batches"), ("tolerance_nats",))
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    _text(doc["engine"], "engine")
    if tol is None and "tolerance_nats" in doc:
        tol = doc["tolerance_nats"]
    if tol is not None and _number(tol, "tolerance_nats") < 0:
        raise ValueError("tolerance_nats: expected 0 or more")
    solos, findings, repeats = {}, [], 0
    for i, row in enumerate(_unique(doc["solo"], "solo")):
        where = f"solo[{i}]"
        _keys(row, where, ("id", "tokens"), ("logprobs", "again"))
        solos[row["id"]] = _run(row, where)
        if "again" in row:
            _keys(row["again"], f"{where}.again", ("tokens",), ("logprobs",))
            repeats += 1
            diff, _ = compare(solos[row["id"]], _run(row["again"], f"{where}.again"), tol)
            if diff:
                findings.append({"kind": "solo-unstable", "stream": row["id"],
                                 "detail": f"solo {row['id']}: two solo runs differ at token {diff['index']} "
                                           f"({diff['kind']}); a difference in the batch says nothing about batching"})
    drift = {p: {"tokens": 0, "max_abs": None} for p in PLACES}
    crossed = {"join": 0, "leave": 0, "entry": 0, "from_alone": 0, "to_alone": 0}
    batches, exact, total, sizes = [], 0, 0, set()
    for b, batch in enumerate(_unique(doc["batches"], "batches")):
        _keys(batch, f"batches[{b}]", ("id", "streams"))
        runs, spans = {}, {}
        for s, row in enumerate(_unique(batch["streams"], f"batches[{b}].streams")):
            where = f"batches[{b}].streams[{s}]"
            _keys(row, where, ("id", "tokens"), ("logprobs", "solo", "start", "steps", "joined", "mode"))
            if row.get("solo", row["id"]) not in solos:
                raise ValueError(f"{where}: no solo run {row.get('solo', row['id'])!r}")
            run = _run(row, where)
            steps, joined = _steps(row, where, len(run[0]))
            runs[row["id"]], spans[row["id"]] = (row.get("solo", row["id"]), run, steps), (joined, steps[-1])
        streams = []
        for name, (solo, run, steps) in runs.items():
            places = place(name, steps, spans)
            diff, changes = compare(solos[solo], run, tol)
            for (kind, *_), change in zip(places, changes, strict=False):
                if change is not None:
                    drift[kind]["tokens"] += 1
                    drift[kind]["max_abs"] = max(drift[kind]["max_abs"] or 0.0, change)
            sizes.update(others + 1 for *_, others in places[:-1])
            mid = list(pairwise(places[:-1]))  # (the token before, this token), from the second token on
            crossings = {"join": sum(bool(now[1]) for _, now in mid), "leave": sum(bool(now[2]) for _, now in mid),
                         "entry": int(places[0][0] == "boundary"),
                         "from_alone": sum(not was[3] and now[3] > 0 for was, now in mid),
                         "to_alone": sum(was[3] > 0 and not now[3] for was, now in mid)}
            for key, n in crossings.items():
                crossed[key] += n
            total, exact = total + 1, exact + (diff is None)
            if diff:
                # A stream that stopped early made that choice at the step after its last token.
                diff.update(place=places[diff["index"]][0], step=[*steps, steps[-1] + 1][diff["index"]])
                findings.append({"kind": f"{diff['kind']}-mismatch", "batch": batch["id"], "stream": name,
                                 "detail": f"{batch['id']}/{name}: {_what(diff)}, at step {diff['step']}, "
                                           f"{_where(places, diff['index'], steps)}"})
            streams.append({"id": name, "solo": solo, "tokens_solo": len(solos[solo][0]), "tokens_batch": len(run[0]),
                            "crossings": crossings, "difference": diff,
                            "max_abs_change": max((c for c in changes if c is not None), default=None)})
        modes = sorted({_text(row["mode"], "mode") for row in batch["streams"] if "mode" in row})
        batches.append({"id": batch["id"], "modes": modes, "streams": streams})
    for key, verb in (("join", "joined"), ("leave", "left")):
        if not crossed[key]:
            findings.append({"kind": f"no-{key}", "detail": f"no stream kept decoding while another {verb} the batch: "
                                                            f"parity across a {key} is not shown"})
    return {"schema": REPORT_SCHEMA, "prov": "measured", "engine": doc["engine"], "tolerance_nats": tol,
            "streams": total, "exact": exact, "solo_repeats": repeats, "crossings": crossed,
            "batch_sizes": sorted(sizes), "drift": drift,
            "batches": batches, "findings": findings, "ok": not findings}


def inspect(path, *, tol=None):
    return check(json.loads(Path(path).read_text(encoding="utf-8")), tol=tol)


def describe(report):
    crossed, drift = report["crossings"], report["drift"]
    sizes = ", ".join(map(str, report["batch_sizes"]))
    lines = [f"{report['engine']}: {report['exact']} of {report['streams']} batched streams match their solo run",
             (f"  they decoded across {_n(crossed['join'], 'join')} and {_n(crossed['leave'], 'leave')}, in batches of "
              f"{sizes}; {crossed['entry']} entered a running batch"),
             (f"  switches from decoding alone to sharing the batch: {crossed['from_alone']}; from sharing to "
              f"alone: {crossed['to_alone']}")]
    mixed = [f"{b['id']} ({', '.join(b['modes'])})" for b in report["batches"] if len(b["modes"]) > 1]
    if mixed:
        lines.append("  sampling modes mixed in one batch: " + "; ".join(mixed))
    if any(d["max_abs"] is not None for d in drift.values()):
        gate = ("not gated: no tolerance given" if report["tolerance_nats"] is None
                else f"tolerance {report['tolerance_nats']:g}")
        lines.append("  largest logprob change in nats, " + gate + ": " + ", ".join(
            f"{place} " + ("not captured" if drift[place]["max_abs"] is None
                           else f"{drift[place]['max_abs']:.3g} over {_n(drift[place]['tokens'], 'token')}")
            for place in PLACES))
    else:
        lines.append("  logprobs not captured: token ids only")
    if not report["solo_repeats"]:
        lines.append("  no second solo run: whether the engine repeats itself alone is not shown")
    return "\n".join(lines + [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]])
