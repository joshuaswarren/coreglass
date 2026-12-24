"""fused-pass: how many next-round drafts can one self-speculative pass carry? (Workbook #328)

FuseSpec (arXiv 2612.37709) verifies a proposal of B tokens and drafts the next proposal from M likely
prefixes in the same target pass, so one pass holds ``requests * B * (1 + M)`` rows. While the pass is
bound by memory, more rows cost little. Past the ridge point every draft costs time, and a longer
acceptance length (tau) no longer means more tokens per second:

    tok/s = 1000 * tau / round_ms

A sweep holds one round time, and tau if it was measured, for each (M, requests, context). For each
request count and context the report gives

* the ridge: the last M whose round stays within ``RIDGE_PCT`` of the fastest round at a smaller M,
  the rule of ``guard spec-cliff``
* what each added draft costs. A step of ``FREE_PCT`` or less is free. A paid step that costs
  ``CLIFF_RATIO`` times the step before it or more is a cliff. A curve is flat, stairs (free and paid
  steps) or a ramp (every draft is paid).
* the M with the longest acceptance and the M with the most tokens per second.

A recurrent (Gated DeltaNet) layer needs its own state for each draft, because every draft starts from
another prefix. Attention layers share one KV cache between the drafts. So the state traffic grows with
drafts times requests, while all requests share one read of the weights.

``model_sweep`` builds the same sweep from a model header and a GPU profile. Its times are floors, and
it gives the time of the recurrent state apart.
"""

import contextlib
import itertools
import json
import math
import os
import signal
import statistics
import subprocess
from pathlib import Path

from . import guards, model_stats, roofline
from .repeatability import _number

SWEEP_SCHEMA = "coreglass/fused-pass-sweep/v1"
SCHEMA = "coreglass/fused-pass/v1"
DRAFTS = tuple(range(1, 9))
REQUESTS = tuple(range(1, 9))
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768)
PROPOSAL = 16  # rows in one proposal, as in the paper
RIDGE_PCT = round(100 * (guards.SPEC_VERIFY_CLIFF_RATIO - 1), 6)
FREE_PCT = 3.0
CLIFF_RATIO = 2.0


# --- reading a sweep --------------------------------------------------------


M_MAX = 1 << 16  # drafts in one pass. The gaps between the cells of a sweep are listed one by one


def _count(value, where, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{where}: expected a whole number of {minimum} or more, got {value!r}")
    return value


def _times(value, where):
    values = value if isinstance(value, list) else [value]
    if not values:
        raise ValueError(f"{where}: round_ms is empty")
    times = [_number(v, f"{where} round_ms") for v in values]
    if min(times) <= 0:
        raise ValueError(f"{where}: round_ms must be above 0")
    return times


def _cell(cell, where, proposal):
    if not isinstance(cell, dict):
        raise ValueError(f"{where}: expected an object")
    context = cell.get("context")
    if _count(cell.get("m"), f"{where} m") > M_MAX:
        raise ValueError(f"{where}: m {cell['m']} is more than the {M_MAX} drafts that a pass can have here")
    out = {"m": cell["m"], "b_req": _count(cell.get("b_req"), f"{where} b_req"),
           "context": None if context is None else _count(context, f"{where} context"),
           "bound": cell.get("bound"), "error": cell.get("error"), "times": None, "tau": None,
           "state_ms": None if cell.get("state_ms") is None else _number(cell["state_ms"], f"{where} state_ms")}
    if out["error"] is None:
        out["times"] = _times(cell.get("round_ms"), where)
    if cell.get("tau") is not None:
        out["tau"] = _number(cell["tau"], f"{where} tau")
        if not 0 < out["tau"] <= proposal + 1:  # a full proposal and the target's own next token
            raise ValueError(f"{where}: tau {out['tau']:g} is more than a pass over {proposal} proposed tokens can accept, "
                             "or not above 0")
    return out


def _sweep(doc, where):
    """A checked sweep: its cells by (context, b_req, m) and its autoregressive baselines by (context, b_req)."""
    if not isinstance(doc, dict) or doc.get("schema", SWEEP_SCHEMA) != SWEEP_SCHEMA:
        raise ValueError(f"{where}: expected a {SWEEP_SCHEMA} object")
    for key in ("device", "model"):
        if not isinstance(doc.get(key), str) or not doc[key].strip():
            raise ValueError(f"{where}: {key} is missing")
    if not isinstance(doc.get("cells"), list) or not doc["cells"]:
        raise ValueError(f'{where}: expected "cells": [{{"m": 1, "b_req": 1, "context": 1024, "round_ms": 4.2, "tau": 3.1}}]')
    proposal = _count(doc.get("proposal", PROPOSAL), f"{where} proposal")
    cells, baseline = {}, {}
    for i, raw in enumerate(doc["cells"]):
        cell = _cell(raw, f"{where} cells[{i}]", proposal)
        key = (cell["context"], cell["b_req"], cell["m"])
        if key in cells:
            raise ValueError(f"{where}: context {key[0]}, b_req {key[1]}, m {key[2]} appears twice")
        cells[key] = cell
    for i, raw in enumerate(doc.get("ar") or []):
        if not isinstance(raw, dict):
            raise ValueError(f"{where} ar[{i}]: expected an object")
        baseline[raw.get("context"), raw.get("b_req")] = str(raw["error"]) if raw.get("error") else statistics.median(
            _times(raw.get("round_ms"), f"{where} ar[{i}]"))
    recurrent = doc.get("recurrent_layers")
    return {"device": doc["device"], "model": doc["model"], "prov": doc.get("prov", "measured"), "proposal": proposal,
            "recurrent_layers": None if recurrent is None else _count(recurrent, f"{where} recurrent_layers", 0),
            "tau_from": doc.get("tau_from"), "assumptions": doc.get("assumptions") or [],
            "unmodeled": doc.get("unmodeled") or [], "cells": cells, "ar": baseline}


def load(path):
    """The sweeps of one file: a sweep object or a list of them."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return doc if isinstance(doc, list) else [doc]


# --- analysis ---------------------------------------------------------------


def _ridge(points, ridge_pct):
    """(last x whose time stays within ``ridge_pct`` of the fastest one before it, whether a later x crossed that)."""
    last, floor = points[0]
    for x, ms in points[1:]:
        if ms >= floor * (1 + ridge_pct / 100):
            return last, True
        last, floor = x, min(floor, ms)
    return last, False


def _step(before, after, free_pct):
    """The cost of one more draft: free, paid, or noise when the runs of both cells overlap."""
    ms = after["round_ms"] - before["round_ms"]
    pct = 100 * ms / before["round_ms"]
    repeated = min(len(before["times"]), len(after["times"])) > 1
    if repeated and min(after["times"]) <= max(before["times"]) and min(before["times"]) <= max(after["times"]):
        kind = "noise"
    else:
        kind = "free" if pct <= free_pct else "paid"
    return {"step_ms": ms, "step_pct": pct, "step": kind}


def _cliff(before, after):
    """A paid step of ``CLIFF_RATIO`` times the step before it or more. That step may be free, but not noise."""
    return (after["step"] == "paid" and before["step"] in ("free", "paid")
            and after["step_ms"] >= CLIFF_RATIO * before["step_ms"])


def _slice(sweep, context, b_req, ridge_pct, free_pct, findings):
    cells = sorted((c for (ctx, req, _), c in sweep["cells"].items() if (ctx, req) == (context, b_req)),
                   key=lambda c: c["m"])
    where = {"sweep": sweep["index"], "device": sweep["device"], "model": sweep["model"], "context": context, "b_req": b_req}
    at = f"{sweep['device']}, {sweep['model']}, context {context or 'not stated'}, {_requests(b_req)}"
    for c in cells:
        if c["error"] is not None:
            findings.append({"kind": "failed-cell", **where, "m": c["m"], "detail": f"{at}: M={c['m']} failed: {c['error']}"})
    timed = [{**c, "round_ms": statistics.median(c["times"])} for c in cells if c["times"]]
    if not timed:
        return None
    present = {c["m"] for c in cells}
    holes = [m for m in range(min(present), max(present)) if m not in present]
    if holes:
        findings.append({"kind": "hole", **where, "m": holes,
                         "detail": f"{at}: no cell for M={', '.join(map(str, holes))}, so the ridge may lie in the gap"})
    baseline = sweep["ar"].get((context, b_req))
    if isinstance(baseline, str):
        findings.append({"kind": "failed-baseline", **where, "m": 0, "detail": f"{at}: no speedup, the baseline failed: {baseline}"})
        baseline = None
    rows, previous = [], None
    for c in timed:
        row = {"m": c["m"], "rows": b_req * sweep["proposal"] * (1 + c["m"]), "round_ms": c["round_ms"],
               "runs": len(c["times"]), "bound": c["bound"], "state_ms": c["state_ms"],
               "tau": c["tau"], "tok_s": None, "tok_s_total": None,
               "speedup": None, "break_even_tau": None, "step_ms": None, "step_pct": None, "step": None}
        if previous and previous["m"] == c["m"] - 1:
            row.update(_step(previous, c, free_pct))
        if c["tau"] is not None:
            row["tok_s"] = 1000 * c["tau"] / c["round_ms"]
            row["tok_s_total"] = b_req * row["tok_s"]
            row["speedup"] = c["tau"] * baseline / c["round_ms"] if baseline else None
        rows.append(row)
        previous = c
    ridge, crossed = _ridge([(r["m"], r["round_ms"]) for r in rows], ridge_pct)
    kinds = {r["step"] for r in rows if r["step"]}
    shape = {frozenset(["free"]): "flat", frozenset(["paid"]): "ramp", frozenset(["free", "paid"]): "stairs"}
    out = {**where, "prov": sweep["prov"], "ridge_m": ridge, "ridge_crossed": crossed,
           # None: no step was measured, or some lie inside the noise
           "shape": shape.get(frozenset(kinds)),
           "cliffs": [b["m"] for a, b in itertools.pairwise(rows) if _cliff(a, b)],
           "best_m": None, "best_tau_m": None, "tau_gain_pct": None, "tok_s_loss_pct": None, "rows": rows}
    rated = [r for r in rows if r["tok_s"] is not None]
    if rated:
        best = max(rated, key=lambda r: (r["tok_s"], -r["m"]))
        longest = max(rated, key=lambda r: (r["tau"], -r["m"]))
        for r in rated:
            r["break_even_tau"] = best["tok_s"] * r["round_ms"] / 1000
        out.update(best_m=best["m"], best_tau_m=longest["m"], tau_gain_pct=100 * (longest["tau"] / best["tau"] - 1),
                   tok_s_loss_pct=100 * (1 - longest["tok_s"] / best["tok_s"]))
    return out


def _state_cost(s):
    """What the recurrent state alone adds for the first extra draft, in % of the round, or None where compute sets it."""
    first = s["rows"][0]
    if first["state_ms"] is None or first["bound"] != "memory":
        return None
    return 100 * first["state_ms"] / (1 + first["m"]) / first["round_ms"]


def _context(sweep, context, slices, ridge_pct, free_pct):
    """The request axis at one context: where more requests stop sharing a pass, from how many requests on the
    recurrent state alone makes the first extra draft paid, and the fastest cell of all."""
    ridges = {}
    for m in sorted({r["m"] for s in slices for r in s["rows"]}):
        points = sorted((s["b_req"], r["round_ms"]) for s in slices for r in s["rows"] if r["m"] == m)
        if len(points) > 1:
            ridges[str(m)] = _ridge(points, ridge_pct)[0]
    rated = [(r["tok_s_total"], -s["b_req"], -r["m"]) for s in slices for r in s["rows"] if r["tok_s_total"] is not None]
    total, requests, drafts = max(rated) if rated else (None, None, None)
    heavy = [s["b_req"] for s in slices if (_state_cost(s) or 0) > free_pct]
    return {"sweep": sweep["index"], "device": sweep["device"], "model": sweep["model"], "context": context,
            "ridge_b_req": ridges, "state_cliff_b_req": min(heavy, default=None),
            "best": None if total is None else {"m": -drafts, "b_req": -requests, "tok_s_total": total}}


def analyze(docs, ridge_pct=RIDGE_PCT, free_pct=FREE_PCT):
    """`coreglass/fused-pass/v1` from one or more sweeps."""
    if not math.isfinite(ridge_pct) or not math.isfinite(free_pct) or ridge_pct <= 0 or free_pct < 0:
        raise ValueError("the ridge limit must be above 0 and the free limit 0 or more")
    if not docs:
        raise ValueError("no sweep to read")
    sweeps, slices, contexts, findings = [], [], [], []
    for i, doc in enumerate(docs):
        sweep = {"index": i, **_sweep(doc, f"sweep {i + 1}")}
        sweeps.append({k: v for k, v in sweep.items() if k not in ("cells", "ar")})
        for context in sorted({c for c, _, _ in sweep["cells"]}, key=lambda c: c or 0):
            requests = sorted({b for c, b, _ in sweep["cells"] if c == context})
            found = [_slice(sweep, context, b, ridge_pct, free_pct, findings) for b in requests]
            found = [s for s in found if s]
            slices.extend(found)
            contexts.append(_context(sweep, context, found, ridge_pct, free_pct))
    return {"schema": SCHEMA, "ridge_pct": ridge_pct, "free_pct": free_pct, "cliff_ratio": CLIFF_RATIO, "sweeps": sweeps,
            "slices": slices, "contexts": contexts, "findings": findings, "ok": not findings}


# --- a sweep from a model header and a GPU profile --------------------------


def tau_curve(docs):
    """({(context, m): tau}, source) of one measured sweep. tau belongs to the model, the drafter and the prompts,
    not to the GPU, so it carries over to another device. A cell without it stays without it."""
    if len(docs) != 1:
        raise ValueError("tau needs a file with one sweep")
    sweep = _sweep(docs[0], "tau sweep")
    curve = {}
    for (context, _, m), cell in sorted(sweep["cells"].items(), key=lambda kv: (kv[0][0] or 0, *kv[0][1:])):
        if cell["tau"] is not None:
            curve.setdefault((context, m), cell["tau"])
    if not curve:
        raise ValueError("the tau sweep holds no tau")
    return curve, {"device": sweep["device"], "model": sweep["model"]}


def model_sweep(profile, stats, *, drafts=DRAFTS, requests=REQUESTS, contexts=CONTEXTS, proposal=PROPOSAL, tau=None):
    """A `coreglass/fused-pass-sweep/v1` of roofline floors: the larger of memory time and compute time per cell."""
    if not drafts or not requests or not contexts:
        raise ValueError("the grid needs at least one M, one request count and one context")
    dims, kv = stats.get("dims") or {}, stats.get("kv_bytes_per_token")
    recurrent = stats.get("recurrent") or {}
    state = recurrent.get("state_bytes") or 0
    params, weights = stats["per_token_params"], stats["per_token_bytes"]
    experts, used = stats.get("expert_bytes") or 0, dims.get("experts_used")
    share = used / dims["experts"] if experts and used and dims.get("experts") else 1.0
    passes = (stats.get("loop") or {}).get("cycles", 1)
    assumptions = [*(stats.get("assumptions") or []),
                   "one pass reads the weights once" + (f", and those of the looped layers {passes} times" if passes > 1 else ""),
                   "each row reads the KV positions its sparse attention picks" if any("topk" in b for b in stats.get("kv_banks") or []) else
                   "one pass reads each request's KV cache once, shared by all its drafts",
                   "2 FLOP for each parameter and row, plus attention over the context"]
    unmodeled = [*(stats.get("unmodeled") or []), "kernel launches, shape cliffs, the draft adapter and the micro-verifier"]
    if share < 1:
        assumptions.append("rows route to experts independently and evenly, so more rows read more experts")
    if state:
        assumptions.append("each draft and the verified proposal read and write one recurrent state per request")
    if kv is None:
        unmodeled.append("KV cache reads: the model file does not give its shape")
    if not model_stats.attention_flops(stats, 1):
        unmodeled.append("attention over the context: the model file does not give its shape")
    cells = []
    for context in contexts:
        model_stats.check_context(stats, context)
        attention = model_stats.attention_flops(stats, context)
        for b_req in requests:
            for m in drafts:
                rows = b_req * proposal * (1 + m)
                # per_token_bytes already holds the experts of one row
                touched = weights + experts * ((1 - (1 - share) ** rows) - share)
                traffic = touched + b_req * (model_stats.kv_read_bytes(stats, context, rows // b_req) + 2 * state * (1 + m))
                floor = roofline.calculate(profile, rows * (2 * params + attention), traffic)
                cell = {"m": m, "b_req": b_req, "context": context, "round_ms": floor["floor_ms"], "bound": floor["bound"]}
                if state:
                    cell["state_ms"] = 1000 * b_req * 2 * state * (1 + m) / profile["BW"]
                if tau and (context, m) in tau[0]:
                    cell["tau"] = tau[0][context, m]
                cells.append(cell)
    if tau and not any("tau" in c for c in cells):
        raise ValueError("the tau sweep has no cell at these contexts and M; measure tau there, or set --contexts")
    return {"schema": SWEEP_SCHEMA, "prov": "modeled", "device": floor["profile"]["name"],
            "model": stats.get("model") or Path(stats["file"]).name, "proposal": proposal,
            "recurrent_layers": recurrent.get("layers", 0), "tau_from": tau[1] if tau else None,
            "assumptions": assumptions, "unmodeled": unmodeled, "cells": cells}


# --- measuring a sweep ------------------------------------------------------


def _measure(cmd, m, b_req, context, proposal, timeout):
    """({"round_ms": [...], "tau"}, None) or (None, why the cell has no result). The last result line counts."""
    env = {**os.environ, "COREGLASS_FUSED_M": str(m), "COREGLASS_FUSED_REQUESTS": str(b_req),
           "COREGLASS_FUSED_CONTEXT": str(context), "COREGLASS_FUSED_PROPOSAL": str(proposal)}
    with subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, env=env, start_new_session=True) as proc:
        try:
            out, _ = proc.communicate(timeout=timeout)
        except BaseException as exc:
            with contextlib.suppress(ProcessLookupError, PermissionError):  # it ended by itself in the meantime
                os.killpg(proc.pid, signal.SIGKILL)
            if isinstance(exc, subprocess.TimeoutExpired):
                return None, f"timeout after {timeout:g} s"
            raise
    if proc.returncode:
        return None, f"exit code {proc.returncode}"
    for line in reversed(out.decode(errors="replace").splitlines()):
        try:
            found = json.loads(line)
        except ValueError:
            continue
        if isinstance(found, dict) and "round_ms" in found:
            try:
                cell = _cell({"m": max(m, 1), "b_req": b_req, "context": context, "round_ms": found["round_ms"],
                              "tau": found.get("tau")}, "result", proposal)
            except ValueError as exc:
                return None, str(exc)
            return {"round_ms": cell["times"], "tau": cell["tau"]}, None
    return None, 'no {"round_ms": ..., "tau": ...} line in the output'


def run(cmd, device, model, *, drafts=DRAFTS, requests=REQUESTS, contexts=CONTEXTS, proposal=PROPOSAL, passes=2,
        baseline=False, recurrent_layers=None, timeout=600.0, save=None):
    """Measure a sweep with a command that reads COREGLASS_FUSED_* and prints one JSON line per cell.

    Every second pass runs M downwards, so a GPU that slows down over time does not look like a cost of M.
    ``save`` gets the sweep so far after each request count, so a stopped run keeps what it measured. A cell that
    fails is recorded, but when all of the first request count fail, the command itself is wrong and the run stops.
    That sweep is saved only when its baseline worked, so a wrong command does not overwrite an older file."""
    _count(passes, "passes")
    cells, plain = [], []
    doc = {"schema": SWEEP_SCHEMA, "prov": "measured", "device": device, "model": model, "proposal": proposal,
           "recurrent_layers": recurrent_layers, "command": cmd, "ar": plain, "cells": cells}
    for context in contexts:
        for b_req in requests:
            if baseline:
                result, error = _measure(cmd, 0, b_req, context, proposal, timeout)
                plain.append({"b_req": b_req, "context": context,
                              **({"error": error} if error else {"round_ms": result["round_ms"]})})
            found = {m: {"m": m, "b_req": b_req, "context": context, "round_ms": [], "tau": []} for m in sorted(drafts)}
            for i in range(passes):
                for m in sorted(found, reverse=bool(i % 2)):
                    cell = found[m]
                    if "error" in cell:
                        continue
                    result, error = _measure(cmd, m, b_req, context, proposal, timeout)
                    if error:
                        cell["error"] = error
                        continue
                    cell["round_ms"] += result["round_ms"]
                    if result["tau"] is not None:
                        cell["tau"].append(result["tau"])
            broken = not cells and all("error" in c for c in found.values())
            for cell in found.values():
                cell["tau"] = statistics.fmean(cell["tau"]) if cell["tau"] else None
                if "error" in cell:
                    cell["round_ms"] = cell["tau"] = None
                cells.append(cell)
            if save and not (broken and all("error" in p for p in plain)):
                save(doc)
            if broken:
                raise ValueError(f"every cell of the first request count failed, M={min(found)} with: {found[min(found)]['error']}")
    return doc


# --- text -------------------------------------------------------------------


def _requests(n):
    return "1 request" if n == 1 else f"{n} requests"


def _curve(s):
    """One slice as text: each M with its round, what the step cost, and tok/s."""
    parts = []
    for r in s["rows"]:
        text = f"M={r['m']} {r['round_ms']:.4g} ms"
        if r["step"]:
            text += f" ({r['step_pct']:+.1f}% {'cliff' if r['m'] in s['cliffs'] else r['step']})"
        if r["tok_s"] is not None:
            text += f" tau {r['tau']:.3g} = {r['tok_s']:.4g} tok/s"
        parts.append(text)
    return parts


def describe(report, curves=False):
    lines = []
    for sweep in report["sweeps"]:
        own = [s for s in report["slices"] if s["sweep"] == sweep["index"]]
        hybrid = f", {sweep['recurrent_layers']} recurrent layers" if sweep["recurrent_layers"] else ""
        lines += [f"{sweep['model']} on {sweep['device']} ({sweep['prov']}, {sweep['proposal']} rows per proposal{hybrid})",
                  "context  requests  ridge M   shape  cliffs at M  longest tau  fastest  tok/s each  tok/s all"]
        for s in own:
            best = next((r for r in s["rows"] if r["m"] == s["best_m"]), None)
            lines.append(
                f"{s['context'] or '-':>7}  {s['b_req']:>8}  {str(s['ridge_m']) + ('' if s['ridge_crossed'] else '+'):>7}  "
                f"{s['shape'] or '-':>6}  {', '.join(map(str, s['cliffs'])) or '-':>11}  "
                f"{'M=' + str(s['best_tau_m']) if best else 'no tau':>11}  {'M=' + str(s['best_m']) if best else '-':>7}  "
                f"{format(best['tok_s'], '.4g') if best else '-':>10}  {format(best['tok_s_total'], '.4g') if best else '-':>9}")
            if curves:
                lines += [f"           {part}" for part in _curve(s)]
        apart = [s for s in own if s["best_m"] != s["best_tau_m"]]
        if apart:
            worst = max(apart, key=lambda s: s["tok_s_loss_pct"])
            lines.append(f"  the longest tau is not the fastest in {len(apart)} of {len(own)} rows. Largest loss: context "
                         f"{worst['context'] or 'not stated'}, {_requests(worst['b_req'])}, where "
                         f"M={worst['best_tau_m']} accepts {worst['tau_gain_pct']:.1f}% more than "
                         f"M={worst['best_m']} but gives {worst['tok_s_loss_pct']:.1f}% fewer tok/s")
        ramps = sum(s["shape"] == "ramp" for s in own)
        if ramps:
            lines.append(f"  no free draft in {ramps} of {len(own)} rows: every added draft costs more than {report['free_pct']:g}%")
        bound = [s for s in own if s["rows"][0]["bound"] == "compute"]
        if bound:
            lines.append(f"  compute-bound at M={bound[0]['rows'][0]['m']} already in {len(bound)} of {len(own)} rows")
        first = own[0]["rows"][0] if own else {"state_ms": None}
        if first["state_ms"] is not None:
            each = first["state_ms"] / (1 + first["m"]) / own[0]["b_req"]
            cliffs = [(c["context"], c["state_cliff_b_req"]) for c in report["contexts"]
                      if c["sweep"] == sweep["index"] and c["state_cliff_b_req"]]
            lines.append(f"  recurrent state: {each:.3g} ms for each draft and request" + (
                f"; it alone makes the first extra draft cost more than {report['free_pct']:g}% from "
                + ", ".join(f"{_requests(b)} at context {c}" for c, b in cliffs) if cliffs else
                f"; alone it never makes the first extra draft cost more than {report['free_pct']:g}% here"))
        if sweep["tau_from"]:
            lines.append(f"  tau measured on {sweep['tau_from']['device']} with {sweep['tau_from']['model']}")
        if sweep["prov"] == "modeled":
            lines.append(f"  floors, not measurements. Not modeled: {'; '.join(sweep['unmodeled'])}")
        lines.append("")
    lines += [f"{f['kind']}: {f['detail']}" for f in report["findings"]]
    return "\n".join(lines).rstrip()
