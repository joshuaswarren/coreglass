"""mas-fault: was a multi-agent run's failure one agent's, the protocol's, or their fit's? (Workbook #378)

A multi-agent run fails at a layer, and a post-hoc "the run failed" blames all of it at once. MAS fault
diagnosis instead scores five evidence channels against the task's own contract, on the trace alone —
no LLM judges anything here:

* ``Y``:   the final answer, against the task's expectation.
* ``Y^m``: each step's intermediate output, against the step's expectation.
* ``K``:   each declared handoff's context. ``d_e^miss`` is the share of the keys the edge requires
           that the last delivery on it did not carry; an edge that never fired misses everything.
* ``F``:   each tool call — one that the task's tool contract does not admit is a malformed call;
           one the contract admits but that errored is a tool error.
* ``J``:   judge flags on steps. A flag corroborates a channel's fault; a flag with no channel
           evidence is unexplained. ``J`` alone never names a fault layer.

Two safeguards keep one fault from being counted twice: identical signals merge, and a step-level
signal that an earlier missing-context handoff already explains is suppressed as a symptom — the run
attributes a fault to the earliest layer that still fires:

* ``K`` missing context or a never-fired edge -> ``P``: the protocol dropped what the task requires.
* ``K`` on an edge the task never declared, or ``F`` malformed -> ``X``: agent and protocol do not fit.
* ``F`` on an admitted call that errored, ``Y^m``, or ``Y`` alone -> ``A``: the agent's own work.
* The run failed, or a judge flagged a step, with no channel that can explain it -> ``U``: abstain.
"""

import json
import re
from fractions import Fraction
from pathlib import Path

from .repeatability import _number

SCHEMA = "coreglass/mas-fault/v1"
MISS = 0.15  # a handoff missing this share of required context is a protocol fault
LAYER_RANK = {"K": 0, "F": 1, "Ym": 2, "Y": 3}
MEANING = {"A": "agent", "P": "protocol", "X": "agent-protocol compatibility", "U": "abstain"}
EXPECTED = ('expected {"task": {"agents": [NAME, ...], "handoffs": [{"from", "to", "requires": [KEY, ...]}], '
            '"tools": [{"name", "required_args": [KEY, ...]}], "final": {"agent", "expect"}}, '
            '"trace": {"steps": [{"agent", "output"?, "expect"?, "ok"?, "handoff"?, "tools"?, "judgments"?}], '
            '"final": {"agent", "output"?, "ok"?, "judgments"?}}}')


def _name(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: expected a name, got {value!r}")
    return value


def _flag(value, where):
    if not isinstance(value, bool):
        raise ValueError(f"{where}: expected true or false, got {value!r}")
    return value


def _expectation(value, where):
    """A step's or the final's expectation: ``"text it must contain"`` or ``{"re": "pattern"}``."""
    if value is None:
        return None
    if isinstance(value, str):
        return ("contains", value)
    if isinstance(value, dict) and isinstance(value.get("re"), str):
        try:
            re.compile(value["re"])
        except re.error as exc:
            raise ValueError(f"{where}: bad pattern {value['re']!r}: {exc}") from None
        return ("re", value["re"])
    raise ValueError(f'{where}: expected "text" or {{"re": "pattern"}}, got {value!r}')


def _met(expectation, output):
    kind, wanted = expectation
    if not isinstance(output, str):
        return False
    return wanted in output if kind == "contains" else re.search(wanted, output) is not None


def _judgments(value, where):
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list of judgments, got {value!r}")
    out = []
    for i, j in enumerate(value):
        if not isinstance(j, dict):
            raise ValueError(f"{where} judgments[{i}]: expected an object, got {j!r}")
        out.append({"source": _name(j.get("source"), f"{where} judgments[{i}] source"),
                    "ok": _flag(j.get("ok"), f"{where} judgments[{i}] ok"),
                    "note": j.get("note")})
        if out[-1]["note"] is not None and not isinstance(out[-1]["note"], str):
            raise ValueError(f"{where} judgments[{i}] note: expected text, got {out[-1]['note']!r}")
    return out


def _handoffs(value, where):
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    if not isinstance(items, list):
        raise ValueError(f"{where} handoff: expected an object or list, got {value!r}")
    out = []
    for i, h in enumerate(items):
        if not isinstance(h, dict) or not isinstance(h.get("context"), dict):
            raise ValueError(f"{where} handoff[{i}]: expected {{'to': NAME, 'context': {{...}}}}, got {h!r}")
        out.append({"to": _name(h.get("to"), f"{where} handoff[{i}] to"), "context": dict(h["context"])})
    return out


def _calls(value, where):
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{where} tools: expected a list of calls, got {value!r}")
    out = []
    for i, call in enumerate(value):
        if not isinstance(call, dict):
            raise ValueError(f"{where} tools[{i}]: expected an object, got {call!r}")
        row = {"name": _name(call.get("name"), f"{where} tools[{i}] name"),
               "args": call.get("args", {}), "ok": call.get("ok"), "error": call.get("error")}
        if not isinstance(row["args"], dict):
            raise ValueError(f"{where} tools[{i}] args: expected an object, got {row['args']!r}")
        if row["ok"] is not None and not isinstance(row["ok"], bool):
            raise ValueError(f"{where} tools[{i}] ok: expected true or false, got {row['ok']!r}")
        if row["error"] is not None and not isinstance(row["error"], str):
            raise ValueError(f"{where} tools[{i}] error: expected text, got {row['error']!r}")
        out.append(row)
    return out


def _parse(doc):
    if not isinstance(doc, dict) or not isinstance(doc.get("task"), dict) or not isinstance(doc.get("trace"), dict):
        raise ValueError(EXPECTED)
    task, trace = doc["task"], doc["trace"]
    agents = task.get("agents")
    if not isinstance(agents, list) or not agents:
        raise ValueError("task.agents: expected a list of one or more names")
    agents = [_name(a, "task.agents") for a in agents]
    if len(set(agents)) != len(agents):
        raise ValueError("task.agents names an agent twice")
    for key in ("handoffs", "tools"):
        if task.get(key) is not None and not isinstance(task[key], list):
            raise ValueError(f"task.{key}: expected a list")
    edges, tools = [], {}
    for i, e in enumerate(task.get("handoffs") or []):
        if not isinstance(e, dict):
            raise ValueError(f"task.handoffs[{i}]: expected an object, got {e!r}")
        edge = {"from": _name(e.get("from"), f"task.handoffs[{i}] from"),
                "to": _name(e.get("to"), f"task.handoffs[{i}] to")}
        for key in ("from", "to"):
            if edge[key] not in agents:
                raise ValueError(f"task.handoffs[{i}] {key}: {edge[key]!r} is not one of task.agents")
        req = e.get("requires", [])
        if not isinstance(req, list) or any(not isinstance(k, str) or not k for k in req):
            raise ValueError(f"task.handoffs[{i}] requires: expected a list of key names")
        edge["requires"] = list(req)
        edges.append(edge)
    for i, t in enumerate(task.get("tools") or []):
        if not isinstance(t, dict):
            raise ValueError(f"task.tools[{i}]: expected an object, got {t!r}")
        name = _name(t.get("name"), f"task.tools[{i}] name")
        req = t.get("required_args", [])
        if not isinstance(req, list) or any(not isinstance(k, str) or not k for k in req):
            raise ValueError(f"task.tools[{i}] required_args: expected a list of key names")
        tools[name] = list(req)
    tfinal = task.get("final")
    if tfinal is not None:
        if not isinstance(tfinal, dict):
            raise ValueError(f"task.final: expected an object, got {tfinal!r}")
        tfinal = {"agent": _name(tfinal.get("agent"), "task.final agent"),
                  "expect": _expectation(tfinal.get("expect"), "task.final expect")}
        if tfinal["agent"] not in agents:
            raise ValueError(f"task.final agent {tfinal['agent']!r} is not one of task.agents")
    raw_steps = trace.get("steps", [])
    if not isinstance(raw_steps, list):
        raise ValueError("trace.steps: expected a list")
    steps = []
    for i, s in enumerate(raw_steps):
        if not isinstance(s, dict):
            raise ValueError(f"trace.steps[{i}]: expected an object, got {s!r}")
        where = f"trace.steps[{i}]"
        if s.get("output") is not None and not isinstance(s["output"], str):
            raise ValueError(f"{where} output: expected text, got {s['output']!r}")
        if s.get("ok") is not None and not isinstance(s["ok"], bool):
            raise ValueError(f"{where} ok: expected true or false, got {s['ok']!r}")
        agent = _name(s.get("agent"), f"{where} agent")
        if agent not in agents:
            raise ValueError(f"{where} agent {agent!r} is not one of task.agents")
        step = {"agent": agent, "pos": i, "output": s.get("output"),
                "expect": _expectation(s.get("expect"), f"{where} expect"), "ok": s.get("ok"),
                "handoffs": _handoffs(s.get("handoff"), where), "tools": _calls(s.get("tools"), where),
                "judgments": _judgments(s.get("judgments"), where)}
        for h in step["handoffs"]:
            if h["to"] not in agents:
                raise ValueError(f"{where} handoff to {h['to']!r} is not one of task.agents")
        steps.append(step)
    final = trace.get("final")
    if final is not None:
        if not isinstance(final, dict):
            raise ValueError(f"trace.final: expected an object, got {final!r}")
        final = {"agent": _name(final.get("agent"), "trace.final agent"), "output": final.get("output"),
                 "ok": final.get("ok"), "judgments": _judgments(final.get("judgments"), "trace.final")}
        if final["agent"] not in agents:
            raise ValueError(f"trace.final agent {final['agent']!r} is not one of task.agents")
        if final["output"] is not None and not isinstance(final["output"], str):
            raise ValueError("trace.final output: expected text")
        if final["ok"] is not None and not isinstance(final["ok"], bool):
            raise ValueError("trace.final ok: expected true or false")
    return agents, edges, tools, tfinal, steps, final


def analyze(doc, miss=None, prov="measured"):
    """`coreglass/mas-fault/v1`: the five channels, deduplicated, and the A/P/X/U attribution."""
    miss = _number(MISS if miss is None else miss, "miss")
    if not 0 < miss <= 1:
        raise ValueError("miss: must be more than 0 and at most 1")
    floor = Fraction(str(miss))
    agents, edges, tools, tfinal, steps, final = _parse(doc)
    last_step, first_step = {}, {}
    for s in steps:
        last_step[s["agent"]] = s["pos"]
        first_step.setdefault(s["agent"], s["pos"])
    edge_keys = {(e["from"], e["to"]) for e in edges}

    def candidate(layer, kind, pos, where, detail):
        return {"layer": layer, "kind": kind, "pos": pos, "where": where, "detail": detail}

    candidates, suppressed, seen = [], [], set()

    def add(c):
        key = (c["layer"], c["pos"], c["detail"])
        if key not in seen:  # duplicate-signal safeguard: identical evidence merges
            seen.add(key)
            candidates.append(c)

    # K: per declared edge, d_e^miss of the last delivery; an edge that never fired misses all of it.
    def edge_miss(e, h):
        missing = [k for k in e["requires"] if h["context"].get(k) is None]
        d = Fraction(len(missing), len(e["requires"])) if e["requires"] else Fraction(0)
        return missing, d

    edge_rows, k_bad = [], []
    for e in edges:
        runs = [(s["pos"], h) for s in steps if s["agent"] == e["from"] for h in s["handoffs"] if h["to"] == e["to"]]
        if runs:
            pos, h = runs[-1]
            missing, d = edge_miss(e, h)
        else:
            # The omission is visible by the receiver's first step, even if the sender runs later.
            pos = min(last_step.get(e["from"], len(steps)), first_step.get(e["to"], len(steps)))
            missing = list(e["requires"])
            d = Fraction(len(missing), len(e["requires"])) if e["requires"] else Fraction(0)
        fired = not runs or (bool(e["requires"]) and d >= floor)
        if fired and runs:
            # A delivered-but-bad handoff is an agent fault: date the unrecovered
            # omission to the FIRST failing delivery of the streak, never to the
            # receiver's first step. Protocol missing-context stays reserved for
            # edges that never fired at all (the runs-empty branch above) - pulling
            # pos before the sender ran would blame the protocol for an agent's
            # bad payload and hide the step failure behind it.
            for run_pos, run_h in reversed(runs):
                _, run_d = edge_miss(e, run_h)
                if run_d < floor:
                    break
                pos = run_pos
        edge_rows.append({"from": e["from"], "to": e["to"], "requires": list(e["requires"]),
                          "missing": missing, "d_miss": float(d), "deliveries": len(runs), "fired": fired})
        if fired:
            base = (f"handoff {e['from']}->{e['to']} carries a d_e^miss of {float(d):.3f} "
                    f"({len(missing)} of {len(e['requires'])} required keys: {', '.join(missing[:3])}"
                    f"{'...' if len(missing) > 3 else ''})") if e["requires"] \
                else f"handoff {e['from']}->{e['to']} is declared"
            c = candidate("K", "missing-context", pos, f"{e['from']}->{e['to']}",
                          base + ("; the edge never fired" if not runs else ""))
            add(c)
            k_bad.append((e, c))
    # K: a handoff on an edge the task never declared is out-of-contract, whichever way it looks.
    for s in steps:
        for h in s["handoffs"]:
            if (s["agent"], h["to"]) not in edge_keys:
                add(candidate("K", "undeclared-edge", s["pos"], f"{s['agent']}->{h['to']}",
                              f"step {s['pos']} hands {len(h['context'])} keys {s['agent']}->{h['to']}, an edge "
                              "the task never declares"))
    # F: calls the tool contract does not admit are malformed; admitted calls that errored are tool errors.
    # `"tools": []` is a contract that admits nothing; no `tools` key is no contract at all.
    has_contract = doc["task"].get("tools") is not None
    declared = set(tools)
    for s in steps:
        for call in s["tools"]:
            missing = [k for k in tools.get(call["name"], ()) if call["args"].get(k) is None]
            undeclared = has_contract and call["name"] not in declared
            if undeclared or missing:
                what = f"tool {call['name']!r} is not in the task's contract" if undeclared \
                    else f"{call['name']} call is missing arg(s): {', '.join(missing)}"
                add(candidate("F", "malformed-call", s["pos"], f"step {s['pos']}", f"step {s['pos']}: {what}"))
            elif call["ok"] is False or call["error"]:
                add(candidate("F", "tool-error", s["pos"], f"step {s['pos']}",
                              f"step {s['pos']}: {call['name']} errored{': ' + call['error'] if call['error'] else ''}"))
    # Y^m: a step's own contract.
    for s in steps:
        if s["expect"] is not None and not _met(s["expect"], s["output"]):
            add(candidate("Ym", "step-contract", s["pos"], f"step {s['pos']}",
                          f"step {s['pos']} ({s['agent']}): output does not meet the step's expectation"))
        if s["ok"] is False:
            add(candidate("Ym", "step-failed", s["pos"], f"step {s['pos']}",
                          f"step {s['pos']} ({s['agent']}) is marked failed"))
    # Y: the final answer. `ok: false` while its expectation is met is a contradiction, not evidence.
    failed, y_conflict = False, False
    if final is not None:
        if tfinal is not None and final["agent"] != tfinal["agent"]:
            add(candidate("Y", "wrong-answerer", len(steps), "final",
                          f"final answer came from {final['agent']}, but the task assigns it to {tfinal['agent']}"))
            failed = True
        expect = (tfinal or {}).get("expect")
        met = _met(expect, final["output"]) if expect is not None else None
        if expect is not None and not met:
            add(candidate("Y", "final-mismatch", len(steps), "final",
                          f"final answer of {final['agent']} does not meet the task's expectation"))
            failed = True
        if final["ok"] is False:
            failed = True
            if met is True:
                y_conflict = True
            elif met is None:
                add(candidate("Y", "final-failed", len(steps), "final",
                              f"final answer of {final['agent']} is marked failed"))
    elif tfinal is not None:
        add(candidate("Y", "final-missing", len(steps), "final",
                      f"the run ended without a final answer, but the task expects one from {tfinal['agent']}"))
        failed = True
    # Duplicate-signal safeguard: a signal a missing-context handoff already explains is a symptom.
    for c in list(candidates):
        if c["kind"] in ("step-contract", "step-failed", "tool-error") and any(
                e["to"] == steps[c["pos"]]["agent"] and k["pos"] <= c["pos"] for e, k in k_bad):
            candidates.remove(c)
            suppressed.append(c)
    if any(c["layer"] == "Y" for c in candidates) and any(c["layer"] != "Y" for c in candidates):
        for c in [c for c in candidates if c["layer"] == "Y"]:
            candidates.remove(c)
            suppressed.append(c)

    candidates.sort(key=lambda c: (c["pos"], LAYER_RANK[c["layer"]]))
    primary = candidates[0] if candidates else None
    flagged = [{"pos": s["pos"], "source": j["source"]} for s in steps for j in s["judgments"] if not j["ok"]]
    flagged += [{"pos": len(steps), "source": j["source"]} for j in (final or {}).get("judgments", []) if not j["ok"]]
    corroborated = primary is not None and any(f["pos"] == primary["pos"] for f in flagged)
    explained = {c["pos"] for c in candidates + suppressed}
    unexplained = [f for f in flagged if f["pos"] not in explained]

    ATTRIBUTION = {"missing-context": "P", "undeclared-edge": "X", "malformed-call": "X",
                   "tool-error": "A", "step-contract": "A", "step-failed": "A",
                   "wrong-answerer": "X", "final-mismatch": "A", "final-failed": "A", "final-missing": "A"}
    attribution = ATTRIBUTION[primary["kind"]] if primary else ("U" if failed or y_conflict or unexplained else None)

    findings = []
    if primary:
        findings.append({"kind": "fault", "layer": primary["layer"], "where": primary["where"],
                         "detail": f"{primary['detail']} -> {attribution} ({MEANING[attribution]})"})
    findings += [{"kind": "also-fires", "layer": c["layer"], "where": c["where"], "detail": c["detail"]}
                 for c in candidates[1:]]
    if y_conflict:
        findings.append({"kind": "conflict", "layer": "Y", "where": "final",
                         "detail": "the final is marked failed but meets the task's expectation; the two "
                                   "signals disagree, so this run is abstained from, not attributed"})
    findings += [{"kind": "unexplained-flag", "layer": "J", "where": f"step {f['pos']}",
                  "detail": f"judge {f['source']} flags step {f['pos']}, and no channel has evidence for it"}
                 for f in unexplained]
    if failed and not primary and not y_conflict:
        findings.append({"kind": "unexplained-failure", "layer": "Y", "where": "final",
                         "detail": "the run is marked failed and no channel has evidence for it"})
    return {"schema": SCHEMA, "prov": prov, "ok": not findings, "failed": failed,
            "attribution": attribution, "meaning": MEANING.get(attribution), "primary": primary,
            "miss": miss, "edges": edge_rows,
            "channels": {layer: [c for c in candidates if c["layer"] == layer] for layer in LAYER_RANK},
            "suppressed": suppressed,
            "judgments": {"flagged": flagged, "corroborated": corroborated},
            "findings": findings}


def inspect(path, miss=None):
    return analyze(json.loads(Path(path).read_text(encoding="utf-8")), miss=miss)


def describe(report):
    lines = ["MAS fault layers, earliest surviving signal first; "
             f"d_e^miss floor {report['miss']:g}"]
    if report["primary"]:
        p = report["primary"]
        lines.append(f"attribution: {report['attribution']} ({report['meaning']}) — {p['layer']} at {p['where']}")
    elif report["attribution"]:
        lines.append(f"attribution: {report['attribution']} ({report['meaning']})")
    else:
        lines.append("attribution: none (clean)")
    for e in report["edges"]:
        mark = "  FAULT" if e["fired"] else ""
        lines.append(f"  K {e['from']}->{e['to']:<12}  d_miss {e['d_miss']:.3f}  "
                     f"{len(e['requires']) - len(e['missing'])}/{len(e['requires'])} keys, "
                     f"{e['deliveries']} delivery(ies){mark}")
    for c in (c for layer in LAYER_RANK for c in report["channels"][layer]):
        star = " *" if c is report["primary"] else ""
        lines.append(f"  {c['layer']} {c['where']:<14}  {c['detail']}{star}")
    if report["suppressed"]:
        lines.append(f"  suppressed as already-explained: {len(report['suppressed'])} signal(s)")
    j = report["judgments"]
    if j["flagged"]:
        lines.append(f"  J: {len(j['flagged'])} flag(s){'  corroborates the primary fault' if j['corroborated'] else ''}")
    lines += [f"{f['kind']}: {f['detail']}" for f in report["findings"]]
    return "\n".join(lines)
