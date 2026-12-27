#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright 2026 Joshua Warren

"""Split-phase crossover profiler: the narrow-vs-wide roofline of an ANE-prefill -> GPU-decode
run, from two measured receipts (Workbook #5 / combination 11).

The measured split this workbook pins (CUDA or ANE prefill feeding a Vulkan/MLX decode, 4.5x
TTFT over 2.5GbE; the zero-copy in-memory form over `ane_m2_chan_map`, omarchy-ane #709) runs
each phase on the engine that wins it. Which engine wins is not a matter of brand: prefill is
the wide phase (one matmul of S rows reads the same weights a decode row reads, so its
arithmetic intensity grows with S) and decode is the narrow phase (one row per weight byte,
memory-bound on every engine). A low-FLOP/s wide-memory engine can win the narrow phase while
a high-FLOP/s engine wins the wide one.

Coreglass already has the two halves: `roofline` bounds a phase from a calibration (F, BW)
and the phase's FLOP/byte counts, and `ane-energy` reads what the ANE actually cost on a Mac.
What was missing is the join: one receipt that says, for one model at one context, which
engine the model's prefill bound favors, which its decode bound favors, and whether the
split beats both single-engine placements -- with the measured exec times as the referee
when the run provides them (ane-run `--time` summaries, `xray` timeline rows).

Nothing here runs a device. The inputs are receipts this repo's own commands already write:
`roofline --model --json --emit` per engine (or `--flops/--bytes` for a single measured
phase), plus optional `ane-energy` and `xray` reports for the measured side. Provenance is
carried per side: a "modeled" comparison says which engine the roofline favors; it never
claims the split is faster -- that claim needs the measured legs, and the report says so
when they are absent.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import roofline
from .repeatability import _number

SCHEMA = "coreglass/split-crossover/v1"
PHASES = ("prefill", "decode")


class CrossoverError(ValueError):
    """The receipts cannot be joined into a crossover report."""


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CrossoverError(f"{path}: {exc}") from None


def _side(doc, where):
    """One engine's roofline receipt (coreglass/roofline/v1 or model-roofline/v1) or a bare
    calibration + measured pair."""
    if not isinstance(doc, dict):
        raise CrossoverError(f"{where}: expected a receipt object")
    schema = doc.get("schema")
    if schema == "coreglass/model-roofline/v1":
        return {"phase_flops": {p: doc[p]["flops"] for p in PHASES},
                "phase_bytes": {p: doc[p]["bytes"] for p in PHASES},
                "profile": doc["profile"]}
    if schema == "coreglass/roofline/v1":
        # One phase measured directly: the caller says which. Both sides of the same phase
        # must carry their own receipt.
        return {"phase_flops": {doc["_phase"]: doc["flops"]},
                "phase_bytes": {doc["_phase"]: doc["bytes"]},
                "profile": doc["profile"]}
    if "profile" in doc and ("F" in doc["profile"]):
        calib = doc["profile"]
        out = {"phase_flops": {}, "phase_bytes": {}, "profile": calib}
        for phase in PHASES:
            side = doc.get(phase)
            if isinstance(side, dict):
                out["phase_flops"][phase] = _number(side.get("flops"), f"{where}.{phase}.flops")
                out["phase_bytes"][phase] = _number(side.get("bytes"), f"{where}.{phase}.bytes")
        return out
    raise CrossoverError(f"{where}: schema must be coreglass/roofline/v1, coreglass/model-roofline/v1 "
                         "or a calibration with per-phase flops/bytes")


def _engine_label(side, where):
    name = side["profile"].get("name") or side["profile"].get("device_name") or side["profile"].get("device")
    if not isinstance(name, str) or not name.strip():
        raise CrossoverError(f"{where}: the calibration has no device name")
    return name.strip()


def _phase_floor(side, phase):
    """The roofline floor of one phase on one engine, recomputed from the saved inputs."""
    flops, byts = side["phase_flops"].get(phase), side["phase_bytes"].get(phase)
    if flops is None or byts is None:
        return None
    try:
        r = roofline.calculate(side["profile"], flops, byts)
    except ValueError:
        return None
    return r["floor_ms"]


def _measured_ms(value, where):
    try:
        timing = _number(value, where)
    except ValueError as exc:
        raise CrossoverError(str(exc)) from None
    if timing <= 0:
        raise CrossoverError(f"{where}: expected a positive time in ms")
    return timing


def crossover(ane_receipt, gpu_receipt, *, ane_side_receipt=None, gpu_side_receipt=None,
              measured=None):
    """The narrow-vs-wide crossover report of two engine calibrations.

    `ane_receipt` and `gpu_receipt` are roofline receipts of the same model and context
    (model-roofline, one per engine), or bare calibrations with per-phase flops/bytes.
    `ane_side_receipt`/`gpu_side_receipt` optionally carry one phase measured on that
    engine (a kernel roofline with `_phase` set by the caller's own tooling, or an
    `ane-energy`/`xray` record in `measured`).

    `measured` optionally carries real run legs: {"prefill_ms": {...engine: ms},
    "decode_ms": {...}, "_split_ms": ms}. A split speedup needs measured prefill and decode
    on the same engine for a baseline. Without measured legs, the placement is modeled-only.
    """
    ane, gpu = _side(ane_receipt, "ane receipt"), _side(gpu_receipt, "gpu receipt")
    ane_name, gpu_name = _engine_label(ane, "ane receipt"), _engine_label(gpu, "gpu receipt")
    if ane_name == gpu_name:
        raise CrossoverError(f"both receipts name {ane_name!r}; crossover compares two engines")

    floors = {}
    for phase in PHASES:
        a, g = _phase_floor(ane, phase), _phase_floor(gpu, phase)
        if a is None or g is None:
            continue
        winner, loser = (ane_name, gpu_name) if a <= g else (gpu_name, ane_name)
        floors[phase] = {"ane_ms": a, "gpu_ms": g, "winner": winner, "loser": loser,
                         "ratio": max(a, g) / min(a, g)}

    findings = []
    narrow, wide = floors.get("decode"), floors.get("prefill")
    crossover_engine = None
    if narrow and wide:
        crossover_engine = narrow["winner"]
        if narrow["winner"] != wide["winner"]:
            findings.append({"kind": "split-favored",
                             "detail": f"{narrow['winner']} wins decode ({narrow['ratio']:.2f}x) and "
                                       f"{wide['winner']} wins prefill ({wide['ratio']:.2f}x): the split "
                                       f"runs each phase on its winner"})
        else:
            findings.append({"kind": "no-split",
                             "detail": f"{narrow['winner']} wins both phases at this shape; a split buys "
                                       "nothing here (narrow-vs-wide crossover not reached)"})
    if measured:
        phase_times = {}
        for phase, legs in sorted(measured.items()):
            if phase.startswith("_"):
                continue  # _split_ms and other report-internal legs are not phase names
            side = phase.rsplit("_ms", 1)[0]
            if side not in PHASES or not isinstance(legs, dict) or not legs:
                raise CrossoverError(f"measured.{phase}: expected prefill_ms/decode_ms legs, {{engine: ms}}")
            named = {e: _measured_ms(ms, f"measured.{phase}.{e}") for e, ms in legs.items()}
            phase_times[side] = named
            best = min(named, key=named.get)
            findings.append({"kind": f"measured-{side}",
                             "detail": f"measured {side}: {best} wins at {named[best]:.6g} ms"
                                       + (f" (modeled favored {floors[side]['winner']})"
                                          if side in floors and floors[side]["winner"] != best else "")})
        if "_split_ms" in measured:
            split_ms = _measured_ms(measured["_split_ms"], "measured._split_ms")
            prefill, decode = (phase_times.get(phase, {}) for phase in PHASES)
            solo = min((prefill[e] + decode[e] for e in prefill.keys() & decode.keys()), default=None)
            if solo is not None and split_ms < solo:
                findings.append({"kind": "split-measured-win",
                                 "detail": f"measured split {split_ms:.6g} ms beats the best measured "
                                           f"single-engine sum {solo:.6g} ms ({solo / split_ms:.3f}x)"})
    else:
        findings.append({"kind": "modeled-only",
                         "detail": "no measured legs in the report: the placement is the roofline's "
                                   "verdict, not a measured speedup"})

    return {"schema": SCHEMA, "prov": "modeled" if not measured else "measured+modeled",
            "engines": {"ane": ane_name, "gpu": gpu_name},
            "floors": floors,
            "crossover_engine": crossover_engine,
            "findings": findings,
            "ok": not any(f["kind"] in ("modeled-only", "no-split") for f in findings) or bool(measured),
            # The receipts the floors came from, so a reader recomputes them instead of trusting
            # this report (a roofline receipt carries its inputs the same way, and `coreglass
            # xray` derives its rows from them again).
            "ane": ane_receipt, "gpu": gpu_receipt, "measured": measured}


def describe(report):
    lines = [f"split crossover: ANE {report['engines']['ane']} vs GPU {report['engines']['gpu']}"]
    for phase in PHASES:
        f = report["floors"].get(phase)
        if f:
            lines.append(f"  {phase:<7} ane {f['ane_ms']:.6g} ms, gpu {f['gpu_ms']:.6g} ms -> {f['winner']} ({f['ratio']:.2f}x)")
    if report["crossover_engine"]:
        lines.append(f"  split decode onto {report['crossover_engine']}")
    return "\n".join(lines + [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]])


def inspect(path):
    """A crossover receipt -> the report (for the CLI's read-a-receipt form)."""
    doc = _load(path)
    if not isinstance(doc, dict) or not {"ane", "gpu"} <= doc.keys():
        raise CrossoverError(f"{path}: expected a {SCHEMA} receipt with 'ane' and 'gpu'")
    return crossover(doc["ane"], doc["gpu"],
                     measured=doc.get("measured"))
