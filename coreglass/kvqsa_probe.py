"""Hybrid SWA/Global KV sanity and QSA sparse-attention profiler diagnostics
(#15733, regression guard #15724).

Reads a ``coreglass/kvqsa-telemetry/v1`` receipt exported by an inference
engine (llama.cpp iSWA + KVQSA path, or any equivalent hybrid-cache profiler)
and emits a ``coreglass/kvqsa-probe/v1`` report.  The probe is a sanity gate:
it checks the four failure shapes that silently erase the sparse/KV wins.

    1. ``swa-full-kv-bloat`` — a hybrid model running with llama.cpp
       ``swa_full=true`` allocates full-context KV on sliding-window layers,
       erasing the window cap.  Nominal bloat is ~4x on a 5:1 SWA pattern;
       the probe computes the exact ratio from the receipt.
    2. ``hadamard-cosine-drift`` — per-layer cosine between the reference
       rotated-KV path and the quantized+rotated path falls below the drift
       threshold (Hadamard KV-rotation drift on quantized KV).
    3. ``qsa-gather-bloat`` / ``qsa-indexer-dominates`` — the QSA indexer
       (``kv_idx``) vs pooled block-gather (``kv_blk``) bandwidth accounting:
       the gather path reading >= dense bytes means sparse selection bought
       nothing; the indexer reading more than the gather means routing
       dominates, which is the wrong sign for a sparse engine.
    4. ``packed-int4-phase-regression`` (#15724) — a packed-INT4 KV format
       must not regress either phase vs its baseline beyond the allowed
       floor; prefill and decode are guarded separately because the
       packed-unpack cost lands differently on each.

Telemetry receipt (all sections optional; the ``kv`` section is checked when
``model`` is present, and ``swa_full`` defaults to ``false``; sections not
present are skipped.  ``throughput`` requires at least one measured phase)::

    {
      "schema": "coreglass/kvqsa-telemetry/v1",
      "model": {"layers": 52, "swa_layers": 39, "swa_window": 2048,
                "context_tokens": 32768, "kv_heads": 2, "head_dim": 128,
                "bytes_per_elem": 2},
      "swa_full": true,
      "measured_kv_bytes": 0,
      "hadamard": {"drift_threshold": 0.995,
                   "layers": [{"layer": 3, "cosine": 0.9998}]},
      "qsa": {"indexer_bytes": 262144, "indexer_ns": 12000,
              "gather_bytes": 4194304, "gather_ns": 80000,
              "dense_bytes": 16777216},
      "throughput": {"format": "packed-int4", "prefill_tps": 812.0,
                     "decode_tps": 41.2, "baseline_format": "f16",
                     "baseline_prefill_tps": 1500.0,
                     "baseline_decode_tps": 42.0,
                     "max_phase_regression": 0.10}
    }

Tunables (optional): ``swa_bloat_threshold`` defaults to 1.25,
``hadamard.drift_threshold`` to 0.995, ``throughput.max_phase_regression``
to 0.10.

Usage: ``coreglass kvqsa-probe <telemetry.json>`` prints one line per check
and exits 1 when any finding fires.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "coreglass/kvqsa-probe/v1"
TELEMETRY_SCHEMA = "coreglass/kvqsa-telemetry/v1"

RULE_SWA_FULL_BLOAT = "swa-full-kv-bloat"
RULE_SWA_FULL_MEASURED = "swa-full-measured"
RULE_HADAMARD_DRIFT = "hadamard-cosine-drift"
RULE_QSA_GATHER_BLOAT = "qsa-gather-bloat"
RULE_QSA_INDEXER_DOMINATES = "qsa-indexer-dominates"
RULE_PACKED_INT4_REGRESSION = "packed-int4-phase-regression"

DEFAULT_SWA_BLOAT_THRESHOLD = 1.25
DEFAULT_DRIFT_THRESHOLD = 0.995
DEFAULT_MAX_PHASE_REGRESSION = 0.10
MEASURED_MATCH_FRACTION = 0.95


class ProbeError(ValueError):
    """Malformed telemetry receipt."""


def _int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProbeError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ProbeError(f"{name} must be >= {minimum}, got {value}")
    return value


def _float(value: Any, name: str, *, minimum: float = 0.0,
           maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProbeError(f"{name} must be a number, got {value!r}")
    x = float(value)
    if not math.isfinite(x):
        raise ProbeError(f"{name} must be finite, got {value!r}")
    if x < minimum:
        raise ProbeError(f"{name} must be >= {minimum}, got {x}")
    if maximum is not None and x > maximum:
        raise ProbeError(f"{name} must be <= {maximum}, got {x}")
    return x


def _bytes_per_token(model: dict[str, Any]) -> int:
    kv_heads = _int(model.get("kv_heads"), "model.kv_heads", minimum=1)
    head_dim = _int(model.get("head_dim"), "model.head_dim", minimum=1)
    bpe = _float(model.get("bytes_per_elem"), "model.bytes_per_elem",
                 minimum=0.0)
    if bpe <= 0:
        raise ProbeError("model.bytes_per_elem must be > 0")
    # K + V planes.
    return int(2 * kv_heads * head_dim * bpe)


def kv_footprint(model: dict[str, Any]) -> dict[str, Any]:
    """KV cache bytes for a hybrid SWA/Global model.

    ``swa_window`` caps the tokens a sliding-window layer must hold;
    ``optimal_bytes`` assumes window layers keep ``min(window, context)``
    tokens while ``full_bytes`` assumes every layer keeps the full context
    (llama.cpp ``swa_full=true``).
    """
    layers = _int(model.get("layers"), "model.layers", minimum=1)
    swa_layers = _int(model.get("swa_layers"), "model.swa_layers")
    if swa_layers > layers:
        raise ProbeError(f"model.swa_layers ({swa_layers}) cannot exceed "
                         f"model.layers ({layers})")
    window = _int(model.get("swa_window"), "model.swa_window")
    context = _int(model.get("context_tokens"), "model.context_tokens", minimum=1)
    if swa_layers and not window:
        raise ProbeError("model.swa_window must be >= 1 when swa_layers > 0")
    bpt = _bytes_per_token(model)
    global_layers = layers - swa_layers
    swa_tokens = min(window, context) if window else context
    optimal_bytes = (swa_layers * swa_tokens + global_layers * context) * bpt
    full_bytes = layers * context * bpt
    return {
        "layers": layers, "swa_layers": swa_layers, "global_layers": global_layers,
        "swa_window": window, "context_tokens": context,
        "bytes_per_token_layer": bpt,
        "optimal_bytes": optimal_bytes, "full_bytes": full_bytes,
        "bloat_ratio": full_bytes / optimal_bytes,
        "wasted_bytes": full_bytes - optimal_bytes,
    }


def _check_swa(telemetry: dict[str, Any], findings: list[dict[str, Any]]) -> dict[str, Any] | None:
    swa_full = telemetry.get("swa_full")
    raw_model = telemetry.get("model")
    if swa_full is None and raw_model is None:
        return None
    if swa_full is None:
        swa_full = False
    if not isinstance(swa_full, bool):
        raise ProbeError("swa_full must be a boolean")
    if not isinstance(raw_model, dict):
        raise ProbeError("model must be an object")
    try:
        fp = kv_footprint(raw_model)
    except ProbeError as exc:
        raise ProbeError(f"model: {exc}") from exc
    threshold = _float(telemetry.get("swa_bloat_threshold", DEFAULT_SWA_BLOAT_THRESHOLD),
                       "swa_bloat_threshold", minimum=1.0)
    fp["swa_full"] = swa_full
    if swa_full and fp["swa_layers"] and fp["bloat_ratio"] > threshold:
        findings.append({
            "rule": RULE_SWA_FULL_BLOAT,
            "detail": (f"swa_full=true on {fp['swa_layers']}/{fp['layers']} window layers: "
                       f"{fp['full_bytes']} B allocated vs {fp['optimal_bytes']} B optimal "
                       f"({fp['bloat_ratio']:.2f}x, {fp['wasted_bytes']} B wasted; "
                       f"window {fp['swa_window']} vs context {fp['context_tokens']})"),
        })
    measured = telemetry.get("measured_kv_bytes")
    if measured is not None:
        measured = _int(measured, "measured_kv_bytes")
        fp["measured_kv_bytes"] = measured
        # Only a model that can actually save bytes (some SWA layers, ratio above
        # the bloat threshold) has a full-context allocation to flag: an all-global
        # or short-context model (bloat_ratio == 1.0, wasted_bytes == 0) is correct.
        bloated = fp["swa_layers"] > 0 and fp["bloat_ratio"] > threshold
        if bloated and measured >= MEASURED_MATCH_FRACTION * fp["full_bytes"]:
            findings.append({
                "rule": RULE_SWA_FULL_MEASURED,
                "detail": (f"measured KV allocation {measured} B matches the full-context "
                           f"footprint {fp['full_bytes']} B on a {fp['bloat_ratio']:.2f}x "
                           f"bloat-capable model (swa_full={'on' if swa_full else 'off'}): "
                           f"the live cache is bloated, not just the config"),
            })
    return fp


def _check_hadamard(telemetry: dict[str, Any], findings: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = telemetry.get("hadamard")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProbeError("hadamard must be an object")
    threshold = _float(raw.get("drift_threshold", DEFAULT_DRIFT_THRESHOLD),
                       "hadamard.drift_threshold", maximum=1.0)
    raw_layers = raw.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ProbeError("hadamard must contain a non-empty 'layers' list")
    layers: list[dict[str, Any]] = []
    worst: dict[str, Any] | None = None
    seen: set[int] = set()
    for index, entry in enumerate(raw_layers):
        if not isinstance(entry, dict):
            raise ProbeError(f"hadamard.layers[{index}] must be an object")
        name = _int(entry["layer"], f"hadamard.layers[{index}].layer", minimum=0) \
            if "layer" in entry else index
        if name in seen:
            raise ProbeError(f"duplicate hadamard layer id {name}")
        seen.add(name)
        cosine = _float(entry.get("cosine"), f"hadamard layer {name}.cosine",
                        minimum=-1.0, maximum=1.0)
        drifted = cosine < threshold
        row = {"layer": name, "cosine": cosine, "drifted": drifted}
        layers.append(row)
        if worst is None or cosine < worst["cosine"]:
            worst = row
        if drifted:
            findings.append({
                "rule": RULE_HADAMARD_DRIFT, "layer": name,
                "detail": (f"layer {name}: rotated-KV cosine {cosine:.6f} "
                           f"< drift threshold {threshold}"),
            })
    return {"drift_threshold": threshold, "layers": layers,
            "worst_layer": worst["layer"], "worst_cosine": worst["cosine"],
            "drifted_layers": [r["layer"] for r in layers if r["drifted"]]}


def _check_qsa(telemetry: dict[str, Any], findings: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = telemetry.get("qsa")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProbeError("qsa must be an object")
    indexer_bytes = _int(raw.get("indexer_bytes"), "qsa.indexer_bytes")
    gather_bytes = _int(raw.get("gather_bytes"), "qsa.gather_bytes")
    dense_bytes = _int(raw.get("dense_bytes"), "qsa.dense_bytes", minimum=1)
    indexer_ns = _int(raw.get("indexer_ns", 0), "qsa.indexer_ns")
    gather_ns = _int(raw.get("gather_ns", 0), "qsa.gather_ns")
    sparse_bytes = indexer_bytes + gather_bytes
    savings = 1.0 - sparse_bytes / dense_bytes
    row = {
        "indexer_bytes": indexer_bytes, "gather_bytes": gather_bytes,
        "dense_bytes": dense_bytes, "sparse_bytes": sparse_bytes,
        "savings_vs_dense": savings,
        "indexer_share": indexer_bytes / sparse_bytes if sparse_bytes else None,
        "indexer_bw_bps": indexer_bytes * 1e9 / indexer_ns if indexer_ns else None,
        "gather_bw_bps": gather_bytes * 1e9 / gather_ns if gather_ns else None,
    }
    if gather_bytes >= dense_bytes:
        findings.append({
            "rule": RULE_QSA_GATHER_BLOAT,
            "detail": (f"block gather read {gather_bytes} B >= dense baseline "
                       f"{dense_bytes} B: sparse selection bought no KV savings"),
        })
    if indexer_bytes > gather_bytes:
        findings.append({
            "rule": RULE_QSA_INDEXER_DOMINATES,
            "detail": (f"indexer read {indexer_bytes} B > gather {gather_bytes} B: "
                       "routing traffic dominates payload traffic"),
        })
    return row


def _check_throughput(telemetry: dict[str, Any], findings: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = telemetry.get("throughput")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProbeError("throughput must be an object")
    fmt = raw.get("format")
    if not isinstance(fmt, str) or not fmt:
        raise ProbeError("throughput.format must be a non-empty string")
    max_reg = _float(raw.get("max_phase_regression", DEFAULT_MAX_PHASE_REGRESSION),
                     "throughput.max_phase_regression", maximum=1.0)
    if max_reg >= 1.0:
        # ratio is always > 0 (cur and base are >= 1e-9), so a floor of
        # 1.0 - max_reg <= 0 can never fire: the receipt declares "any
        # slowdown passes" and certifies nothing.
        raise ProbeError(
            "throughput.max_phase_regression must be < 1: a regression "
            f"floor of {1.0 - max_reg:g} lets every phase pass unchecked")
    phases: dict[str, Any] = {}
    for phase in ("prefill", "decode"):
        cur = raw.get(f"{phase}_tps")
        base = raw.get(f"baseline_{phase}_tps")
        if cur is None and base is None:
            continue
        cur = _float(cur, f"throughput.{phase}_tps", minimum=1e-9)
        base = _float(base, f"throughput.baseline_{phase}_tps", minimum=1e-9)
        ratio = cur / base
        phases[phase] = {"tps": cur, "baseline_tps": base, "ratio": ratio,
                         "regressed": ratio < 1.0 - max_reg}
        if phases[phase]["regressed"]:
            findings.append({
                "rule": RULE_PACKED_INT4_REGRESSION,
                "detail": (f"{fmt} {phase} {cur:g} tok/s = {ratio:.1%} of "
                           f"{raw.get('baseline_format', 'baseline')} {base:g} tok/s, "
                           f"below the {1.0 - max_reg:.0%} floor (#15724)"),
            })
    if not phases:
        raise ProbeError("throughput must include at least one measured phase "
                         "(prefill_tps/baseline_prefill_tps or decode_tps/baseline_decode_tps)")
    return {"format": fmt, "baseline_format": raw.get("baseline_format"),
            "max_phase_regression": max_reg, "phases": phases}


def probe(telemetry: dict[str, Any]) -> dict[str, Any]:
    """``coreglass/kvqsa-probe/v1`` for one hybrid-KV/QSA profiler receipt."""
    if not isinstance(telemetry, dict):
        raise ProbeError("telemetry must be a JSON object")
    schema = telemetry.get("schema")
    if schema is not None and schema != TELEMETRY_SCHEMA:
        raise ProbeError(f"unsupported telemetry schema {schema!r}; expected {TELEMETRY_SCHEMA!r}")
    findings: list[dict[str, Any]] = []
    return {
        "schema": SCHEMA,
        "kv": _check_swa(telemetry, findings),
        "hadamard": _check_hadamard(telemetry, findings),
        "qsa": _check_qsa(telemetry, findings),
        "throughput": _check_throughput(telemetry, findings),
        "findings": findings,
        "ok": not findings,
    }


def inspect(path: str | Path) -> dict[str, Any]:
    """Read a telemetry JSON file and run :func:`probe` on it."""
    path = Path(path)
    try:
        telemetry = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ProbeError(f"{path}: invalid JSON ({exc})") from exc
    report = probe(telemetry)
    if all(report[part] is None for part in ("kv", "hadamard", "qsa", "throughput")):
        raise ProbeError(f"{path}: nothing to check. It has none of model, hadamard, qsa and throughput")
    report["file"] = str(path)
    return report


def describe(report: dict[str, Any]) -> str:
    """One line per section plus a verdict line for the terminal."""
    lines: list[str] = []
    kv = report.get("kv")
    if kv:
        swa = f"swa_full={'on' if kv['swa_full'] else 'off'}"
        lines.append(
            f"kv: {kv['swa_layers']} SWA (window {kv['swa_window']}) + "
            f"{kv['global_layers']} global layers, ctx {kv['context_tokens']}: "
            f"full {kv['full_bytes']} B vs optimal {kv['optimal_bytes']} B "
            f"({kv['bloat_ratio']:.2f}x) [{swa}]")
    had = report.get("hadamard")
    if had:
        drifted = had["drifted_layers"]
        lines.append(
            f"hadamard: worst cosine {had['worst_cosine']:.6f} (layer {had['worst_layer']}) "
            f"vs threshold {had['drift_threshold']}: "
            + (f"drift at layers {', '.join(map(str, drifted))}" if drifted else "no drift"))
    qsa = report.get("qsa")
    if qsa:
        idx_bw = f"{qsa['indexer_bw_bps']/1e9:.2f} GB/s" if qsa["indexer_bw_bps"] else "n/a"
        gat_bw = f"{qsa['gather_bw_bps']/1e9:.2f} GB/s" if qsa["gather_bw_bps"] else "n/a"
        lines.append(
            f"qsa: indexer {qsa['indexer_bytes']} B ({idx_bw}) + gather "
            f"{qsa['gather_bytes']} B ({gat_bw}) vs dense {qsa['dense_bytes']} B "
            f"({qsa['savings_vs_dense']:.1%} saved)")
    tp = report.get("throughput")
    if tp:
        for phase in ("prefill", "decode"):
            row = tp["phases"].get(phase)
            if row:
                verdict = "REGRESS" if row["regressed"] else "ok"
                lines.append(
                    f"throughput {phase}: {tp['format']} {row['tps']:g} tok/s = "
                    f"{row['ratio']:.1%} of {tp.get('baseline_format') or 'baseline'} "
                    f"{row['baseline_tps']:g} -> {verdict}")
    findings = report["findings"]
    lines.append("findings: " + (", ".join(f["rule"] for f in findings) if findings else "none"))
    return "\n".join(lines)
