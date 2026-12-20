"""Per-layer KV certificate fallback-rate and warm-vs-priming break-even probe.

Workbook #191 (#15269, transfer from robbiemu/sufficient-work Track K, MIT).

A certified/quantized KV read path decides per tile whether the certificate
covers the tile, or the reader must fall back to an exact BF16 read.  Early
layers fall back often (layer 0 in the Track K panels) and deep layers
rarely do (layer 27), so a certified path is only worth running on layers
whose fallback rate is low and whose one-time priming cost is paid back
inside the call horizon.

The probe reads a per-layer telemetry receipt (`coreglass/kv-cert-telemetry/v1`)
and returns:

- ``fallback_rate`` per layer: ``fallbacks / decisions`` (certificate decisions
  that fell back to an exact BF16 read).
- warm-vs-priming break-even: ``ceil(priming_bytes / (dense_bytes - warm_bytes))``
  warm calls to pay back the one-time priming bytes, ``net_bytes_at_horizon``
  and ``warm_profitable``.
- ``excluded`` layers with rule names, so a certified KV path can auto-exclude
  low-ROI layers: ``high-fallback`` (rate >= threshold, e.g. layer 0) and
  ``priming-not-amortized`` (break-even beyond the horizon or no warm saving).
- 10-bit-K / 6-bit-V asymmetric tile byte accounting against the dense BF16
  (16+16 bit) baseline, plus optional per-tile metadata bytes.

Input telemetry::

    {
      "schema": "coreglass/kv-cert-telemetry/v1",
      "horizon_calls": 32,
      "fallback_rate_threshold": 0.5,
      "tile": {"rows": 128, "head_dim": 128, "kv_heads": 2, "meta_bytes": 0},
      "layers": [
        {"layer": 0, "decisions": 4096, "fallbacks": 3277,
         "priming_bytes": 1048576, "warm_bytes": 71680, "dense_bytes": 131072},
        {"layer": 27, "decisions": 4096, "fallbacks": 205,
         "priming_bytes": 1048576, "warm_bytes": 71680, "dense_bytes": 131072}
      ]
    }

Output schema ``coreglass/kv-cert-probe/v1``; exit 1 on findings (any layer
auto-excluded), like ``inspect-quant``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "coreglass/kv-cert-probe/v1"
TELEMETRY_SCHEMA = "coreglass/kv-cert-telemetry/v1"

K_BITS_DEFAULT = 10
V_BITS_DEFAULT = 6
DENSE_BITS = 16                     # BF16 per K or V element (the dense baseline)
DEFAULT_HORIZON_CALLS = 16
DEFAULT_FALLBACK_RATE_THRESHOLD = 0.5

RULE_HIGH_FALLBACK = "high-fallback"
RULE_NOT_AMORTIZED = "priming-not-amortized"


class ProbeError(ValueError):
    """Malformed KV certificate telemetry or invalid probe arguments."""


def _int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            isinstance(value, float) and not value.is_integer()):
        raise ProbeError(f"{name} must be a whole number, got {value!r}")
    n = int(value)
    if n < minimum:
        raise ProbeError(f"{name} must be >= {minimum}, got {n}")
    return n


def _float(value: Any, name: str, *, minimum: float = 0.0, maximum: float | None = None) -> float:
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


def _ceil_bytes(bits: int) -> int:
    return -(-bits // 8)


def tile_bytes(rows: int, *, head_dim: int, kv_heads: int,
               k_bits: int = K_BITS_DEFAULT, v_bits: int = V_BITS_DEFAULT,
               meta_bytes: int = 0) -> dict[str, Any]:
    """Bytes for one ``rows``-row certified KV tile with asymmetric K/V widths.

    Defaults are the 10-bit-K / 6-bit-V asymmetric tile: both planes are packed
    independently and rounded up to whole bytes, then compared with the dense
    BF16 baseline (16 bits for K plus 16 bits for V, 4 bytes per element).
    """
    rows = _int(rows, "rows", minimum=1)
    head_dim = _int(head_dim, "head_dim", minimum=1)
    kv_heads = _int(kv_heads, "kv_heads", minimum=1)
    k_bits = _int(k_bits, "k_bits", minimum=1)
    v_bits = _int(v_bits, "v_bits", minimum=1)
    meta_bytes = _int(meta_bytes, "meta_bytes")
    elements = rows * head_dim * kv_heads
    k_bytes = _ceil_bytes(elements * k_bits)
    v_bytes = _ceil_bytes(elements * v_bits)
    dense_bytes = _ceil_bytes(elements * DENSE_BITS) * 2
    total_bytes = k_bytes + v_bytes + meta_bytes
    return {
        "rows": rows, "head_dim": head_dim, "kv_heads": kv_heads, "elements": elements,
        "k_bits": k_bits, "v_bits": v_bits, "asymmetric": k_bits != v_bits,
        "k_bytes": k_bytes, "v_bytes": v_bytes, "meta_bytes": meta_bytes,
        "total_bytes": total_bytes, "dense_bytes": dense_bytes,
        "ratio": total_bytes / dense_bytes,
    }


def fallback_rate(decisions: int, fallbacks: int) -> float:
    """Share of certificate decisions that fell back to an exact BF16 read."""
    decisions = _int(decisions, "decisions", minimum=1)
    fallbacks = _int(fallbacks, "fallbacks")
    if fallbacks > decisions:
        raise ProbeError(f"fallbacks ({fallbacks}) cannot exceed decisions ({decisions})")
    return fallbacks / decisions


def breakeven(priming_bytes: int, warm_bytes: int, dense_bytes: int, *,
              horizon_calls: int = DEFAULT_HORIZON_CALLS) -> dict[str, Any]:
    """Warm-vs-priming break-even for one layer.

    ``priming_bytes`` is the one-time cost of building the certificate (the
    priming call).  Each warm call reads ``warm_bytes`` instead of the dense
    ``dense_bytes`` baseline, so the break-even is the number of warm calls
    needed to pay back the priming bytes.  ``warm_profitable`` is true when
    the layer reaches its break-even inside ``horizon_calls``.
    """
    priming_bytes = _int(priming_bytes, "priming_bytes")
    warm_bytes = _int(warm_bytes, "warm_bytes")
    dense_bytes = _int(dense_bytes, "dense_bytes")
    horizon_calls = _int(horizon_calls, "horizon_calls")
    saving = dense_bytes - warm_bytes
    net = horizon_calls * saving - priming_bytes
    if saving <= 0:
        return {"priming_bytes": priming_bytes, "warm_bytes": warm_bytes,
                "dense_bytes": dense_bytes, "saving_bytes_per_call": saving,
                "break_even_calls": None, "net_bytes_at_horizon": net,
                "warm_profitable": False}
    break_even = (priming_bytes + saving - 1) // saving
    return {"priming_bytes": priming_bytes, "warm_bytes": warm_bytes,
            "dense_bytes": dense_bytes, "saving_bytes_per_call": saving,
            "break_even_calls": break_even, "net_bytes_at_horizon": net,
            "warm_profitable": horizon_calls >= break_even}


def _layer_tile(name: int, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ProbeError(f"layer {name}.tile must be an object")
    try:
        return tile_bytes(raw.get("rows"), head_dim=raw.get("head_dim"),
                          kv_heads=raw.get("kv_heads"),
                          k_bits=raw.get("k_bits", K_BITS_DEFAULT),
                          v_bits=raw.get("v_bits", V_BITS_DEFAULT),
                          meta_bytes=raw.get("meta_bytes", 0))
    except ProbeError as exc:
        raise ProbeError(f"layer {name}.tile: {exc}") from exc


def probe(telemetry: dict[str, Any]) -> dict[str, Any]:
    """``coreglass/kv-cert-probe/v1`` for one per-layer KV certificate receipt."""
    if not isinstance(telemetry, dict):
        raise ProbeError("telemetry must be a JSON object")
    schema = telemetry.get("schema")
    if schema is not None and schema != TELEMETRY_SCHEMA:
        raise ProbeError(f"unsupported telemetry schema {schema!r}; expected {TELEMETRY_SCHEMA!r}")
    raw_layers = telemetry.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ProbeError("telemetry must contain a non-empty 'layers' list")
    horizon_calls = _int(telemetry.get("horizon_calls", DEFAULT_HORIZON_CALLS), "horizon_calls")
    threshold = _float(telemetry.get("fallback_rate_threshold", DEFAULT_FALLBACK_RATE_THRESHOLD),
                       "fallback_rate_threshold", maximum=1.0)

    layers: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    seen: set[int] = set()
    for index, raw in enumerate(raw_layers):
        if not isinstance(raw, dict):
            raise ProbeError(f"layers[{index}] must be an object")
        name = _int(raw["layer"], f"layers[{index}].layer", minimum=0) if "layer" in raw else index
        if name in seen:
            raise ProbeError(f"duplicate layer id {name}")
        seen.add(name)
        decisions = _int(raw.get("decisions"), f"layer {name}.decisions", minimum=1)
        fallbacks = _int(raw.get("fallbacks"), f"layer {name}.fallbacks")
        rate = fallback_rate(decisions, fallbacks)
        be = breakeven(raw.get("priming_bytes"), raw.get("warm_bytes"), raw.get("dense_bytes"),
                       horizon_calls=horizon_calls)
        reasons: list[str] = []
        if rate >= threshold:
            reasons.append(RULE_HIGH_FALLBACK)
            findings.append({
                "layer": name, "rule": RULE_HIGH_FALLBACK,
                "detail": f"fallback rate {rate:.1%} ({fallbacks}/{decisions}) >= {threshold:.1%}"})
        if not be["warm_profitable"]:
            reasons.append(RULE_NOT_AMORTIZED)
            if be["break_even_calls"] is None:
                detail = (f"warm bytes {be['warm_bytes']} >= dense bytes {be['dense_bytes']}: "
                          "no warm saving to pay back priming")
            else:
                detail = (f"break-even {be['break_even_calls']} calls > horizon "
                          f"{horizon_calls} calls")
            findings.append({"layer": name, "rule": RULE_NOT_AMORTIZED, "detail": detail})
        row: dict[str, Any] = {
            "layer": name, "decisions": decisions, "fallbacks": fallbacks,
            "certified": decisions - fallbacks, "fallback_rate": rate,
        }
        row.update(be)
        row["excluded"] = bool(reasons)
        row["reasons"] = reasons
        if "tile" in raw:
            row["tile"] = _layer_tile(name, raw["tile"])
        layers.append(row)

    tile = None
    if "tile" in telemetry:
        raw_tile = telemetry["tile"]
        if not isinstance(raw_tile, dict):
            raise ProbeError("telemetry 'tile' must be an object")
        try:
            tile = tile_bytes(raw_tile.get("rows"), head_dim=raw_tile.get("head_dim"),
                              kv_heads=raw_tile.get("kv_heads"),
                              k_bits=raw_tile.get("k_bits", K_BITS_DEFAULT),
                              v_bits=raw_tile.get("v_bits", V_BITS_DEFAULT),
                              meta_bytes=raw_tile.get("meta_bytes", 0))
        except ProbeError as exc:
            raise ProbeError(f"tile: {exc}") from exc

    excluded_layers = [row["layer"] for row in layers if row["excluded"]]
    certified_layers = [row["layer"] for row in layers if not row["excluded"]]
    return {
        "schema": SCHEMA,
        "horizon_calls": horizon_calls,
        "fallback_rate_threshold": threshold,
        "tile": tile,
        "layers": layers,
        "excluded_layers": excluded_layers,
        "certified_layers": certified_layers,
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
    report["file"] = str(path)
    return report


def describe(report: dict[str, Any]) -> str:
    """One line per layer plus the tile accounting for the terminal."""
    lines: list[str] = []
    for layer in report["layers"]:
        be = layer["break_even_calls"]
        be_text = f"{be} calls" if be is not None else "never"
        verdict = "EXCLUDE" if layer["excluded"] else "keep"
        reasons = f" ({', '.join(layer['reasons'])})" if layer["reasons"] else ""
        lines.append(
            f"layer {layer['layer']}: fallback {layer['fallback_rate']:.1%} "
            f"({layer['fallbacks']}/{layer['decisions']}), break-even {be_text} "
            f"vs horizon {report['horizon_calls']} -> {verdict}{reasons}")
    tile = report.get("tile")
    if tile:
        lines.append(
            f"tile {tile['rows']}x{tile['head_dim']}x{tile['kv_heads']}: "
            f"K {tile['k_bytes']} B ({tile['k_bits']}b) + V {tile['v_bytes']} B ({tile['v_bits']}b) "
            f"+ meta {tile['meta_bytes']} B = {tile['total_bytes']} B "
            f"vs dense BF16 {tile['dense_bytes']} B ({tile['ratio']:.2f}x)")
    excluded = report["excluded_layers"]
    lines.append("auto-excluded layers: " + (", ".join(str(n) for n in excluded) if excluded else "none"))
    return "\n".join(lines)
