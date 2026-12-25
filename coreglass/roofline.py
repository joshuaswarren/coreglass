"""CPU-only Proofline roofline model. Rates use FLOP/s and bytes/s, not TFLOP/s and GB/s."""

import json
import math
import sys
from pathlib import Path

from . import model_stats

SCHEMA = "coreglass/roofline/v1"
DEFAULT_CONTEXT = 8192
_PROFILES = Path(__file__).with_name("profiles")


def profiles():
    return sorted(p.stem for p in _PROFILES.glob("*.json"))


def load_profile(key):
    """Read a bundled calibration or an external Proofline calibration file."""
    path = Path(key)
    if path.suffix != ".json":
        slug = str(key).lower().replace("-", "").replace(" ", "")
        name = next((p for p in profiles() if p.replace("-", "") == slug), None)
        if not name:
            raise ValueError(f"unknown GPU {key!r}; use {', '.join(profiles())} or a .json path")
        path = _PROFILES / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _positive(value, label, *, allow_zero=False):
    if (type(value) not in (int, float) or not 0 <= value <= sys.float_info.max
            or (value == 0 and not allow_zero)):
        kind = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{label} must be a finite {kind} number")
    return value


def calculate(profile, flops, traffic, *, stages=None, measured_ms=None):
    """Bound one workload under ideal overlap. Do not estimate missing launch costs."""
    if not isinstance(profile, dict):
        raise ValueError("expected a JSON profile object")
    name = profile.get("name") or profile.get("device_name") or profile.get("device")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("profile requires a device name")
    rate = _positive(profile.get("F"), "F (FLOP/s)")
    bandwidth = _positive(profile.get("BW"), "BW (bytes/s)")
    _positive(flops, "flops", allow_zero=True)
    _positive(traffic, "bytes")
    limits = {"compute": flops / rate, "memory": traffic / bandwidth}
    if stages is not None:
        if type(stages) is not int or stages < 1:
            raise ValueError("stages must be a positive integer")
        limits["launch"] = _positive(stages, "stages") * _positive(profile.get("tau_graph"), "tau_graph (seconds per stage)")
    floor = _positive(max(limits.values()), "latency floor")
    bound = max(limits, key=lambda k: limits[k]) if list(limits.values()).count(floor) == 1 else "balanced"
    # Do not copy unrelated machine metadata from a user-supplied calibration into a shared receipt.
    fields = ("F", "BW", "tensor_gemm_dtype", "tau_graph", "calibration", "sources", "prov")
    calibration = {key: profile[key] for key in fields if key in profile}
    calibration["name"] = name
    result = {"schema": SCHEMA, "prov": "modeled", "profile": calibration,
              "flops": flops, "bytes": traffic, "arithmetic_intensity": flops / traffic,
              "ridge_flops_per_byte": rate / bandwidth, "bound": bound,
              "floor_ms": floor * 1000, "ceiling_tflops": flops / floor / 1e12}
    result.update({f"{k}_ms": seconds * 1000 for k, seconds in limits.items()})
    if stages is not None:
        result["stages"] = stages
    if measured_ms is not None:
        result["measured_ms"] = _positive(measured_ms, "measured_ms")
        result["speedup_ceiling"] = measured_ms / result["floor_ms"]
    if any(isinstance(v, float) and not math.isfinite(v) for v in result.values()):
        raise ValueError("roofline result exceeds the numeric range")
    return result


def from_receipt(report):
    """Recompute a kernel roofline from the saved inputs, not the saved floor."""
    return calculate(report.get("profile"), report.get("flops"), report.get("bytes"),
                     stages=report.get("stages"), measured_ms=report.get("measured_ms"))


MODEL_SCHEMA = "coreglass/model-roofline/v1"


def describe_model(report):
    """The limits of ``model_bounds`` in a few lines for the terminal."""
    model, decode, prefill = report["model"], report["decode"], report["prefill"]
    kv, loop = model.get("kv_bytes_per_token"), model.get("loop")
    profile = report["profile"]
    precision = profile.get("tensor_gemm_dtype")
    calibration = f"{precision} calibration" if precision else "calibration precision not specified"
    window = " beyond the sliding windows" if any("window" in b for b in model.get("kv_banks") or []) else ""
    headline = (f"{profile['name']} ({calibration}) on {model.get('model') or Path(model['file']).name}: "
                f"decode {decode['bound']} limit, {decode['tps_ceiling']:.4g} tok/s ceiling; "
                f"prefill@{report['context']} {prefill['bound']} limit, {prefill['tps_ceiling']:.4g} tok/s")
    lines = [headline, f"{model['weight_bytes'] / 1e9:.3g} GB weights, {model['per_token_bytes'] / 1e9:.3g} GB/token"
             + (f", KV {kv / 1e3:.4g} KB/token{window}" if kv is not None else "")]
    if loop:
        lines.append(f"{loop['stored_layers']} stored layers, {loop['layer_passes']} layer passes for each token")
    lines += [f"assumption: {line}" for line in model.get("assumptions") or []]
    return "\n".join(lines + [f"unmodeled: {line}" for line in model.get("unmodeled") or []])


def model_bounds(profile, stats, context=DEFAULT_CONTEXT):
    """Roofline bounds derived from a model header, without a GPU.

    ``stats`` is a ``coreglass/model-stats/v1`` report (see model_stats.py):
    per-token decode traffic and parameter count from the file's own header.
    Decode models one generated token at ``context``: the weights, the KV cache
    it reads, a read and a write of each recurrent state, and attention over
    the context where the header gives its shape. These are the bytes and FLOP
    of one row of ``fused-pass model``. Prefill models
    ``context`` prompt tokens amortizing the weight read across the batch.
    KV traffic assumes the F16 cache the stats report declares. Prefill FLOPs
    add causal attention over the prompt to ``2×params×context`` where its
    shape is known, honoring sliding-window and sparse top-k bounds.
    """
    if not isinstance(stats, dict) or stats.get("schema") != model_stats.SCHEMA:
        raise ValueError(f"stats must be a {model_stats.SCHEMA} report")
    pt_bytes = float(_positive(stats.get("per_token_bytes"), "per_token_bytes"))
    pt_params = float(_positive(stats.get("per_token_params"), "per_token_params"))
    if stats.get("kv_bytes_per_token") is not None:
        _positive(stats["kv_bytes_per_token"], "kv_bytes_per_token", allow_zero=True)
    if type(context) is not int or context < 1:
        raise ValueError("context must be a positive integer")
    model_stats.check_context(stats, context)

    kv_term = float(model_stats.kv_bytes(stats, context))
    state = (stats.get("recurrent") or {}).get("state_bytes") or 0
    decode_bytes = pt_bytes + model_stats.kv_read_bytes(stats, context) + 2 * state
    decode_flops = 2 * pt_params + model_stats.attention_flops(stats, context)
    decode = calculate(profile, decode_flops, decode_bytes)  # this also refuses a profile that is no calibration
    prefill_attention = model_stats.attention_flops(stats, context, prefill=True)
    prefill_flops = 2 * pt_params * context + prefill_attention
    prefill = calculate(profile, prefill_flops, pt_bytes + kv_term)
    model_block = {k: stats[k] for k in
                   ("file", "format", "model", "tensor_count", "elements",
                    "weight_bytes", "per_token_bytes", "per_token_params",
                    "kv_bytes_per_token", "kv_banks", "loop", "dims", "assumptions", "unmodeled")
                   if k in stats}
    assumptions = list(model_block.get("assumptions") or [])
    if state:
        assumptions.append("decode reads and writes each recurrent state once; prefill leaves the states out")
    assumptions.append(
        "prefill FLOPs include causal self-attention over growing prefixes, up to each bank's window and top-k"
        if prefill_attention else "prefill FLOPs use 2×per_token_params×context; self-attention "
        "O(context²) not counted — compute ceiling optimistic at long context")
    if (trained := stats.get("trained_context")) and context > trained:
        assumptions.append(f"context {context:,} is more than the {trained:,} tokens that the model file names")
    model_block["assumptions"] = assumptions
    if not stats.get("kv_banks") and stats.get("kv_bytes_per_token") is None:
        dims = stats.get("dims") or {}
        absent = [name for key, name in (("layers", "layers"), ("heads", "heads"), ("head_dim", "head size")) if not dims.get(key)]
        states = (stats.get("recurrent") or {}).get("layers")
        if absent and not (states and states == dims.get("layers")):  # Mamba keeps states and has no KV cache
            model_block["unmodeled"] = [*(model_block.get("unmodeled") or []),
                                        f"KV cache: the header gives no {' or '.join(absent)}, so decode counts no KV traffic"]
    result = {
        "schema": MODEL_SCHEMA, "prov": "modeled",
        "profile": decode["profile"],
        "model": model_block,
        "context": context,
        "decode": {"flops": decode_flops, "bytes": decode_bytes,
                   "bound": decode["bound"], "floor_ms": decode["floor_ms"],
                   "tps_ceiling": 1000.0 / decode["floor_ms"]},
        "prefill": {"context": context, "flops": prefill_flops,
                    "bytes": pt_bytes + kv_term,
                    "bound": prefill["bound"], "floor_ms": prefill["floor_ms"],
                    "tps_ceiling": context * 1000.0 / prefill["floor_ms"]},
    }
    if kv_term:
        marks = [1024, 8192, 32768, 131072, 1048576]
        marks = sorted({m for m in marks if m <= context} | {context})
        result["kv_bytes_at"] = {str(m): float(model_stats.kv_bytes(stats, m)) for m in marks}
    if any(isinstance(v, float) and not math.isfinite(v)
           for r in (result["decode"], result["prefill"]) for v in r.values()):
        raise ValueError("model roofline result exceeds the numeric range")
    return result
