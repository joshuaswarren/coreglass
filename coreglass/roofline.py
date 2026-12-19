"""CPU-only Proofline roofline model. Rates use FLOP/s and bytes/s, not TFLOP/s and GB/s."""

import json
import math
from pathlib import Path

SCHEMA = "coreglass/roofline/v1"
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
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (value == 0 and not allow_zero)):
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
        limits["launch"] = stages * _positive(profile.get("tau_graph"), "tau_graph (seconds per stage)")
    floor = _positive(max(limits.values()), "latency floor")
    bound = max(limits, key=limits.get) if list(limits.values()).count(floor) == 1 else "balanced"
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
