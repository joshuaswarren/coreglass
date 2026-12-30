"""Apple Silicon dispatches matched by layer, never by kernel name or trace order.

One `coreglass/apple-layers/v1` receipt carries Metal, Vulkan and ANE dispatches of the same
workload, named per layer; the comparison rows (GPU time / ANE time, delta = GPU minus ANE) only
ever join timings inside one layer, so a winner that changes between layers never borrows another
layer's clock.
"""

import math

SCHEMA = "coreglass/apple-layers/v1"
_BACKENDS = ("metal", "vulkan", "ane")
_LIMITS = ("sram_limit_bytes", "register_limit_per_thread")
_COUNTS = {"dram_bytes", "sram_bytes", "registers_per_thread", "spill_bytes", *_LIMITS}
_FIELDS = {"source", "dispatch_us", "dram_gbps", *_COUNTS}


def _finite(v):
    """A number we can judge: real, not bool, finite, and inside the float range."""
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:
        return False


def _positive(v):
    """A measured rate, size or duration only counts as a finite number above zero."""
    return v if _finite(v) and v > 0 else None


def _label(obj, key):
    value = obj.get(key) if isinstance(obj, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected a nonempty {key}")
    return value.strip()


def _dispatch(sample, backend):
    source = _label(sample, "source")
    us = _positive(sample.get("dispatch_us"))
    if us is None:
        raise ValueError(f"{backend}: expected positive finite dispatch_us")
    if "dram_gbps" in sample and not _positive(sample["dram_gbps"]):
        raise ValueError(f"{backend}: expected positive finite dram_gbps")
    unknown = sample.keys() - _FIELDS
    if unknown:
        raise ValueError(f"{backend}: unexpected field {min(unknown)}")
    counters = {}
    for key in sorted(sample.keys() & _COUNTS):
        value = sample[key]
        if type(value) is not int or not (1 if key in _LIMITS else 0) <= value < 2**64:
            raise ValueError(f"{backend}: invalid {key}")
        counters[key] = value
    return {"source": source, "dispatch_us": us, "dram_gbps": sample.get("dram_gbps"), "counters": counters}


def _pressure(notes, label, used, limit):
    risk = "unknown"
    if used is None:
        amount = "not captured"
    elif limit is None:
        amount = f"{used} (no limit)"
    else:
        amount = f"{used}/{limit}"
        risk = "over limit" if used > limit else "at limit" if used == limit else "within limit"
    notes.append(f"{label} {amount}, spill risk: {risk}")
    return risk


def _headroom(label, value, ceiling, unit, src, prov, note):
    row = {"label": label, "value": value, "ceiling": ceiling, "unit": unit, "prov": prov, "src": src}
    if ceiling:
        row["headroom_pct"] = round(100.0 * (ceiling - value) / ceiling, 1)
        row["factor"] = round(ceiling / value, 3) if value else None
    if note:
        row["note"] = note
    return row


def _bandwidth(out, row, sample, notes):
    traffic = sample["counters"].get("dram_bytes")
    if traffic is None:
        notes.append("DRAM not captured")
        return
    rate = traffic / sample["dispatch_us"] / 1000
    peak = sample["dram_gbps"]
    roof = _headroom(row["label"] + " DRAM", rate, peak, "GB/s", row["src"], row["model"]["prov"],
                     note="Off-chip bytes / dispatch time against sustained bandwidth")
    roof.update(component=row["component"], layer=row["layer"], backend=row["backend"])
    if peak is None:
        notes.append(f"DRAM {rate:.4g} GB/s, no ceiling")
    else:
        floor = traffic / peak / 1000
        pct = rate / peak * 100
        roof.update(dram_floor_us=floor, utilization_pct=pct)
        notes.append(f"DRAM {rate:.4g}/{peak:g} GB/s ({pct:.4g}%, {floor:.4g} us floor)")
        if rate > peak:
            out["flags"].append(f"{row['label']}: above the DRAM roof; check traffic scope and calibration")
    if any(not _finite(v) for v in roof.values() if isinstance(v, float)):
        raise ValueError("dispatch_us or dram_gbps gives a nonfinite roofline")
    out["headroom"].append(roof)


def _profile(out, name, backend, sample, ane_us, src, prov):
    us, counters = sample["dispatch_us"], sample["counters"]
    component = "ane" if backend == "ane" else "gpu"
    label = f"{out['meta']['workload']} · {name} · {backend} dispatch"
    row = {"component": component, "label": label, "value": us, "unit": "us", "prov": prov, "src": src}
    model = {"prov": "demo" if prov == "demo" else "modeled"}
    row.update(layer=name, backend=backend, source=sample["source"], counters=counters, model=model, **out["meta"])
    notes = [f"{prov}: {sample['source']}"]
    if component == "gpu":
        if ane_us is None:
            notes.append("ANE not captured")
        else:
            ratio = us / ane_us
            if not _positive(ratio):
                raise ValueError("dispatch_us ratio out of range")
            model.update(gpu_over_ane=ratio, delta_us=us - ane_us)
            notes.append(f"{ratio:.4g}x ANE ({model['delta_us']:+.4g} us)")
    model["sram_risk"] = _pressure(notes, "SRAM B", counters.get("sram_bytes"), counters.get("sram_limit_bytes"))
    if component == "gpu":
        model["register_risk"] = _pressure(notes, "registers/thread", counters.get("registers_per_thread"),
                                            counters.get("register_limit_per_thread"))
    if "spill_bytes" in counters:
        notes.append(f"{counters['spill_bytes']} B spilled")
    _bandwidth(out, row, sample, notes)
    row["note"] = "; ".join(notes)
    out["attribution"].append(row)


def _samples(layer, name):
    samples = {b: _dispatch(layer[b], b) for b in _BACKENDS if b in layer}
    if not samples or layer.keys() - _BACKENDS - {"name"}:
        raise ValueError(f"{name}: expected metal, vulkan or ane dispatches")
    return samples


def analyze(doc, path):
    """One apple-layers document -> the normalized xray record; anything malformed or
    ambiguous raises, so a partial comparison never reaches a report."""
    device, workload = _label(doc, "device"), _label(doc, "workload")
    prov = doc.get("prov")
    if prov not in ("measured", "replay", "demo"):
        raise ValueError("expected measured, replay or demo prov")
    layers = doc.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("expected a nonempty layers list")
    out = {"tool": "coreglass", "kind": "apple-layers", "attribution": [], "headroom": [],
           "meta": {"device": device, "workload": workload},
           "flags": [(f"{device} · {workload} ({prov}): GPU time / ANE time, delta = GPU minus ANE. "
                      "Spill risk and bandwidth are modeled. Only spill counters report spills.")]}
    src = str(path)
    seen = set()
    for layer in layers:
        name = _label(layer, "name")
        if name in seen:
            raise ValueError(f"duplicate layer: {name}")
        seen.add(name)
        samples = _samples(layer, name)
        ane_us = samples.get("ane", {}).get("dispatch_us")
        for backend, sample in samples.items():
            _profile(out, name, backend, sample, ane_us, src, prov)
    return out
