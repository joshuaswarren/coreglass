"""Static shader evidence for Metal AIR and Vulkan shader statistics, never runtime events."""

import math

from .xray_common import _dicts

SPILL_CLIFF = 252
BANKS = 32
BANK_BYTES = 4


def count(value):
    """A whole, nonnegative count from a compiler receipt, or None."""
    if type(value) is int and 0 <= value < 2**64:
        return value
    if type(value) is float and 0 <= value < 2**64 and value.is_integer():
        return int(value)
    return None


def _first_count(fields, primary, fallback):
    value = count(fields.get(primary))
    return value if value is not None else count(fields.get(fallback))


def _broadcast(fields):
    ops = _first_count(fields, "subgroup_broadcasts", "simd_broadcasts")
    loads = _first_count(fields, "uniform_loads", "loop_uniform_loads")
    if ops:
        return {"status": "reported", "ops": ops, "prov": "measured"}
    if loads:
        return {"status": "candidate", "uniform_loads": loads, "prov": "modeled"}
    if ops == 0:
        return {"status": "zero", "ops": 0, "prov": "measured"}


def _strides(fields):
    yield _first_count(fields, "workgroup_stride_bytes", "threadgroup_stride_bytes")
    for layout in _dicts(fields.get("tg_arrays")) + _dicts(fields.get("bank_conflict_details")):
        if "row_stride_bytes" in layout:
            yield layout["row_stride_bytes"]
        else:
            yield (count(layout.get("inner_dim")) or 0) * (count(layout.get("elem_bytes")) or 0)


def _bank_arrays(names):
    names = names if isinstance(names, list) else [names]
    return [n for n in names if isinstance(n, str) and n.strip()]


def _bank_conflict(fields):
    """Worst column access under a 32-bank, 4-byte-word model. Zero stride can broadcast."""
    arrays = _bank_arrays(fields.get("bank_conflict_arrays"))
    risk: dict = {"arrays": arrays} if arrays else {}
    for stride in map(count, _strides(fields)):
        if stride and stride % BANK_BYTES == 0:
            overlap = math.gcd(stride // BANK_BYTES, BANKS)
            if overlap > risk.get("bank_gcd", 1):
                risk.update(stride_bytes=stride, bank_gcd=overlap, banks=BANKS, bank_bytes=BANK_BYTES)
    if risk:
        return {"status": "risk", "prov": "modeled", **risk}


def _pressure(fields, high_pressure):
    # Intel GRFs, scratch bytes and spill/fill instructions are not register counts for this rule.
    for key in ("est_live_regs_32b", "vgprs", "gprs", "registers"):
        regs = count(fields.get(key))
        if regs is None:
            continue
        if regs and (high_pressure or regs >= SPILL_CLIFF):
            return {"status": "risk", "registers": regs, "register_field": key, "prov": "modeled",
                    "basis": "HIGH_LIVE_REGISTERS" if high_pressure else f">={SPILL_CLIFF} registers"}
        break


def annotate(resources, fields, spill, *, high_pressure=False):
    hints = {}
    if broadcast := _broadcast(fields):
        hints["subgroup_broadcast"] = broadcast
    if bank := _bank_conflict(fields):
        hints["threadgroup_bank_conflict"] = bank
    if count(spill) is not None:
        hints["register_spill"] = {"status": "reported" if spill else "zero", "prov": "measured"}
    elif count(fields.get("spill_stores")) or count(fields.get("spill_loads")):
        hints["register_spill"] = {"status": "reported", "prov": "measured"}
    elif pressure := _pressure(fields, high_pressure):
        hints["register_spill"] = pressure
    if hints:
        resources["shader_analysis"] = hints


def summary(kernels):
    """Count kernels, not operations: bytes, spill instructions and spilled registers cannot be added."""
    totals = {}
    captured = 0
    for kernel in kernels:
        if hints := kernel.get("shader_analysis"):
            captured += 1
            for kind, hint in hints.items():
                counts = totals.setdefault(kind, {})
                status = hint["status"]
                counts[status] = counts.get(status, 0) + 1
    return {"shader_summary": {"kernels_with_evidence": captured, **totals}} if captured else {}


def notes(name, resources):
    hints = resources.get("shader_analysis", {})
    broadcast = hints.get("subgroup_broadcast", {})
    if broadcast.get("status") == "candidate":
        yield (f"{name}: subgroup broadcast candidate — {broadcast['uniform_loads']} uniform loads; "
               "check lane uniformity and whether the compiler already broadcasts")
    elif broadcast.get("ops"):
        yield f"{name}: {broadcast['ops']} subgroup broadcast ops (static)"
    bank = hints.get("threadgroup_bank_conflict", {})
    if bank.get("stride_bytes"):
        yield (f"{name}: possible threadgroup bank conflict at {bank['stride_bytes']} B row stride "
               f"(column access, modeled {BANKS} banks × {BANK_BYTES} B) — try padding or swizzling")
    spill = hints.get("register_spill", {})
    if spill.get("status") == "risk":
        yield (f"{name}: register spill risk ({spill['register_field']}={spill['registers']}, "
               f"{spill['basis']}) — modeled, check compiler spill counters before reducing unrolling")
