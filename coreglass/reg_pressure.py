"""reg-pressure: arch-aware register-pressure lint of a compiler log, no GPU needed (Workbook #356).

One command over every shader-statistics format coreglass already reads, instead of one rule per tool:

* **AGX** (`AGX_MESA_DEBUG=shaderdb` stderr, Apple GPU on Asahi) — spills/fills and scratch are findings;
  the register and thread counts are reported. There is no public occupancy table for AGX, so none is
  invented: pressure findings on AGX come only from what the compiler itself reports spilling.
* **Intel Xe/Xe2** (`INTEL_DEBUG=cs`) — the register file is per-thread, not a pool: `grf <= 128` keeps
  the Vector Engine at 8 resident threads, `grf > 128` forces large-GRF mode and halves it (Xe guide,
  "Small Register Mode vs. Large Register Mode"). Crossing that line is a finding; any spill is an error.
* **AMD RADV GFX10.3+** (`RADV_DEBUG=shaderstats`) — 768 wave64-VGPRs per SIMD (1536 wave32), at most 16
  resident waves. Registers a shader allocates are waves the machine cannot run: the report computes the
  resident waves it leaves, and flags below the cap; spills or scratch are errors.
* **NVIDIA** (`ptxas -v` / `cuobjdump -res-usage`) — 65536 registers per SM, allocated 8 per thread at a
  time, and 32, 48 or 64 resident warps depending on the compute capability in the log. A kernel keeps
  every warp up to 32 registers under a 64-warp cap, 40 under 48 and 64 under 32; above that it is
  flagged with the warps it leaves, as on RADV. An `sm_` without a known cap gets no occupancy, and a
  finding that says so. Spill stores/loads are errors, local memory is a warning.

Thresholds are the hardware's own, not tunables: a shader under its arch's full-occupancy budget is not
flagged, whatever the count is.
"""

import re

from . import agx_mesh, vulkan_stats, xray

SCHEMA = "coreglass/reg-pressure/v1"

_NV_REGFILE = 65536   # 32-bit registers per SM, on every compute capability below
_NV_GRAIN = 8         # register allocation granularity per thread
# Resident warps per SM: CUDA Programming Guide, "Device and Streaming Multiprocessor (SM) Information per
# Compute Capability". 5.0 to 7.2 are from the 12.4 edition, the later ones no longer list them.
_NV_MAX_WARPS = {
    **dict.fromkeys(("50", "52", "53", "60", "61", "62", "70", "72", "80", "90", "100", "103"), 64),
    **dict.fromkeys(("86", "87", "89", "110", "120", "121"), 48),
    **dict.fromkeys(("75", "107"), 32),
}


def _nv_occupancy(arch, registers):
    """Resident warps an R-register kernel leaves on one SM of ``arch`` (sm_120, sm_107f), or None for an
    arch whose cap is not known."""
    capability = re.match(r"sm_(\d+)", arch or "")
    cap = _NV_MAX_WARPS.get(capability[1]) if capability else None
    if cap is None:
        return None
    allocated = -(-max(registers, 1) // _NV_GRAIN) * _NV_GRAIN
    warps = min(cap, _NV_REGFILE // (allocated * 32))
    return {"warps": warps, "cap": cap, "pct": round(100.0 * warps / cap, 1)}


def inspect(path):
    from pathlib import Path

    text = Path(path).read_text(encoding="utf-8", errors="replace")
    shaders, findings = [], []

    for row in agx_mesh.parse_shaderdb_text(text, str(path)):
        if row.get("isa") != "agx":
            continue
        fields = row.get("fields") or {}
        registers = fields.get("gprs")
        spills, fills = fields.get("spills"), fields.get("fills")
        scratch = fields.get("scratch")
        shaders.append({"shader": row["stage"], "arch": "agx", "registers": registers,
                        "spills": spills, "fills": fills, "scratch_bytes": scratch,
                        "occupancy": None})
        if registers is None or spills is None:
            findings.append({"kind": "incomplete", "arch": "agx", "shader": row["stage"],
                             "detail": f"{row['stage']}: the shaderdb line is missing registers or spill counts"})
        elif spills or fills:
            findings.append({"kind": "spill", "arch": "agx", "shader": row["stage"],
                             "detail": f"{row['stage']}: {spills} spills, {fills} fills, "
                                       f"{scratch} B scratch per thread, {registers} 16-bit GPRs"})

    for row in vulkan_stats.parse_shaderstats(text):
        is_xe = row.get("isa") == "intel"
        arch = "intel" if is_xe else "amd"
        name = row.get("stage") or "shader"
        registers = row.get("grf") or row.get("vgprs")
        spills = (row.get("spilled") or 0) + (row.get("spilled_vgprs") or 0) \
            + (row.get("spilled_sgprs") or 0)
        scratch = row.get("scratch") or row.get("scratch_memory_size") or 0
        occupancy = vulkan_stats.occupancy_xe(row) if is_xe else vulkan_stats.occupancy_amd(row)
        shaders.append({"shader": name, "arch": arch, "registers": registers, "spills": spills,
                        "scratch_bytes": scratch, "occupancy": occupancy})
        if spills:
            findings.append({"kind": "spill", "arch": arch, "shader": name,
                             "detail": f"{name}: {spills} spill ops, {scratch} B scratch, "
                                       f"{registers} registers"})
        elif scratch:
            findings.append({"kind": "scratch", "arch": arch, "shader": name,
                             "detail": f"{name}: {scratch} B scratch, {registers} registers"})
        if occupancy:
            resident = occupancy.get("warps") or occupancy.get("subgroups_per_simd")
            cap = occupancy["cap"]
            if resident is not None and resident < cap:
                unit = "GRF" if is_xe else "VGPR"
                findings.append({"kind": "occupancy", "arch": arch, "shader": name,
                                 "detail": f"{name}: {registers} {unit} leaves {resident} of {cap} "
                                           f"resident warps ({occupancy['pct']}% occupancy)"})

    for (name, arch), stats in xray.cuda_resources(text).items():
        registers = stats.get("registers")
        spills = stats.get("spill_stores", 0) + stats.get("spill_loads", 0)
        lmem = stats.get("lmem", 0)
        label = f"{name} [{arch}]" if arch else name
        occupancy = None if registers is None else _nv_occupancy(arch, registers)
        shaders.append({"shader": label, "arch": "nvidia", "registers": registers, "spills": spills,
                        "lmem_bytes": lmem, "occupancy": occupancy})
        if spills:
            findings.append({"kind": "spill", "arch": "nvidia", "shader": label,
                             "detail": f"{label}: ptxas reports {spills} B of spill stores and loads"})
        if registers is not None and occupancy is None:
            findings.append({"kind": "incomplete", "arch": "nvidia", "shader": label,
                             "detail": f"{label}: {registers} registers, but the resident-warp cap of "
                                       f"{arch or 'an arch the log does not name'} is not known, so occupancy "
                                       f"is not checked"})
        elif occupancy and occupancy["warps"] < occupancy["cap"]:
            findings.append({"kind": "occupancy", "arch": "nvidia", "shader": label,
                             "detail": f"{label}: {registers} registers leaves {occupancy['warps']} of "
                                       f"{occupancy['cap']} resident warps ({occupancy['pct']}% occupancy)"})
        if lmem:
            findings.append({"kind": "lmem", "arch": "nvidia", "shader": label,
                             "detail": f"{label}: {lmem} B of local memory; not necessarily spills"})

    if not shaders:
        raise ValueError(f"{path}: no shader register statistics; keep stderr of AGX_MESA_DEBUG=shaderdb, "
                         f"INTEL_DEBUG=cs, RADV_DEBUG=shaderstats, or ptxas -v")
    return {"schema": SCHEMA, "prov": "measured", "shaders": shaders,
            "worst_registers": max((s["registers"] for s in shaders if s["registers"] is not None),
                                   default=None),
            "findings": findings, "ok": not findings}


def describe(report):
    by_arch = {}
    for s in report["shaders"]:
        by_arch.setdefault(s["arch"], []).append(s)
    lines = [f"reg-pressure: {len(report['shaders'])} shaders "
             f"({', '.join(f'{len(v)} {k}' for k, v in sorted(by_arch.items()))})"]
    for s in report["shaders"]:
        occ = s.get("occupancy") or {}
        resident = occ.get("warps") or occ.get("subgroups_per_simd")
        occ_text = f", {resident}/{occ['cap']} warps resident" if resident is not None else ""
        reg = "not captured" if s["registers"] is None else str(s["registers"])
        lines.append(f"  {s['shader']} [{s['arch']}]: {reg} registers{occ_text}")
    lines += [f"  FINDING {f['kind']}: {f['detail']}" for f in report["findings"]]
    if not report["findings"]:
        lines.append("  no findings")
    return "\n".join(lines)
