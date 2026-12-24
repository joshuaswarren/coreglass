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
* **NVIDIA** (`ptxas -v` / `cuobjdump -res-usage`) — 65536 registers per SM, at most 64 warps, 8-register
  allocation granularity. `>= 128` registers per thread halves occupancy and is a finding; spill
  stores/loads are errors, local memory is a warning.

Thresholds are the hardware's own, not tunables: a shader under its arch's full-occupancy budget is not
flagged, whatever the count is.
"""

from . import agx_mesh, vulkan_stats, xray

SCHEMA = "coreglass/reg-pressure/v1"

_NV_REGFILE = 65536   # registers per SM (compute capability 7.0+)
_NV_MAX_WARPS = 64    # resident warps per SM
_NV_GRAIN = 8         # register allocation granularity per thread


def _nv_warps(registers):
    """Resident warps an R-register kernel leaves on one SM."""
    return min(_NV_MAX_WARPS, _NV_REGFILE // (((registers + _NV_GRAIN - 1) // _NV_GRAIN * _NV_GRAIN) * 32))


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
        warps = _nv_warps(registers) if registers else None
        shaders.append({"shader": label, "arch": "nvidia", "registers": registers, "spills": spills,
                        "lmem_bytes": lmem,
                        "occupancy": {"warps": warps, "cap": _NV_MAX_WARPS,
                                      "pct": round(100.0 * warps / _NV_MAX_WARPS, 1)} if warps else None})
        if spills:
            findings.append({"kind": "spill", "arch": "nvidia", "shader": label,
                             "detail": f"{label}: ptxas reports {spills} B of spill stores and loads"})
        if registers is not None and registers >= 128:
            findings.append({"kind": "occupancy", "arch": "nvidia", "shader": label,
                             "detail": f"{label}: {registers} registers leaves {warps} of "
                                       f"{_NV_MAX_WARPS} resident warps"})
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
