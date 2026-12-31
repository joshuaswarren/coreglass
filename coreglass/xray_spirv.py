"""SPIR-V analyzer for `coreglass xray`: static compute shader rows from a `.spv` binary, `spirv-dis` text, or the
assembly inside a Vulkan compile receipt.

``coreglass.spirv`` reads the assembly; this module makes the report rows. ``coreglass.xray`` re-exports the
entry points."""

from coreglass import kernel_counters, spirv
from coreglass.xray_common import _comp, _plural, _src


def _spirv_sites(row, counters):
    scope = (f"{counters['workgroup_barriers']} workgroup, {counters['subgroup_barriers']} subgroup"
             if "workgroup_barriers" in counters else "execution scope not resolved")
    for label, key in (("subgroup ops", "subgroup_ops"), (f"control barriers ({scope})", "control_barriers"),
                       ("memory barriers", "memory_barriers")):
        row(label, counters[key], "site" if counters[key] == 1 else "sites")


def _spirv_rows(out, src, name, occ, counters, pressure):
    def row(label, value, unit, note=None):
        out["compile"].append(_comp(name, label, value, unit, src, note=note, prov="modeled"))

    resources = {"register_pressure": pressure}
    warnings = []
    if occ:
        resources["occupancy"] = occ
        dims = "×".join(map(str, occ["local_size"]))
        row(f"workgroup {dims}", occ["threads_per_workgroup"], "threads")
        for model in occ.get("scenarios", [occ]):
            width = model["wave_size"]
            what = "if subgroup size" if "scenarios" in occ else "subgroup size"
            groups = _plural(model["subgroups_per_workgroup"], "subgroup")
            row(f"lane fill ({what} {width}, {groups}/workgroup)", model["lane_fill_pct"], "%")
        if "wave_size" in occ and occ["threads_per_workgroup"] % occ["wave_size"]:
            warnings.append("partial-subgroup")
            out["flags"].append(f"{name}: partial subgroup — check the workgroup size against the subgroup width")
    else:
        out["flags"].append(f"{name}: fixed workgroup size not captured; lane fill needs the specialized dimensions")

    _spirv_sites(row, counters)
    row("register pressure proxy", pressure["peak_live_ids"], "peak live IDs", pressure["basis"])
    across = pressure["live_across_barrier"]
    if across:
        warnings.append("live-across-barrier")
        out["flags"].append(f"{name}: linear estimate of values live across a control barrier: {across}. "
                            "Check whether shorter live ranges reduce register pressure.")
    if warnings:
        resources["warnings"] = warnings
    out["kernels"].extend(kernel_counters.kernel(name, src, resources=resources, **counters))


def _spirv(text, path, module="", width=None):
    """Standalone assembly or inline compiler evidence. Never open a file named by a receipt."""
    if not isinstance(text, str) or "OpEntryPoint" not in text:
        return None
    out = {"tool": "vulkan", "kind": "spirv", "attribution": [], "headroom": [], "compile": [], "kernels": [],
           "flags": ["Static SPIR-V: lane fill is not measured occupancy. Sites are not stall counts. "
                     "The live-ID estimate ignores control flow and does not count hardware registers."]}
    try:
        for name, occ, counters, pressure in spirv.analyze(text, width):
            _spirv_rows(out, _src(path), f"{module}: {name}" if module else name, occ, counters, pressure)
    except ValueError:
        return None
    return out if out["kernels"] else None


def _pipeline_shaders(out, path, rows):
    for _, p in rows:
        if "spirv" not in p:
            continue
        module = p.get("module") or "pipeline"
        shader = _spirv(p["spirv"], path, module, p.get("subgroup_size"))
        if not shader:
            out["flags"].append(f"{module}: no complete SPIR-V compute entry point; static analysis skipped")
            continue
        for key in ("compile", "kernels", "flags"):
            out.setdefault(key, []).extend(shader[key])
