"""Vulkan shaderstats + validation-layer intake (`coreglass xray --vulkan-stats`).

Clean-room implementation: standard library only, no Mesa/RADV code. The
parser accepts the plain-text dumps two common Vulkan diagnostics print:

1. ``RADV_DEBUG=shaderstats`` — one ``Shader`` block per compiled stage with
   per-shader resource lines. The fields extracted per shader are the ones a
   bench gate actually needs: ``VGPRs``, ``SGPRs``, ``LDS``, ``Spilled``
   (must be 0), ``Scratch`` (must be 0 B) and the wave mode (Wave32/Wave64).
   Block headers in the wild come in a few spellings — ``Shader Stats for
   <stage>``, ``Shader: <stage>``, ``== <stage> SHADER STATS ==`` — so the
   parser keys on the stat *rows* and keeps the last stage line it saw.
   Any shader with ``Spilled != 0`` or ``Scratch != 0`` is a finding: a
   "zero-spill" claim only stands when every parsed shader reports it.

2. ``VK_LAYER_KHRONOS_validation`` — validation messages are counted by
   severity (ERROR / WARNING / PERFORMANCE / INFO) with the first messages
   quoted, so a receipt can show the layer ran clean or carry its findings.

3. Working-set aliasing flag. When the caller passes the benchmark tensor's
   resident bytes (``--workset-bytes``) and a GPU last-level cache size
   (``--l3-bytes``, default 96 MiB — RDNA3 Infinity Cache), a working set
   that fits inside L3 is flagged: every trial after the first hits cache,
   so the measured bandwidth is a hot-set number, not DRAM. This is the
   classic aliasing between "benchmark says fast" and "serving is slow".

Report schema: ``coreglass/vulkan-stats/v1``. Exit 1 on findings.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from . import kernel_counters, pipeline_stats, shader_analysis

AUDIT_SCHEMA = "coreglass/vulkan-stats/v1"
DEFAULT_L3_BYTES = 96 << 20  # RDNA3-class Infinity Cache; --l3-bytes overrides
AGX_MAX_THREADS = 1024
# Apple AGX (AGX2/AGX3, M1-M5) per-thread 16-bit GPR budget -> max resident threads/core
# (32 SIMD-32 groups = 1024 threads at <=104 half-registers, down to 384 at <=256).
AGX_OCCUPANCY_STEPS = (
    (104, 1024),
    (112, 896),
    (128, 832),
    (136, 768),
    (144, 704),
    (160, 640),
    (184, 576),
    (208, 512),
    (232, 448),
    (256, 384),
)

_AGX_NAMED = re.compile(r"^(?:--|shaderdb)\s+(\S.*?):?\s+(?=[A-Z]{2,3}\s+shader:)")
_AGX_LINE = re.compile(r"^([A-Za-z][A-Za-z0-9]{0,7})\s+shader:\s*(.*)$")
_AGX_MARKERS = frozenset({"gprs", "uniforms", "threads", "alu", "fscib", "ic", "preamble_inst",
                          "carriers", "cf_drains", "loop_cf_drains", "staging_copies"})

_STAGE_RE = re.compile(
    r"(?:shader\s+stats\s+for|shader\s*:|shader\s+(?:stage|type)\s*[:=])\s*"
    r"([A-Za-z0-9_+.\-/ ]+)", re.IGNORECASE)
# "VGPRs: 24", "num_sgprs = 96", "LDS: 0", "Scratch: 0", "ScratchSize: 0 bytes",
# "Spilled VGPRs: 0", "spill_stores: 0" — one key: value per line.
_KV_RE = re.compile(
    r"^\s*(vgprs?|sgprs?|lds(?: size)?|scratch(?: ?size)?|subgroups per simd|spilled?\s*vgprs?|spilled?\s*sgprs?|"
    rf"{'|'.join(pipeline_stats.SHADER_STATS)}|"
    r"spill(?:ed)?s?|code\s*size|wave(?:size|64|32)?|waves?(?:\s*per\s*cu)?|"
    r"max(?:imum)?\s*waves?)\s*[:=]\s*([0-9xa-f]+)\s*(bytes?|b|w(?:ave)?64|w32)?\s*$",
    re.IGNORECASE)
_WAVE_RE = re.compile(r"wave\s*(32|64)\b", re.IGNORECASE)
_VALIDATION_RE = re.compile(
    r"(validation)\s+(error|warning|performance|info|verbose|debug)\b", re.IGNORECASE)
# Intel Xe / Xe2 (Arc Pro B60) `INTEL_DEBUG=cs` shaderdb lines:
# "CS SIMD32 shader: 1054 instrs, 12656 code size, 33 sends, ..., 6:6 spills:fills, 1024 scratch memory size, 128 grf registers"
_XE_LINE = re.compile(r"^(CS\s+SIMD(?:8|16|32))\s+shader:\s*(.*)$", re.IGNORECASE)
_XE_NUM = re.compile(r"(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _/-]*?)(?=,|$)")
_XE_SPILLS = re.compile(r"(\d+):(\d+)\s+spills:fills")
_XE_GRF = re.compile(r"GRF registers:\s*(\d+)", re.IGNORECASE)


# Per-SIMD VGPR register-file size used by the occupancy estimate, in
# wave64-VGPR units: ac_gpu_info.c reports num_physical_wave64_vgprs_per_simd
# = 768 for the RDNA3 dGPUs (NAVI31/32) and all of GFX12 (RDNA4), 512 for the
# other GFX10+ parts. We quote the dGPU figure — coreglass's qualified
# targets — and the wave32 count doubles it (64 / wave_size in
# radv_get_max_waves). Allocation granularity on GFX10_3+ is 8 (wave64) /
# 16 (wave32); the per-SIMD wave ceiling is max_waves_per_simd = 16.
_PHYS_W64_VGPRS_PER_SIMD = 768
_MAX_WAVES_PER_SIMD = 16


def _align(v, g):
    return -(-v // g) * g


def occupancy_amd(stage):
    """Theoretical occupancy for a RADV/GFX10_3+ shader row (see coreglass.xray.occupancy_amd).

    ``max_waves`` is the driver's own ``Subgroups per SIMD`` and is already
    the per-SIMD wave count capped at the hardware ceiling, so it is used
    unclamped. ``waves_per_cu`` is a per-CU count and halves on RDNA
    (2 SIMDs per CU). With neither, the register-file estimate follows
    radv_get_max_waves: min(16, physical_vgprs // align(vgprs, g)) with
    physical_vgprs = 768 (wave64) / 1536 (wave32) and g = 8 / 16."""
    wave32 = stage.get("wave") == 32
    cap = _MAX_WAVES_PER_SIMD
    if stage.get("max_waves"):
        subgroups = int(stage["max_waves"])
    elif stage.get("waves_per_cu"):
        subgroups = int(stage["waves_per_cu"]) // 2
    elif stage.get("vgprs"):
        phys = _PHYS_W64_VGPRS_PER_SIMD * (2 if wave32 else 1)
        subgroups = min(cap, phys // _align(int(stage["vgprs"]),
                                            16 if wave32 else 8))
    else:
        return None
    if subgroups <= 0:
        return None
    # pct saturates at 100: a driver count above the documented GFX10_3+
    # ceiling (e.g. a GFX12 wave32 part) is at/above full occupancy, not
    # a >100% reading.
    result = {"subgroups_per_simd": subgroups, "cap": cap,
              "pct": min(100.0, round(100.0 * subgroups / cap, 1))}
    if stage.get("wave") in (32, 64):
        result["wave_size"] = stage["wave"]
    return result


def occupancy_xe(stage):
    """Theoretical occupancy for an Intel Xe/Xe2 shader row.

    A Vector Engine has 8 hardware threads and the register file is not a
    shared pool: each thread's GRF seat is fixed — 128 registers in
    small-GRF mode, 256 in large-GRF mode (Intel Xe GPU architecture
    guide, "Small Register Mode vs. Large Register Mode"). Register
    pressure therefore does not slide occupancy: grf <= 128 runs small
    mode (8 threads resident), grf > 128 must be large mode (4 threads)."""
    grf = stage.get("grf") or stage.get("grf_registers")
    if isinstance(grf, dict):
        grf = grf.get("grf")
    if not grf:
        # Xe rows nest stats under "fields" (see _parse_xe_line)
        grf = (stage.get("fields") or {}).get("grf") or \
            (stage.get("fields") or {}).get("grf_registers")
    if not grf:
        return None
    warps = 8 if int(grf) <= 128 else 4
    return {"warps": warps, "cap": 8, "pct": round(100.0 * warps / 8, 1)}


def occupancy_agx(stage):
    """Theoretical occupancy and GPR cliff for an Apple AGX / Honeykrisp shader row.

    Prefers the compiler's own ``threads`` count when present (capped at 1024
    threads = 32 SIMD-32 groups per compute unit), otherwise looks up ``gprs``
    (16-bit half-registers) in ``AGX_OCCUPANCY_STEPS``. When ``gprs`` is known
    and residency is below 1024 threads, computes the exact register reduction
    needed to climb to the next residency step and to full occupancy."""
    fields = stage.get("fields") if isinstance(stage.get("fields"), dict) else {}
    raw_threads = stage.get("threads") if stage.get("threads") is not None else fields.get("threads")
    raw_gprs = stage.get("gprs") if stage.get("gprs") is not None else fields.get("gprs")
    gprs = int(raw_gprs) if isinstance(raw_gprs, (int, float)) and not isinstance(raw_gprs, bool) and raw_gprs > 0 else None
    threads, source = None, None
    if isinstance(raw_threads, (int, float)) and not isinstance(raw_threads, bool) and raw_threads > 0:
        threads, source = int(raw_threads), "driver"
    elif gprs is not None:
        for max_regs, step_threads in AGX_OCCUPANCY_STEPS:
            if gprs <= max_regs:
                threads, source = step_threads, "register-table"
                break
        else:
            threads, source = AGX_OCCUPANCY_STEPS[-1][1], "register-table"
    if threads is None or threads <= 0:
        return None
    out = {"threads": threads, "cap": AGX_MAX_THREADS,
           "pct": min(100.0, round(100.0 * threads / AGX_MAX_THREADS, 1)),
           "source": source}
    if gprs is not None and threads < AGX_MAX_THREADS:
        higher = [(max_regs, st) for max_regs, st in AGX_OCCUPANCY_STEPS if st > threads]
        if higher:
            next_regs, next_threads = higher[-1]
            if gprs > next_regs:
                out["next_threads"] = next_threads
                out["next_step_max_gprs"] = next_regs
                out["regs_to_cut_next"] = gprs - next_regs
            full_regs = AGX_OCCUPANCY_STEPS[0][0]
            if gprs > full_regs:
                out["regs_to_cut_full"] = gprs - full_regs
    return out


def _parse_agx_line(line):
    """One Honeykrisp AGX ``CS shader:`` (or named ``-- k: CS shader:``) line -> shader row, or None."""
    stripped = line.strip()
    if "shader:" not in stripped or stripped.startswith("CS SIMD"):
        return None
    named = _AGX_NAMED.match(stripped)
    m = _AGX_LINE.match(stripped[named.end():] if named else stripped)
    if not m:
        return None
    stage, rest = (named.group(1) if named else m.group(1)), m.group(2)
    fields = {}
    rest2 = _XE_SPILLS.sub(lambda mm: f"{mm.group(1)} spills, {mm.group(2)} fills", rest)
    for num, label in _XE_NUM.findall(rest2):
        key = label.strip().lower().replace(" ", "_")
        fields.setdefault(key, int(num.replace(",", "")))
    if not (fields.keys() & _AGX_MARKERS):
        return None
    spill, _ = kernel_counters.shader_spill("agx", fields)
    if spill is not None:
        fields["spilled"] = spill
    row = {"stage": stage, "isa": "agx", "fields": fields}
    row.update(fields)
    return row


def _parse_xe_line(line):
    """One Intel Xe ``CS SIMD* shader:`` line -> shader row, or None."""
    m = _XE_LINE.match(line.strip())
    if not m:
        return None
    stage, rest = m.group(1), m.group(2)
    fields = {}
    rest2 = _XE_SPILLS.sub(lambda mm: f"{mm.group(1)} spills, {mm.group(2)} fills", rest)
    for num, label in _XE_NUM.findall(rest2):
        key = label.strip().lower().replace(" ", "_")
        fields.setdefault(key, int(num.replace(",", "")))
    if "grf_registers" in fields:
        fields["grf"] = fields.pop("grf_registers")
    if "scratch_memory_size" in fields:
        fields["scratch"] = fields.pop("scratch_memory_size")
    spill, _ = kernel_counters.shader_spill("intel", fields)
    if spill is not None:
        fields["spilled"] = spill
    if not fields:
        return None
    row = {"stage": stage, "isa": "intel", "fields": fields}
    # audit() reads spilled/scratch/grf at row level; keep "fields" for
    # callers that want the raw dump.
    row.update(fields)
    return row


_VUID_RE = re.compile(r"\b(VUID[-\w]+)\b")

_STAT_KEYS = {
    **{key.lower(): value for key, value in pipeline_stats.SHADER_STATS.items()},
    "vgpr": "vgprs", "vgprs": "vgprs",
    "sgpr": "sgprs", "sgprs": "sgprs",
    "lds": "lds", "lds size": "lds", "scratch": "scratch", "scratchsize": "scratch", "scratch size": "scratch",
    "subgroups per simd": "max_waves",
    "spilled vgprs": "spilled_vgprs", "spilled vgpr": "spilled_vgprs",
    "spilled sgprs": "spilled_sgprs", "spilled sgpr": "spilled_sgprs",
    "spilled": "spilled", "spills": "spilled", "spill": "spilled",
    "code size": "code_size",
    "wave": "waves_per_cu",
    "waves per cu": "waves_per_cu", "waves": "waves_per_cu",
    # RADV's "Max Waves" stat is max_simd_waves — already per-SIMD
    # (radv_shader.c generate_shader_stats), unlike a literal per-CU count.
    "max waves": "max_waves",
}


def _num(text):
    try:
        return int(text, 16) if text.lower().startswith("0x") else int(text)
    except ValueError:
        return None


def _shaderstat_token(line):
    """Return immutable tokens; shader rows themselves are built by the reducer."""
    kv = _KV_RE.match(line)
    if kv:
        return "resource", (kv.group(1).lower().strip(), _num(kv.group(2)))
    if line.lstrip().startswith("*****") and not line.strip("* \t"):
        return "blank", None
    folded = line.casefold()
    # Both header grammars contain this token; casefold also covers long-s.
    if "shader" in folded:
        return "header", None
    if "wave" in folded and (wave := _WAVE_RE.search(line)):
        return "wave", int(wave.group(1))
    return ("other" if folded.strip() else "blank"), None


def parse_shaderstats(text):
    """Per-shader stat rows -> [{stage, vgprs, sgprs, lds, scratch, spilled_*, wave, ...}].

    Parses RADV shaderstats blocks, Intel Xe ``CS SIMD* shader:`` lines,
    Honeykrisp AGX ``* shader:`` lines, and ``VK_KHR_pipeline_executable_properties``
    captures (llama.cpp ``GGML_VK_PIPELINE_STATS`` and Fossilize CSV)."""
    # Compiler dumps repeat identical stat rows and disassembly across shaders.
    # Reuse their tokens within this capture, not the mutable output rows.
    tokenize = lru_cache(maxsize=2048)(_shaderstat_token)
    shaders = []
    cur = None
    previous = ""
    for line in text.splitlines():
        kind, payload = tokenize(line)
        if kind == "header" and line.strip("* \t").upper() == "SHADER STATS" and previous.rstrip().endswith(":"):
            if cur and cur.get("_has_stats"):
                shaders.append(cur)
            cur = {"stage": previous.rstrip()[:-1].strip().lower()}
        previous = line
        if kind == "resource":
            if cur is None:
                cur = {"stage": None}
            key, val = payload
            if val is None:
                continue
            # wave-mode keys only — "waves"/"waves per cu"/"max waves" must
            # fall through to _STAT_KEYS (a startswith("wave") test steals
            # waves_per_cu before the map sees it)
            if key in ("wave", "wavesize", "wave64", "wave32") and val in (32, 64):
                cur["wave"] = val
                cur["_has_stats"] = True
                continue
            field = _STAT_KEYS.get(key)
            if field:
                cur[field] = val
                cur["_has_stats"] = True
            continue
        if kind == "header":
            xe = _parse_xe_line(line)
            if xe:
                if cur is not None and cur.get("_has_stats"):
                    shaders.append(cur)
                    cur = None
                shaders.append(xe)
                continue
            agx = _parse_agx_line(line)
            if agx:
                if cur is not None and cur.get("_has_stats"):
                    shaders.append(cur)
                    cur = None
                shaders.append(agx)
                continue
            stage_m = _STAGE_RE.search(line)
            if stage_m:
                # Rename an empty block, or close a populated one.
                if cur is not None and cur.get("_has_stats"):
                    shaders.append(cur)
                    cur = None
                stage = stage_m.group(1).strip()
                if cur is None:
                    cur = {"stage": stage}
                else:
                    cur["stage"] = stage
                continue
            # A line that mentioned "shader" without a valid header can still
            # carry a wave annotation.
            if cur is not None and "wave" not in cur and (wave := _WAVE_RE.search(line)):
                cur["wave"] = int(wave.group(1))
        elif cur is not None:
            if kind == "wave" and "wave" not in cur:
                cur["wave"] = payload
            elif kind == "blank" and cur.get("_has_stats"):
                shaders.append(cur)
                cur = None
    if cur is not None and cur.get("_has_stats"):
        shaders.append(cur)
    for s in shaders:
        s.pop("_has_stats", None)
    # Also ingest VK_KHR_pipeline_executable_properties captures (llama.cpp / Fossilize),
    # which prefix every row with "ggml_vulkan:   " or format as CSV so the line loop above
    # never matches them.
    if pstats := pipeline_stats.parse(text):
        for r in pstats["rows"]:
            f = dict(r["fields"])
            if r["isa"] != "amd":
                spill, _ = kernel_counters.shader_spill(r["isa"], f)
                if spill is not None:
                    f["spilled"] = spill
            row = {"stage": r["stage"], "isa": r["isa"], "fields": f}
            row.update(f)
            shaders.append(row)
    return shaders


def shader_resources(isa, fields, spilled):
    """The same per-shader evidence for xray receipts and the standalone Vulkan audit."""
    occupancy = None
    if isa == "amd":
        occupancy = occupancy_amd(fields)
        basis = ("driver subgroups/SIMD" if fields.get("max_waves") else
                 "waves/CU divided by two" if fields.get("waves_per_cu") else
                 "aligned VGPR allocation" if fields.get("wave") else "aligned VGPR allocation, wave64 model")
    elif isa == "intel":
        occupancy = occupancy_xe(fields)
        basis = "GRF allocation mode"
    elif isa == "agx":
        occupancy = occupancy_agx(fields)
        if occupancy:
            occupancy.update(wave_size=32, subgroups_per_core=occupancy["threads"] // 32)
            basis = occupancy["source"] + " threads, SIMD32"
    if occupancy:
        occupancy.update(prov="modeled", basis=basis)
    size = fields.get("lds", fields.get("workgroup_memory_size"))
    resources = kernel_counters.resources(occupancy, "LDS" if isa == "amd" else "workgroup", size, spilled)
    shader_analysis.annotate(resources, fields, spilled)
    return resources


def occupancy_text(occ):
    if not occ:
        return ""
    if "subgroups_per_simd" in occ:
        count = f"{occ['subgroups_per_simd']} subgroups/SIMD"
        cap = f"{occ['cap']} subgroups"
    elif "subgroups_per_core" in occ:
        count = f"{occ['subgroups_per_core']} subgroups/core"
        cap = f"{occ['cap']} threads"
    else:
        count = f"{occ['warps']} threads/vector engine"
        cap = f"{occ['cap']} threads"
    return f"{count}, {occ['pct']}% modeled occupancy ({occ['basis']}, cap {cap})"


def parse_validation(text):
    """VK_LAYER_KHRONOS_validation lines -> severity counts + quoted messages."""
    counts, messages, kept = {}, [], {}
    for line in text.splitlines():
        m = _VALIDATION_RE.search(line)
        if not m:
            continue
        sev = m.group(2).lower()
        counts[sev] = counts.get(sev, 0) + 1
        # cap per severity: a flat cap lets >=10 early warnings crowd out a
        # later ERROR, and audit() would then report ok despite counts>0
        if sev in ("error", "warning", "performance") and kept.get(sev, 0) < 10:
            kept[sev] = kept.get(sev, 0) + 1
            vuid = _VUID_RE.search(line)
            messages.append({"severity": sev,
                             "vuid": vuid.group(1) if vuid else None,
                             "line": line.strip()[:200]})
    return {"counts": counts, "messages": messages}


def hot_set_check(workset_bytes, l3_bytes):
    """The L3/Infinity-Cache aliasing flag for a resident benchmark tensor."""
    if workset_bytes is None:
        return {"enabled": False}
    out = {"enabled": True, "workset_bytes": workset_bytes,
           "l3_bytes": l3_bytes, "finding": None}
    if workset_bytes <= 0:
        out["skipped"] = "workset-bytes must be positive"
    elif workset_bytes <= l3_bytes:
        out["finding"] = {"kind": "hot-set-aliasing",
                          "workset_bytes": workset_bytes,
                          "l3_bytes": l3_bytes}
    return out


def audit(paths, workset_bytes=None, l3_bytes=DEFAULT_L3_BYTES):
    """`coreglass/vulkan-stats/v1` over one or more stats/validation logs."""
    texts = []
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise ValueError(f"no such file: {p}")
        texts.append((str(p), p.read_text(errors="replace")))
    shaders, validation = [], {"counts": {}, "messages": []}
    for name, text in texts:
        for s in parse_shaderstats(text):
            s["source"] = name
            isa = s.get("isa", "amd")
            observed, total = kernel_counters.shader_spill(isa, s)
            s.update(shader_resources(isa, s, observed))
            if total is not None:
                s["spilled_total"] = total
            elif observed:
                s["spilled_min"] = observed
            shaders.append(s)
        v = parse_validation(text)
        for sev, n in v["counts"].items():
            validation["counts"][sev] = validation["counts"].get(sev, 0) + n
        validation["messages"].extend(v["messages"])

    findings = []
    occupancy = {"worst_pct": None, "best_pct": None, "low": 0, "total": 0}
    for s in shaders:
        if s.get("occupancy"):
            occupancy["total"] += 1
            pct = s["occupancy"]["pct"]
            occupancy["worst_pct"] = pct if occupancy["worst_pct"] is None else min(occupancy["worst_pct"], pct)
            occupancy["best_pct"] = pct if occupancy["best_pct"] is None else max(occupancy["best_pct"], pct)
            if pct < 50.0:
                occupancy["low"] += 1
    for s in shaders:
        spilled = s.get("spilled_total", s.get("spilled_min"))
        scratch = s.get("scratch") or 0
        if spilled:
            findings.append({"kind": "shader-spill", "stage": s["stage"],
                             "spilled": spilled, "partial": "spilled_min" in s, "source": s["source"]})
        if scratch:
            findings.append({"kind": "shader-scratch", "stage": s["stage"],
                             "scratch": scratch, "source": s["source"]})
        if s.get("isa") == "agx" and (s.get("loop_cf_drains") or 0) > 0:
            findings.append({"kind": "agx3-loop-cf-drain", "stage": s["stage"],
                             "loop_cf_drains": s["loop_cf_drains"], "source": s["source"]})
    for msg in validation["messages"]:
        if msg["severity"] == "error":
            findings.append({"kind": "validation-error",
                             "vuid": msg["vuid"], "line": msg["line"]})
    err_count = validation["counts"].get("error", 0)
    err_quoted = sum(1 for m in validation["messages"] if m["severity"] == "error")
    if err_count > err_quoted:
        findings.append({"kind": "validation-error", "vuid": None,
                         "line": f"{err_count - err_quoted} further "
                                 f"error-severity message(s) not quoted"})

    hot = hot_set_check(workset_bytes, l3_bytes)
    if hot.get("finding"):
        findings.append(hot["finding"])

    return {"schema": AUDIT_SCHEMA, "files": [n for n, _ in texts],
            "ok": not findings, "shaders": shaders,
            "validation": validation, "hot_set": hot, "findings": findings,
            "occupancy": occupancy, **shader_analysis.summary(shaders)}


def audit_text(report):
    lines = [f"vulkan stats: {len(report['files'])} file(s)"]
    lines.append(f"  shaders: {len(report['shaders'])}")
    occ = report.get("occupancy")
    if occ and occ.get("total"):
        lines.append(f"  occupancy: worst={occ['worst_pct']}% best={occ['best_pct']}% "
                     f"below-50%={occ['low']}/{occ['total']}")
    for s in report["shaders"]:
        lines.extend(f"    {note}" for note in shader_analysis.notes(s["stage"] or "?", s))
        occ_txt = occupancy_text(s.get("occupancy"))
        if s.get("isa") == "agx":
            agx3 = []
            if s.get("carriers"):
                agx3.append(f"Carriers={s['carriers']}")
            if s.get("loop_cf_drains"):
                agx3.append(f"LoopCFDrains={s['loop_cf_drains']}")
            tail = (" " + " ".join(agx3)) if agx3 else ""
            lines.append(f"    {s['stage'] or '?'}: GPRs={s.get('gprs', '?')} "
                         f"Threads={s.get('threads', '?')} {occ_txt} "
                         f"Spilled={s.get('spilled_total', '?')} "
                         f"Scratch={s.get('scratch', '?')}{tail}")
            continue
        wave = f"wave{s['wave']}" if s.get("wave") else "wave?"
        lines.append(f"    {s['stage'] or '?'}: VGPRs={s.get('vgprs', '?')} "
                     f"SGPRs={s.get('sgprs', '?')} LDS={s.get('lds', '?')} "
                     f"Spilled={s.get('spilled_total', '?')} "
                     f"Scratch={s.get('scratch', '?')} {wave} {occ_txt}".rstrip())
    c = report["validation"]["counts"]
    if c:
        lines.append("  validation: " +
                     ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
    hot = report["hot_set"]
    if hot.get("enabled"):
        if hot.get("finding"):
            lines.append(f"  hot-set: workset {hot['workset_bytes']} B <= "
                         f"L3 {hot['l3_bytes']} B — ALIASED")
        else:
            lines.append(f"  hot-set: workset {hot['workset_bytes']} B > "
                         f"L3 {hot['l3_bytes']} B — clean")
    if report["findings"]:
        lines.append(f"  FINDINGS: {len(report['findings'])}")
        for f in report["findings"][:15]:
            kind = f["kind"]
            if kind == "shader-spill":
                prefix = "at least " if f.get("partial") else ""
                lines.append(f"    {f['stage']}: {prefix}{f['spilled']} spilled regs")
            elif kind == "shader-scratch":
                lines.append(f"    {f['stage']}: scratch {f['scratch']} B")
            elif kind == "agx3-loop-cf-drain":
                lines.append(f"    {f['stage']}: {f['loop_cf_drains']} AGX3 loop control-flow drain(s)")
            elif kind == "validation-error":
                lines.append(f"    validation {f.get('vuid') or 'error'}: {f['line'][:80]}")
            elif kind == "hot-set-aliasing":
                lines.append(f"    benchmark workset {f['workset_bytes']} B fits "
                             f"inside L3 {f['l3_bytes']} B — cache-resident, not DRAM")
    else:
        lines.append("  no findings")
    return "\n".join(lines)
