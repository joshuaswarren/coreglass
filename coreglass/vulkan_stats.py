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
from pathlib import Path

AUDIT_SCHEMA = "coreglass/vulkan-stats/v1"
DEFAULT_L3_BYTES = 96 << 20  # RDNA3-class Infinity Cache; --l3-bytes overrides

_STAGE_RE = re.compile(
    r"(?:shader\s+stats\s+for|shader\s*:|shader\s+(?:stage|type)\s*[:=])\s*"
    r"([A-Za-z0-9_+.\-/ ]+)", re.I)
# "VGPRs: 24", "num_sgprs = 96", "LDS: 0", "Scratch: 0", "ScratchSize: 0 bytes",
# "Spilled VGPRs: 0", "spill_stores: 0" — one key: value per line.
_KV_RE = re.compile(
    r"^\s*(vgprs?|sgprs?|lds|scratch(?:size)?|spilled?\s*vgprs?|spilled?\s*sgprs?|"
    r"spill(?:ed)?s?|code\s*size|wave(?:size|64|32)?|waves?(?:\s*per\s*cu)?|"
    r"max(?:imum)?\s*waves?)\s*[:=]\s*([0-9xa-f]+)\s*(bytes?|b|w(?:ave)?64|w32)?\s*$",
    re.I)
_WAVE_RE = re.compile(r"wave\s*(32|64)\b", re.I)
_VALIDATION_RE = re.compile(
    r"(validation)\s+(error|warning|performance|info|verbose|debug)\b", re.I)
_VUID_RE = re.compile(r"\b(VUID[-\w]+)\b")

_STAT_KEYS = {
    "vgpr": "vgprs", "vgprs": "vgprs",
    "sgpr": "sgprs", "sgprs": "sgprs",
    "lds": "lds", "scratch": "scratch", "scratchsize": "scratch",
    "spilled vgprs": "spilled_vgprs", "spilled vgpr": "spilled_vgprs",
    "spilled sgprs": "spilled_sgprs", "spilled sgpr": "spilled_sgprs",
    "spilled": "spilled", "spills": "spilled", "spill": "spilled",
    "code size": "code_size",
    "wave": "waves_per_cu",
    "waves per cu": "waves_per_cu", "max waves": "waves_per_cu",
    "waves": "waves_per_cu",
}


def _num(text):
    try:
        return int(text, 16) if text.lower().startswith("0x") else int(text)
    except ValueError:
        return None


def parse_shaderstats(text):
    """Per-shader stat rows -> [{stage, vgprs, sgprs, lds, scratch, spilled_*, wave}]."""
    shaders = []
    cur = None
    for line in text.splitlines():
        stage_m = _STAGE_RE.search(line)
        kv_m = _KV_RE.match(line)
        if stage_m and not kv_m:
            # a new stage header: flush the finished block if it has stats,
            # else rename the still-empty one (headers can nest e.g.
            # "Shader: vs")
            if cur is not None and cur.get("_has_stats"):
                shaders.append(cur)
                cur = None
            if cur is None:
                cur = {"stage": stage_m.group(1).strip()}
            else:
                cur["stage"] = stage_m.group(1).strip()
            continue
        if kv_m:
            if cur is None:
                cur = {"stage": None}
            key = kv_m.group(1).lower().strip()
            val = _num(kv_m.group(2))
            unit = (kv_m.group(3) or "").lower()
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
        wave_m = _WAVE_RE.search(line)
        if wave_m and cur is not None and "wave" not in cur:
            cur["wave"] = int(wave_m.group(1))
        elif cur is not None and cur.get("_has_stats") and not line.strip():
            shaders.append(cur)
            cur = None
    if cur is not None and cur.get("_has_stats"):
        shaders.append(cur)
    for s in shaders:
        s.pop("_has_stats", None)
    return shaders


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
            shaders.append(s)
        v = parse_validation(text)
        for sev, n in v["counts"].items():
            validation["counts"][sev] = validation["counts"].get(sev, 0) + n
        validation["messages"].extend(v["messages"])

    findings = []
    for s in shaders:
        spilled = (s.get("spilled") or 0) + (s.get("spilled_vgprs") or 0) + \
                  (s.get("spilled_sgprs") or 0)
        scratch = s.get("scratch") or 0
        if spilled:
            findings.append({"kind": "shader-spill", "stage": s["stage"],
                             "spilled": spilled, "source": s["source"]})
        if scratch:
            findings.append({"kind": "shader-scratch", "stage": s["stage"],
                             "scratch": scratch, "source": s["source"]})
        s["spilled_total"] = spilled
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
            "validation": validation, "hot_set": hot, "findings": findings}


def audit_text(report):
    lines = [f"vulkan stats: {len(report['files'])} file(s)"]
    lines.append(f"  shaders: {len(report['shaders'])}")
    for s in report["shaders"]:
        wave = f"wave{s['wave']}" if s.get("wave") else "wave?"
        lines.append(f"    {s['stage'] or '?'}: VGPRs={s.get('vgprs', '?')} "
                     f"SGPRs={s.get('sgprs', '?')} LDS={s.get('lds', '?')} "
                     f"Spilled={s.get('spilled_total', 0)} "
                     f"Scratch={s.get('scratch', 0)} {wave}")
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
                lines.append(f"    {f['stage']}: {f['spilled']} spilled regs")
            elif kind == "shader-scratch":
                lines.append(f"    {f['stage']}: scratch {f['scratch']} B")
            elif kind == "validation-error":
                lines.append(f"    validation {f.get('vuid') or 'error'}: {f['line'][:80]}")
            elif kind == "hot-set-aliasing":
                lines.append(f"    benchmark workset {f['workset_bytes']} B fits "
                             f"inside L3 {f['l3_bytes']} B — cache-resident, not DRAM")
    else:
        lines.append("  no findings")
    return "\n".join(lines)
