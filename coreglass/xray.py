"""Unified cross-vendor x-ray ingestion (JOSHUA #12799).

One `coreglass xray` command reads the receipts the fleet's profiler tools
already emit and prints bottleneck attribution plus roofline headroom, so a
kernel lane sees where the time goes before it patches anything.

Supported receipts (content-sniffed, any mix in one invocation):

  cuda-xray analyze    schema "cuda-xray-analyze/1"  (`cuda-xray analyze --out`)
                       per-kernel registers, spill loads/stores, local memory,
                       occupancy, labeled heuristics
  cuda-xray dossier    schema "cuda-xray-dossier/1"  (`cuda-xray dossier --out`)
                       gate.sol_headroom_pct / max_sol_pct / e2e_share_pct
  cuda-xray world      schema "cuda-xray-world-model/1"
                       per-kernel sol_pct headroom history
  metal-xray analyze   {"air_profile", "cost_estimate"} JSON
                       (`metal-xray analyze --output-format json`): register
                       proxy, threadgroup bytes, barriers, per-workload
                       mem/compute/launch split, dominant regime
  cpu-xray receipt     {"host", "memory_probe", "static_discovery"} JSON
                       (the live-receipt shape): stream GB/s, MLP probe,
                       hotspot exclusive % and Amdahl ceilings
  AGX/Xe shaderdb      driver stderr text: "CS shader: N instrs, ...,
                       N:N spills:fills, ..." lines (AGX_MESA_DEBUG=shaderdb
                       on Honeykrisp; the same stats framework on ANV/Xe)
  omarchy-mlx census   analysis-*.json ({"steady", "top_kernels_by_gpu_ms"}):
                       per-kernel GPU-time shares and gpu busy fraction

Every row keeps `prov`/`src` per docs/DESIGN.md. Derived numbers (headroom
percentages, regime shares) are `modeled` with the rule stated; raw counters
are `measured`.
"""

import json
import re
from pathlib import Path

REPORT_SCHEMA = "coreglass/xray-report/v1"
BUNDLE_SCHEMA = "coreglass/v1"

# ---------------------------------------------------------------------------
# Normalized record shapes
#
# parse_* returns a dict:
#   tool        producer name
#   kind        receipt kind
#   attribution [{component, label, value, unit, share?, note?, prov, src}]
#   headroom    [{label, value, ceiling, unit, note?, prov, src}]
#   flags       [str]  compiler-pressure / caveats a lane should read first
#   meta        {chip?, host?, kernel_name?, ...} free-form context
# ---------------------------------------------------------------------------


def _src(path):
    return str(path)


def _att(component, label, value, unit, src, prov="measured", share=None, note=None):
    row = {"component": component, "label": label, "value": value, "unit": unit,
           "prov": prov, "src": src}
    if share is not None:
        row["share"] = share
    if note:
        row["note"] = note
    return row


def _head(label, value, ceiling, unit, src, prov="measured", note=None):
    row = {"label": label, "value": value, "ceiling": ceiling, "unit": unit,
           "prov": prov, "src": src}
    if ceiling:
        row["headroom_pct"] = round(100.0 * (ceiling - value) / ceiling, 1)
        row["factor"] = round(ceiling / value, 3) if value else None
    if note:
        row["note"] = note
    return row


# ---------------------------------------------------------------------------
# cuda-xray
# ---------------------------------------------------------------------------

def _cuda_analyze(d, path):
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "analyze", "attribution": [], "headroom": [],
           "flags": [], "meta": {"arch": d.get("arch"), "chip": d.get("chip")}}
    total_spills = 0
    for k in d.get("kernels") or []:
        name = k.get("short_name") or k.get("name") or k.get("kernel", "?")
        spills = (k.get("spill_stores") or 0) + (k.get("spill_loads") or 0)
        total_spills += spills
        occ = k.get("occupancy") or {}
        occ_pct = (occ.get("theoretical_occupancy_pct") if isinstance(occ, dict) else None)
        if occ_pct is None and isinstance(occ, (int, float)):
            occ_pct = occ
        regs = k.get("registers")
        local_b = k.get("local_mem_bytes") or 0
        if spills:
            out["flags"].append(f"{name}: {spills} spill ops (stores {k.get('spill_stores')}, "
                                f"loads {k.get('spill_loads')}), {local_b} B local memory")
        if regs and regs >= 128:
            out["flags"].append(f"{name}: {regs} registers — occupancy cliff risk on "
                                f"{d.get('arch', '?')}")
        if local_b:
            out["flags"].append(f"{name}: {local_b} B local memory per thread")
        heur = k.get("heuristics") or []
        if isinstance(heur, dict):
            heur = [{"name": kk, "severity": vv} for kk, vv in heur.items()]
        for h in heur if isinstance(heur, list) else []:
            if not isinstance(h, dict):
                continue
            sev = str(h.get("severity", "")).lower()
            msg = str(h.get("message", ""))
            if sev in ("high", "medium") or any(
                    w in (h.get("name", "") + " " + msg).lower()
                    for w in ("spill", "occup", "roofline", "bound", "local")):
                out["flags"].append(f"{name}: {h.get('name', 'heuristic')} "
                                    f"[{sev or '?'}] — {msg[:160]}")
        if spills or (regs and regs >= 128) or local_b:
            note = f"{regs or '?'} regs"
            if occ_pct is not None:
                note += f", occupancy {occ_pct}"
            if local_b and not spills and not (regs and regs >= 128):
                note += f", {local_b} B local"
            out["attribution"].append(_att(
                "gpu", name,
                spills or (regs if regs and regs >= 128 else 0) or local_b,
                "spill-ops" if spills else ("registers" if regs and regs >= 128 else "bytes"),
                src, note=note))
    if total_spills:
        out["flags"].insert(0, f"{total_spills} total spill ops across {d.get('kernel_count', '?')} kernels")
    return out


def _cuda_dossier(d, path):
    src = _src(path)
    gate = d.get("gate") or {}
    out = {"tool": "cuda-xray", "kind": "dossier", "attribution": [], "headroom": [],
           "flags": [], "meta": {"kernel": d.get("kernel"), "arch": d.get("arch"),
                                 "gate_status": gate.get("status"),
                                 "authorized": d.get("authorized")}}
    # SOL split: how saturated each roofline axis already is.
    for key, label in (("sol_bw_pct", "DRAM bw SOL"), ("sol_memory_pct", "memory SOL"),
                       ("sol_compute_pct", "SM SOL")):
        v = gate.get(key)
        if v is not None:
            out["attribution"].append(_att("gpu", label, v, "% SOL", src))
    max_sol = gate.get("max_sol_pct")
    if max_sol is not None:
        out["headroom"].append(_head(
            f"SOL headroom {d.get('kernel', '?')}", max_sol, 100.0, "% SOL", src,
            note=f"gate {gate.get('status')}; e2e share {gate.get('e2e_share_pct')}%; "
                 f"policy: {gate.get('eligibility_policy', '')}"))
    if gate.get("e2e_share_pct") is not None:
        out["attribution"].append(_att("host", "verified app e2e share",
                                       gate["e2e_share_pct"], "%", src))
    for w in gate.get("warnings") or []:
        out["flags"].append(str(w))
    if gate.get("status") and str(gate.get("status")).startswith("BLOCK"):
        out["flags"].append(f"dossier gate {gate.get('status')}: {gate.get('reason', '')}")
    return out


def _cuda_world(d, path):
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "world-model", "attribution": [], "headroom": [],
           "flags": [], "meta": {"target": d.get("canonical_target") or d.get("target"),
                                 "arch": d.get("arch")}}
    attempts = d.get("attempts") or []
    by_status = {}
    for a in attempts:
        st = str(a.get("status", "?")).upper()
        by_status[st] = by_status.get(st, 0) + 1
        sol = a.get("median_sol_headroom_pct")
        if sol is None:
            sol = a.get("worst_case_sol_headroom_pct")
        if sol is not None:
            out["headroom"].append(_head(
                f"SOL headroom attempt {a.get('attempt_id', '?')}", 100.0 - sol, 100.0,
                "%", src, note=f"status {st}"))
    if by_status:
        out["attribution"].append(_att(
            "gpu", "attempts by verdict", sum(by_status.values()), "count", src,
            note=", ".join(f"{k}={v}" for k, v in sorted(by_status.items()))))
    return out


# ---------------------------------------------------------------------------
# metal-xray
# ---------------------------------------------------------------------------

def _metal_analyze(d, path):
    src = _src(path)
    est = d.get("cost_estimate") or {}
    air = d.get("air_profile") or {}
    out = {"tool": "metal-xray", "kind": "analyze", "attribution": [], "headroom": [],
           "flags": [], "meta": {"chip": d.get("chip"),
                                 "kernel": est.get("function_name") or air.get("function_name"),
                                 "family": est.get("family"),
                                 "backend": d.get("backend")}}
    for f in est.get("bottleneck_flags") or []:
        out["flags"].append(str(f))
    regs = air.get("est_live_regs_32b")
    if regs:
        out["attribution"].append(_att(
            "gpu", "live registers (AIR proxy)", regs, "regs32", src,
            note="backward-liveness estimate, not allocated GPU registers"))
    if air.get("static_tg_bytes"):
        out["attribution"].append(_att("gpu", "static threadgroup", air["static_tg_bytes"],
                                       "B", src))
    if air.get("barriers_in_loop"):
        out["attribution"].append(_att("gpu", "barriers in loop", air["barriers_in_loop"],
                                       "count", src))
    # per-workload regime split: mem vs compute vs launch microseconds
    wcs = est.get("workload_costs") or []
    if wcs:
        total = sum(w.get("est_total_us") or 0 for w in wcs)
        if total > 0:
            for part in ("est_mem_us", "est_compute_us", "est_launch_us"):
                s = sum(w.get(part) or 0 for w in wcs)
                lane = {"est_mem_us": "mem", "est_compute_us": "compute",
                        "est_launch_us": "launch"}[part]
                out["attribution"].append(_att(
                    "gpu", f"{lane} regime", round(s, 1), "us", src,
                    prov="modeled", share=round(s / total, 3),
                    note="sum over modeled workloads; rule: cost_model regime split"))
    out["meta"]["primary_bottleneck"] = est.get("primary_bottleneck")
    out["meta"]["geomean_est_us"] = est.get("geomean_est_us")
    out["meta"]["worst_workload_est_us"] = est.get("worst_workload_est_us")
    if est.get("eligible_for_ranking") is False:
        out["flags"].append("cost estimate not eligible for ranking: "
                            + "; ".join(est.get("limitations") or []))
    return out


# ---------------------------------------------------------------------------
# cpu-xray
# ---------------------------------------------------------------------------

def _cpu_xray(d, path):
    src = _src(path)
    out = {"tool": "cpu-xray", "kind": "live-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {"host": (d.get("host") or {}).get("brand")}}
    probe = d.get("memory_probe") or {}
    gbs = probe.get("stream_read_gbs")
    if gbs:
        out["headroom"].append(_head("stream read bandwidth", gbs, None, "GB/s", src,
                                     note="no DRAM ceiling in the receipt; compare to the "
                                          "chip's spec by hand"))
        mlp = (probe.get("mlp_probe") or {}).get("mlp8_speedup")
        if mlp:
            out["attribution"].append(_att("cpu", "MLP-8 speedup", mlp, "x", src,
                                           note="parallel-chain MSHR probe"))
    disc = d.get("static_discovery") or {}
    hotspots = disc.get("hotspots") or []
    for h in hotspots[:8]:
        pct = h.get("exclusive_pct")
        if pct is None:
            continue
        ceiling = h.get("amdahl_max_ceiling")
        out["attribution"].append(_att(
            "cpu", h.get("bare_name") or h.get("symbol") or "?", pct, "%", src,
            share=round(pct / 100.0, 4),
            note=(f"{h.get('source_location', '?')}; Amdahl ceiling {ceiling}"
                  if ceiling else h.get("source_location", ""))))
        if ceiling:
            # amdahl_max_ceiling is a whole-program speedup multiplier S=1/(1-p).
            # Emit it as speedup headroom: 1.0x today vs Sx if the function vanished.
            if ceiling > 1:
                out["headroom"].append(_head(
                    f"Amdahl ceiling {h.get('bare_name') or h.get('symbol')}",
                    1.0, ceiling, "x program", src,
                    prov="modeled",
                    note="exclusive share "
                         f"{pct}%; cap if this function got infinitely fast"))
    if disc.get("static_weight") is not None:
        out["meta"]["static_weight"] = disc["static_weight"]
    return out


# ---------------------------------------------------------------------------
# AGX / Xe shaderdb stderr text
# ---------------------------------------------------------------------------

# AGX: "CS shader: 2823 instrs, 2610 alu, ..., 67 gprs, ..., 0:0 spills:fills, ..."
# (comma-separated, field order per src/util/shader_stats.xml AGX2).
# Intel/brw (Xe): "SIMD16 shader: 1234 instructions. 2 loops. 5678 cycles.
# 0:0 spills:fills, 17 sends, scheduled with mode top-down. ..." — period-
# separated sentences, different label vocabulary.
_SHADER_LINE = re.compile(r"^([A-Za-z][A-Za-z0-9]{0,7})\s+shader:\s*(.*)$")
_NUM_LABEL = re.compile(r"(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _/-]*?)(?=,|$)")
_SPILLS_FILLS = re.compile(r"(\d+):(\d+)\s+spills:fills")
_BRW_SEG = re.compile(r"^\s*(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _-]*?)\s*$")


def _brw_fields(rest):
    """Parse an Intel/brw `* shader:` stat line (period-separated sentences)."""
    fields = {}
    for seg in re.split(r"\.\s*", rest):
        m = _SPILLS_FILLS.search(seg)
        if m:
            fields["spills"] = int(m.group(1))
            fields["fills"] = int(m.group(2))
        # "17 sends" can share a sentence with spills:fills after a comma
        for num, label in re.findall(r"(\d[\d,]*)\s+([A-Za-z][A-Za-z0-9 _-]*?)(?=,|\.|$)", seg):
            key = label.strip().lower().replace(" ", "_")
            if key in ("spills:fills",):
                continue
            fields.setdefault(key, int(num.replace(",", "")))
    return fields


def parse_shaderdb_text(text, path):
    """Parse `* shader:` statistics lines (AGX and Intel/brw) into rows."""
    src = _src(path)
    rows = []
    for line in text.splitlines():
        m = _SHADER_LINE.match(line.strip())
        if not m:
            continue
        stage, rest = m.group(1), m.group(2)
        fields = {}
        rest2 = _SPILLS_FILLS.sub(lambda mm: f"{mm.group(1)} spills, {mm.group(2)} fills", rest)
        for num, label in _NUM_LABEL.findall(rest2):
            key = label.strip().lower().replace(" ", "_")
            fields[key] = int(num.replace(",", ""))
        # Intel/brw lines are period-separated; the AGX comma regex can still
        # pick up spills:fills/sends from them, so prefer the richer parse.
        if ". " in rest or stage.upper().startswith("SIMD"):
            bf = _brw_fields(rest)
            if len(bf) > len(fields):
                fields = bf
        if not fields:
            continue
        rows.append({"stage": stage, "fields": fields, "raw": line.strip()})
    return rows


def _shaderdb(path, rows):
    src = _src(path)
    # The same shader is often dumped once per pipeline compile; collapse
    # identical stat lines and keep the multiplicity in the note.
    dedup = {}
    for r in rows:
        key = (r["stage"], tuple(sorted(r["fields"].items())))
        dedup.setdefault(key, {"stage": r["stage"], "fields": r["fields"], "count": 0})
        dedup[key]["count"] += 1
    rows = sorted(dedup.values(),
                  key=lambda r: -(r["fields"].get("spills", 0) + r["fields"].get("fills", 0)
                                  or r["fields"].get("gprs", 0)
                                  or r["fields"].get("instructions", r["fields"].get("instrs", 0))))
    unique = len(rows)
    rows = rows[:16]
    out = {"tool": "shaderdb", "kind": "agx/xe-stats", "attribution": [], "headroom": [],
           "flags": [], "meta": {"shaders": unique, "shown": len(rows)}}
    spill_total = sum(r["fields"].get("spills", 0) + r["fields"].get("fills", 0)
                      for r in dedup.values())
    gpr_max = max((r["fields"].get("gprs", r["fields"].get("registers", 0))
                   for r in dedup.values()), default=0)
    scratch_max = max((r["fields"].get("scratch", 0) for r in dedup.values()), default=0)
    for r in rows:
        f = r["fields"]
        spills = f.get("spills", 0)
        fills = f.get("fills", 0)
        gprs = f.get("gprs", f.get("registers", 0))
        scratch = f.get("scratch", 0)
        label = f"{r['stage']} shader ({f.get('instrs', f.get('instructions', '?'))} instrs)"
        note_bits = []
        if spills or fills:
            note_bits.append(f"{spills} spills / {fills} fills")
        if scratch:
            note_bits.append(f"{scratch} B scratch")
        if gprs:
            note_bits.append(f"{gprs} gprs")
        if r.get("count", 1) > 1:
            note_bits.append(f"x{r['count']} compiles")
        out["attribution"].append(_att(
            "gpu", label,
            spills + fills or gprs or f.get("instrs", f.get("instructions", 0)),
            "spill-ops" if (spills or fills) else ("gprs" if gprs else "instrs"),
            src, share=None, note="; ".join(note_bits) or None))
        if spills or fills:
            out["flags"].append(f"{label}: {spills} spills / {fills} fills, "
                                f"{scratch} B scratch — register pressure spills to memory")
        elif gprs and gprs >= 64:
            out["flags"].append(f"{label}: {gprs} gprs at zero spills — near the AGX occupancy edge")
    if unique:
        spill_free = sum(1 for r in dedup.values()
                         if not (r["fields"].get("spills", 0) + r["fields"].get("fills", 0)))
        out["meta"].update({"max_gprs": gpr_max, "max_scratch_bytes": scratch_max,
                            "total_spill_ops": spill_total})
        out["headroom"].append(_head(
            "spill-free shader share", 100.0 * spill_free / unique,
            100.0, "%", src, prov="modeled",
            note="share of unique captured shaders with zero spill/fill ops"))
    return out


# ---------------------------------------------------------------------------
# omarchy-mlx per-op census (analysis-*.json)
# ---------------------------------------------------------------------------

def _omarchy_census(d, path):
    src = _src(path)
    out = {"tool": "omarchy-mlx", "kind": "op-census", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    steady = d.get("steady") or {}
    top = d.get("top_kernels_by_gpu_ms") or []
    total_ms = steady.get("gpu_ms_total") or sum(t[1] for t in top if len(t) > 1)
    if total_ms:
        for name, ms, *rest in top[:12]:
            count = rest[0] if rest else None
            share = ms / total_ms if total_ms else None
            out["attribution"].append(_att(
                "gpu", name, round(ms, 3), "gpu-ms", src,
                share=round(share, 4) if share else None,
                note=f"{count} dispatches" if count else None))
    busy = steady.get("gpu_busy_fraction")
    if busy is not None:
        out["headroom"].append(_head("GPU busy fraction", busy * 100, 100.0, "%", src,
                                     note=f"steady tok/s {steady.get('tok_s_from_wall')}, "
                                          f"{steady.get('dispatches_per_token_median')} dispatches/token"))
    wall = steady.get("wall_ms_median")
    gpu = steady.get("gpu_ms_median")
    if wall and gpu:
        out["attribution"].append(_att(
            "host", "host+submit share per token", round(wall - gpu, 3), "ms", src,
            prov="modeled", share=round((wall - gpu) / wall, 4),
            note="wall median minus GPU median; rule: steady window"))
    out["meta"].update({"tok_s": steady.get("tok_s_from_wall"),
                        "tokens": d.get("tokens")})
    return out


# ---------------------------------------------------------------------------
# Detection and ingestion
# ---------------------------------------------------------------------------

def _detect_json(d):
    if not isinstance(d, dict):
        return None
    schema = d.get("schema")
    if schema == "cuda-xray-analyze/1":
        return "cuda-analyze"
    if schema in ("cuda-xray-dossier/1",):
        return "cuda-dossier"
    if schema == "cuda-xray-world-model/1":
        return "cuda-world"
    if "cost_estimate" in d and "air_profile" in d:
        return "metal-analyze"
    if "memory_probe" in d and "static_discovery" in d:
        return "cpu-xray"
    if "steady" in d and "top_kernels_by_gpu_ms" in d:
        return "omarchy-census"
    if schema == "cuda-xray-app-wall-receipt/1":
        return "cuda-wall"
    return None


def _cuda_wall(d, path):
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "app-wall-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    # wall receipt: verified app wall time; emit as attribution vs any gpu span when present
    wall_ms = d.get("wall_ms") or d.get("app_wall_ms")
    if wall_ms:
        out["attribution"].append(_att("host", "verified app wall", wall_ms, "ms", src))
    for k in ("gpu_busy_ms", "gpu_span_ms", "kernel_ms"):
        if isinstance(d.get(k), (int, float)):
            out["attribution"].append(_att("gpu", k, d[k], "ms", src))
    return out


def parse(path):
    """Parse one receipt file into a normalized xray record, or None if unrecognized."""
    path = Path(path)
    text = path.read_text(errors="replace")
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            d = json.loads(text)
        except json.JSONDecodeError:
            d = None
        if isinstance(d, dict):
            kind = _detect_json(d)
            if kind:
                fn = {"cuda-analyze": _cuda_analyze, "cuda-dossier": _cuda_dossier,
                      "cuda-world": _cuda_world, "cuda-wall": _cuda_wall,
                      "metal-analyze": _metal_analyze, "cpu-xray": _cpu_xray,
                      "omarchy-census": _omarchy_census}[kind]
                return fn(d, path)
        if isinstance(d, list):
            return None
    rows = parse_shaderdb_text(text, path)
    if rows:
        return _shaderdb(path, rows)
    return None


def ingest(paths):
    """Parse every receipt; returns the xray report dict."""
    records, skipped = [], []
    for p in paths:
        try:
            rec = parse(p)
        except Exception as exc:  # noqa: BLE001 — one bad receipt never sinks the report
            skipped.append({"src": str(p), "error": f"parser failed: {exc}"})
            continue
        if rec is None:
            skipped.append({"src": str(p), "error": "unrecognized receipt format"})
        else:
            records.append(rec)
    return build_report(records, skipped)


def build_report(records, skipped):
    attribution, headroom, flags, sources = [], [], [], []
    tools = []
    for rec in records:
        tools.append(f"{rec['tool']}:{rec['kind']}")
        for row in rec["attribution"]:
            row.setdefault("prov", "measured")
            attribution.append(row)
        headroom.extend(rec["headroom"])
        flags.extend(f"[{rec['kind']}] {f}" for f in rec["flags"])
        srcs = {r["src"] for r in rec["attribution"] + rec["headroom"]}
        sources.extend(sorted(srcs))
    # de-dup flags preserving order
    seen, flags_u = set(), []
    for f in flags:
        if f not in seen:
            seen.add(f)
            flags_u.append(f)
    return {"schema": REPORT_SCHEMA, "tools": tools, "sources": sorted(set(sources)),
            "attribution": attribution, "headroom": headroom, "flags": flags_u,
            "skipped": skipped}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fmt(v, unit):
    if v is None:
        return "–"
    if isinstance(v, float):
        v = round(v, 3)
    return f"{v} {unit}".strip()


def _cell(v):
    return str(v).replace("|", "\\|") if v is not None else ""


def markdown(report, title="xray"):
    lines = [f"# Coreglass x-ray: {title}", ""]
    if report["tools"]:
        lines.append("Tools: " + ", ".join(report["tools"]))
        lines.append("")
    if report["flags"]:
        lines.append("## Compiler pressure / caveats")
        lines += [f"- {f}" for f in report["flags"]]
        lines.append("")
    if report["headroom"]:
        lines.append("## Roofline headroom (largest factor first)")
        lines.append("| factor | achieved | ceiling | headroom | label | prov | src |")
        lines.append("|---|---|---|---|---|---|---|")
        rows = [h for h in report["headroom"] if h.get("factor")]
        for h in sorted(rows, key=lambda h: -(h["factor"] or 0)):
            lines.append(f"| {h['factor']}x | {_fmt(h['value'], h['unit'])} | "
                         f"{_fmt(h['ceiling'], h['unit'])} | {h.get('headroom_pct', '–')}% | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        noceil = [h for h in report["headroom"] if not h.get("ceiling")]
        for h in noceil:
            lines.append(f"| – | {_fmt(h['value'], h['unit'])} | no ceiling | – | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        # ceiling exists but value is 0 (or non-finite factor): show the ceiling honestly
        zerof = [h for h in report["headroom"]
                 if h.get("ceiling") and not h.get("factor")]
        for h in zerof:
            lines.append(f"| – | {_fmt(h['value'], h['unit'])} | "
                         f"{_fmt(h['ceiling'], h['unit'])} | {h.get('headroom_pct', '–')}% | "
                         f"{_cell(h['label'])} | {h['prov']} | `{h['src']}` |")
        lines.append("")
    if report["attribution"]:
        lines.append("## Bottleneck attribution")
        lines.append("| share | value | component | label | note | src |")
        lines.append("|---|---|---|---|---|---|")
        for a in sorted(report["attribution"],
                        key=lambda a: -(a.get("share") if a.get("share") is not None else -1)):
            share = f"{a['share'] * 100:.1f}%" if a.get("share") is not None else "–"
            note = _cell(a.get("note"))
            lines.append(f"| {share} | {_fmt(a['value'], a['unit'])} | {_cell(a['component'])} | "
                         f"{_cell(a['label'])} | {note} | `{a['src']}` |")
        lines.append("")
    if report["skipped"]:
        lines.append("## Skipped")
        lines += [f"- `{s['src']}`: {s['error']}" for s in report["skipped"]]
        lines.append("")
    lines.append("prov: measured = parsed counter; modeled = derived by a stated rule. "
                 "No stand-in values: a missing ceiling renders as 'no ceiling'.")
    return "\n".join(lines) + "\n"


def to_bundle(report):
    """Emit a coreglass/v1 bundle so `coreglass build` can render xray headroom
    as findings. Attribution rows without a ceiling stay report-only."""
    metrics = []
    for i, h in enumerate(report["headroom"]):
        if not h.get("ceiling"):
            continue
        metrics.append({"id": f"xray.{i}.{re.sub(r'[^a-z0-9]+', '.', h['label'].lower()).strip('.')}",
                        "component": "gpu", "label": h["label"],
                        "value": h["value"], "ceiling": h["ceiling"], "unit": h["unit"],
                        "prov": h["prov"], "src": h["src"]})
    return {"schema": BUNDLE_SCHEMA,
            "title": "x-ray receipts",
            "host": {},
            "metrics": metrics,
            "sources": sorted(set(report["sources"])),
            "not_captured": ["per-kernel attribution detail (see `coreglass xray` markdown)"]}
