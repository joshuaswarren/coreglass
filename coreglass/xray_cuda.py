"""CUDA and cuda-xray receipt analyzers."""

import re
import statistics

from coreglass import bench_gates, gate
from coreglass.xray_common import _att, _comp, _dicts, _head, _src


# ---------------------------------------------------------------------------
# cuda-xray
# ---------------------------------------------------------------------------

# `ptxas -v` / `nvcc -Xptxas=-v` stderr resource blocks (same regexes the
# cuda-xray analyzer feeds on) and `cuobjdump --dump-sass` Function sections.
_CU_COMPILING = re.compile(r"Compiling entry function\s+'([^']+)'(?:\s+for\s+'([^']+)')?",
                           re.IGNORECASE)
_CU_PROPS = re.compile(r"Function properties for\s+(\S+)", re.IGNORECASE)
_CU_REGS = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_CU_BARRIERS = re.compile(r"used\s+(\d+)\s+barriers", re.IGNORECASE)
_CU_BYTES = re.compile(r"(\d+)\s+bytes\s+(smem|lmem|stack frame|spill stores|spill loads)",
                       re.IGNORECASE)
_CU_CMEM = re.compile(r"(\d+)\s+bytes\s+cmem(?:\[\d+\])?", re.IGNORECASE)
_CU_CTIME = re.compile(r"Compile time\s*=\s*([0-9.]+)\s*ms", re.IGNORECASE)
_CU_SASS_FN = re.compile(r"^\s*Function\s*:\s*(\S+)")
_CU_SASS_LINE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)")
_CU_SASS_ARCH = re.compile(r"\barch\s*=\s*(sm_\S+)", re.IGNORECASE)


def cuda_resources(text):
    """Key ptxas and SASS data by (name, arch) so one SM never overwrites another's flags."""
    kernels = {}
    cur = None
    cur_arch = None
    for number, line in enumerate(text.splitlines(), 1):
        a = _CU_SASS_ARCH.search(line)
        if a:
            cur_arch = a.group(1)
        m = _CU_COMPILING.search(line) or _CU_PROPS.search(line) or _CU_SASS_FN.match(line)
        if m:
            name = m.group(1)
            arch = (m.group(2) if m.re is _CU_COMPILING else None) or cur_arch
            if arch is None:
                # "Function properties for X" / SASS headers repeat the name
                # without an arch: keep the kernel in flight when it is the
                # same name, else fold onto the most recent same-name kernel —
                # never a phantom (name, None) row.
                if cur is not None and cur[0] == name:
                    continue
                cur = next((kk for kk in reversed(kernels) if kk[0] == name),
                           (name, None))
            else:
                cur = (name, arch)
            if cur not in kernels:
                kernels[cur] = {"line": number, "sass_instrs": 0, "sass_local_ops": 0, "sass_barriers": 0}
            continue
        if cur is None:
            continue
        k = kernels[cur]
        m = _CU_REGS.search(line)
        if m:
            k["registers"] = max(k.get("registers", 0), int(m.group(1)))
        m = _CU_BARRIERS.search(line)
        if m:
            k["barriers"] = max(k.get("barriers", 0), int(m.group(1)))
        for num, key in _CU_BYTES.findall(line):
            key = key.lower().replace(" ", "_")
            k[key] = max(k.get(key, 0), int(num))
        for num in _CU_CMEM.findall(line):
            k["cmem"] = max(k.get("cmem", 0), int(num))
        m = _CU_CTIME.search(line)
        if m:
            k["compile_ms"] = float(m.group(1))
        m = _CU_SASS_LINE.match(line)
        if m:
            op = m.group(1)
            k["sass_instrs"] += 1
            if op.startswith("LDL") or op.startswith("STL"):
                k["sass_local_ops"] += 1
            elif op.startswith("BAR"):
                k["sass_barriers"] += 1
            elif op.startswith("TCGEN05"):
                # Workbook #248: modeled for the SM100-compat check (ops stay in
                # the census, not the unknowns list).
                k["sass_tcgen05"] = k.get("sass_tcgen05", 0) + 1
            else:
                # knife anti-fabrication: an op the model does not read is
                # recorded verbatim under evidence.unknowns, never dropped.
                k.setdefault("unmodeled_ops", []).append(op)
    return kernels


def _cuda_ptxas_sass_text(text, path):
    """Read ptxas -v resource blocks and cuobjdump --dump-sass sections."""
    src = _src(path)
    kernels = cuda_resources(text)
    local_ok, local_reasons = bench_gates.cuobjdump_local_zero_gate(text)
    if not kernels:
        if local_reasons:
            out = {"tool": "cuda-xray", "kind": "cuobjdump-resource", "attribution": [],
                   "headroom": [], "flags": list(local_reasons), "meta": {"local_ok": local_ok},
                   "timeline": [], "compile": []}
            return out
        return None
    out = {"tool": "cuda-xray", "kind": "ptxas-sass", "attribution": [], "headroom": [],
           "flags": [], "meta": {"kernels": len(kernels)}, "timeline": [], "compile": []}
    compile_ms_total = 0.0
    static_fail = {"local_spill": 0, "icache": 0, "tcgen05": 0}
    for (name, arch), k in kernels.items():
        label = f"{name} [{arch}]" if arch else name
        spills = k.get("spill_stores", 0) + k.get("spill_loads", 0)
        regs = k.get("registers", 0)
        note_bits = []
        for key, lab in (("registers", "regs"), ("smem", "B smem"), ("cmem", "B cmem"),
                         ("lmem", "B lmem"), ("stack_frame", "B stack"),
                         ("barriers", "barriers"), ("sass_instrs", "SASS instrs"),
                         ("sass_local_ops", "local mem ops"), ("sass_barriers", "BAR ops"),
                         ("sass_tcgen05", "tcgen05 ops")):
            if k.get(key):
                note_bits.append(f"{k[key]} {lab}")
        if spills:
            out["flags"].append(f"{label}: {spills} B spill stores+loads "
                                f"({k.get('lmem', 0)} B lmem) — register spilling")
        if regs >= 128:
            out["flags"].append(f"{label}: {regs} registers — occupancy cliff risk")
        if k["sass_local_ops"]:
            out["flags"].append(f"{label}: {k['sass_local_ops']} LDL/STL ops in SASS — "
                                "local-memory traffic")
        # Workbook #248: static local-spill / L1 I-cache / tcgen05-on-SM120 checks.
        for flag in bench_gates.cuda_static_checks(
                label, k, arch=arch, tcgen05_ops=k.get("sass_tcgen05", 0)):
            out["flags"].append(flag)
            if "local_spill_bytes" in flag:
                static_fail["local_spill"] += 1
            elif "I-cache" in flag:
                static_fail["icache"] += 1
            elif "tcgen05" in flag:
                static_fail["tcgen05"] += 1
        # One stable unit per metric so --diff never hides a spill drop behind
        # a unit flip: spill bytes and SASS instrs always (when seen), and a
        # registers row only when a ptxas -v block or a cuobjdump table actually
        # reported one. A `--dump-sass` section carries no register count, and
        # `cuda_resources` leaves the key unset there — emitting it would print
        # a fabricated "0 registers" that reads as a measured zero.
        note = "; ".join(note_bits) or None
        has_regs = k.get("registers") is not None
        if has_regs:
            out["attribution"].append(_att("gpu", label, regs, "registers", src,
                                           share=None, note=note))
        out["attribution"].append(_att("gpu", f"{label} spill bytes", spills,
                                       "spill-B", src, share=None))
        if k["sass_instrs"]:
            # the SASS counters (instrs, local ops, BAR ops) stay readable even
            # when there is no register row to hang them on.
            out["attribution"].append(_att("gpu", f"{label} SASS instrs",
                                           k["sass_instrs"], "instrs", src, share=None,
                                           note=None if has_regs else note))
        if k.get("compile_ms"):
            compile_ms_total += k["compile_ms"]

    # Evidence envelope (knife port, #14477): ops the model does not
    # interpret print verbatim under unknowns — never guessed; a kernel
    # with no SASS lines is "analysis not run", never zero instructions.
    unknowns, limitations = [], []
    for (name, arch), k in kernels.items():
        label = f"{name} [{arch}]" if arch else name
        ops = sorted(set(k.get("unmodeled_ops", [])))
        if len(ops) > 96:
            ops, truncated = ops[:96], len(ops) - 96
            limitations.append(f"{label}: unmodeled opcode list truncated "
                               f"({truncated} more mnemonics)")
        if ops:
            unknowns.append({"what": "unmodeled SASS opcodes",
                             "kernel": label, "values": ops})
        if not k["sass_instrs"]:
            unknowns.append({"what": "SASS instruction mix",
                             "kernel": label,
                             "values": ["analysis not run — no dump-sass "
                                        "section for this kernel"]})
        if k.get("registers") is None:
            # A dump-sass section alone carries no register count. Say so
            # rather than let the absent key read as a measured zero.
            unknowns.append({"what": "register count",
                             "kernel": label,
                             "values": ["unmeasured — no ptxas -v block or "
                                        "cuobjdump resource table for this kernel"]})
    if unknowns or limitations:
        limitations.append("opcode model reads LDL/STL and BAR only; every "
                           "other SASS mnemonic is recorded verbatim under "
                           "evidence.unknowns")
        out["evidence"] = {"unknowns": unknowns, "limitations": limitations}

    if compile_ms_total:
        out["compile"].append(_comp("gpu", "ptxas compile time", round(compile_ms_total, 3),
                                    "ms", src))
    out["compile"].append(_comp("gpu", "kernels with resource stats", len(kernels), "kernels", src))
    for reason in local_reasons:
        out["flags"].append(reason)
    if local_reasons:
        out["meta"]["local_ok"] = False
    if any(static_fail.values()):
        out["meta"]["static_check_failures"] = static_fail
    return out


# Ampere+ SchedulerStats stall reasons and the bounded transform each one points at
# (cuda-xray's playbook "stall-to-transform menu").
_STALL_HINT = {
    "long_scoreboard": "DRAM/L2 latency exposed — coalesce, prefetch or double-buffer loads",
    "short_scoreboard": "shared-memory latency — pad strides or swizzle to kill bank conflicts",
    "barrier": "__syncthreads imbalance — double-buffer tiles or rebalance warps",
    "mio_throttle": "MIO queue saturated — widen SMEM ops, hoist LUTs to registers",
    "lg_throttle": "LSU queue full of narrow global ops — coalesce to 128-bit loads",
    "wait": "fixed-latency dependency chains — unroll and interleave independent work",
    "math_pipe_throttle": "math pipe saturated — cut FLOPs/thread or use tensor cores",
    "not_selected": "issue-bound at healthy occupancy — cut instructions, raising occupancy will not help",
    "drain": "warps draining at exit",
    "selected": "issuing — no stall",
    "branch_resolving": "divergent branch resolution — straighten control flow",
    "no_instruction": "instruction fetch misses — L1 I-cache thrash",
    "tex_throttle": "texture/LSU pipe saturated",
    "sleeping": "warps parked by a sync primitive",
    "imc_miss": "immediate-constant cache miss",
    "dispatch_stall": "dispatch port blocked",
    "css_throttle": "constant-space pipe saturated",
    "misc": "miscellaneous stall",
}


def _bytes_note(b):
    for div, unit in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
        if b >= div:
            return f"{b / div:.1f} {unit} moved"
    return f"{b:g} B moved"


def _stall_rows(out, ks, name, src, used, alt=None):
    """Attribution row + flag for a receipt's warp-stall counters (`top_stalls`, dominant first).
    Returns 1 when a row was emitted, so a kernels list without stalls falls back to the
    receipt's summary-level top_stalls. `used` holds emitted labels: --diff folds rows with the
    same key, so a duplicate kernel name gets a disambiguating suffix instead of summing."""
    stalls = [s for s in ks.get("top_stalls") or []
              if isinstance(s, dict) and isinstance(s.get("value"), (int, float))
              and not isinstance(s.get("value"), bool)]
    pct = [s for s in stalls if s.get("unit") == "%"]
    if pct:
        stalls = pct  # one stable unit so --diff sees a real change, not a unit flip
    stalls.sort(key=lambda s: -s["value"])
    if not stalls:
        return 0
    dom = stalls[0]
    stall = str(dom.get("stall") or "?")
    hint = _STALL_HINT.get(stall)
    bits = [f"{s.get('stall', '?')} {s['value']:g}{s.get('unit') or ''}" for s in stalls[:4]]
    note = "; ".join(bits) + (f" — {hint}" if hint else "")
    label = f"{name} warp stall"
    if label in used:
        label = f"{label} [{alt or '?'}]"
    used.add(label)
    out["attribution"].append(_att("gpu", label, dom["value"], dom.get("unit") or "?", src,
                                   share=None, note=note))
    if dom.get("unit") == "%" and dom["value"] >= 25.0 and hint \
            and not stall.startswith(("selected", "drain")):
        out["flags"].append(f"{label}: dominant warp stall {stall} {dom['value']:g}% — {hint}")
    return 1


def _cuda_profile(d, path):
    """cuda-xray `profile --out` (Nsight Systems timeline summary + Nsight Compute kernel metrics)."""
    src = _src(path)
    tl, chip = d.get("timeline") or {}, d.get("chip")
    out = {"tool": "cuda-xray", "kind": "profile", "attribution": [], "headroom": [], "timeline": [],
           "flags": [str(w) for w in d.get("warnings") or []],
           "meta": {"chip": chip.get("chip_id") if isinstance(chip, dict) else chip, "ok": d.get("ok")}}
    kernels = _dicts(tl.get("top_kernels"))
    for k in kernels:
        share = k.get("exclusive_share_pct")
        share = k.get("raw_share_pct") if share is None else share
        out["attribution"].append(_att(
            "gpu", k.get("short_name") or k.get("kernel") or "?", round((k.get("total_us") or 0) / 1e3, 3), "ms", src,
            share=round(share / 100.0, 4) if share is not None else None,
            note=f"{k.get('calls')} calls, avg {k.get('avg_us')} us; share of the GPU trace span"))
    for m in _dicts(tl.get("memory_ops"))[:4]:
        share = m.get("share_pct")
        out["attribution"].append(_att("gpu", m.get("name") or "memory op", round((m.get("total_us") or 0) / 1e3, 3),
                                       "ms", src, share=round(share / 100.0, 4) if share is not None else None,
                                       note=f"{m.get('calls')} calls"))
    if tl.get("wall_span_us"):
        out["timeline"].append({"track": "gpu", "label": None, "spans": sum(k.get("calls") or 0 for k in kernels),
                                "busy_ms": round((tl.get("gpu_busy_us") or 0) / 1e3, 3),
                                "wall_ms": round(tl["wall_span_us"] / 1e3, 3), "busy_pct": tl.get("gpu_busy_pct"),
                                "median_us": None, "p99_us": None, "prov": "measured", "src": src})
        if tl.get("gpu_busy_pct") is not None:
            out["headroom"].append(_head("GPU busy in the trace span", tl["gpu_busy_pct"], 100.0, "%", src,
                                         note=f"{tl.get('gap_count')} idle gaps, largest "
                                              f"{tl.get('largest_gap_us')} us"))
    if tl.get("note"):
        out["flags"].append(str(tl["note"]))
    ncu = d.get("kernel_metrics") or {}
    if not isinstance(ncu, dict):
        ncu = {}
    stall_rows = 0
    used_labels = set()
    for i, k in enumerate(_dicts(ncu.get("kernels"))):
        name = k.get("short_name") or k.get("kernel") or "?"
        sol = [k.get(key) for key in ("sol_bw_pct", "sol_memory_pct", "sol_compute_pct")
               if isinstance(k.get(key), (int, float)) and not isinstance(k.get(key), bool)]
        if sol:
            bits = []
            if k.get("achieved_occupancy_pct") is not None:
                bits.append(f"occupancy {k['achieved_occupancy_pct']}%")
            if k.get("l1_hit_pct") is not None:
                bits.append(f"L1 hit {k['l1_hit_pct']}%")
            if k.get("l2_hit_pct") is not None:
                bits.append(f"L2 hit {k['l2_hit_pct']}%")
            if isinstance(k.get("dram_bytes"), (int, float)) and not isinstance(k.get("dram_bytes"), bool):
                bits.append(_bytes_note(k["dram_bytes"]))
            out["headroom"].append(_head(f"SOL headroom {name}", max(sol), 100.0, "% SOL", src,
                                         note="; ".join(bits) or None))
        stall_rows += _stall_rows(out, k, name, src, used_labels,
                                  k.get("id") or k.get("kernel") or str(i))
    if not stall_rows:
        _stall_rows(out, ncu, "primary kernel", src, used_labels)  # summary-only receipts
    return out


def _cuda_trace(d, path):
    """cuda-xray `analyze-trace --out`: the profile's hotspots mapped to source files."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "trace-analysis", "attribution": [], "headroom": [], "flags": [],
           "meta": {"chip": d.get("chip"), "arch": d.get("arch"), "share_scope": d.get("share_scope")}}
    for h in _dicts(d.get("hotspots")):
        share = h.get("app_e2e_share_pct")
        share = h.get("gpu_span_share_pct") if share is None else share
        matched = (h.get("source_matches") or {}).get("matched")
        out["attribution"].append(_att(
            "gpu", h.get("short_name") or h.get("base_name") or "?", round((h.get("total_us") or 0) / 1e3, 3), "ms",
            src, share=round(share / 100.0, 4) if share is not None else None,
            note=f"{h.get('calls')} calls; source {'matched' if matched else 'not matched'}"))
    if d.get("host_gap_pct"):
        out["flags"].append(f"GPU idle {d['host_gap_pct']}% of the trace span (gaps between kernels)")
    return out


def _cuda_int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _cuda_inst_count(inst, key):
    """One SASS instruction counter (`local_loads`, `tma_count`, `fp8_ops`, ...) as a number or None."""
    if not isinstance(inst, dict):
        return None
    return _cuda_int(inst.get(key))


def _cuda_width_total(inst, key):
    """The `total` of a width-bucketed counter (`global_loads`, `shared_stores`, ...) or None."""
    if not isinstance(inst, dict):
        return None
    bucket = inst.get(key)
    if not isinstance(bucket, dict):
        return None
    return _cuda_int(bucket.get("total"))


def _cuda_analyze(d, path):
    """cuda-xray `analyze --out` (`cuda-xray-analyze/1`): per-kernel resources, the SASS instruction
    census, the occupancy ladder and labeled heuristics.

    The producer reports more than the spill/register pressure rows this parser ranks: a kernel whose
    ptxas block was unavailable still carries SASS local-load/store counts, an occupancy model that says
    how many registers to cut to gain a block per SM, and an `unavailable_fields` /
    `unavailable_reasons` map naming every counter it could not measure. Those land here as rows,
    headroom and evidence unknowns — a null counter is an unknown, never a zero."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "analyze", "attribution": [], "headroom": [],
           "flags": [], "meta": {"arch": d.get("arch"), "chip": d.get("chip")}}
    total_spills = 0
    unknowns, limitations = [], []
    kernel_facts = []
    static_fail = {"local_spill": 0, "icache": 0, "tcgen05": 0}
    for k in d.get("kernels") or []:
        if not isinstance(k, dict):
            continue
        name = k.get("short_name") or k.get("name") or k.get("kernel", "?")
        inst = k.get("instructions") if isinstance(k.get("instructions"), dict) else {}
        local_ops = (_cuda_inst_count(inst, "local_loads") or 0) + (_cuda_inst_count(inst, "local_stores") or 0)
        # ptxas spills and SASS local ops are two independent measurements of the
        # same traffic. A receipt whose ptxas block was unavailable reports null
        # spill counts but real local-load/store instructions; reading only the
        # null spill keys loses the spill entirely.
        spills = (k.get("spill_stores") or 0) + (k.get("spill_loads") or 0)
        total_spills += spills
        occ = k.get("occupancy") or {}
        occ_pct = (occ.get("theoretical_occupancy_pct") if isinstance(occ, dict) else None)
        if occ_pct is None and isinstance(occ, (int, float)):
            occ_pct = occ
        regs = k.get("registers")
        local_b = k.get("local_mem_bytes") or 0
        if not spills and local_ops:
            out["flags"].append(f"{name}: {local_ops} SASS local-memory ops (loads "
                                f"{_cuda_inst_count(inst, 'local_loads')}, stores "
                                f"{_cuda_inst_count(inst, 'local_stores')}) with no ptxas spill count — "
                                f"{k.get('stack_bytes') or 0} B stack frame; local traffic is real even "
                                "when the spill bytes are unmeasured")
        if spills:
            out["flags"].append(f"{name}: {spills} spill ops (stores {k.get('spill_stores')}, "
                                f"loads {k.get('spill_loads')}), {local_b} B local memory")
        if regs and regs >= 128:
            out["flags"].append(f"{name}: {regs} registers — occupancy cliff risk on "
                                f"{d.get('arch', '?')}")
        if local_b:
            out["flags"].append(f"{name}: {local_b} B local memory per thread")
        # Workbook #248: static local_spill_bytes==0 / 128 KiB L1 I-cache /
        # tcgen05-on-SM120 checks over the receipt's per-kernel facts.
        tensor = inst.get("tensor_ops") if isinstance(inst.get("tensor_ops"), dict) else {}
        for flag in bench_gates.cuda_static_checks(
                name, k, arch=k.get("arch") or d.get("arch"),
                instr_count=_cuda_inst_count(inst, "total_instructions"),
                tcgen05_ops=tensor.get("tcgen05") or 0):
            out["flags"].append(flag)
            if "local_spill_bytes" in flag:
                static_fail["local_spill"] += 1
            elif "I-cache" in flag:
                static_fail["icache"] += 1
            elif "tcgen05" in flag:
                static_fail["tcgen05"] += 1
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
        kernel_facts.append((name, k, occ, occ_pct, inst))

    # The producer reports one record per *template instantiation*, and demangles them
    # all to one short_name (a fattn cubin yields 36 records named flash_attn_ext_vec).
    # One row per record would repeat the same label a dozen times and bury the rest of
    # the report, so the census sums per name — the kernel the lane patches is the name.
    census, narrow_by_name = {}, {}
    for name, _k, _occ, _pct, inst in kernel_facts:
        if not inst:
            continue
        slot = census.setdefault(name, {"instantiations": 0, "source": inst.get("source"),
                                       "counters": {}, "tensor": {}, "widths": {}})
        slot["instantiations"] += 1
        for key in ("async_copy_count", "tma_count", "tma_control_count", "pdl_count",
                    "shfl_count", "atomic_count", "bar_sync_count", "total_instructions",
                    "fp8_ops", "nvfp4_ops"):
            n = _cuda_inst_count(inst, key)
            if n is not None:
                slot["counters"][key] = slot["counters"].get(key, 0) + n
        for bucket_key in ("global_loads", "global_stores", "shared_loads", "shared_stores"):
            bucket = inst.get(bucket_key) if isinstance(inst.get(bucket_key), dict) else {}
            for width in ("128b", "64b", "32b", "16b", "8b", "other"):
                n = bucket.get(width)
                if isinstance(n, int) and not isinstance(n, bool):
                    slot["widths"][f"{bucket_key}.{width}"] = (
                        slot["widths"].get(f"{bucket_key}.{width}", 0) + n)
        tensor = inst.get("tensor_ops") if isinstance(inst.get("tensor_ops"), dict) else {}
        for cls, n in tensor.items():
            if isinstance(n, int) and not isinstance(n, bool) and n:
                slot["tensor"][cls] = slot["tensor"].get(cls, 0) + n
        # narrow global loads per name, for the coalescing share below
        slots = narrow_by_name.setdefault(name, [0, 0])
        gl = inst.get("global_loads") if isinstance(inst.get("global_loads"), dict) else {}
        for width in ("64b", "32b", "16b", "8b", "other"):
            n = gl.get(width)
            if isinstance(n, int) and not isinstance(n, bool):
                slots[0] += n
        total_loads = _cuda_width_total(inst, "global_loads")
        if total_loads:
            slots[1] += total_loads

    for name, slot in census.items():
        bits = []
        for key, label in (("async_copy_count", "async copies"), ("tma_count", "TMA ops"),
                           ("tma_control_count", "TMA control ops"), ("pdl_count", "PDL ops"),
                           ("shfl_count", "SHFL ops"), ("atomic_count", "atomics"),
                           ("bar_sync_count", "BAR.SYNC ops")):
            n = slot["counters"].get(key)
            if n:
                bits.append(f"{n} {label}")
        for key, label in (("global_loads", "global loads"), ("global_stores", "global stores"),
                           ("shared_loads", "shared loads"), ("shared_stores", "shared stores")):
            total = sum(v for kk, v in slot["widths"].items() if kk.startswith(key + "."))
            if total:
                bits.append(f"{total} {label}")
        if slot["tensor"]:
            bits.append("tensor: " + ", ".join(f"{n} {cls}" for cls, n in
                                               sorted(slot["tensor"].items(), key=lambda kv: -kv[1])))
        for key, label in (("fp8_ops", "FP8 ops"), ("nvfp4_ops", "NVFP4 ops")):
            n = slot["counters"].get(key)
            if n:
                bits.append(f"{n} {label}")
        total = slot["counters"].get("total_instructions")
        if total is None:
            continue
        note = "; ".join(bits) or "no bucketed ops"
        if slot["instantiations"] > 1:
            note += f"; summed over {slot['instantiations']} instantiations"
        if slot["source"]:
            note += f" [{slot['source']}]"
        out["attribution"].append(_att("gpu", f"{name} SASS census", total, "instrs", src, note=note))
    for name, (narrow, gl_total) in narrow_by_name.items():
        # A narrow-access share is the coalescing smell the producer's heuristic names
        # but does not quantify: loads narrower than 128 b as a share of all global loads.
        if not (narrow and gl_total):
            continue
        out["attribution"].append(_att(
            "gpu", f"{name} narrow global loads", narrow, "loads", src,
            share=round(narrow / gl_total, 4),
            note=f"{round(100.0 * narrow / gl_total, 1)}% of {gl_total} global loads are "
                 "under 128 b; rule: width buckets / total"))
    # The occupancy model names the cliff: how many registers to cut to gain a block
    # per SM, and what still caps it afterwards. That is the actionable headroom, and
    # it is already a factor (blocks after / active blocks). Instantiations of one
    # kernel share a short_name, so keep one row per name: the worst (lowest) occupancy,
    # since that is the one a lane must fix first.
    cliffs = {}
    for name, k, occ, occ_pct, _inst in kernel_facts:
        cliff = occ.get("next_register_cliff") if isinstance(occ, dict) else None
        if not isinstance(cliff, dict):
            continue
        after = cliff.get("net_occupancy_after_pct")
        if not isinstance(after, (int, float)) or isinstance(after, bool):
            continue
        if not isinstance(occ_pct, (int, float)) or isinstance(occ_pct, bool) or after <= occ_pct:
            continue
        prev = cliffs.get(name)
        if prev is None or occ_pct < prev[1]:
            cliffs[name] = (k, occ_pct, cliff, occ)
    for name, (k, occ_pct, cliff, occ) in cliffs.items():
        out["headroom"].append(_head(
            f"occupancy at {cliff.get('target_registers')} regs ({name})",
            occ_pct, round(cliff["net_occupancy_after_pct"], 2), "%", src, prov="modeled",
            note=(f"cap {cliff.get('target_registers')} regs from {k.get('registers')} "
                  f"(-{cliff.get('registers_to_save')}), giving "
                  f"{cliff.get('net_active_blocks_after')}/{occ.get('max_blocks_per_sm')} blocks/SM"
                  + (f"; still capped by {', '.join(cliff['other_constraints_blocking'])}"
                     if cliff.get("other_constraints_blocking") else ""))))

    # `unavailable_fields` / `unavailable_reasons` name every counter this receipt could
    # not measure: unknowns, one entry per distinct (kernel, field set), never a zero.
    unmeasured = {}
    for name, k, _occ, _pct, _inst in kernel_facts:
        missing = [f for f in (k.get("unavailable_fields") or []) if isinstance(f, str)]
        if not missing:
            continue
        reasons = k.get("unavailable_reasons") or {}
        key = (k.get("short_name") or k.get("kernel") or name, tuple(missing))
        unmeasured.setdefault(key, [f"{f} ({reasons[f]})" if reasons.get(f) else f
                                    for f in missing])
    for (kernel, missing), values in unmeasured.items():
        unknowns.append({"what": "analyze counters unavailable",
                         "kernel": kernel, "values": values})
        limitations.append(f"{kernel}: {len(missing)} counter(s) unmeasured in this receipt "
                           f"({', '.join(missing[:6])}{', ...' if len(missing) > 6 else ''})")
    if total_spills:
        out["flags"].insert(0, f"{total_spills} total spill ops across {d.get('kernel_count', '?')} kernels")
    vsg = d.get("verify_sync_gate")
    if isinstance(vsg, dict):
        _apply_verify_sync_gate(out, vsg, src, scope="analyze-summary")
    for k in d.get("kernels") or []:
        kg = k.get("verify_sync_gate")
        if not isinstance(kg, dict) or not kg.get("applicable"):
            continue
        name = k.get("short_name") or k.get("name") or "?"
        prims = kg.get("detected_primitives") or []
        tpls = kg.get("matched_templates") or kg.get("recommended_templates") or []
        prim_s = ", ".join(str(p) for p in prims[:8]) or "sync primitives"
        tpl_s = f"; litmus templates: {', '.join(str(t) for t in tpls)}" if tpls else ""
        out["flags"].append(
            f"{name}: verify-sync applicable ({prim_s}){tpl_s} — run cuda-xray verify-sync before GPU")
        cmds = kg.get("recommended_commands") or []
        if cmds:
            out["flags"].append(f"{name}: suggested — {cmds[0][:200]}")
    if unknowns or limitations:
        out["evidence"] = {"unknowns": unknowns, "limitations": limitations}
    if any(static_fail.values()):
        out["meta"]["static_check_failures"] = static_fail
    return out


def _lachesis_verify_flags(d):
    """Normalize cuda-xray Lachesis receipts into coreglass xray flags."""
    flags = []
    vstat = str(d.get("verification_status") or d.get("status") or "")
    ok = bool(d.get("ok"))
    code = str(d.get("code") or "")
    if code == "EVTCHK_NOT_FOUND":
        flags.append("Lachesis pre-gate blocked: evtchk binary not found (see cuda-xray verify-sync --install-hint)")
    if vstat == "DECODED_NO_LITMUS_MATCH" and ok:
        flags.append(
            "Lachesis decode OK but no curated litmus template matched — proof_linkage abstract_model_only; "
            "run Mode B templates or --allow-blackwell-shims before claiming sync safety")
    if vstat.startswith("BLOCKED") or (not ok and vstat):
        flags.append(f"Lachesis verify-sync {vstat or 'BLOCKED'}: {d.get('refusal_reason') or d.get('hint') or code}")
    if d.get("numerical_equivalence_verified") is False:
        flags.append("numerical_equivalence_verified=false (sync/decode scope only)")
    if d.get("runtime_verified") is False:
        flags.append("runtime_verified=false (CPU pre-gate only)")
    wc = d.get("warning_counts") or {}
    if isinstance(wc, dict):
        for key, n in sorted(wc.items()):
            if n:
                flags.append(f"Lachesis warning_counts.{key}={n}")
    for w in d.get("warnings") or []:
        flags.append(f"Lachesis: {w}")
    return flags


def _apply_verify_sync_gate(out, vsg, src, *, scope):
    if not vsg.get("applicable"):
        reason = vsg.get("reason") or "not applicable"
        out["flags"].append(f"verify-sync skipped ({scope}): {reason}")
        return
    kernels_n = vsg.get("kernels_with_sync") or vsg.get("applicable_kernel_count")
    prims = vsg.get("union_primitives") or vsg.get("detected_primitives") or []
    prim_s = ", ".join(str(p) for p in prims[:10]) if prims else "sync primitives"
    note = f"union primitives: {prim_s}"
    if kernels_n is not None:
        note = f"{kernels_n} kernel(s); {note}"
    out["attribution"].append(_att(
        "host", f"verify-sync gate ({scope})", kernels_n or len(prims) or 1,
        "kernels" if kernels_n is not None else "primitives", src, note=note))
    tpls = vsg.get("union_templates") or vsg.get("matched_templates") or []
    if tpls:
        out["flags"].append(
            f"verify-sync recommended litmus templates ({scope}): {', '.join(str(t) for t in tpls[:12])}")


def _cuda_verify_sync(d, path):
    src = _src(path)
    vstat = d.get("verification_status") or d.get("status")
    out = {
        "tool": "cuda-xray", "kind": "verify-sync",
        "attribution": [], "headroom": [], "flags": [],
        "meta": {
            "verification_status": vstat,
            "ok": d.get("ok"),
            "mode": d.get("mode"),
            "decode_mode": d.get("decode_mode"),
            "entry": d.get("entry"),
            "evtchk_source": d.get("evtchk_source"),
            "verification_scope": d.get("verification_scope"),
        },
    }
    elapsed = d.get("elapsed_ms")
    if elapsed is not None:
        out["attribution"].append(_att("host", "verify-sync CPU time", elapsed, "ms", src))
    tpls = d.get("matched_templates") or []
    if tpls:
        out["flags"].append(f"matched litmus templates: {', '.join(str(t) for t in tpls)}")
    failed = d.get("failed_templates") or []
    for ft in failed:
        if isinstance(ft, dict):
            out["flags"].append(
                f"litmus template {ft.get('template')}: {ft.get('status') or ft.get('reason')}")
    out["flags"].extend(_lachesis_verify_flags(d))
    if d.get("ok") and str(vstat) in ("VERIFIED_LITMUS_CLEAN", "VERIFIED"):
        out["flags"].insert(0, f"Lachesis pre-gate clean ({vstat}); evtchk_source={d.get('evtchk_source')}")
    return out


def _cuda_dev_check(d, path):
    src = _src(path)
    verdict = d.get("verdict") or ("GO_TO_GPU" if d.get("ok") else "FIX_BEFORE_GPU")
    out = {
        "tool": "cuda-xray", "kind": "dev-check",
        "attribution": [], "headroom": [], "flags": [],
        "meta": {
            "verdict": verdict,
            "ok": d.get("ok"),
            "arch": d.get("arch"),
            "kernel": d.get("short_name") or d.get("kernel"),
            "input": d.get("input"),
        },
    }
    if d.get("elapsed_ms") is not None:
        out["attribution"].append(_att("host", "dev-check CPU time", d["elapsed_ms"], "ms", src))
    res = d.get("resources") or {}
    spills = (res.get("spill_stores") or 0) + (res.get("spill_loads") or 0)
    regs = res.get("registers")
    if regs is not None:
        out["attribution"].append(_att("gpu", "registers", regs, "regs", src))
    if spills:
        out["attribution"].append(_att("gpu", "spill traffic", spills, "spill-ops", src))
    occ = res.get("theoretical_occupancy_pct")
    if occ is not None:
        out["attribution"].append(_att("gpu", "theoretical occupancy", occ, "%", src,
                                       note=res.get("occupancy_limiter")))
    vs = d.get("verify_sync") or {}
    if vs:
        vstat = vs.get("verification_status") or vs.get("status")
        out["meta"]["verify_sync_status"] = vstat
        if vs.get("elapsed_ms") is not None:
            out["attribution"].append(_att(
                "host", "nested verify-sync", vs["elapsed_ms"], "ms", src, note=str(vstat)))
        out["flags"].extend(_lachesis_verify_flags(vs))
    for b in d.get("blockers") or []:
        if isinstance(b, dict):
            out["flags"].append(f"[BLOCKER] {b.get('code', 'BLOCKER')}: {b.get('message', '')}")
        else:
            out["flags"].append(f"[BLOCKER] {b}")
    for w in d.get("warnings") or []:
        if isinstance(w, dict):
            out["flags"].append(f"[WARNING] {w.get('code', 'WARN')}: {w.get('message', '')}")
        else:
            out["flags"].append(f"[WARNING] {w}")
    if verdict != "GO_TO_GPU":
        out["flags"].insert(0, f"dev-check verdict {verdict} — do not run on GPU until blockers cleared")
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


def _pick_speedup(stats):
    """Full-precision speedup when present (the tool keeps unrounded values for internal gates)."""
    if not isinstance(stats, dict):
        return None
    sp = stats.get("geom_speedup_pct_exact")
    return stats.get("geom_speedup_pct") if sp is None else sp


def _llmprobe_completion_texts(d):
    texts: list[str] = []
    gs = d.get("generation_samples")
    if isinstance(gs, dict):
        for arm in gs.values():
            if isinstance(arm, list):
                texts.extend(str(x) for x in arm if x)
    elif isinstance(gs, list):
        texts.extend(str(x) for x in gs if x)
    for key in ("baseline_completions", "candidate_completions"):
        arm = d.get(key)
        if isinstance(arm, list):
            texts.extend(str(x) for x in arm if x)
    return texts


def _attach_dally_tax(out, d, src):
    dt = d.get("dally") or d.get("dally_tax")
    if not isinstance(dt, dict):
        return
    hidden = dt.get("hidden_size")
    layers = dt.get("n_layers")
    if not isinstance(hidden, int) or not isinstance(layers, int):
        return
    batch = int(dt.get("batch", 1))
    seq = int(dt.get("seq_len", dt.get("seq", 1)))
    bpa = int(dt.get("bytes_per_activation", 2))
    per = bench_gates.dally_tax_bytes_per_layer(
        hidden_size=hidden, batch=batch, seq_len=seq, bytes_per_activation=bpa)
    total = bench_gates.dally_tax_total_bytes(
        n_layers=layers, hidden_size=hidden, batch=batch, seq_len=seq, bytes_per_activation=bpa)
    out["attribution"].append(_att(
        "gpu", "Dally tax per layer", per, "B/layer", src, prov="modeled",
        note=f"2× batch×seq×hidden×{bpa} B activation DRAM round-trip"))
    out["compile"].append(_comp("gpu", "Dally tax all layers", total, "B", src))


def _cuda_llmprobe(d, path):
    """cuda-xray `llmprobe --out` (schema "cuda-xray-llmprobe/1"): a paired ABBA probe of two LLM
    endpoints — per-arm decode tok/s, TTFT and wall medians plus the primary-metric verdict."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "llmprobe", "attribution": [], "headroom": [],
           "flags": [], "compile": [],
           "meta": {"status": d.get("status"), "mode": d.get("mode"),
                    "primary_metric": d.get("primary_metric"),
                    "blocks": d.get("blocks")}}
    if not d.get("ok"):
        errs = "; ".join(str(e) for e in (d.get("errors") or []))
        out["flags"].append(f"llmprobe {d.get('status')}: {errs[:200]}".rstrip(": "))
    parity = d.get("output_parity") or {}
    if parity.get("all_match") is False:
        out["flags"].append(
            f"output parity failed on {len(parity.get('mismatched_prompts') or [])} prompt(s)")
    drift = d.get("drift") or {}
    for v in drift.get("violations") or []:
        out["flags"].append(f"drift: {v}")
    per_block = d.get("per_block_metrics") or {}
    for metric, unit in (("decode_tok_s", "tok/s"), ("wall_ms", "ms"), ("ttft_ms", "ms")):
        arms = per_block.get(metric) or {}
        for arm in ("baseline", "candidate"):
            vals = [v for v in arms.get(arm) or [] if isinstance(v, (int, float))]
            if vals:
                out["attribution"].append(_att("gpu", f"{arm} {metric}",
                                               round(statistics.median(vals), 3), unit, src,
                                               note=f"median of {len(vals)} block means"))
    sp = _pick_speedup(d.get("primary_stats"))
    if sp is not None:
        p_st = d.get("primary_stats") or {}
        out["headroom"].append(_head(
            f"candidate {d.get('primary_metric') or 'metric'} vs baseline", round(sp, 2), None,
            "%", src,
            note=f"verdict {d.get('status')}; holm_significant={p_st.get('holm_significant')}"))
    _attach_dally_tax(out, d, src)
    if d.get("degeneration_check", True):
        deg_ok, deg_reasons = bench_gates.degeneration_gate(_llmprobe_completion_texts(d))
        out["meta"]["degeneration_ok"] = deg_ok
        if not deg_ok:
            for reason in deg_reasons[:6]:
                out["flags"].append(f"degeneration gate: {reason}")
            if d.get("ok") and d.get("primary_metric") == "decode_tok_s":
                out["flags"].append(
                    "degeneration gate: decode tok/s claim is not trustworthy until outputs pass")
    return out


def _dally_tax_receipt(d, path):
    """`coreglass dally-tax --out` (schema coreglass/dally-tax/1): modeled activation DRAM bytes."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "dally-tax", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {}}
    _attach_dally_tax(out, d, src)
    return out


def _cuda_pick(d, path):
    """cuda-xray `pick --out` (schema "cuda-xray-pick/3"): palindromic ABBA kernel-variant selection —
    per-candidate paired speedup over the baseline plus the winner verdict."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "pick", "attribution": [], "headroom": [],
           "flags": [], "meta": {"status": d.get("status"), "spec_id": d.get("spec_id"),
                                 "sm_arch": d.get("sm_arch"), "winner": d.get("winner_label"),
                                 "rounds": d.get("rounds")}}
    status = d.get("status")
    if status and status != "PICKED":
        reason = d.get("reason") or "; ".join(str(e) for e in (d.get("errors") or [])[:3])
        out["flags"].append(f"pick {status}: {str(reason)[:200]}".rstrip(": "))
    drift = d.get("drift") or {}
    for v in drift.get("violations") or []:
        out["flags"].append(f"drift: {v}")
    for lbl, st in sorted((d.get("comparisons") or {}).items()):
        sp = _pick_speedup(st)
        if sp is None:
            continue
        sig = st.get("multiplicity_adjusted_significant")
        if sig is None:
            sig = (st.get("holm") or {}).get("holm_significant")
        out["attribution"].append(_att(
            "gpu", f"{lbl} vs baseline", round(sp, 2), "%", src,
            note=f"p={st.get('p_value')}; significant={sig}"))
    if d.get("winner_label"):
        wsp = _pick_speedup(d.get("winner_stats"))
        if wsp is not None:
            out["headroom"].append(_head(
                f"pick winner {d['winner_label']}", round(wsp, 2), None, "%", src,
                note=f"{d.get('rounds')} rounds vs {d.get('baseline_label') or 'baseline'}"))
    return out


def _cuda_diff_receipt(d, path):
    """cuda-xray `diff-test` receipt (schema "cuda-xray-diff-receipt/3"): bitwise/numeric parity of the
    variant set a `pick` gates on — parity outcome and pick eligibility."""
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "diff-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {"spec_id": d.get("spec_id"), "ok": d.get("ok"),
                                 "eligible_for_pick": d.get("eligible_for_pick"),
                                 "all_bitwise_equal": d.get("all_bitwise_equal"),
                                 "parity_mode": d.get("parity_mode")}}
    if not d.get("ok"):
        out["flags"].append(f"diff-test failed: bug_category {d.get('bug_category')}")
    elif d.get("all_bitwise_equal") is False:
        out["flags"].append("parity passed within tolerance but not bitwise equal")
    if d.get("ok") and d.get("eligible_for_pick") is False:
        out["flags"].append("parity passed but the receipt is not pick-eligible")
    variants = d.get("variants")
    n_variants = len(variants) if isinstance(variants, (dict, list)) else 0
    if n_variants:
        cases = d.get("cases_tested")
        out["attribution"].append(_att(
            "gpu", "variants verified", n_variants, "count", src,
            note=f"{len(cases) if isinstance(cases, list) else '?'} cases tested"))
    return out


def _cuda_pick_cache(d, path):
    """cuda-xray pick cache `pick.json` (schema "cuda-xray-pick-cache/3"): the per-SM index of past
    pick winners — provenance for which kernel variant a device should launch."""
    src = _src(path)
    by_sm = d.get("by_sm")
    out = {"tool": "cuda-xray", "kind": "pick-cache", "attribution": [], "headroom": [],
           "flags": [], "meta": {"sm_arches": sorted(by_sm) if isinstance(by_sm, dict) else []}}
    if not isinstance(by_sm, dict):
        out["flags"].append("pick cache has no by_sm map")
        return out
    total, winners = 0, []
    for sm, entries in sorted(by_sm.items()):
        if not isinstance(entries, dict):
            continue
        total += len(entries)
        for key, entry in list(entries.items())[:50]:
            if isinstance(entry, dict) and entry.get("winner_label"):
                winners.append(f"{sm}:{entry.get('spec_id') or key.split('::')[0]}={entry['winner_label']}")
    if total:
        out["attribution"].append(_att(
            "gpu", "cached pick winners", total, "count", src,
            note="; ".join(winners[:12])))
    return out


def _cuda_tile_ir(d, path):
    """cuda-xray `tile-ir --out` (schema "cuda-xray-tile-ir/1"): Tile IR / cubin
    visibility — which kernels a cubin carries, which were lowered through
    Tile IR, and each one's registers/spill/SASS footprint per SM."""
    src = _src(path)
    kernels = _dicts(d.get("kernels"))
    out = {"tool": "cuda-xray", "kind": "tile-ir", "attribution": [], "headroom": [],
           "flags": [], "meta": {"cubin": d.get("cubin"), "producer": d.get("producer"),
                                 "target_archs": d.get("target_archs"),
                                 "kernels": len(kernels)}}
    targets = [a for a in (d.get("target_archs") or []) if isinstance(a, str)]
    tile_ir_count, archs_seen, unknowns = 0, set(), []
    for k in kernels:
        name = k.get("short_name") or k.get("name") or "?"
        arch = k.get("arch")
        label = f"{name} [{arch}]" if arch else str(name)
        if arch:
            archs_seen.add(arch)
        spills = (k.get("spill_stores") or 0) + (k.get("spill_loads") or 0)
        regs = k.get("registers") or 0
        note_bits = []
        for key, lab in (("registers", "regs"), ("smem_bytes", "B smem"),
                         ("local_mem_bytes", "B lmem"), ("barriers", "barriers"),
                         ("sass_instrs", "SASS instrs"), ("sass_local_ops", "local mem ops")):
            if k.get(key):
                note_bits.append(f"{k[key]} {lab}")
        ts = k.get("tile_shape")
        if isinstance(ts, dict):
            note_bits.append("tile " + "x".join(str(ts.get(x, "?")) for x in ("m", "n", "k")))
        if spills:
            out["flags"].append(f"{label}: {spills} B spill stores+loads — Tile IR kernel spills registers")
        if regs >= 128:
            out["flags"].append(f"{label}: {regs} registers — occupancy cliff risk")
        if k.get("sass_local_ops"):
            out["flags"].append(f"{label}: {k['sass_local_ops']} LDL/STL ops in SASS — "
                                "local-memory traffic")
        if k.get("tile_ir") is True:
            tile_ir_count += 1
        elif k.get("tile_ir") is False:
            out["flags"].append(f"{label}: no Tile IR provenance — PTX/SASS-only entry "
                                "inside a Tile IR cubin")
        out["attribution"].append(_att("gpu", label, regs, "registers", src,
                                       share=None, note="; ".join(note_bits) or None))
        out["attribution"].append(_att("gpu", f"{label} spill bytes", spills,
                                       "spill-B", src, share=None))
        if k.get("sass_instrs"):
            out["attribution"].append(_att("gpu", f"{label} SASS instrs",
                                           k["sass_instrs"], "instrs", src, share=None))
        else:
            unknowns.append({"what": "SASS instruction mix", "kernel": label,
                             "values": ["analysis not run — no dump-sass section "
                                        "for this kernel"]})
    if kernels:
        out["headroom"].append(_head(
            "Tile IR provenance share", tile_ir_count, len(kernels), "kernels", src,
            note=f"{tile_ir_count} of {len(kernels)} cubin entries carry Tile IR provenance"))
    for arch in targets:
        if arch not in archs_seen:
            out["flags"].append(f"target {arch}: no cubin entry — no kernel image for this SM")
    if not kernels:
        out["flags"].append("tile-ir receipt lists no kernels — cubin visibility unavailable")
    if unknowns:
        out["evidence"] = {"unknowns": unknowns,
                           "limitations": ["opcode mix is not dumped per kernel; only "
                                           "SASS instruction and local-op counts are carried"]}
    if d.get("compile_ms"):
        out["compile"] = [_comp("gpu", "Tile IR compile time", d["compile_ms"], "ms", src)]
    return out


def _cuda_safe_kernel(d, path):
    """cuda-xray `safe-kernel --out` (schema "cuda-xray-safe-kernel/1"): the
    safe-kernel gate — zero register spills in the cubin plus output parity
    against the cuBLASLt reference, with a PASS/FAIL verdict. The verdict is
    derived from the gate evidence when the receipt omits it, and never
    upgrades past what the gates prove."""
    src = _src(path)
    gates = d.get("gates") or {}
    out = {"tool": "cuda-xray", "kind": "safe-kernel", "attribution": [], "headroom": [],
           "flags": [], "meta": {"kernel": d.get("kernel"), "arch": d.get("arch"),
                                 "tile_ir": d.get("tile_ir")}}

    zs = gates.get("zero_spill")
    if isinstance(zs, dict) and any(k in zs for k in ("spill_stores", "spill_loads",
                                                    "local_mem_bytes", "ok")):
        spills = (zs.get("spill_stores") or 0) + (zs.get("spill_loads") or 0)
        lmem = zs.get("local_mem_bytes")
        zs_ok = zs.get("ok")
        if zs_ok is None:
            zs_ok = spills == 0 and lmem in (None, 0)
        out["meta"]["zero_spill_ok"] = zs_ok
        out["attribution"].append(_att("gpu", "spill bytes", spills, "spill-B", src))
        if not zs_ok:
            out["flags"].append(f"[GATE] zero_spill FAIL: {spills} B spill stores+loads "
                                f"({lmem} B lmem) — the safe kernel leaves the "
                                "zero-spill contract")

    par = gates.get("cublaslt_parity")
    if isinstance(par, dict) and par:
        par_ok = par.get("ok")
        mismatches = par.get("mismatches")
        max_abs = par.get("max_abs_err")
        abs_tol = par.get("abs_tol") if par.get("abs_tol") is not None else par.get("tolerance")
        if par_ok is None:
            if mismatches is not None:
                par_ok = mismatches == 0
            elif max_abs is not None and abs_tol is not None:
                par_ok = max_abs <= abs_tol
        out["meta"]["cublaslt_parity_ok"] = par_ok
        ref = par.get("reference") or "cublasLt"
        for key, unit in (("max_abs_err", "abs-err"), ("max_rel_err", "rel-err")):
            if par.get(key) is not None:
                out["attribution"].append(_att("gpu", f"cuBLASLt parity {key}",
                                               par[key], unit, src))
        if isinstance(par.get("elements_checked"), (int, float)):
            out["attribution"].append(_att("gpu", "parity elements checked",
                                           par["elements_checked"], "elements", src,
                                           note=f"reference {ref}"))
        if par_ok is False:
            out["flags"].append(f"[GATE] cublaslt_parity FAIL: max_abs_err {max_abs} "
                                f"vs tol {abs_tol} ({mismatches} mismatch(es)) — "
                                "the safe kernel diverges from the cuBLASLt reference")
        elif par_ok is True and mismatches:
            out["flags"].append(f"cuBLASLt parity passed with {mismatches} tolerated "
                                "mismatch(es)")
        if max_abs is not None and abs_tol:
            out["headroom"].append(_head("cuBLASLt parity margin", max_abs, abs_tol,
                                         "abs-err", src, note=f"reference {ref}"))

    res = d.get("resources") or {}
    if res.get("registers") is not None:
        out["attribution"].append(_att("gpu", "registers", res["registers"], "regs", src))
    if res.get("smem_bytes"):
        out["attribution"].append(_att("gpu", "static smem", res["smem_bytes"], "B", src))
    if res.get("theoretical_occupancy_pct") is not None:
        out["attribution"].append(_att("gpu", "theoretical occupancy",
                                       res["theoretical_occupancy_pct"], "%", src,
                                       note=res.get("occupancy_limiter")))

    perf = d.get("perf") or {}
    if perf.get("gflops") is not None:
        out["attribution"].append(_att("gpu", "safe kernel throughput", perf["gflops"],
                                       "GFLOP/s", src))
    pct = perf.get("pct_of_cublaslt")
    if pct is not None:
        out["headroom"].append(_head("safe kernel vs cuBLASLt", pct, 100.0, "%", src,
                                     note="share of cuBLASLt reference throughput"))

    verdict = d.get("verdict")
    if verdict is None:
        oks = [out["meta"][k] for k in ("zero_spill_ok", "cublaslt_parity_ok")
               if out["meta"].get(k) is not None]
        if any(v is False for v in oks):
            verdict = "FAIL"
        elif len(oks) == 2:
            verdict = "PASS"
        else:
            verdict = "UNKNOWN"
    out["meta"]["verdict"] = verdict
    if verdict != "PASS":
        out["flags"].insert(0, f"safe-kernel verdict {verdict} — not eligible to "
                               "replace the reference GEMM path")
    if not gates:
        out["flags"].append("safe-kernel receipt carries no gates — verdict is unverified")
    return out
