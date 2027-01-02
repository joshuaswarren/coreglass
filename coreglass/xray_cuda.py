"""NVIDIA CUDA receipt analyzers for `coreglass xray`: nvcc/ptxas/SASS compile stats, ncu
counters, CUDA profiles and traces, verify-sync, llmprobe and split-k checks.

Split out of ``xray.py`` (G14 modular vendor analyzers); ``coreglass.xray`` re-exports the
entry points."""

import re
import statistics

from coreglass import (
    bench_gates,
    kernel_counters,
    ncu_counters,
    ncu_source,
)
from coreglass.xray_common import (
    _att,
    _comp,
    _diagnose_empty,
    _dicts,
    _finite,
    _g,
    _head,
    _num,
    _src,
    _us_to_ms,
)
from coreglass.xray_cuda_l2 import _sector_row

# ---------------------------------------------------------------------------
# cuda-xray
# ---------------------------------------------------------------------------

# `ptxas -v` / `nvcc -Xptxas=-v` stderr resource blocks (same regexes the
# cuda-xray analyzer feeds on) and `cuobjdump --dump-sass` Function sections.
# The old loop ran up to ten regex calls on every line; the loop below gates
# each line on a cheap substring prefilter against the lowered line ("/*"
# marks a SASS instruction, the only token kind whose prefix cannot carry a
# structural token) so a multi-hundred-KLOC dump pays one match + a few `in`
# probes per instruction instead of a battery of searches.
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
    cur = ptxas_arch = sass_arch = None

    def structural(line, number):
        """The original check order: arch > compiling > props > function header.
        True when a structural token matched (counters on that line die)."""
        nonlocal cur, ptxas_arch, sass_arch
        if a := _CU_SASS_ARCH.search(line):
            sass_arch = a.group(1)
            cur = None  # a new cubin image has not announced its function yet
            return True
        # Compiler and disassembler sections carry their own target. A ptxas
        # properties line (including a device helper) belongs to its active
        # compilation, not the most recent cubin or same-named function.
        if m := _CU_COMPILING.search(line):
            ptxas_arch = m.group(2)
            cur = (m.group(1), ptxas_arch)
        elif m := _CU_PROPS.search(line):
            cur = (m.group(1), ptxas_arch)
        elif m := _CU_SASS_FN.match(line):
            cur = (m.group(1), sass_arch)
        if not m:
            return False
        if cur not in kernels:
            kernels[cur] = {"line": number, "sass_instrs": 0,
                            "sass_local_ops": 0, "sass_barriers": 0}
        return True

    def counters(k, line):
        if m := _CU_REGS.search(line):
            k["registers"] = max(k.get("registers", 0), int(m.group(1)))
        if m := _CU_BARRIERS.search(line):
            k["barriers"] = max(k.get("barriers", 0), int(m.group(1)))
        for num, key in _CU_BYTES.findall(line):
            key = key.lower().replace(" ", "_")
            k[key] = max(k.get(key, 0), int(num))
        for num in _CU_CMEM.findall(line):
            k["cmem"] = max(k.get("cmem", 0), int(num))
        if m := _CU_CTIME.search(line):
            k["compile_ms"] = float(m.group(1))

    for number, line in enumerate(text.splitlines(), 1):
        ll = line.lower()
        if ("arch" in ll or "compiling" in ll or "function" in ll) and structural(line, number):
            continue  # a structural token shares the line: it wins
        if "/*" in line and (m := _CU_SASS_LINE.match(line)):
            if cur is None:
                continue
            k = kernels[cur]
            op = m.group(1)
            k["sass_instrs"] += 1
            if op.startswith(("LDL", "STL")):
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
            if "used" in ll or "bytes" in ll or "compile" in ll:
                counters(k, line)
            continue
        if cur is None:
            continue
        if "used" in ll or "bytes" in ll or "compile" in ll:
            counters(kernels[cur], line)
    return kernels

# The union of the literal tokens `cuda_resources` and
# `cuobjdump_local_zero_gate` can act on, folded: a text carrying none of them
# claims nothing here.
_CUDA_TEXT_TOKENS = re.compile(
    r"/\*|arch|compiling|function|used|bytes|compile|local|fatbin|ptxas"
    r"|resource|reg|stack|shared|constant|texture|surface|sampler")

def _cuda_ptxas_sass_text(text, path):
    """Read ptxas -v resource blocks and cuobjdump --dump-sass sections."""
    if not _CUDA_TEXT_TOKENS.search(text.lower()):
        return None
    src = _src(path)
    kernels = cuda_resources(text)
    local_ok, local_reasons = bench_gates.cuobjdump_local_zero_gate(text)
    if not kernels:
        if local_ok is not None:
            out = {"tool": "cuda-xray", "kind": "cuobjdump-resource", "attribution": [],
                   "headroom": [], "flags": list(local_reasons), "meta": {"local_ok": local_ok},
                   "timeline": [], "compile": []}
            _diagnose_empty(out, "cuobjdump LOCAL certification", ["all functions report LOCAL:0"],
                            section="observations")
            return out
        return None
    out = {"tool": "cuda-xray", "kind": "ptxas-sass", "attribution": [], "headroom": [],
           "flags": [], "meta": {"kernels": len(kernels)}, "timeline": [], "compile": [], "kernels": []}
    compile_ms_total = 0.0
    static_fail = {"local_spill": 0, "icache": 0, "tcgen05": 0}
    for (name, arch), k in kernels.items():
        label = f"{name} [{arch}]" if arch else name
        spills = k.get("spill_stores", 0) + k.get("spill_loads", 0)
        regs = k.get("registers", 0)
        # ptxas and cuobjdump print a spill line only next to a register count, and a SASS dump alone has
        # neither: spills are a measured zero in the first case and unknown in the second
        resources = k.get("registers") is not None
        out["kernels"] += kernel_counters.kernel(
            label, src, registers=k.get("registers"), spill_bytes=spills if resources else None,
            local_bytes=k.get("lmem"), shared_bytes=k.get("smem"), barriers=k.get("barriers"),
            instructions=k["sass_instrs"] or None, local_ops=k["sass_local_ops"] if k["sass_instrs"] else None)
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
                             "values": ["analysis not run — no dump-sass section for this kernel"]})
        if k.get("registers") is None:
            # A dump-sass section alone carries no register count. Say so
            # rather than let the absent key read as a measured zero.
            unknowns.append({"what": "register count",
                             "kernel": label,
                             "values": [("unmeasured — no ptxas -v block or "
                                         "cuobjdump resource table for this kernel")]})
    if unknowns or limitations:
        limitations.append("opcode model reads LDL/STL and BAR only; every "
                           "other SASS mnemonic is recorded verbatim under "
                           "evidence.unknowns")
        out["evidence"] = {"unknowns": unknowns, "limitations": limitations}

    if compile_ms_total:
        out["compile"].append(_comp("gpu", "ptxas compile time", round(compile_ms_total, 3),
                                    "ms", src))
    out["compile"].append(_comp("gpu", "kernels with resource stats", len(kernels), "kernels", src))
    out["flags"].extend(local_reasons)
    if local_ok is not None:
        out["meta"]["local_ok"] = local_ok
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
    if _finite(b):
        for div, unit in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
            if b >= div:
                return f"{b / div:.1f} {unit} moved"
    return f"{_g(b)} B moved"

def _stall_rows(out, ks, name, src, used, alt=None):
    """Attribution row + flag for a receipt's warp-stall counters (`top_stalls`, dominant first).
    Returns 1 when a row was emitted, so a kernels list without stalls falls back to the
    receipt's summary-level top_stalls. `used` holds emitted labels: --diff folds rows with the
    same key, so a duplicate kernel name gets a disambiguating suffix instead of summing."""
    # _finite, not bare isinstance: a float NaN passes isinstance but poisons the
    # ranking (-nan compares False), so a NaN row could land dominant and the
    # `>= 25.0` flag would silently fail open on it
    stalls = [s for s in ks.get("top_stalls") or []
              if isinstance(s, dict) and (type(s.get("value")) is int or _finite(s.get("value")))]
    pct = [s for s in stalls if s.get("unit") == "%"]
    if pct:
        stalls = pct  # one stable unit so --diff sees a real change, not a unit flip
    stalls.sort(key=lambda s: -s["value"])
    if not stalls:
        return 0
    dom = stalls[0]
    stall = str(dom.get("stall") or "?")
    hint = _STALL_HINT.get(stall)
    bits = [f"{s.get('stall', '?')} {_g(s['value'])}{s.get('unit') or ''}" for s in stalls[:4]]
    note = "; ".join(bits) + (f" — {hint}" if hint else "")
    label = f"{name} warp stall"
    if label in used:
        label = f"{label} [{alt or '?'}]"
    used.add(label)
    out["attribution"].append(_att("gpu", label, dom["value"], dom.get("unit") or "?", src,
                                   share=None, note=note))
    if dom.get("unit") == "%" and dom["value"] >= 25.0 and hint \
            and not stall.startswith(("selected", "drain")):
        out["flags"].append(f"{label}: dominant warp stall {stall} {_g(dom['value'])}% — {hint}")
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
            "gpu", k.get("short_name") or k.get("kernel") or "?", _us_to_ms(k.get("total_us")), "ms", src,
            share=round(share / 100.0, 4) if _finite(share) else None,
            note=f"{k.get('calls')} calls, avg {k.get('avg_us')} us; share of the GPU trace span"))
    for m in _dicts(tl.get("memory_ops"))[:4]:
        share = m.get("share_pct")
        out["attribution"].append(_att("gpu", m.get("name") or "memory op", _us_to_ms(m.get("total_us")),
                                       "ms", src, share=round(share / 100.0, 4) if _finite(share) else None,
                                       note=f"{m.get('calls')} calls"))
    wall = tl.get("wall_span_us")
    busy_ms = _us_to_ms(tl.get("gpu_busy_us"))
    if busy_ms is not None or (isinstance(wall, (int, float)) and not isinstance(wall, bool) and wall):
        out["timeline"].append({"track": "gpu", "label": None,
                                "spans": kernel_counters.total(*(k.get("calls") for k in kernels)),
                                "busy_ms": busy_ms, "wall_ms": _us_to_ms(wall),
                                "busy_pct": tl.get("gpu_busy_pct") if busy_ms is not None else None,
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
               if _finite(k.get(key))]
        if sol:
            bits = []
            if _finite(k.get("achieved_occupancy_pct")):
                bits.append(f"occupancy {k['achieved_occupancy_pct']}%")
            if _finite(k.get("l1_hit_pct")):
                bits.append(f"L1 hit {k['l1_hit_pct']}%")
            if _finite(k.get("l2_hit_pct")):
                bits.append(f"L2 hit {k['l2_hit_pct']}%")
            dram = k.get("dram_bytes")
            if type(dram) is int or _finite(dram):
                bits.append(_bytes_note(dram))
            out["headroom"].append(_head(f"SOL headroom {name}", max(sol), 100.0, "% SOL", src,
                                         note="; ".join(bits) or None))
        roof = k.get("roofline") if isinstance(k.get("roofline"), dict) else {}
        floor, took = roof.get("roofline_floor_us"), roof.get("duration_us")
        if _finite(floor) and _finite(took) and floor > 0 and took > 0:
            bits = [f"DRAM {roof.get('achieved_dram_bw_gbs')} of {roof.get('peak_bw_gbs')} GB/s"]
            if roof.get("dram_amplification_ratio") is not None:
                bits.append(f"{roof['dram_amplification_ratio']}x the ideal bytes")
            out["headroom"].append(_head(f"{name} launches/s at the DRAM floor", 1e6 / took, 1e6 / floor, "launches/s",
                                         src, prov="modeled", note="; ".join(bits)))
            if took < floor:
                out["flags"].append(f"{name}: measured time beats the modeled DRAM floor; check the chip and the bytes")
        stall_rows += _stall_rows(out, k, name, src, used_labels,
                                  k.get("id") or k.get("kernel") or str(i))
    if not stall_rows:
        _stall_rows(out, ncu, "primary kernel", src, used_labels)  # summary-only receipts
    _diagnose_empty(out, "no usable CUDA profile rows", ["timeline", "kernel_metrics"])
    return out

def _ncu_csv(text, path):
    src = _src(path)
    launches = ncu_counters.parse(text)
    attribution = [_att("gpu", label, value, unit, src, prov=prov, note=note)
                   for label, value, unit, prov, note in ncu_counters.rows(launches)]
    if not attribution:
        return None
    return {"tool": "nsight-compute", "kind": "ncu-counters", "attribution": attribution,
            "headroom": [], "flags": [],
            "meta": {"launches": len(launches)},
            "evidence": {"limitations": [("Nsight Compute profiles individual launches; "
                                          "these counters do not measure application time or overlap.")]}}

def _ncu_source_csv(text, path):
    scopes = ncu_source.parse(text)
    if not scopes:
        return None
    src = _src(path)
    return {"tool": "nsight-compute", "kind": "ncu-source-counters",
            "attribution": [_sector_row(counter, label, value, unit, src, note)
                            if counter else _att("gpu", label, value, unit, src, note=note)
                            for label, value, unit, note, counter in ncu_source.rows(scopes)],
            "headroom": [], "flags": list(ncu_source.flags(scopes)),
            "evidence": {"limitations": [
                "Hotspots are the five highest observed PCs per counter and source table. Stalls may be charged to a waiter, not the cause.",
                "All-cycle and not-issued samples overlap; do not add them. Shared bank conflicts are not register-file events.",
            ]}}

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
            "gpu", h.get("short_name") or h.get("base_name") or "?", _us_to_ms(h.get("total_us")), "ms",
            src, share=round(share / 100.0, 4) if _finite(share) else None,
            note=f"{h.get('calls')} calls; source {'matched' if matched else 'not matched'}"))
    if _finite(d.get("host_gap_pct")) and d["host_gap_pct"]:
        out["flags"].append(f"GPU idle {d['host_gap_pct']}% of the trace span (gaps between kernels)")
    _diagnose_empty(out, "no usable CUDA trace rows", ["hotspots"])
    return out

def _cuda_inst_count(inst, key):
    """One SASS instruction counter (`local_loads`, `tma_count`, `fp8_ops`, ...) as a number or None."""
    if not isinstance(inst, dict):
        return None
    v = inst.get(key)
    return v if isinstance(v, int) and not isinstance(v, bool) else None

def _cuda_width_total(inst, key):
    """The `total` of a width-bucketed counter (`global_loads`, `shared_stores`, ...) or None."""
    if not isinstance(inst, dict):
        return None
    return _cuda_inst_count(inst.get(key), "total")

# The instruction counters that a census sums per kernel name, and how its note calls them.
_CUDA_CENSUS_OPS = (("async_copy_count", "async copies"), ("tma_count", "TMA ops"),
                    ("tma_control_count", "TMA control ops"), ("pdl_count", "PDL ops"),
                    ("shfl_count", "SHFL ops"), ("atomic_count", "atomics"),
                    ("bar_sync_count", "BAR.SYNC ops"))

_CUDA_CENSUS_FORMATS = (("fp8_ops", "FP8 ops"), ("nvfp4_ops", "NVFP4 ops"))

_CUDA_CENSUS_BUCKETS = (("global_loads", "global loads"), ("global_stores", "global stores"),
                        ("shared_loads", "shared loads"), ("shared_stores", "shared stores"))

_CUDA_NARROW_WIDTHS = ("64b", "32b", "16b", "8b", "other")

# The static checks of Workbook #248, in the order in which a flag is matched to one.
_CUDA_STATIC_CHECKS = (("local_spill", "local_spill_bytes"), ("icache", "I-cache"), ("tcgen05", "tcgen05"))

_CUDA_MANY_REGISTERS = 128


def _cuda_kernel_facts(k, receipt_arch):
    """Parse step: one kernel record with its counts read and its missing counts kept apart from zero."""
    inst = k.get("instructions") if isinstance(k.get("instructions"), dict) else {}
    occ = k.get("occupancy") or {}
    occ_pct = occ.get("theoretical_occupancy_pct") if isinstance(occ, dict) else None
    if occ_pct is None and isinstance(occ, (int, float)):
        occ_pct = occ
    regs = k.get("registers")
    return {"record": k, "name": k.get("short_name") or k.get("name") or k.get("kernel", "?"),
            "arch": k.get("arch") or receipt_arch, "inst": inst,
            "loads": _cuda_inst_count(inst, "local_loads"), "stores": _cuda_inst_count(inst, "local_stores"),
            "spills": (k.get("spill_stores") or 0) + (k.get("spill_loads") or 0),
            "occ": occ, "occ_pct": occ_pct, "regs": regs,
            "many_regs": bool(regs and regs >= _CUDA_MANY_REGISTERS), "local_b": k.get("local_mem_bytes") or 0}


def _cuda_kernel_counters(fact, src):
    """Measure step: the counters of one kernel that `--diff` compares."""
    k, name, arch = fact["record"], fact["name"], fact["arch"]
    return kernel_counters.kernel(
        f"{name} [{arch}]" if arch else name, src, ident=f"{k.get('name') or k.get('kernel') or name} [{arch}]",
        registers=fact["regs"], spill_ops=kernel_counters.total(k.get("spill_stores"), k.get("spill_loads")),
        local_bytes=k.get("local_mem_bytes"), occupancy=fact["occ_pct"],
        local_ops=kernel_counters.total(fact["loads"], fact["stores"]),
        instructions=_cuda_inst_count(fact["inst"], "total_instructions"))


def _cuda_pressure_row(fact, src):
    """Measure step: the spills of a kernel, else its many registers, else its local memory, else None."""
    spills, regs, local_b = fact["spills"], fact["regs"], fact["local_b"]
    if spills:
        value, unit = spills, "spill-ops"
    elif fact["many_regs"]:
        value, unit = regs, "registers"
    elif local_b:
        value, unit = local_b, "bytes"
    else:
        return None
    note = f"{regs or '?'} regs"
    if fact["occ_pct"] is not None:
        note += f", occupancy {fact['occ_pct']}"
    if unit == "bytes":
        note += f", {local_b} B local"
    return _att("gpu", fact["name"], value, unit, src, note=note)


def _cuda_census(facts):
    """Measure step: the SASS instruction counts, summed per kernel name.

    The producer reports one record per *template instantiation*, and demangles them
    all to one short_name (a fattn cubin yields 36 records named flash_attn_ext_vec).
    One row per record would repeat the same label a dozen times and bury the rest of
    the report, so the census sums per name — the kernel the lane patches is the name."""
    census = {}
    for fact in facts:
        inst = fact["inst"]
        if not inst:
            continue
        slot = census.setdefault(fact["name"], {"instantiations": 0, "source": inst.get("source"),
                                                "counters": {}, "tensor": {}, "widths": {},
                                                "narrow": 0, "global_loads": 0})
        slot["instantiations"] += 1
        for key in (*(key for key, _ in _CUDA_CENSUS_OPS + _CUDA_CENSUS_FORMATS), "total_instructions"):
            n = _cuda_inst_count(inst, key)
            if n is not None:
                slot["counters"][key] = slot["counters"].get(key, 0) + n
        for bucket, _ in _CUDA_CENSUS_BUCKETS:
            for width in ("128b", *_CUDA_NARROW_WIDTHS):
                n = _cuda_inst_count(inst.get(bucket), width)
                if n is not None:
                    slot["widths"][bucket] = slot["widths"].get(bucket, 0) + n
        tensor = inst.get("tensor_ops") if isinstance(inst.get("tensor_ops"), dict) else {}
        for cls in tensor:
            n = _cuda_inst_count(tensor, cls)
            if n:
                slot["tensor"][cls] = slot["tensor"].get(cls, 0) + n
        slot["narrow"] += sum(_cuda_inst_count(inst.get("global_loads"), width) or 0 for width in _CUDA_NARROW_WIDTHS)
        slot["global_loads"] += _cuda_width_total(inst, "global_loads") or 0
    return census


def _cuda_census_rows(census, src):
    """Measure step: one row per kernel name, then the share of its global loads that are narrow."""
    rows = []
    for name, slot in census.items():
        counters = slot["counters"]
        total = counters.get("total_instructions")
        if total is None:
            continue
        bits = [f"{counters[key]} {label}" for key, label in _CUDA_CENSUS_OPS if counters.get(key)]
        bits += [f"{slot['widths'][key]} {label}" for key, label in _CUDA_CENSUS_BUCKETS if slot["widths"].get(key)]
        if slot["tensor"]:
            bits.append("tensor: " + ", ".join(f"{n} {cls}" for cls, n in
                                               sorted(slot["tensor"].items(), key=lambda kv: -kv[1])))
        bits += [f"{counters[key]} {label}" for key, label in _CUDA_CENSUS_FORMATS if counters.get(key)]
        note = "; ".join(bits) or "no bucketed ops"
        if slot["instantiations"] > 1:
            note += f"; summed over {slot['instantiations']} instantiations"
        if slot["source"]:
            note += f" [{slot['source']}]"
        rows.append(_att("gpu", f"{name} SASS census", total, "instrs", src, note=note))
    for name, slot in census.items():
        # A narrow-access share is the coalescing smell the producer's heuristic names
        # but does not quantify: loads narrower than 128 b as a share of all global loads.
        narrow, loads = slot["narrow"], slot["global_loads"]
        if narrow and loads and _finite(narrow) and _finite(loads):
            rows.append(_att(
                "gpu", f"{name} narrow global loads", narrow, "loads", src,
                share=round(narrow / loads, 4),
                note=f"{round(100.0 * narrow / loads, 1)}% of {loads} global loads are "
                     "under 128 b; rule: width buckets / total"))
    return rows


def _cuda_cliff_rows(facts, src):
    """Measure step: the headroom at the next register cliff.

    The occupancy model names the cliff: how many registers to cut to gain a block
    per SM, and what still caps it afterwards. That is the actionable headroom, and
    it is already a factor (blocks after / active blocks). Instantiations of one
    kernel share a short_name, so keep one row per name: the worst (lowest) occupancy,
    since that is the one a lane must fix first."""
    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    worst = {}
    for fact in facts:
        cliff = fact["occ"].get("next_register_cliff") if isinstance(fact["occ"], dict) else None
        if not isinstance(cliff, dict):
            continue
        after, now = cliff.get("net_occupancy_after_pct"), fact["occ_pct"]
        if not number(after) or not number(now) or after <= now:
            continue
        if fact["name"] not in worst or now < worst[fact["name"]][0]["occ_pct"]:
            worst[fact["name"]] = (fact, cliff)
    return [_head(
        f"occupancy at {cliff.get('target_registers')} regs ({name})",
        fact["occ_pct"], round(cliff["net_occupancy_after_pct"], 2), "%", src, prov="modeled",
        note=(f"cap {cliff.get('target_registers')} regs from {fact['regs']} "
              f"(-{cliff.get('registers_to_save')}), giving "
              f"{cliff.get('net_active_blocks_after')}/{fact['occ'].get('max_blocks_per_sm')} blocks/SM"
              + (f"; still capped by {', '.join(cliff['other_constraints_blocking'])}"
                 if cliff.get("other_constraints_blocking") else "")))
        for name, (fact, cliff) in worst.items()]


def _cuda_unmeasured(facts):
    """Measure step: the evidence of the counters that this receipt could not measure, or None.

    `unavailable_fields` / `unavailable_reasons` name them: unknowns, one entry per
    distinct (kernel, field set), never a zero."""
    unmeasured = {}
    for fact in facts:
        k = fact["record"]
        missing = [f for f in (k.get("unavailable_fields") or []) if isinstance(f, str)]
        if not missing:
            continue
        reasons = k.get("unavailable_reasons") or {}
        key = (k.get("short_name") or k.get("kernel") or fact["name"], tuple(missing))
        unmeasured.setdefault(key, [f"{f} ({reasons[f]})" if reasons.get(f) else f
                                    for f in missing])
    if not unmeasured:
        return None
    return {"unknowns": [{"what": "analyze counters unavailable", "kernel": kernel, "values": values}
                         for (kernel, _missing), values in unmeasured.items()],
            "limitations": [f"{kernel}: {len(missing)} counter(s) unmeasured in this receipt "
                            f"({', '.join(missing[:6])}{', ...' if len(missing) > 6 else ''})"
                            for kernel, missing in unmeasured]}


def _cuda_memory_flags(fact, receipt_arch):
    """Verdict step: spills, local memory and register pressure of one kernel."""
    k, name, spills, local_b = fact["record"], fact["name"], fact["spills"], fact["local_b"]
    local_ops = (fact["loads"] or 0) + (fact["stores"] or 0)
    flags = []
    # ptxas spills and SASS local ops are two independent measurements of the
    # same traffic. A receipt whose ptxas block was unavailable reports null
    # spill counts but real local-load/store instructions; reading only the
    # null spill keys loses the spill entirely.
    if not spills and local_ops:
        flags.append(f"{name}: {local_ops} SASS local-memory ops (loads "
                     f"{fact['loads']}, stores "
                     f"{fact['stores']}) with no ptxas spill count — "
                     f"{k.get('stack_bytes') or 0} B stack frame; local traffic is real even "
                     "when the spill bytes are unmeasured")
    if spills:
        flags.append(f"{name}: {spills} spill ops (stores {k.get('spill_stores')}, "
                     f"loads {k.get('spill_loads')}), {local_b} B local memory")
    if fact["many_regs"]:
        flags.append(f"{name}: {fact['regs']} registers — occupancy cliff risk on {receipt_arch}")
    if local_b:
        flags.append(f"{name}: {local_b} B local memory per thread")
    return flags


def _cuda_static_flags(fact):
    """Verdict step: Workbook #248, static local_spill_bytes==0 / 128 KiB L1 I-cache /
    tcgen05-on-SM120 checks over the facts of one kernel."""
    inst = fact["inst"]
    tensor = inst.get("tensor_ops") if isinstance(inst.get("tensor_ops"), dict) else {}
    return list(bench_gates.cuda_static_checks(
        fact["name"], fact["record"], arch=fact["arch"],
        instr_count=_cuda_inst_count(inst, "total_instructions"), tcgen05_ops=tensor.get("tcgen05") or 0))


def _cuda_static_check(flag):
    """The name of the static check that wrote this flag, or None."""
    return next((check for check, text in _CUDA_STATIC_CHECKS if text in flag), None)


def _cuda_heuristic_flags(fact):
    """Verdict step: the producer's own heuristics that are severe or about memory and occupancy."""
    heur = fact["record"].get("heuristics") or []
    if isinstance(heur, dict):
        heur = [{"name": name, "severity": severity} for name, severity in heur.items()]
    flags = []
    for h in _dicts(heur):
        sev = str(h.get("severity", "")).lower()
        msg = str(h.get("message", ""))
        if sev in ("high", "medium") or any(
                w in f"{h.get('name') or ''} {msg}".lower()
                for w in ("spill", "occup", "roofline", "bound", "local")):
            flags.append(f"{fact['name']}: {h.get('name', 'heuristic')} "
                         f"[{sev or '?'}] — {msg[:160]}")
    return flags


def _cuda_sync_flags(fact):
    """Verdict step: a kernel with sync primitives needs verify-sync before it runs on a GPU."""
    k = fact["record"]
    gate = k.get("verify_sync_gate")
    if not isinstance(gate, dict) or not gate.get("applicable"):
        return []
    name = k.get("short_name") or k.get("name") or "?"
    prims = gate.get("detected_primitives") or []
    tpls = gate.get("matched_templates") or gate.get("recommended_templates") or []
    prim_s = ", ".join(str(p) for p in prims[:8]) or "sync primitives"
    tpl_s = f"; litmus templates: {', '.join(str(t) for t in tpls)}" if tpls else ""
    flags = [f"{name}: verify-sync applicable ({prim_s}){tpl_s} — run cuda-xray verify-sync before GPU"]
    cmds = gate.get("recommended_commands") or []
    if cmds:
        flags.append(f"{name}: suggested — {cmds[0][:200]}")
    return flags


def _cuda_analyze(d, path):
    """cuda-xray `analyze --out` (`cuda-xray-analyze/1`): per-kernel resources, the SASS instruction
    census, the occupancy ladder and labeled heuristics.

    The producer reports more than the spill/register pressure rows this parser ranks: a kernel whose
    ptxas block was unavailable still carries SASS local-load/store counts, an occupancy model that says
    how many registers to cut to gain a block per SM, and an `unavailable_fields` /
    `unavailable_reasons` map naming every counter it could not measure. Those land here as rows,
    headroom and evidence unknowns — a null counter is an unknown, never a zero."""
    src = _src(path)
    facts = [_cuda_kernel_facts(k, d.get("arch")) for k in d.get("kernels") or [] if isinstance(k, dict)]
    pressure = [row for fact in facts if (row := _cuda_pressure_row(fact, src))]
    out = {"tool": "cuda-xray", "kind": "analyze",
           "attribution": pressure + _cuda_census_rows(_cuda_census(facts), src),
           "headroom": _cuda_cliff_rows(facts, src),
           "flags": [], "meta": {"arch": d.get("arch"), "chip": d.get("chip")},
           "kernels": [row for fact in facts for row in _cuda_kernel_counters(fact, src)]}
    if total_spills := sum(fact["spills"] for fact in facts):
        out["flags"].append(f"{total_spills} total spill ops across {d.get('kernel_count', '?')} kernels")
    static_fail = {check: 0 for check, _ in _CUDA_STATIC_CHECKS}
    for fact in facts:
        static = _cuda_static_flags(fact)
        for check in filter(None, map(_cuda_static_check, static)):
            static_fail[check] += 1
        out["flags"] += _cuda_memory_flags(fact, d.get("arch", "?")) + static + _cuda_heuristic_flags(fact)
    if isinstance(d.get("verify_sync_gate"), dict):
        _apply_verify_sync_gate(out, d["verify_sync_gate"], src, scope="analyze-summary")
    for fact in facts:
        out["flags"] += _cuda_sync_flags(fact)
    if evidence := _cuda_unmeasured(facts):
        out["evidence"] = evidence
    _diagnose_empty(out, "no usable analyze rows", ["kernels"])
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
    out["kernels"] = kernel_counters.kernel(
        out["meta"]["kernel"] or "kernel", src, registers=regs, occupancy=occ,
        spill_ops=kernel_counters.total(res.get("spill_stores"), res.get("spill_loads")))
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
    _diagnose_empty(out, "no usable dossier rows", ["gate"])
    return out

def _cuda_world(d, path):
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "world-model", "attribution": [], "headroom": [],
           "flags": [], "meta": {"target": d.get("canonical_target") or d.get("target"),
                                 "arch": d.get("arch")}}
    attempts = _dicts(d.get("attempts"))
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
    _diagnose_empty(out, "no usable world-model attempts", ["attempts"])
    return out

def _pick_speedup(stats):
    """Full-precision speedup when present (the tool keeps unrounded values for internal gates)."""
    if not isinstance(stats, dict):
        return None
    sp = stats.get("geom_speedup_pct_exact")
    return stats.get("geom_speedup_pct") if sp is None else sp

def _llmprobe_completions(d):
    """{arm: its completion texts} of the probe's two arms. An arm that the receipt has no text of is there
    with none. A plain list names no arm, so it is a group of its own, alone or beside the arms."""
    samples = d.get("generation_samples")
    by_arm = samples if isinstance(samples, dict) else {}
    groups = {arm: [text for given in (by_arm.get(arm), d.get(f"{arm}_completions")) if isinstance(given, list)
                    for text in given] for arm in ("baseline", "candidate")}
    if isinstance(samples, list):
        groups = {**groups, "samples": samples} if any(groups.values()) else {"samples": samples}
    return {group: [str(text or "") for text in texts] for group, texts in groups.items()}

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
    for key in ("model", "context", "device", "chip"):
        if d.get(key) is not None:
            out["meta"][key] = d[key]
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
        # Each arm on its own: good text from the baseline says nothing about what the candidate wrote.
        reasons = [f"{arm}: {reason}" for arm, texts in _llmprobe_completions(d).items()
                   for reason in bench_gates.degeneration_gate(texts)[1][:6]]
        out["meta"]["degeneration_ok"] = not reasons
        if reasons:
            out["flags"].extend(f"degeneration gate: {reason}" for reason in reasons)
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
    _diagnose_empty(out, "no usable Dally tax rows", ["dally"])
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
    _diagnose_empty(out, "no cached pick winners", ["by_sm"])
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
                                 "kernels": len(kernels)}, "kernels": []}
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
        out["kernels"] += kernel_counters.kernel(
            label, src, ident=f"{k.get('name') or name} [{arch}]", registers=k.get("registers"),
            spill_bytes=kernel_counters.total(k.get("spill_stores"), k.get("spill_loads")),
            local_bytes=k.get("local_mem_bytes"), local_ops=k.get("sass_local_ops"),
            shared_bytes=k.get("smem_bytes"), barriers=k.get("barriers"), instructions=k.get("sass_instrs"))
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
        out["attribution"].append(_att("gpu", label, k.get("registers"), "registers", src,
                                       share=None, note="; ".join(note_bits) or None))
        out["attribution"].append(_att("gpu", f"{label} spill bytes",
                                       kernel_counters.total(k.get("spill_stores"), k.get("spill_loads")),
                                       "spill-B", src, share=None))
        if k.get("sass_instrs"):
            out["attribution"].append(_att("gpu", f"{label} SASS instrs",
                                           k["sass_instrs"], "instrs", src, share=None))
        else:
            unknowns.append({"what": "SASS instruction mix", "kernel": label,
                             "values": ["analysis not run — no dump-sass section for this kernel"]})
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
                           "limitations": [("opcode mix is not dumped per kernel; only "
                                            "SASS instruction and local-op counts are carried")]}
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
    gate = zs if isinstance(zs, dict) else {}
    out["kernels"] = kernel_counters.kernel(
        d.get("kernel") or "kernel", src, registers=res.get("registers"), shared_bytes=res.get("smem_bytes"),
        occupancy=res.get("theoretical_occupancy_pct"), local_bytes=gate.get("local_mem_bytes"),
        spill_bytes=kernel_counters.total(gate.get("spill_stores"), gate.get("spill_loads")))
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

def _coda_dma(d, path):
    """`coreglass coda-dma --out` (schema "coreglass/coda-dma/1"): Coda's
    coalesced-DMA counter (arXiv:2612.22688) — pages moved per PCIe DMA
    transfer. One page per transfer means every 4 KiB pays the full
    transfer setup; a coalesced transfer spreads that setup over many
    pages, so the average pages-per-transfer is the efficiency number."""
    src = _src(path)
    uuid = d.get("gpu_uuid") or "unknown"
    out = {"tool": "coreglass", "kind": "coda-dma", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"gpu_uuid": uuid}}
    out["attribution"].append(_att("gpu", "gpu uuid", uuid, "id", src))
    # Accept both shapes Coda's harness emits: per-transfer legs (a list of
    # dicts) or aggregates ({transfers, pages, bytes}). Anything else is
    # malformed, never a crash.
    transfers = d.get("transfers")
    malformed = False
    if isinstance(transfers, list):
        legs = []
        for t in transfers:
            if isinstance(t, dict) and _num(t.get("pages")) and t["pages"] >= 0:
                legs.append(t)
            else:
                malformed = True
        pages = sum(t["pages"] for t in legs)
        nbytes = sum(t["bytes"] for t in legs if _num(t.get("bytes")) and t["bytes"] >= 0)
        n = len(legs)
    elif _num(transfers):
        n = transfers
        pages = d.get("pages") if _num(d.get("pages")) else None
        nbytes = d.get("bytes") if _num(d.get("bytes")) else None
        if pages is None or n < 0:
            malformed = True
    else:
        malformed = True
        n, pages, nbytes = 0, None, None
    if malformed:
        partial = "; no rate computed" if (not n or pages is None) else             f"; rate computed from {n} valid leg(s) only"
        out["flags"].append("coda-dma receipt malformed: transfers/pages/bytes "
                            f"not numeric or negative{partial}")
    if not n or pages is None or pages < 0:
        if not malformed:
            out["flags"].append("coda-dma receipt carries no usable transfer/pages counts; no rate rows emitted")
        return out
    per = pages / n
    out["attribution"].append(_att("gpu", "DMA transfers", n, "transfers", src))
    out["attribution"].append(_att("gpu", "pages transferred", pages, "pages", src))
    out["attribution"].append(_att("gpu", "pages per transfer", round(per, 6),
                                   "pages/transfer", src))
    if nbytes:
        out["compile"].append(_comp("gpu", "bytes moved by DMA", nbytes, "bytes", src))
    out["compile"].append(_comp("gpu", "transfers", n, "transfers", src))
    if per < 2.0:
        out["flags"].append(
            f"{per:.1f} pages/transfer across {n} DMA transfers — under-coalesced; "
            f"each page (page size from the harness, typically 4 KiB) pays full "
            f"transfer setup (Coda: batch contiguous pages)")
    return out

def _coda_smcopy(d, path):
    """`coreglass coda-smcopy --out` (schema "coreglass/coda-smcopy/1"): Coda's
    SM-copy interference counter (arXiv:2612.22688) — SM-driven copies run
    overlapped with kernel execution, and the overlapped share of the kernel
    window is how much of the kernel's time the copies contend for."""
    src = _src(path)
    uuid = d.get("gpu_uuid") or "unknown"
    out = {"tool": "coreglass", "kind": "coda-smcopy", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"gpu_uuid": uuid}}
    out["attribution"].append(_att("gpu", "gpu uuid", uuid, "id", src))
    copies = d.get("copies", 0)
    nbytes = d.get("copy_bytes", 0)
    busy = d.get("kernel_busy_s")
    overlapped = d.get("overlapped_s")
    numeric = (_num(copies) and _num(nbytes)
               and (busy is None or (_num(busy) and busy > 0))
               and (overlapped is None or _num(overlapped)))
    if not numeric:
        out["flags"].append("coda-smcopy receipt malformed: copies/bytes/window fields not numeric; no share computed")
        return out
    if copies:
        out["attribution"].append(_att("gpu", "SM copies", copies, "copies", src))
    if nbytes:
        out["attribution"].append(_att("gpu", "SM copy bytes", nbytes, "bytes", src))
        out["compile"].append(_comp("gpu", "SM copy bytes", nbytes, "bytes", src))
    if busy and overlapped is not None:
        share = min(overlapped / busy, 1.0)
        out["attribution"].append(_att("gpu", "kernel busy window", busy, "s", src))
        out["attribution"].append(_att("gpu", "copy-overlapped window", overlapped, "s", src))
        out["compile"].append(_comp("gpu", "copy/kernel interference share",
                                    round(share, 6), "share", src))
        if share > 0.25:
            out["flags"].append(
                f"SM copies overlap {100.0 * share:.0f}% of the kernel busy window — "
                f"copy/kernel contention; move copies off the kernel's SMs or shrink the copy")
    return out

def _cuverflo_scan(d, path):
    """`coreglass cuverflo --out` (schema "coreglass/cuverflo-scan/1"): post-compile
    incompatible-instruction scan (arXiv:2612.29125) — per-target IR instruction
    lists (ptx/spirv/air) with the target's rejected opcodes. Any unsupported
    instruction is a silent-corruption or codegen-fallback risk: flag per target."""
    src = _src(path)
    kernel = d.get("kernel", "?")
    out = {"tool": "coreglass", "kind": "cuverflo-scan", "attribution": [], "headroom": [],
           "flags": [], "compile": [], "meta": {"kernel": kernel}}
    scanned = bad = 0
    for t in d.get("targets") or []:
        ir = t.get("ir", "?")
        instrs = t.get("instructions") or []
        unsup = t.get("unsupported") or []
        if isinstance(unsup, str):
            # A bare string iterated per character ("bar.sync" -> flags for
            # b, a, r, ...) — require a list and flag the malformed receipt.
            out["flags"].append(
                f"{kernel} {ir}: 'unsupported' is a string, not a list — "
                "malformed receipt, no per-instruction scan")
            scanned += 1
            continue
        unsup = unsup or []
        scanned += 1
        out["attribution"].append(_att("gpu", f"{ir} instructions", len(instrs),
                                       "instrs", src))
        out["attribution"].append(_att("gpu", f"{ir} unsupported", len(unsup),
                                       "instrs", src,
                                       note=", ".join(unsup) if unsup else None))
        for op in unsup:
            bad += 1
            out["flags"].append(f"{kernel} {ir}: {op} is unsupported by the target — "
                                "incompatible instruction emitted")
    out["compile"].append(_comp("gpu", "targets scanned", scanned, "targets", src))
    out["compile"].append(_comp("gpu", "incompatible instructions", bad, "instrs", src))
    return out

def _ptx_gate_report(d, path):
    """`coreglass guard ptx --emit` (schema "coreglass/ptx-gate-report/v1"):
    the Workbook #88 TensorLean static bug-pattern gate over CUDA/PTX
    source — findings carry rule names from the three classes (int32
    index wrap near 2^31, async-proxy sync hazards, unaligned scale and
    empty-KV boundaries). The gate is fail-closed at merge time; here the
    findings surface as flags so a capture can carry them next to
    runtime counters."""
    src = _src(path)
    out = {"tool": "coreglass", "kind": "ptx-gate-report", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    records = [f for f in d.get("findings") or [] if isinstance(f, dict)]
    rules = {}
    for f in records:
        rules[f.get("rule", "?")] = rules.get(f.get("rule", "?"), 0) + 1
        out["flags"].append(
            f"{f.get('file', '?')}:{f.get('line', '?')} {f.get('rule', '?')}: "
            f"{f.get('detail', '')}")
    files = d.get("files") or []
    out["meta"]["files_scanned"] = len(files)
    out["meta"]["gate_ok"] = bool(d.get("ok"))
    out["attribution"].append(_att("host", "files scanned", len(files),
                                   "files", src))
    out["attribution"].append(_att("host", "gate findings", len(records),
                                   "findings", src,
                                   note=", ".join(f"{r}×{n}" for r, n in
                                                  sorted(rules.items())) or None))
    return out

# split-K autotune forensics (clean-room). A memset-class kernel immediately
# before a split_k>1 GEMM in launch order is the injection signature: the
# autotuner zeroes the partial-sum workspace right before the split-K GEMM
# writes into it. When every TP rank shows the pattern the choice is
# unanimous (TP-consensus); partial coverage means the ranks' autotuners
# diverged — a stronger smell, since it also breaks rank symmetry.
_MEMSET_NAME = re.compile(r"memset", re.IGNORECASE)

_SPLITK_NAME = re.compile(r"split[_-]?k", re.IGNORECASE)

_GEMM_NAME = re.compile(r"gemm|matmul|nvjet|cutlass|wmma|sgemm|hgemm|dgemm", re.IGNORECASE)

def _is_memset_launch(k):
    name = str(k.get("name") or k.get("kernel") or "")
    kind = str(k.get("kind") or k.get("type") or "").lower()
    return kind == "memset" or _MEMSET_NAME.search(name) is not None

def _gemm_split_k(k):
    """The split_k factor of a GEMM-class launch (0 = not a split-K GEMM).

    An explicit ``split_k``/``splitK`` field wins. Without it, a `splitK`
    token inside a GEMM-class kernel name means the autotuner picked a
    split-K config — a split_k=1 build would carry the plain kernel name.
    """
    name = str(k.get("name") or k.get("kernel") or "")
    kind = str(k.get("kind") or k.get("type") or "").lower()
    if kind != "gemm" and not _GEMM_NAME.search(name):
        return 0
    v = k.get("split_k", k.get("splitK"))
    if isinstance(v, bool):
        v = None
    if isinstance(v, (int, float)):
        return int(v) if v > 1 else 0
    return 2 if _SPLITK_NAME.search(name) else 0

def splitk_injections(kernels):
    """(index, memset_record, gemm_record) for each memset->split_k>1 pair in
    launch order. Exported for tests and the receipt parser."""
    kern = _dicts(kernels)
    return [(i, kern[i - 1], kern[i]) for i in range(1, len(kern))
            if _is_memset_launch(kern[i - 1]) and _gemm_split_k(kern[i]) > 1]

def _splitk_trace(d, path):
    """`coreglass/splitk-trace/v1`: ordered per-rank kernel-launch records.

    {"ranks": [{"rank": 0, "kernels": [{"name", "kind"?, "split_k"?}..]}..]}
    or a single-rank {"kernels": [...]} shorthand. Detects the autotune
    signature "memset immediately before a split_k>1 GEMM" per rank and
    reports TP-consensus (all ranks injected) vs divergent coverage.
    """
    src = _src(path)
    out = {"tool": "coreglass", "kind": "splitk-trace", "attribution": [],
           "headroom": [], "flags": [], "meta": {}}
    ranks = _dicts(d.get("ranks"))
    if not ranks and isinstance(d.get("kernels"), list):
        ranks = [{"rank": d.get("rank", 0), "kernels": d["kernels"]}]
    kernel_n = 0
    injected = 0
    total = 0
    names = []
    for pos, r in enumerate(ranks):
        hits = splitk_injections(r.get("kernels"))
        kern = _dicts(r.get("kernels"))
        kernel_n += len(kern)
        rank = r.get("rank", pos)
        if hits:
            injected += 1
            total += len(hits)
            _, memset_k, gemm_k = hits[0]
            names.append(f"rank {rank}: {memset_k.get('name') or memset_k.get('kernel')} -> "
                         f"{gemm_k.get('name') or gemm_k.get('kernel')} "
                         f"(split_k={_gemm_split_k(gemm_k)})")
        out["attribution"].append(_att(
            "gpu", f"rank {rank} split_k memset injections", len(hits), "pairs", src,
            note=f"{len(kern)} launches scanned"))
    n_ranks = len(ranks)
    out["meta"]["ranks"] = n_ranks
    out["meta"]["kernels_scanned"] = kernel_n
    out["meta"]["injected_ranks"] = injected
    out["attribution"].append(_att(
        "gpu", "split_k memset injections", total, "pairs", src,
        note="; ".join(names[:8]) or None))
    if n_ranks:
        share = injected / n_ranks
        out["attribution"].append(_att(
            "gpu", "TP ranks with split_k injection", injected, "ranks", src,
            share=round(share, 4), note=f"{injected} of {n_ranks}"))
        if injected == n_ranks:
            out["flags"].append(
                f"TP-consensus split-K memset injection on all {n_ranks} ranks "
                f"({total} pair(s)): the autotuner zero-fills a partial-sum workspace "
                "before every split_k>1 GEMM — one extra kernel plus workspace "
                "traffic per affected GEMM")
        elif injected:
            out["flags"].append(
                f"divergent split-K memset injection on {injected}/{n_ranks} TP ranks "
                f"({total} pair(s)): the ranks' autotuners picked different configs — "
                "expect skewed step times, not just the memset cost")
    return out

def _cuda_wall(d, path):
    src = _src(path)
    out = {"tool": "cuda-xray", "kind": "app-wall-receipt", "attribution": [], "headroom": [],
           "flags": [], "meta": {}}
    # cuda-xray writes external_wall_ms and child_internal_wall_ms; the other names are from older receipts
    wall_ms = next((d[k] for k in ("external_wall_ms", "wall_ms", "app_wall_ms") if d.get(k) is not None), None)
    workload, iters = d.get("child_workload"), d.get("child_iters")
    out["attribution"].append(_att("host", "verified app wall", wall_ms, "ms", src,
                                   note=f"{workload}, iterations: {iters}" if workload else None))
    if d.get("child_internal_wall_ms") is not None:
        out["attribution"].append(_att("host", "app wall inside the process", d["child_internal_wall_ms"], "ms", src))
    if d.get("ok") is False:
        out["flags"].append(f"wall receipt of a failed run: exit code {d.get('child_returncode')}")
    for k in ("gpu_busy_ms", "gpu_span_ms", "kernel_ms"):
        if isinstance(d.get(k), (int, float)):
            out["attribution"].append(_att("gpu", k, d[k], "ms", src))
    return out
