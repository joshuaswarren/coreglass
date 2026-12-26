"""Join a single-kernel native ISA listing to a hardware counter capture in each A/B arm.

Apple's occupancy influences are not elapsed-cycle fractions. Radeon SQ wait
counters are sums over SQs, not elapsed GPU cycles. Neither is DRAM traffic;
Apple silicon uses unified DRAM and gfx1201 uses GDDR6, not HBM.
"""

import csv
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

from . import metal_counters

SCHEMA = "coreglass/shader-profile-ab/v1"
CLI_HELP = "Compare native shader disassembly and live counters on Apple G14-G18 or AMD gfx1201"
MANIFEST_HELP = "JSON manifest naming the baseline and candidate disassembly and native counter captures"
LIVE_HELP = "Run the manifest collector once to produce fresh artifacts in a temporary directory"
_PC = re.compile(r"^\s*([0-9a-fA-F]+):\s+([a-zA-Z_][a-zA-Z_0-9.]*)\b")
_AMD_SYMBOL = re.compile(r"^\s*[0-9a-fA-F]+\s+<(.+)>:\s*$")
_AMD_PC = re.compile(r"^\s*([a-zA-Z_][a-zA-Z_0-9.]*)\b.*//\s*([0-9a-fA-F]+):")
_AMD_COUNTERS = {
    "VALUBusy": "alu_util_pct", "MemUnitBusy": "memory_busy_pct",
    "OccupancyPercent": "occupancy_pct", "SQ_INSTS_VALU": "valu_wave_instructions",
    "SQ_WAIT_CNT_ANY_sum": "wait_counter_cycles", "SQ_WAIT_BARRIER_sum": "wait_barrier_cycles",
    "SQ_WAIT_IFETCH_sum": "wait_ifetch_cycles", "GL2C_EA_RDREQ_sum": "external_read_requests",
}
_APPLE_COUNTERS = {
    "temp_registers": "registers", "spilled_bytes": "spill_bytes", "kernel_occupancy": "occupancy_pct",
    "register_pressure_influence": "register_influence_pct",
    "memory_request_stalls_influence": "memory_wait_influence_pct",
    "last_level_cache_limiter": "llc_limiter_pct",
    "neural_accelerator_limiter": "nax_limiter_pct",
    "neural_accelerator_utilization": "nax_util_pct",
    "instruction_throughput_limiter": "instruction_limiter_pct",
}
_AMD_METADATA = {"vgpr_spill_count": "vgpr_spills", "sgpr_spill_count": "sgpr_spills"}
# GPU-time numbers are separate: a debugger frame is not an AMD kernel dispatch.
METRICS = {
    "dispatch_us": ("Profiled dispatch time", "us"), "frame_gpu_ms": ("Debugger frame GPU time", "ms"),
    "registers": ("Allocated registers/thread", "registers"), "occupancy_pct": ("Achieved occupancy", "%"),
    "spill_bytes": ("Compiler-reported spilled bytes", "B"), "scratch_bytes": ("Private scratch allocation", "B"),
    "vgpr_spills": ("Compiler VGPR spills", "registers"), "sgpr_spills": ("Compiler SGPR spills", "registers"),
    "alu_util_pct": ("Selected ALU pipe utilization", "%"), "alu_limiter_pct": ("Selected ALU pipe limiter", "%"),
    "nax_util_pct": ("Neural Accelerator utilization", "%"), "nax_limiter_pct": ("Neural Accelerator limiter", "%"),
    "instruction_limiter_pct": ("Aggregate instruction throughput limiter", "%"),
    "alu_gap_points": ("ALU limiter minus utilization", "points"),
    "memory_busy_pct": ("Vector memory unit busy", "%"), "llc_limiter_pct": ("Last-level cache limiter", "%"),
    "memory_wait_influence_pct": ("Memory-request stalls influence", "% influence"),
    "register_influence_pct": ("Register pressure influence", "% influence"),
    "valu_wave_instructions": ("Executed VALU wave instructions", "instructions"),
    "wait_counter_cycles": ("Wait-counter cycles summed across SQs", "cycles"),
    "wait_barrier_cycles": ("Barrier-wait cycles summed across SQs", "cycles"),
    "wait_ifetch_cycles": ("Instruction-fetch wait cycles summed across SQs", "cycles"),
    "external_read_requests": ("External read requests", "requests"),
    "fetch_size_kib": ("Reported FETCH_SIZE", "KiB"),
    "dram_read_bytes": ("DRAM read traffic", "B"), "dram_read_gbs": ("Profiled DRAM read rate", "GB/s"),
}
ISA_LABELS = {"alu": "ALU", "matrix": "Matrix", "device": "Device-memory", "flat": "Flat-memory",
              "shared": "Shared-memory", "private": "Private-memory", "wait": "Wait", "other": "Other"}
_CLIFF_POINTS = 10
_APPLE_ISA = (
    ("device", ("device_load", "device_store", "device_atomic")),
    ("shared", ("threadgroup_",)), ("private", ("stack_load", "stack_store")),
    ("wait", ("wait",)), ("matrix", ("simdgroup_matrix",)),
    ("alu", ("fadd", "fsub", "fmul", "fmadd", "iadd", "imad", "bfi", "bitop", "convert")),
)
_AMD_ISA = (
    ("private", ("scratch_",)), ("device", ("global_", "buffer_")), ("flat", ("flat_",)),
    ("shared", ("ds_",)), ("wait", ("s_wait",)), ("matrix", ("v_wmma", "v_swmmac")),
    ("alu", ("v_", "s_add", "s_mul", "s_sub")),
)


def disassembly(text, *, apple, symbol=None):
    """Static opcode census and PCs of waits/private accesses, not executed counts."""
    counts = dict.fromkeys(ISA_LABELS, 0)
    sites = []
    # Shader listings repeat the same instruction mnemonics with different
    # PCs/operands. Classify each spelling once per listing and architecture.
    classes = _APPLE_ISA if apple else _AMD_ISA
    opcodes = {}
    lines = text.splitlines()
    symbols = {} if apple else {
        i: m[1] for i, line in enumerate(lines)
        if "<" in line and (m := _AMD_SYMBOL.fullmatch(line))
        and not m[1].startswith(("label_", ".L")) and "+0x" not in m[1]
    }
    if symbol is None and len(symbols) > 1:
        raise ValueError("disassembly contains multiple symbols; select one with symbol or export one shader")
    selected = not symbols or symbol is None
    for i, line in enumerate(lines):
        if i in symbols:
            selected = symbol is None or symbols[i] == symbol
        if not selected:
            continue
        if match := _PC.match(line):
            pc, op = match.groups()
        elif not apple and (match := _AMD_PC.match(line)):
            op, pc = match.groups()
        else:
            continue
        kind = opcodes.get(op)
        if kind is None:
            opcode = op.lower()
            kind = opcodes[op] = next((kind for kind, prefixes in classes if opcode.startswith(prefixes)), "other")
        counts[kind] += 1
        if kind in ("wait", "private"):
            sites.append({"pc": f"0x{int(pc, 16):x}", "op": op, "kind": kind})
    if not sum(counts.values()):
        raise ValueError("disassembly has no decoded instructions for the selected shader; retain native PC addresses")
    return {"counts": counts, "sites": sites}


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _amd(path, kernel, dispatch):
    required = {"Kernel_Name", "Dispatch_Id", "Agent_Id", "Counter_Name", "Counter_Value",
                "Start_Timestamp", "End_Timestamp"}
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"{path.name}: expected rocprofv3 counter_collection CSV")
        for row in reader:
            if row["Kernel_Name"] != kernel or (dispatch is not None and row["Dispatch_Id"] != str(dispatch)):
                continue
            key = tuple(row.get(k) for k in ("Process_Id", "Queue_Id", "Agent_Id", "Dispatch_Id",
                                             "Start_Timestamp", "End_Timestamp", "VGPR_Count", "Scratch_Size"))
            groups.setdefault(key, []).append(row)
    if len(groups) != 1:
        raise ValueError(f"{path.name}: {kernel!r} selected {len(groups)} dispatches; select one dispatch in one PMC pass")
    rows = next(iter(groups.values()))
    pmc = {r["Counter_Name"]: _number(r["Counter_Value"]) for r in rows}
    if len(pmc) != len(rows):
        raise ValueError(f"{path.name}: repeated counter in one dispatch; use one aggregated CSV pass")
    metrics = {key: pmc[name] for name, key in _AMD_COUNTERS.items() if pmc.get(name) is not None}
    first = rows[0]
    for col, key in (("VGPR_Count", "registers"), ("Scratch_Size", "scratch_bytes")):
        if (value := _number(first.get(col))) is not None:
            metrics[key] = value
    start_ns, end_ns = _number(first.get("Start_Timestamp")), _number(first.get("End_Timestamp"))
    if start_ns is None or end_ns is None:
        raise ValueError(f"{path.name}: dispatch row is missing timestamps; the capture looks truncated")
    duration_ns = int(end_ns - start_ns)
    if duration_ns > 0:
        metrics["dispatch_us"] = duration_ns / 1000
    notes = []
    if (read_kib := pmc.get("FETCH_SIZE")) is not None:
        metrics["fetch_size_kib"] = read_kib
        # Real gfx1201 captures can report zero even during a memory workload.
        # Retain the raw counter, but do not turn that into a bandwidth verdict.
        if read_kib == 0:
            notes.append("FETCH_SIZE reported zero; gfx1201 can return zero for this counter, so DRAM read rate is not inferred")
        else:
            metrics["dram_read_bytes"] = read_kib * 1024
            if duration_ns > 0:
                metrics["dram_read_gbs"] = metrics["dram_read_bytes"] / duration_ns
    return metrics, notes, first["Agent_Id"]


def _apple(path, kernel):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not metal_counters.is_gpudebug(doc):
        raise ValueError(f"{path.name}: expected a single-shader Metal GPU debugger export")
    found = metal_counters.parse_gpudebug(doc)
    if len(found["scopes"]) != 1:
        raise ValueError(f"{path.name}: capture counters for exactly one shader")
    shader = doc.get("shader") or {}
    if isinstance(shader, dict) and shader.get("Name") not in (None, kernel):
        raise ValueError(f"{path.name}: shader name does not match {kernel!r}")
    source = {key: row["value"] for key, row in found["scopes"][0]["counters"].items()}
    metrics = {key: source[name] for name, key in _APPLE_COUNTERS.items() if name in source}
    # Compare limiter and utilization within a single pipe, never with the
    # peak of two different pipes or the sum of percentages from each pipe.
    pipes = [p for p in ("f16", "f32", "integer_and_conditional", "integer_and_complex")
             if f"{p}_limiter" in source and f"{p}_utilization" in source]
    if pipes:
        pipe = max(pipes, key=lambda p: source[f"{p}_limiter"])
        limiter, util = source[f"{pipe}_limiter"], source[f"{pipe}_utilization"]
        metrics.update(alu_limiter_pct=limiter, alu_util_pct=util, alu_gap_points=limiter - util)
    else:
        pipe = None
    notes = list(found["flags"])
    if found["meta"].get("gpu_ms") is not None:
        metrics["frame_gpu_ms"] = found["meta"]["gpu_ms"]
    return metrics, notes, found["meta"].get("device"), pipe


def _artifact(root, name):
    if not isinstance(name, str) or not name:
        raise ValueError("capture artifact paths must be non-empty strings")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"artifact must be inside the capture directory: {name}")
    return path


def _arm(root, arm, apple):
    if not isinstance(arm, dict) or not isinstance(kernel := arm.get("kernel"), str) or not kernel:
        raise ValueError("baseline and candidate must each name a kernel, disassembly, and counter capture")
    asm = _artifact(root, arm.get("disassembly"))
    evidence = disassembly(asm.read_text(encoding="utf-8"), apple=apple, symbol=arm.get("symbol"))
    counters = _artifact(root, arm.get("counters"))
    if apple:
        metrics, notes, device, pipe = _apple(counters, kernel)
        agent = None
    else:
        metrics, notes, agent = _amd(counters, kernel, arm.get("dispatch"))
        device = pipe = None  # ROCm's Agent_Id is local to this capture, not a physical GPU identity
        if (meta_name := arm.get("metadata")) is not None:
            meta = _artifact(root, meta_name).read_text(encoding="utf-8")
            # Kernel-level .name only: every .args/.symbols entry carries its
            # own .name deeper inside that container block. A key ending the
            # line opens a block; entries deeper than its column are inside it.
            names, blocks = [], []
            for line in meta.splitlines():
                m = re.match(r"^\s*(?:-\s*)?\.([a-z_]+)\s*:", line)
                if not m:
                    continue
                col = line.index(".")
                while blocks and col <= blocks[-1]:
                    blocks.pop()
                if blocks:
                    continue
                if line.rstrip().endswith(":"):
                    blocks.append(col)
                elif m.group(1) == "name":
                    names.append(line[m.end():].strip())
            if [n.strip().strip("'\"") for n in names] != [arm.get("symbol", kernel)]:
                raise ValueError("AMD metadata must contain exactly one matching .name; use symbol for a mangled name")
            for name, value in re.findall(r"(?m)^\s*\.(vgpr_spill_count|sgpr_spill_count):\s*(\d+)\s*$", meta):
                metrics[_AMD_METADATA[name]] = int(value)
    return {"kernel": kernel, "device": device, "agent": agent, "alu_pipe": pipe, "metrics": metrics,
            "isa": evidence, "notes": notes}


def _compare(doc, root, apple):
    baseline = _arm(root, doc.get("baseline"), apple)
    candidate = _arm(root, doc.get("candidate"), apple)
    if baseline["device"] is not None and candidate["device"] is not None and baseline["device"] != candidate["device"]:
        raise ValueError("compare captures from the same device")
    before, after = baseline["metrics"], candidate["metrics"]
    comparable = (before.keys() & after.keys()) - {"frame_gpu_ms"}
    if baseline["alu_pipe"] != candidate["alu_pipe"]:
        comparable -= {"alu_util_pct", "alu_limiter_pct", "alu_gap_points"}
    deltas = {key: after[key] - before[key] for key in sorted(comparable)}
    findings = [f"{METRICS[key][0]} increased from {before[key]:g} to {after[key]:g}"
                for key in ("spill_bytes", "vgpr_spills", "sgpr_spills") if deltas.get(key, 0) > 0]
    if deltas.get("occupancy_pct", 0) <= -_CLIFF_POINTS and deltas.get("registers", 0) > 0:
        findings.append(f"Register-associated occupancy cliff: occupancy {deltas['occupancy_pct']:+g} points with "
                        f"{deltas['registers']:+g} registers/thread; check launch geometry and shared memory too")
    return {"schema": SCHEMA, "arch": doc["arch"], "prov": "demo" if doc.get("prov") == "demo" else "measured",
            "baseline": baseline, "candidate": candidate,
            "deltas": deltas, "findings": findings, "ok": not findings}


def inspect(path, *, live=False):
    path = Path(path).resolve()
    doc = json.loads(path.read_text(encoding="utf-8"))
    arch = doc.get("arch") if isinstance(doc, dict) else None
    apple = isinstance(arch, str) and re.fullmatch(r"g1[4-8][a-z]?", arch) is not None
    if not (apple or arch == "gfx1201"):
        raise ValueError("arch must name Apple g14-g18 (optional suffix) or AMD gfx1201")
    if not live:
        return _compare(doc, path.parent, apple)
    argv = doc.get("collector")
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
        raise ValueError("--live requires collector as a non-empty argv list in the manifest")
    with tempfile.TemporaryDirectory(prefix="coreglass-shader-") as out:
        try:
            proc = subprocess.run([a.replace("{out}", out) for a in argv], cwd=path.parent,
                                  capture_output=True, text=True, timeout=120, check=False)
        except subprocess.TimeoutExpired:
            raise ValueError("shader collector timed out after 120 seconds") from None
        if proc.returncode:
            raise ValueError(f"shader collector exited {proc.returncode}: {proc.stderr.strip()[-500:]}")
        return _compare(doc, Path(out).resolve(), apple)


def describe(report):
    lines = [f"shader-profile: {report['arch']}"]
    for name in ("baseline", "candidate"):
        arm = report[name]
        pipe = f" ({arm['alu_pipe']} pipe)" if arm["alu_pipe"] else ""
        agent = f", profiler {arm['agent']}" if arm.get("agent") else ""
        lines.append(f"  {name}: {arm['kernel']}{pipe}{agent}")
        for key, (label, unit) in METRICS.items():
            if key in arm["metrics"]:
                lines.append(f"    {label}: {arm['metrics'][key]:g} {unit}")
        lines.append("    ISA (static): " + ", ".join(f"{ISA_LABELS[k]} {v}" for k, v in arm["isa"]["counts"].items()))
        lines.extend(f"    {site['pc']} {site['op']} ({site['kind']})" for site in arm["isa"]["sites"])
        lines.extend(f"    Note: {note}" for note in arm["notes"])
    if "dispatch_us" in report["deltas"]:
        lines.append(f"  Candidate minus baseline profiled dispatch time: {report['deltas']['dispatch_us']:+g} us")
    lines.extend(f"  FINDING: {finding}" for finding in report["findings"])
    return "\n".join(lines)
