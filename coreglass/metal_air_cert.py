"""Metal AIR / LLVM-IR certification (`coreglass xray --metal-air-cert`).

The checks here are a clean-room-in-Python port of the stage-A verifier in
SelfHostedSI/ZeroULP `zeroulp/air_cert.py` (Apache-2.0,
github.com/SelfHostedSI/ZeroULP): per-instruction fast-math flags, forbidden
intrinsics (`air.fast_*`, implicit contraction via `llvm.fmuladd.*`),
fast-math function attributes, the module compile options
(`air.compile.fast_math_*`), and the three places Metal 4 encodes NAX
`matmul2d` `relaxed_precision`. The ZeroULP file certifies that project's
own kernels; this port certifies any `.metal` source compiled on the host
(``xcrun -sdk macosx metal -std=metal4.0 -fno-fast-math -ffp-contract=off
-S -emit-llvm``) or a pre-emitted `.ll` / `.air` file, so the same gate runs
on machines without a GPU.

Every finding carries the rule id and 1-based IR line number, mirroring the
upstream diagnostic shape. Report schema: ``coreglass/metal-air-cert/v1``.
Exit 1 on findings, 2 when a `.metal` input needs a missing toolchain.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from coreglass.metal_nax import MATMUL2D_RUN

AUDIT_SCHEMA = "coreglass/metal-air-cert/v1"

COMPILE_FLAGS = ("-std=metal4.0", "-fno-fast-math", "-ffp-contract=off")
FORBIDDEN_FMF = ("fast", "reassoc", "contract", "arcp", "afn", "nsz",
                 "nnan", "ninf")
# FP opcodes plus phi/select — the only other LLVM instructions that may
# carry fast-math flags (stricter, matching upstream).
FP_OPCODES = ("fadd", "fsub", "fmul", "fdiv", "frem", "fcmp", "fneg",
              "call", "phi", "select")
FORBIDDEN_FN_ATTRS = (
    '"unsafe-fp-math"="true"', '"no-nans-fp-math"="true"',
    '"no-infs-fp-math"="true"', '"no-signed-zeros-fp-math"="true"',
    '"approx-func-fp-math"="true"')
FORBIDDEN_INTRINSIC_PREFIXES = ("air.fast_", "llvm.fmuladd.")

_NAME = r'("[^"]+"|[\w.$-]+)'
_DEFINE_NAME_RE = re.compile(r"@" + _NAME + r"\(")
_RESULT_RE = re.compile(r"^\s*%" + _NAME + r"\s*=\s*(.*)$")
_CALLEE_RE = re.compile(r"\b(?:call|invoke|callbr)\b[^@;]*@" + _NAME + r"\(")
_KERNEL_RE = re.compile(r"!\{\s*(?:ptr|void)\b[^@;]*@" + _NAME + r"(?=\s*[,}])")
_ATTR_GROUP_RE = re.compile(r"^attributes #(\d+) = \{(.*)\}\s*$")
_META_RE = re.compile(r"^\s*!([\w.]+)\s*=\s*(.*)$")
_FMF_SET = frozenset(FORBIDDEN_FMF)

# NAX `mpp::tensor_ops::matmul2d`: relaxed_precision is encoded in the
# descriptor constant, the Itanium mangling and the tensorops call args.
_DESC_GLOBAL_RE = re.compile(
    r"^@(\S+) = .*constant %\"struct\.mpp::tensor_ops::matmul2d_descriptor\" "
    r"\{ i32 (\d+), i32 (\d+), i32 (\d+), i8 (\d+), i8 (\d+), i8 (\d+), "
    r"i32 (\d+) \}")
_TOPS_ARGS_RE = re.compile(
    r"@__tensorops_impl_matmul2d_op_(\w+)\(i32 (?:noundef )?(-?\d+), "
    r"i32 (\d+), i32 (\d+), i32 (\d+), i8 (\d+), i8 (\d+), i8 (\d+), i32 (\d+)")
_MANGLED_RE = re.compile(
    r"matmul2d_descriptorELi(\d+)ELi(\d+)ELi(\d+)ELb([01])ELb([01])"
    r"ELb([01])ELNS\w+?4modeE(\d+)")


def _fmf_of(toks, opcode_pos):
    fmf, j = [], opcode_pos + 1
    while j < len(toks) and toks[j] in _FMF_SET:
        fmf.append(toks[j])
        j += 1
    return fmf


def _metadata_value(value, source, idx):
    """Join a wrapped tuple. One that never closes keeps its first line, and no part of the next definition."""
    if not value.startswith("!{") or "}" in value:
        return value
    parts = [value]
    while idx < len(source) and not _META_RE.match(source[idx]):
        parts.append(source[idx].strip())
        if "}" in source[idx]:
            return " ".join(parts)
        idx += 1
    return value


def _compile_options(meta):
    options = []
    for ref in re.findall(r"!(\d+)", meta.get("air.compile_options", "")):
        options += re.findall(r"!\"([^\"]+)\"", meta.get(ref, ""))
    return options


def _kernel_names(declaration, meta):
    """The kernels that !air.kernel names, and whether that list is whole.

    Certification keeps the names it can resolve. A mix read from a partial list would silently omit entries."""
    declaration = declaration.partition(";")[0].strip()
    whole = re.fullmatch(r"!\{\s*!\d+(?:\s*,\s*!\d+)*\s*\}", declaration) is not None
    kernels = []
    for ref in re.findall(r"!(\d+)", declaration):
        entry = meta.get(ref, "")
        whole = whole and "}" in entry
        if m := _KERNEL_RE.match(entry):
            kernels.append(m.group(1).strip('"'))
        else:
            whole = False
    return kernels, whole and len(set(kernels)) == len(kernels)


_BLOCK_RE = re.compile(r"^([\w.$-]+):(?:\s|$)")


def _instruction(idx, raw):
    m = _RESULT_RE.match(raw)
    rhs = m.group(2) if m else raw
    toks = rhs.split()
    k = 0
    while k < len(toks) and toks[k] in ("tail", "musttail", "notail"):
        k += 1
    opcode = toks[k] if k < len(toks) else ""
    fmf = _fmf_of(toks, k) if opcode in FP_OPCODES else []
    cm = _CALLEE_RE.search(rhs) if opcode in ("call", "invoke", "callbr") else None
    return {"line": idx, "text": raw.strip()[:220], "opcode": opcode,
            "fmf": tuple(fmf), "callee": cm.group(1).strip('"') if cm else None}


def _definition(idx, header, lines):
    m = _DEFINE_NAME_RE.search(header)
    name = m.group(1).strip('"') if m else f"<anon{idx}>"
    groups = tuple(re.findall(r"#(\d+)", header.rsplit(")", 1)[-1]))
    fn = {"name": name, "line": idx, "attr_groups": groups, "instrs": []}
    valid = m is not None
    for line, raw in lines:
        if raw.startswith("}"):
            return fn, valid and bool(fn["instrs"])
        if raw.startswith("define "):
            valid = False
        if not raw.strip() or raw.lstrip().startswith(";") or _BLOCK_RE.match(raw):
            continue
        fn["instrs"].append(_instruction(line, raw))
    return fn, False


def parse_air(text):
    """AIR/LLVM-IR text -> functions' instructions, attr groups, metadata.

    Keep partial instructions for certification diagnostics, but never use an
    incomplete set of definitions to infer zero sites for a kernel.
    """
    functions, attr_groups, meta = {}, {}, {}
    declares = []
    complete = True
    source = text.splitlines()
    lines = enumerate(source, start=1)
    for idx, raw in lines:
        if raw.startswith("define "):
            fn, valid = _definition(idx, raw, lines)
            if not valid or fn["name"] in functions:
                complete = False
            functions[fn["name"]] = fn
        elif raw.startswith("declare "):
            if m := _DEFINE_NAME_RE.search(raw):
                declares.append((idx, m.group(1).strip('"')))
        elif am := _ATTR_GROUP_RE.match(raw):
            attr_groups[am.group(1)] = am.group(2).strip()
        elif mm := _META_RE.match(raw):
            meta[mm.group(1)] = _metadata_value(mm.group(2), source, idx)
    kernels, whole = _kernel_names(meta.get("air.kernel", ""), meta)
    return {"lines": source, "functions": functions, "complete": complete,
            "declares": declares, "attr_groups": attr_groups,
            "kernels": kernels, "kernel_list_complete": whole,
            "compile_options": _compile_options(meta)}


def _diag(rule, fn, line, instr, detail):
    return {"rule": rule, "function": fn, "line": line,
            "instr": instr, "detail": detail}


def check_fast_math(mod, fnames):
    """FMF, forbidden intrinsics, fn attrs, compile options -> diagnostics."""
    diags = []
    fmf_count = fast_intr = fmuladd = 0
    by_flag = {}
    for fn in fnames:
        for ins in mod["functions"][fn]["instrs"]:
            if ins["fmf"]:
                fmf_count += 1
                for flag in ins["fmf"]:
                    by_flag[flag] = by_flag.get(flag, 0) + 1
                diags.append(_diag("fast_math_flag", fn, ins["line"],
                                   ins["text"],
                                   f"{ins['opcode']} carries "
                                   f"'{' '.join(ins['fmf'])}'"))
            if ins["callee"] and ins["callee"].startswith("air.fast_"):
                fast_intr += 1
                diags.append(_diag("air_fast_intrinsic", fn, ins["line"],
                                   ins["text"], f"call of {ins['callee']}"))
            elif ins["callee"] and ins["callee"].startswith("llvm.fmuladd."):
                fmuladd += 1
                diags.append(_diag("implicit_contraction", fn, ins["line"],
                                   ins["text"], f"call of {ins['callee']}"))
    attr_bad = 0
    groups = {g for fn in fnames for g in mod["functions"][fn]["attr_groups"]}
    for g in sorted(groups):
        for bad in FORBIDDEN_FN_ATTRS:
            if bad in mod["attr_groups"].get(g, ""):
                attr_bad += 1
                ln = next((i for i, t in enumerate(mod["lines"], start=1)
                           if t.startswith(f"attributes #{g} =")), 0)
                diags.append({"rule": "fast_math_fn_attribute",
                              "function": fnames[0] if fnames else "",
                              "line": ln, "instr": f"attributes #{g}",
                              "detail": bad})
    declared = [(ln, n) for ln, n in mod["declares"]
                if n.startswith(FORBIDDEN_INTRINSIC_PREFIXES)]
    opt_enable = "air.compile.fast_math_enable" in mod["compile_options"]
    opt_disable = "air.compile.fast_math_disable" in mod["compile_options"]
    if opt_enable or not opt_disable:
        ln = next((i for i, t in enumerate(mod["lines"], start=1)
                   if "air.compile.fast_math_" in t), 0)
        diags.append({"rule": "compile_option_fast_math",
                      "function": "<module>", "line": ln,
                      "instr": mod["lines"][ln - 1][:220] if ln
                      else "!air.compile_options",
                      "detail": "module compiled with fast math enabled"
                      if opt_enable else "fast_math_disable missing"})
    return {"fmf_flagged_instructions": fmf_count,
            "fmf_by_flag": dict(sorted(by_flag.items())),
            "air_fast_intrinsic_calls": fast_intr,
            "fmuladd_calls": fmuladd,
            "forbidden_declarations": len(declared),
            "fast_math_fn_attributes": attr_bad,
            "compile_option_fast_math": ("enable" if opt_enable else
                                         "disable" if opt_disable
                                         else "missing"),
            "compile_options": sorted(mod["compile_options"]),
            "diagnostics": diags}


def nax_analysis(mod, fnames):
    """NAX matmul2d relaxed-precision evidence in all three encodings."""
    descs, desc_lines = [], []
    for n, ln in enumerate(mod["lines"], start=1):
        m = _DESC_GLOBAL_RE.match(ln)
        if m:
            d = {"M": int(m.group(2)), "N": int(m.group(3)),
                 "K": int(m.group(4)), "transpose_left": int(m.group(5)),
                 "transpose_right": int(m.group(6)),
                 "relaxed_precision": int(m.group(7)),
                 "mode": int(m.group(8))}
            descs.append(d)
            desc_lines.append((n, d))
    call_relaxed = {}
    diags = []
    for n, d in desc_lines:
        if d["relaxed_precision"] != 0:
            diags.append({"rule": "nax_relaxed_precision",
                          "function": "<module>", "line": n,
                          "instr": mod["lines"][n - 1][:220],
                          "detail": "descriptor constant: "
                                    "relaxed_precision = 1"})
    tops = 0
    for fn in fnames:
        for ins in mod["functions"][fn]["instrs"]:
            if not (ins["callee"] and
                    ins["callee"].startswith("__tensorops_impl_matmul2d_op_")):
                continue
            tops += 1
            m = _TOPS_ARGS_RE.search(ins["text"])
            if m:
                rv = int(m.group(8))
                call_relaxed[rv] = call_relaxed.get(rv, 0) + 1
                if rv != 0:
                    diags.append(_diag("nax_relaxed_precision", fn,
                                       ins["line"], ins["text"],
                                       "tensorops call argument: "
                                       "relaxed_precision = 1"))
    mangled = sorted({int(m.group(6)) for m in _MANGLED_RE.finditer(
        "\n".join(mod["lines"]))})
    if 1 in mangled:
        n = next((i for i, t in enumerate(mod["lines"], start=1)
                  if any(mm.group(6) == "1"
                         for mm in _MANGLED_RE.finditer(t))), 0)
        diags.append({"rule": "nax_relaxed_precision", "function": "<module>",
                      "line": n,
                      "instr": mod["lines"][n - 1][:220] if n else "",
                      "detail": "Itanium mangling: ELb1 "
                                "(relaxed_precision = 1)"})
    return {"descriptors": descs,
            "tensorops_calls": tops,
            "relaxed_in_descriptor":
                sorted({d["relaxed_precision"] for d in descs}),
            "relaxed_in_call_args":
                {str(k): v for k, v in sorted(call_relaxed.items())},
            "relaxed_in_mangling": mangled,
            "diagnostics": diags}


def metal_toolchain():
    import shutil
    xcrun = shutil.which("xcrun")
    if xcrun:
        return {"xcrun": xcrun}
    metal = shutil.which("metal")
    return {"metal": metal} if metal else None


def compile_metal(source_path, flags=COMPILE_FLAGS, timeout=600):
    """`.metal` source -> AIR text via `xcrun -sdk macosx metal -S -emit-llvm`."""
    tools = metal_toolchain()
    if not tools or "xcrun" not in tools:
        raise CertError("no Metal toolchain: need xcrun with the macosx SDK "
                        "(run on macOS, or pass a pre-emitted .ll/.air file)")
    with tempfile.TemporaryDirectory(prefix="aircert-") as td:
        out = Path(td) / (Path(source_path).stem + ".ll")
        cmd = [tools["xcrun"], "-sdk", "macosx", "metal", *flags,
               "-S", "-emit-llvm", str(source_path), "-o", str(out)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            raise CertError(f"metal compile timed out after {timeout}s")
        if p.returncode != 0:
            raise CertError("metal compile failed: " +
                            p.stderr.strip()[:400])
        return out.read_text()


class CertError(Exception):
    pass


def _kernel_functions(mod):
    """Every defined function: a helper called by a kernel can carry the
    same flags, so all of them are checked (upstream checks the reachable
    set; checking the whole module is stricter)."""
    return sorted(mod["functions"])


_ALU = {"add", "sub", "mul", "udiv", "sdiv", "urem", "srem", "shl", "lshr", "ashr", "and", "or", "xor",
        "icmp", "fadd", "fsub", "fmul", "fdiv", "frem", "fneg", "fcmp"}
_MATRIX = re.compile(r"air\.simdgroup_matrix_(?:\d+x\d+_)?(multiply_accumulate|multiply|load|store)(?:\.|$)")


def _site(op, callee):
    if op in _ALU or callee.startswith(("llvm.fma.", "llvm.fmuladd.", "air.fma.", "air.fast_fma.", "air.dot.")):
        return "alu"
    if op in ("load", "store", "atomicrmw", "cmpxchg") or callee.startswith("air.atomic."):
        return "memory"
    if callee in ("air.wg.barrier", "air.threadgroup_barrier"):
        return "barrier"
    if matrix := _MATRIX.match(callee):
        return "memory" if matrix[1] in ("load", "store") else "matrix"
    if MATMUL2D_RUN.fullmatch(callee):
        return "tensor"
    return None


def reachable_instructions(functions, entry):
    """Visit each directly reachable definition once, regardless of loop trips or call count.

    A call of a function that the module defines is followed, and is not a site of its own."""
    pending, seen = [entry], set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for ins in functions[name]["instrs"]:
            if ins["callee"] in functions:
                pending.append(ins["callee"])
            else:
                yield ins


def _kernel_sites(functions, entry):
    for ins in reachable_instructions(functions, entry):
        if kind := _site(ins["opcode"], ins["callee"] or ""):
            yield kind


def _instruction_mix(functions, entry):
    counts = Counter(_kernel_sites(functions, entry))
    alu, memory = counts["alu"], counts["memory"]
    matrix, tensor = counts["matrix"], counts["tensor"]
    compute = alu + matrix + tensor
    return {"prov": "modeled", "simdgroup_matrix_ops": matrix, "tensor_ops": tensor,
            "simdgroup_matrix_density": matrix / compute if compute else None,
            "tensor_op_density": tensor / compute if compute else None,
            "threadgroup_barrier_stall_sites": counts["barrier"],
            "alu_ops": alu, "memory_ops": memory,
            "alu_to_memory_ratio": alu / memory if memory else None}


def audit_ir(air_text, source=""):
    """`coreglass/metal-air-cert/v1` over one AIR/LLVM-IR text."""
    mod = parse_air(air_text)
    fnames = _kernel_functions(mod)
    fm = check_fast_math(mod, fnames)
    nax = nax_analysis(mod, fnames)
    findings = []
    for d in fm["diagnostics"] + nax["diagnostics"]:
        findings.append({"kind": d["rule"], "function": d["function"],
                         "line": d["line"], "detail": d["detail"],
                         "instr": d["instr"]})
    return {"schema": AUDIT_SCHEMA, "file": source,
            "ok": not findings,
            "air_sha256": hashlib.sha256(air_text.encode()).hexdigest(),
            "kernels": mod["kernels"], "functions_checked": len(fnames),
            "instruction_mix": {name: _instruction_mix(mod["functions"], name)
                                for name in mod["kernels"] if mod["complete"] and name in mod["functions"]},
            "fast_math": {k: v for k, v in fm.items() if k != "diagnostics"},
            "nax": {k: v for k, v in nax.items() if k != "diagnostics"},
            "findings": findings}


def audit(paths):
    """Certify `.metal` sources (xcrun compile) or pre-emitted `.ll`/`.air`."""
    reports = []
    findings = []
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise CertError(f"no such file: {p}")
        if p.suffix in (".metal", ".mm"):
            air = compile_metal(str(p))
            compiled = True
        else:
            air = p.read_text(errors="replace")
            compiled = False
        r = audit_ir(air, source=str(p))
        r["compiled_on_host"] = compiled
        reports.append(r)
        for f in r["findings"]:
            findings.append(dict(f, file=str(p)))
    return {"schema": AUDIT_SCHEMA, "files": [r["file"] for r in reports],
            "ok": not findings, "units": reports, "findings": findings}


def _mix_text(name, mix):
    def show(key, spec=".1%"):
        value = mix[key]
        return format(value, spec) if value is not None else "not captured"

    return (f"    {name} (static): simdgroup_matrix={show('simdgroup_matrix_density')}, "
            f"tensor={show('tensor_op_density')} of compute sites; "
            f"{mix['threadgroup_barrier_stall_sites']} potential threadgroup barrier stalls; "
            f"ALU/memory={show('alu_to_memory_ratio', '.4g')}")


def audit_text(report):
    lines = [f"metal air cert: {len(report['files'])} file(s)"]
    for u in report["units"]:
        fm = u["fast_math"]
        nax = u["nax"]
        mode = "compiled" if u.get("compiled_on_host") else "pre-emitted IR"
        lines.append(f"  {u['file']} ({mode}): {u['functions_checked']} "
                     f"functions, kernels={len(u['kernels'])}, "
                     f"fmf={fm['fmf_flagged_instructions']} "
                     f"fmuladd={fm['fmuladd_calls']} "
                     f"air_fast={fm['air_fast_intrinsic_calls']} "
                     f"compile_opt={fm['compile_option_fast_math']}")
        lines.extend(_mix_text(name, mix) for name, mix in u.get("instruction_mix", {}).items())
        if nax["descriptors"]:
            lines.append(f"    nax descriptors={len(nax['descriptors'])} "
                         f"relaxed: desc={nax['relaxed_in_descriptor']} "
                         f"args={nax['relaxed_in_call_args']} "
                         f"mangling={nax['relaxed_in_mangling']}")
    if report["findings"]:
        lines.append(f"  FINDINGS: {len(report['findings'])}")
        for f in report["findings"][:15]:
            lines.append(f"    {f['file']}:{f['line']} {f['kind']} "
                         f"in {f['function']}: {f['detail']}")
    else:
        lines.append("  no findings")
    return "\n".join(lines)
