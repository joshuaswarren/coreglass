"""Dead-kernel / unwired-module linker audit (`coreglass xray
--audit-kernels`, Workbook #209).

Collects GPU kernel entry points declared or compiled in a source tree and
counts their dispatch call sites — any word-boundary use of the kernel's
name anywhere else in the tree (``k<<<…>>>``, ``dispatchThreads`` via a
named function, ``newFunctionWithName``, ``vkCmdDispatch`` pipeline
strings, ``metal_kernel(name="k")``, config/JSON wiring). A kernel whose
name appears nowhere but its own definition has zero ways to be launched:
``dead-kernel``. A file where *every* kernel is dead is an
``unwired-module``.

Sources read:

- CUDA/PTX: ``__global__ void NAME(`` in ``*.cu/.cuh/.cuda`` and
  ``.entry NAME`` in ``*.ptx`` (JIT kernels).
- Metal: ``kernel void NAME(`` / ``[[kernel]] void NAME(`` in ``*.metal``.
- Vulkan: ``*.comp`` GLSL files (entry is ``main`` — the shader is wired
  by path, so the file stem is the kernel id) and ``*.spv`` SPIR-V
  binaries, whose ``OpEntryPoint`` names are read directly.
- OpenCL: ``__kernel void NAME(`` in ``*.cl``.

Schema ``coreglass/kernel-link/v1``. Exit 1 on findings.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

AUDIT_SCHEMA = "coreglass/kernel-link/v1"

_MAX_FILE_BYTES = 4 << 20
_MAX_LISTED = 15

_DEF_RE = (
    (re.compile(r"__global__\s+void\s+(\w+)\s*\("),
     ("cu", "cuh", "cuda")),
    (re.compile(r"(?:\[\[\s*kernel\s*\]\]\s*)?kernel\s+void\s+(\w+)\s*\("),
     ("metal",)),
    (re.compile(r"__kernel\s+void\s+(\w+)\s*\("), ("cl",)),
    (re.compile(r"\.entry\s+(\w+)"), ("ptx",)),
)

_TEXT_EXT = {
    "c", "cc", "cpp", "cxx", "h", "hh", "hpp", "cu", "cuh", "cuda",
    "metal", "m", "mm", "cl", "comp", "glsl", "vert", "frag", "geom",
    "tesc", "tese", "hlsl", "ptx", "py", "pyi", "js", "ts", "tsx",
    "swift", "zig", "rs", "go", "java", "kt", "cs", "rb", "lua",
    "json", "jsonl", "toml", "yaml", "yml", "xml", "cfg", "ini",
    "cmake", "mk", "make", "sh", "txt", "md", "plist", "slang",
}

_SPIRV_MAGIC = 0x07230203
_OP_ENTRY_POINT = 15


def _spv_entry_points(buf):
    """OpEntryPoint names from a SPIR-V binary (little-endian words)."""
    if len(buf) < 20 or struct.unpack_from("<I", buf, 0)[0] != _SPIRV_MAGIC:
        return []
    names, pos, end = [], 20, len(buf)
    while pos + 4 <= end:
        (word,) = struct.unpack_from("<I", buf, pos)
        wc, opcode = word >> 16, word & 0xFFFF
        if wc == 0 or pos + wc * 4 > end:
            break
        if opcode == _OP_ENTRY_POINT and wc >= 4:
            # operands: ExecutionModel, EntryPointId, then the name literal
            raw = buf[pos + 12:pos + wc * 4]
            names.append(raw.split(b"\x00", 1)[0].decode("utf-8",
                                                          "replace"))
        pos += wc * 4
    return names


def _tree_files(root):
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if p.stat().st_size > _MAX_FILE_BYTES:
            continue
        yield p


def _add_def(defs, name, rec):
    """Record a definition; disambiguate same-name entries in other files
    (e.g. every SPIR-V shader's ``main``) as ``name@file`` so a later file
    can't hide an earlier dead kernel."""
    key = name
    if key in defs and defs[key]["file"] != rec["file"]:
        key = f"{name}@{rec['file']}"
    defs.setdefault(key, rec)


def _kernel_defs(root):
    """key -> {lang, file, line} kernel entry-point definitions."""
    defs = {}
    for p in _tree_files(root):
        ext = p.suffix.lstrip(".").lower()
        rel = str(p.relative_to(root))
        if ext == "spv":
            for name in _spv_entry_points(p.read_bytes()):
                _add_def(defs, name, {"lang": "spirv", "file": rel,
                                      "line": 0})
            continue
        if ext == "comp":
            # GLSL compute: entry is "main"; the pipeline wires the file
            _add_def(defs, p.stem, {"lang": "glsl", "file": rel,
                                    "line": 0})
            continue
        if ext not in _TEXT_EXT:
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        for rx, exts in _DEF_RE:
            if ext not in exts:
                continue
            for m in rx.finditer(text):
                name = m.group(1)
                line = text.count("\n", 0, m.start()) + 1
                _add_def(defs, name, {"lang": ext, "file": rel,
                                      "line": line})
    return defs


def audit(root):
    """`coreglass/kernel-link/v1` for a source tree."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"--audit-kernels needs a directory: {root}")
    defs = _kernel_defs(root)
    # corpus of searchable text: definition files plus any text file —
    # a call site can live in .cpp host code, JSON config or a build file
    corpus = []
    for p in _tree_files(root):
        ext = p.suffix.lstrip(".").lower()
        if ext in _TEXT_EXT or ext in ("", "def", "conf"):
            try:
                corpus.append((str(p.relative_to(root)),
                               p.read_text(errors="replace")))
            except OSError:
                pass
    kernels, findings = [], []
    for name, d in sorted(defs.items()):
        bare = name.split("@", 1)[0]
        word = re.compile(r"\b" + re.escape(bare) + r"\b")
        # `void name(` spans the definition *and* forward declarations /
        # prototypes — neither launches anything, so both are excluded.
        # Same for PTX `.entry name` / `.extern .entry name` directives.
        decl = re.compile(r"\bvoid\b[^;\n]{0,80}?\b" + re.escape(bare) +
                          r"\s*\(|\.entry\s+" + re.escape(bare) + r"\b")
        call_sites, files = 0, set()
        for rel, text in corpus:
            hits = len(word.findall(text)) - len(decl.findall(text))
            if hits > 0:
                call_sites += hits
                files.add(rel)
        entry = {"name": name, "lang": d["lang"], "file": d["file"],
                 "line": d["line"], "call_sites": call_sites,
                 "referencing_files": sorted(files)[:_MAX_LISTED]}
        kernels.append(entry)
        if call_sites == 0:
            findings.append({"kind": "dead-kernel", "name": name,
                             "file": d["file"], "line": d["line"],
                             "lang": d["lang"],
                             "detail": "compiled kernel entry point with "
                                       "zero dispatch call sites anywhere "
                                       "in the tree"})
    dead_by_file = {}
    for k in kernels:
        dead_by_file.setdefault(k["file"], []).append(
            k["call_sites"] == 0)
    for f, dead in sorted(dead_by_file.items()):
        if dead and all(dead):
            findings.append({"kind": "unwired-module", "file": f,
                             "kernels": len(dead),
                             "detail": "every kernel in this compilation "
                                       "unit is dead — the module is "
                                       "linked but never dispatched"})
    return {"schema": AUDIT_SCHEMA, "root": str(root),
            "kernels": kernels, "kernel_count": len(kernels),
            "ok": not findings, "findings": findings}


def audit_text(report):
    lines = [f"kernel link audit: {report['root']} — "
             f"{report['kernel_count']} kernel entry points"]
    for k in report["kernels"]:
        state = "DEAD" if k["call_sites"] == 0 else \
                f"{k['call_sites']} sites"
        lines.append(f"  {k['name']} [{k['lang']} {k['file']}"
                     f"{':' + str(k['line']) if k['line'] else ''}]: {state}")
    if report["findings"]:
        lines.append(f"  FINDINGS: {len(report['findings'])}")
        for f in report["findings"][:_MAX_LISTED]:
            if f["kind"] == "unwired-module":
                lines.append(f"    {f['file']}: {f['detail']}")
            else:
                lines.append(f"    {f['file']}:{f['line']} "
                             f"{f['name']}: zero dispatch call sites")
    else:
        lines.append("  no findings")
    return "\n".join(lines)
