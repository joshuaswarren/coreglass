"""metal-nax — offline G17G NAX op census over an Apple .metallib archive.

Joshua #16531 Step A: inspect compiled Metal 4 (air64_v28) metallib binaries
without a GPU. A shipping .metallib is a MTLB container of wrapped AIR
bitcode modules, one per compiled function. The Apple NAX matrix unit
(apple9/apple10, G17G family on M5) is reached at AIR level through two op
families:

  * mpp::tensor_ops cooperative-tensor ops — the matmul2d_descriptor driven
    path (__tensorops_impl_matmul2d_op_*), emitted by Metal 4 MPP headers;
  * air.simdgroup_matrix_8x8_* — the portable simdgroup matrix intrinsics
    that also lower onto the matrix unit.

The type suffix of each matmul2d run symbol gives its operand types, so the receipt counts
int8 x int8 -> int32 products and FP8 x FP8 products separately, and counts modules with exactly
one FP8 input apart from those with two. The FP8 counts read each run's operand types, not a packed
weight or a kernel name. They do not measure speed. The mangled
descriptor gives the tile shape, and a tile with a side of 8 or less is reported as a note: at
that batch size the matrix units have been measured slower than the 8x8 SIMD-group kernels.

Every number in the receipt is prov "measured" (present in the file) or
"modeled" (the static op->class map). Nothing here executes a GPU.
"""

import re
import struct
from pathlib import Path

SCHEMA = "coreglass/metal-nax/v1"
MAGIC = b"MTLB"
WRAPPER_MAGIC = b"\xde\xc0\x17\x0b"  # wrapped bitcode unit
BITCODE_MAGIC = b"BC\xc0\xde"

# G17G NAX op map (prov: modeled). prefix -> (op_class, unit, note)
NAX_OPS = [
    (b"__tensorops_impl_matmul2d_op_run_cooperative",
     "matmul2d_run", "nax", "MPP tensor_ops cooperative matmul2d issue op"),
    (b"__tensorops_impl_matmul2d_op_cooperative_tensor_init",
     "tensor_init", "nax", "cooperative tensor/fragment operand init"),
    (b"__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer",
     "tensor_address", "nax", "cooperative tensor element addressing"),
    (b"matmul2d_descriptor",
     "descriptor", "nax", "mpp::tensor_ops matmul2d shape/mode descriptor"),
    (b"air.simdgroup_matrix_8x8_multiply_accumulate",
     "mma_8x8", "matrix_unit", "simdgroup 8x8 multiply-accumulate"),
    (b"air.simdgroup_matrix_8x8_load",
     "matrix_load", "matrix_unit", "simdgroup 8x8 matrix load"),
    (b"air.simdgroup_matrix_8x8_store",
     "matrix_store", "matrix_unit", "simdgroup 8x8 matrix store"),
]

# Metal 4 cooperative execution marker
COOP_MARKER = b"metal20execution_simdgroups"  # metal::execution_simdgroups<N>

# kernel families that name the NAX path in their mangled symbol
KERNEL_FAMILIES = [
    ("gemm_splitk_nax", b"gemm_splitk_nax"),
    ("segmented_mm_nax", b"segmented_mm_nax"),
    ("qmm_t_nax_tgp", b"qmm_t_nax_tgp_impl"),
    ("steel_NAXTile", b"NAXTile"),
    ("steel_BaseNAXFrag", b"BaseNAXFrag"),
    ("generic_nax_suffix", b"_nax"),
]

_HEADER_MIN = 0x60

# matmul2d run symbols end in their three operand types. A tensor in memory has its address space
# in front ("dv_i8", "tg_b16"), a cooperative tensor has none:
#   run_dv_i8_dv_i8_dv_i32, run_cooperative_dv_i8_tg_i8_i32, run_single_thread_th_f16_dv_ui8_th_f32_v2
# This reads all 3,310 run symbols that MPPTensorOpsMatMul2dImpl.h names in Xcode's macOS SDK.
# No separator follows the last type in a metallib's string table.
_OPERAND = rb"(?:(?:dv|tg|th)_)?(fp8e4m3|fp8e5m2|fp4e2m1|b16|f16|f32|ui8|ui4|ui2|i32|i8|i4|i2)"
# Each symbol rule pairs a literal prefix with the grammar that follows it.
_RUN = (b"__tensorops_impl_matmul2d_op_run_",
        re.compile(rb"(cooperative_)?(?:single_thread_)?"
                   + _OPERAND + rb"_" + _OPERAND + rb"_" + _OPERAND))
# Textual AIR delimits the entire symbol, unlike a metallib string table.
MATMUL2D_RUN = re.compile((_RUN[0] + _RUN[1].pattern).decode() + r"(?:_v\d+)?")
# matmul2d_descriptor{M, N, K, ...} as a mangled template argument
_DESCRIPTOR = (b"matmul2d_descriptorELi", re.compile(rb"(\d+)ELi(\d+)ELi(\d+)E"))
_MATRIX = (b"air.simdgroup_matrix_8x8_", re.compile(rb"[a-z_]+\.(v\d+[a-z0-9]+\.?)+"))
_TARGET = (b"air64_v", re.compile(rb"\d+-apple-macosx\d+\.\d+\.\d+"))

INT8_RUN = "i8 x i8 -> i32"
FP8_INPUTS = {b"fp8e4m3", b"fp8e5m2"}
SMALL_BATCH_ROWS = 8
SMALL_BATCH_NOTE = ("M or N is 8 or less. For batches of 8 rows ANEMLL Forge v0.2.4 measured 73-101 GB/s on the matrix "
                    "units of an M6 against 104-123 GB/s for the 8x8 SIMD-group kernels. MPP rejects a side below 8 with "
                    "SIMD-group execution, so smaller batches are padded. Compare both kernels in a whole decode")


class ScanError(ValueError):
    """Malformed metallib input."""


def _module_offsets(data: bytes) -> list[int]:
    """Offsets of wrapped bitcode units inside the container."""
    offs = []
    i = 0
    while True:
        i = data.find(WRAPPER_MAGIC, i)
        if i < 0:
            break
        # wrapper: magic, version u32, offset u32, size u32, cpu u32, bitcode
        if i + 24 <= len(data) and data[i + 20:i + 24] == BITCODE_MAGIC:
            offs.append(i)
        i += 4
    return offs


def _symbols(data, start, end, rule):
    """Skip opaque bitcode with a bounded literal search before parsing a symbol."""
    prefix, tail = rule
    pos = start
    while (pos := data.find(prefix, pos, end)) != -1:
        match = tail.match(data, pos + len(prefix), end)
        if match is None:
            pos += 1
            continue
        yield pos, match
        pos = match.end()


def scan(path) -> dict:
    data = Path(path).read_bytes()
    if len(data) < _HEADER_MIN or data[:4] != MAGIC:
        raise ScanError(f"{path}: not a MTLB metallib container")
    major, minor = struct.unpack_from("<HH", data, 4)
    registry_id, file_size, tag_off = struct.unpack_from("<QQQ", data, 0x08)

    offs = _module_offsets(data)

    op_hist = {}
    families = {}
    matrix_sig = {}
    runs = {}
    shapes = {}
    int8_mods = 0
    fp8_mods = 0
    fp8_mixed_mods = 0
    nax_mods = 0
    coop_mods = 0
    for start, end in zip(offs, offs[1:] + [len(data)]):
        ops = {op_class for needle, op_class, _unit, _note in NAX_OPS
               if data.find(needle, start, end) != -1}
        module_runs = set()
        has_fp8_pair = False
        has_fp8_mixed = False
        for _, match in _symbols(data, start, end, _RUN):
            coop, a, b, c = match.groups()
            module_runs.add((f"{a.decode()} x {b.decode()} -> {c.decode()}", bool(coop)))
            if a in FP8_INPUTS and b in FP8_INPUTS:
                has_fp8_pair = True
            elif a in FP8_INPUTS or b in FP8_INPUTS:
                has_fp8_mixed = True
        fp8_mods += has_fp8_pair
        fp8_mixed_mods += has_fp8_mixed
        # Direct runs need not carry a descriptor or the cooperative marker.
        if module_runs:
            ops.add("matmul2d_run")
        for op_class in ops:
            op_hist[op_class] = op_hist.get(op_class, 0) + 1
        for sig in {sig for sig, _ in module_runs}:
            row = runs.setdefault(sig, {"modules": 0, "cooperative": 0, "direct": 0})
            row["modules"] += 1
            row["cooperative"] += (sig, True) in module_runs
            row["direct"] += (sig, False) in module_runs
        int8_mods += any(sig == INT8_RUN for sig, _ in module_runs)
        for shape in {tuple(map(int, match.groups())) for _, match in _symbols(data, start, end, _DESCRIPTOR)}:
            shapes[shape] = shapes.get(shape, 0) + 1
        if ops:
            nax_mods += 1
            coop_mods += data.find(COOP_MARKER, start, end) != -1
        for fam, needle in KERNEL_FAMILIES:
            n = data.count(needle, start, end)
            if n:
                families[fam] = families.get(fam, 0) + n
        for pos, match in _symbols(data, start, end, _MATRIX):
            sig = data[pos:match.end()].decode("latin1")
            matrix_sig[sig] = matrix_sig.get(sig, 0) + 1

    small = [list(shape) for shape in sorted(shapes) if 0 < min(shape[:2]) <= SMALL_BATCH_ROWS]
    air_targets = sorted({data[pos:match.end()].decode()
                          for pos, match in _symbols(data, 0, len(data), _TARGET)})

    return {
        "schema": SCHEMA,
        "metallib": {"version": f"{major & 0x7fff}.{minor}",
                     "registry_id": hex(registry_id),
                     "file_size_bytes": file_size,
                     "tag_list_offset": tag_off},
        "air_targets": air_targets,
        "modules": {"wrapped_bitcode": len(offs),
                    "nax_ops_present": nax_mods,
                    "cooperative_execution": coop_mods},
        "nax_op_histogram": dict(sorted(op_hist.items())),
        "matmul2d_runs": dict(sorted(runs.items())),
        "int8_int32_modules": int8_mods,
        "fp8_fp8_modules": fp8_mods,
        "fp8_mixed_modules": fp8_mixed_mods,
        "matmul2d_shapes": [{"m": m, "n": n, "k": k, "modules": count}
                            for (m, n, k), count in sorted(shapes.items())],
        "notes": [{"kind": "small-batch-nax", "shapes": small, "detail": SMALL_BATCH_NOTE}] if small else [],
        "kernel_family_mentions": families,
        "simdgroup_matrix_signatures": matrix_sig,
        "prov": {"counts": "measured",
                 "op_class_map": "modeled",
                 "note": "shipping metallibs carry AIR bitcode, not compiled "
                         "G17G machine code; opcode class is the AIR-level "
                         "NAX op that lowers onto the matrix unit"},
        "ok": True,
    }


def inspect(path, gpu_family=None) -> dict:
    report = scan(path)
    report["file"] = str(path)
    if gpu_family is not None:
        report["nax_execution"] = nax_execution(gpu_family)
    return report


# Workbook #341: which devices run the NAX op families this census finds, and which
# emulate them. MTLGPUFamilyApple10 (M5 class, G17G) carries the matrix unit in
# hardware; Apple9 (M4) compiles the cooperative-tensor and simdgroup-matrix ops but
# executes them on the SIMD-group units; nothing earlier reaches either op family.
FAMILY_NAX = {
    "mtlgpufamilyapple10": "hardware",
    "mtlgpufamilyapple9": "emulated",
    "apple10": "hardware",
    "apple9": "emulated",
}


def nax_execution(gpu_family):
    """Hardware-NAX vs emulated-NAX for a device family (Workbook #341).

    Accepts the Metal spelling (``MTLGPUFamilyApple10``), the short name
    (``apple10``), any letter case. The census says which NAX ops a metallib
    uses; this says what executes them.
    """
    name = str(gpu_family or "").strip().lower()
    if not name:
        return {"mode": "absent", "family": None,
                "reason": "no GPU family given; the census alone says which NAX ops "
                          "the metallib uses, not what executes them"}
    mode = FAMILY_NAX.get(name)
    if mode is None:
        return {"mode": "absent", "family": str(gpu_family),
                "reason": "unknown family: the G17G NAX families are apple9 (emulated) "
                          "and apple10 (hardware)"}
    return {"mode": mode, "family": str(gpu_family),
            "reason": ("the M5-class G17G matrix unit executes matmul2d and "
                       "tensor-ops in hardware" if mode == "hardware" else
                       "M4-class compiles the NAX ops but executes them on the "
                       "SIMD-group units")}


def describe(report: dict) -> str:
    ml = report["metallib"]
    mods = report["modules"]
    lines = [(f"{report.get('file', 'metallib')}: MTLB v{ml['version']}, "
              f"{mods['wrapped_bitcode']} wrapped AIR modules, "
              f"targets {', '.join(report['air_targets']) or 'unknown'}")]
    lines.append(f"NAX: {mods['nax_ops_present']} modules carry NAX ops "
                 f"({mods['cooperative_execution']} cooperative-execution)")
    for op, n in sorted(report["nax_op_histogram"].items()):
        lines.append(f"  {op}: {n}")
    if report.get("fp8_fp8_modules"):
        lines.append(f"  modules with FP8 x FP8 matmul2d: {report['fp8_fp8_modules']} (static count)")
    if report.get("fp8_mixed_modules"):
        lines.append(f"  modules with one FP8 input matmul2d: {report['fp8_mixed_modules']} (static count)")
    for sig, row in report["matmul2d_runs"].items():
        lines.append(f"  matmul2d {sig}: {row['modules']} modules "
                     f"({row['cooperative']} cooperative, {row['direct']} direct)")
    for shape in report["matmul2d_shapes"]:
        lines.append(f"  matmul2d tile {shape['m']}x{shape['n']}, K={shape['k'] or 'dynamic'}: "
                     f"{shape['modules']} modules")
    for note in report["notes"]:
        lines.append(f"  note: {', '.join('x'.join(map(str, s)) for s in note['shapes'])} (MxNxK): {note['detail']}")
    for fam, n in sorted(report["kernel_family_mentions"].items()):
        lines.append(f"  kernel {fam}: {n} mentions")
    if not mods["nax_ops_present"]:
        lines.append("no NAX/matrix-unit ops found")
    nax_exec = report.get("nax_execution")
    if nax_exec:
        lines.append(f"  execution: {nax_exec['mode']} on {nax_exec['family']} — {nax_exec['reason']}")
    return "\n".join(lines)
