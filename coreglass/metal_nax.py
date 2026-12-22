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
MPP_EXECUTION_MARKER = b"metal20execution_simdgroup"
NAX_EXECUTION_MARKER = b"metal20execution_simdgroups"

# kernel families that name the NAX path in their mangled symbol
KERNEL_FAMILIES = [
    ("cholesky_update_mpp", rb"cholesky_update_mpp"),
    ("qr_mpp", rb"qr_[A-Za-z0-9_]*"),
    ("qr_nax", rb"qr_[A-Za-z0-9_]*_nax"),
    ("svd_mpp", rb"svd_[A-Za-z0-9_]*"),
    ("svd_nax", rb"svd_[A-Za-z0-9_]*_nax"),
    ("gemm_splitk_nax", rb"gemm_splitk_nax"),
    ("segmented_mm_nax", rb"segmented_mm_nax"),
    ("qmm_t_nax_tgp", rb"qmm_t_nax_tgp_impl"),
    ("steel_NAXTile", rb"NAXTile"),
    ("steel_BaseNAXFrag", rb"BaseNAXFrag"),
    ("generic_nax_suffix", rb"_nax"),
]

_HEADER_MIN = 0x60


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


def scan(path) -> dict:
    data = Path(path).read_bytes()
    if len(data) < _HEADER_MIN or data[:4] != MAGIC:
        raise ScanError(f"{path}: not a MTLB metallib container")
    major, minor = struct.unpack_from("<HH", data, 4)
    registry_id, file_size, tag_off = struct.unpack_from("<QQQ", data, 0x08)

    offs = _module_offsets(data)
    bounds = offs + [len(data)]

    op_hist = {}
    families = {}
    matrix_sig = {}
    nax_mods = 0
    mpp_mods = 0
    nax_execution_mods = 0
    for i, o in enumerate(offs):
        seg = data[o:bounds[i + 1]]
        hit = False
        for needle, op_class, _unit, _note in NAX_OPS:
            n = seg.count(needle)
            if n:
                op_hist[op_class] = op_hist.get(op_class, 0) + 1
                hit = True
        nax_execution_mods += seg.count(NAX_EXECUTION_MARKER) > 0
        mpp_mods += (seg.count(MPP_EXECUTION_MARKER) > 0
                     and seg.count(NAX_EXECUTION_MARKER) == 0)
        if hit:
            nax_mods += 1
        for fam, pat in KERNEL_FAMILIES:
            n = len(re.findall(pat, seg))
            if n:
                families[fam] = families.get(fam, 0) + n
        for m in re.finditer(rb"air\.simdgroup_matrix_8x8_[a-z_]+\.(v\d+[a-z0-9]+\.?)+", seg):
            sig = m.group(0).decode("latin1")
            matrix_sig[sig] = matrix_sig.get(sig, 0) + 1

    air_targets = sorted({m.group(0).decode() for m in
                          re.finditer(rb"air64_v\d+-apple-macosx\d+\.\d+\.\d+", data)})

    return {
        "schema": SCHEMA,
        "metallib": {"version": f"{major & 0x7fff}.{minor}",
                     "registry_id": hex(registry_id),
                     "file_size_bytes": file_size,
                     "tag_list_offset": tag_off},
        "air_targets": air_targets,
        "modules": {"wrapped_bitcode": len(offs),
                    "nax_ops_present": nax_mods,
                    "mpp_execution_simdgroup": mpp_mods,
                    "nax_execution_simdgroups": nax_execution_mods},
        "nax_op_histogram": op_hist,
        "kernel_family_mentions": families,
        "simdgroup_matrix_signatures": matrix_sig,
        "prov": {"counts": "measured",
                 "op_class_map": "modeled",
                 "note": "shipping metallibs carry AIR bitcode, not compiled "
                         "G17G machine code; opcode class is the AIR-level "
                         "NAX op that lowers onto the matrix unit"},
        "ok": True,
    }


def inspect(path) -> dict:
    report = scan(path)
    report["file"] = str(path)
    return report


def describe(report: dict) -> str:
    ml = report["metallib"]
    mods = report["modules"]
    lines = [(f"{report.get('file', 'metallib')}: MTLB v{ml['version']}, "
              f"{mods['wrapped_bitcode']} wrapped AIR modules, "
              f"targets {', '.join(report['air_targets']) or 'unknown'}")]
    lines.append(f"NAX: {mods['nax_ops_present']} modules carry NAX ops "
                 f"({mods['mpp_execution_simdgroup']} Apple7+ MPP, "
                 f"{mods['nax_execution_simdgroups']} M5 NAX execution-simdgroups)")
    for op, n in sorted(report["nax_op_histogram"].items()):
        lines.append(f"  {op}: {n}")
    for fam, n in sorted(report["kernel_family_mentions"].items()):
        lines.append(f"  kernel {fam}: {n} mentions")
    if not mods["nax_ops_present"]:
        lines.append("no NAX/matrix-unit ops found")
    return "\n".join(lines)
