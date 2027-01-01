"""Metal 4 AIR analyzer for `coreglass xray`: the static instruction mix per kernel of textual AIR, the NAX module
census of a metallib, and the matrix, barrier and loop metrics of a metal-xray AIR profile.

``coreglass.metal_air_cert`` reads the AIR text; this module makes the report rows. ``coreglass.xray`` re-exports
the entry points."""

from coreglass import kernel_counters, metal_air_cert, metal_nax
from coreglass.kernel_counters import unsigned_count as _metal_byte_count
from coreglass.xray_common import _comp, _src


def _air_mix(functions, entry):
    counts = {"air_simd_mma": 0, "air_matmul2d": 0, "air_multiply_adds": 0,
              "air_fp_ops": 0, "air_loads": 0, "air_stores": 0}
    for ins in metal_air_cert.reachable_instructions(functions, entry):
        op, callee = ins["opcode"], ins["callee"]
        if op == "load":
            counts["air_loads"] += 1
        elif op == "store":
            counts["air_stores"] += 1
        elif op in ("fneg", "fadd", "fsub", "fmul", "fdiv", "frem"):
            counts["air_fp_ops"] += 1
        elif callee:
            if callee.startswith(("llvm.fma.", "llvm.fmuladd.", "air.fma.", "air.fast_fma.")):
                counts["air_multiply_adds"] += 1
            elif callee.startswith("air.simdgroup_matrix_8x8_multiply_accumulate."):
                counts["air_simd_mma"] += 1
            elif metal_nax.MATMUL2D_RUN.fullmatch(callee):
                counts["air_matmul2d"] += 1
    return counts


def _metal_air_mix(text, path):
    mod = metal_air_cert.parse_air(text)
    if not mod["complete"] or not mod["kernel_list_complete"] or not set(mod["kernels"]) <= mod["functions"].keys():
        return None
    src = _src(path)
    kernels, rows = [], []
    for name in mod["kernels"]:
        counts = _air_mix(mod["functions"], name)
        kernels.extend(kernel_counters.kernel(name, src, **counts))
        for key, value in counts.items():
            label = kernel_counters.COUNTERS[key][0]
            rows.append(_comp("shader", f"{name}: {label}", value, "site" if value == 1 else "sites", src, prov="modeled"))
    return {"tool": "metal", "kind": "air-mix", "compile": rows, "kernels": kernels,
            "attribution": [], "headroom": [],
            "flags": [("Static AIR sites, not GPU executions. Follow direct calls within the module; "
                       "count each function once per kernel.")]}


def _metal_nax(d, path):
    """Counts overlap across signatures. Read the scanner's module totals, never sum runs."""
    modules = d.get("modules")
    total = modules.get("wrapped_bitcode") if isinstance(modules, dict) else None
    if d.get("ok") is not True or type(total) is not int or not 0 <= total < 2**64:
        return None
    src = _src(path)
    rows = [_comp("gpu", "Metal AIR", total, "modules", src)]
    for data, key, label in (
        (modules, "nax_ops_present", "NAX ops present"),
        (d, "int8_int32_modules", "matmul2d INT8 x INT8 to INT32"),
        (d, "fp8_fp8_modules", "matmul2d two FP8 inputs"),
        (d, "fp8_mixed_modules", "matmul2d one FP8 input"),
    ):
        if key in data:
            count = data[key]
            if type(count) is not int or not 0 <= count <= total:
                count = None  # parse() reports invalid observations under unknowns
            rows.append(_comp("gpu", label, count, "modules", src))
    return {"tool": "metal-nax", "kind": "air-census", "compile": rows, "meta": {},
            "attribution": [], "headroom": [],
            "flags": ["Static AIR module counts can overlap; they do not measure GPU execution."]}


def _matrix_densities(blocks, mma, tensor):
    # metal-xray folds helper hits into the entry, and includes Metal 4 hits in mma_ops.
    if not blocks or tensor is None:
        return
    basis = f"/ {blocks} entry-function blocks; includes staging and helpers folded per call"
    if mma is not None and tensor <= mma:
        yield ("simdgroup_matrix density", (mma - tensor) / blocks, "ops/block",
               f"({mma} MMA - {tensor} tensor hits) {basis}")
    yield "Metal 4 tensor-op density", tensor / blocks, "ops/block", f"{tensor} tensor hits {basis}"


def _air_profile_metrics(air, unknown_fields, loop_mix, access):
    """Keep whole-kernel intrinsics separate from the producer's weighted loop counts."""
    def count(key):
        return None if key in unknown_fields else _metal_byte_count(air.get(key))

    def loop_total(fields):
        values = [count(key) for key, _ in fields if key.startswith("loop_")]
        return sum(values) if None not in values else None

    yield from _matrix_densities(count("num_basic_blocks"), count("mma_ops"), count("metal4_tensor_ops"))

    barriers, inner = count("barriers_total"), count("barriers_in_loop")
    if barriers is not None:
        loops = f"; {inner} in loops" if inner is not None and inner <= barriers else ""
        yield ("potential threadgroup barrier stalls", barriers, "sites",
               f"static workgroup barriers{loops}; not measured wait time")

    alu, memory = loop_total(loop_mix), loop_total(access)
    if alu is not None and memory:
        yield ("loop ALU-to-memory ratio", alu / memory, "ops/access",
               f"{alu} weighted loop ops including conversions / {memory} global + threadgroup loop loads and stores")
