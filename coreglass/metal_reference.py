"""M5/M6 NAX reference Metal kernel profiles (Workbook #271/#274 transfer).

Three declared reference kernels — a 4-row grouped-tile SLC swizzle, an
IEEE-754 uint NaN-payload-preserving amax reduction, and a single-dispatch
threadgroup-halo SnakeBeta — give metal-xray dispatch-profile receipts a
fixed shape to gate against, the way the CUDA side gates against cuBLASLt.
The facts here are the reference declarations (modeled, from the workbook
write-ups), not measurements; the committed fixtures in
``tests/fixtures/xray/metal-nax-*.json`` are the matching receipts. Report
side: ``coreglass/metal-xray-reference/v1``.
"""

from __future__ import annotations

REFERENCE_SCHEMA = "coreglass/metal-xray-reference/v1"

REFERENCE_KERNELS: dict[str, dict] = {
    "nax_grouped_tile_slc_swizzle": {
        "symbol": "nax::grouped_tile_slc_swizzle<4>",
        "chip": "m5",
        "rows_per_group": 4,
        "swizzle": "slc",
        "dispatches": 24,
        "static_tg_bytes": 16384,
        "max_threads_per_tg": 256,
        "simd_width": 32,
    },
    "nax_nan_preserving_amax": {
        "symbol": "nax::amax_nan_preserve<uint>",
        "chip": "m5",
        "dispatches": 1,
        "nan_payload_preserving": True,
        "compare_width": "uint",
        "static_tg_bytes": 8192,
        "max_threads_per_tg": 1024,
        "simd_width": 32,
    },
    "nax_halo_snakebeta": {
        "symbol": "nax::snake_beta_halo<f32>",
        "chip": "m6",
        "dispatches": 1,
        "threadgroup_halo": True,
        "boundary_dispatches": False,
        "static_tg_bytes": 12288,
        "max_threads_per_tg": 512,
        "simd_width": 32,
    },
}


def metal_reference_gate(kernel: dict) -> list[str]:
    """One measured dispatch-profile kernel row vs its declared reference.

    Rows name their reference in ``kernel["reference"]``; rows without one are
    not reference-gated (the way non-cuBLASLt kernels skip the parity gate).
    Unknown reference names flag — a typo must not silently skip the gate."""
    name = str(kernel.get("reference") or "")
    if not name:
        return []
    ref = REFERENCE_KERNELS.get(name)
    if ref is None:
        return [(f"{kernel.get('name') or '?'}: reference {name!r} is not a declared "
                 f"NAX reference kernel")]
    flags = []
    calls = kernel.get("calls")
    if isinstance(calls, (int, float)) and not isinstance(calls, bool) and calls != ref["dispatches"]:
        flags.append(f"{kernel.get('name')}: {calls} dispatches vs reference "
                     f"{ref['dispatches']} ({name})")
    tg = kernel.get("static_tg_bytes")
    if isinstance(tg, (int, float)) and not isinstance(tg, bool) and tg != ref["static_tg_bytes"]:
        flags.append(f"{kernel.get('name')}: static_tg_bytes={tg} vs reference "
                     f"{ref['static_tg_bytes']} — threadgroup footprint drift ({name})")
    threads = kernel.get("max_threads_per_tg")
    if isinstance(threads, (int, float)) and not isinstance(threads, bool) \
            and threads != ref["max_threads_per_tg"]:
        flags.append(f"{kernel.get('name')}: max_threads_per_tg={threads} vs reference "
                     f"{ref['max_threads_per_tg']} ({name})")
    simd = kernel.get("simd_width")
    if isinstance(simd, (int, float)) and not isinstance(simd, bool) and simd != ref["simd_width"]:
        flags.append(f"{kernel.get('name')}: simd_width={simd} vs reference "
                     f"{ref['simd_width']} ({name})")
    if name == "nax_nan_preserving_amax" and kernel.get("nan_payload_preserving") is False:
        flags.append(f"{kernel.get('name')}: NaN payload preservation lost — the reference "
                     f"amax keeps payloads via the uint compare ({name})")
    if name == "nax_halo_snakebeta" and kernel.get("boundary_dispatches") is True:
        flags.append(f"{kernel.get('name')}: boundary dispatches appeared — the reference "
                     f"SnakeBeta folds the halo into the single dispatch ({name})")
    return flags
