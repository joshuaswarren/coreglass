# vectorized-memory — intel-arc-b60-xe2

Use `float4`/`int4`/`double2` element types so each work-item moves 16+ B.
SYCL vector types lower to SIMD-width accesses; unaligned access silently
decomposes to scalar ops, so pin buffer alignment. Check bytes-moved and
EU issue density.
