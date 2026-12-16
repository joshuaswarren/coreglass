# vectorized-memory — nvidia-sm120

SM120 global loads are 32 B sectors; a warp of float4 loads moves 512 B per
instruction vs 128 B for float. Pair `float4`/`int4` access with `__ldg` for
read-only data and align allocations to 16 B. Verification: LSU wavefronts and
sectors per byte fall; if the kernel was already DRAM-saturated the wall-clock
gain will be small — that is honest, record it.
