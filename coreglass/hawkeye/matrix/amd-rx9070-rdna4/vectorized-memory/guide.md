# vectorized-memory — amd-rx9070-rdna4

`float4`/`double4`/`uint4` accesses give 16-32 B per lane per transaction.
Pair with `__ldg` for read-only data. On RDNA the win shows in VMEM
instruction count and wavefront issue slots; a DRAM-saturated kernel gains
little — record honestly.
