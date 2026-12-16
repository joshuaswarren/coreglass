# quantized-precision — amd-rx9070-rdna4

Narrow paths on RDNA4: INT8 packed dot via integer ALU (`v_dot`-class where
the LLVM builtin is exposed, else unpack+MAC), FP16 storage with fp32
accumulate via `__half`/`__half2`, and WMMA fp16 tiles for the matmul case.
Loads shrink proportionally to the byte width — check VMEM instruction count
and VALU share, not just wall time.
