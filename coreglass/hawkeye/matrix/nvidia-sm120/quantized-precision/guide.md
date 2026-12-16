# quantized-precision — nvidia-sm120

Two honest narrow paths on SM120: `__dp4a` for INT8 dot products (4 int8 per
instruction, per-byte products summed into i32) and the FP8 tensor formats
(e4m3/e5m2) via `cuda_fp8.h` + `mma.sync` f8 forms. Both widen to fp32 only in
the accumulator. Check `sm__inst_executed_pipe_fma` collapses and LSU load
sectors drop proportionally to the byte-width reduction.
