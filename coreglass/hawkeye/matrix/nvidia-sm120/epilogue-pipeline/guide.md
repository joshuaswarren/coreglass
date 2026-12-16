# epilogue-pipeline — nvidia-sm120

Never write GEMM results to global and re-read them for bias/activation.
Fuse: accumulate in registers/shared, apply bias + activation + type convert
in the epilogue, store once — ideally as `float4`/`__nv_bfloat162` vectors.
For split-K or stream-K the epilogue also owns the cross-block reduce; keep
that reduction in shared/registers, not a second global pass.
