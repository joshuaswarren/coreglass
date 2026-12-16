# multi-unit-coordination — nvidia-sm120

SM120 issues multiple warps per scheduler; within a warp, independent
accumulator chains are the only way to keep the FMA/ALU pipes issued back to
back. Unroll k by 4, use 4 accumulators, feed them with float4 loads. Do not
confuse this with tensor-core 'multi-unit' (QGMMA/TMA partitions) — that is
the mma-unit cell's job.
