# shared-memory-layout — nvidia-sm120

Shared-memory bank conflicts show up as `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_*`.
Two cures: pad the leading dimension (8 bf16 = 16 B rotates bank phase per
row) or swizzle the index (`x ^ (y & 7)`). ldmatrix wants 16 B-aligned rows —
pad to a multiple of 8 elements. The check is a conflict *rate*, not a speed:
verify `dram__throughput` and warps_active did not regress.
