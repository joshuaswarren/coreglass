# warp-wave-reduction — amd-rx9070-rdna4

Wave reductions belong in `__shfl_*` (butterfly `xor` for all-lanes result,
`down` for lane 0), not LDS + `__syncthreads`. Cross the wave boundary only
when the block result is needed. RDNA wave size is 32 or 64 — check the
launch config before fixing shuffle offsets.
