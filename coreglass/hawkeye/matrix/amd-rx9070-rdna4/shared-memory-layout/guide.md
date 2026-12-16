# shared-memory-layout — amd-rx9070-rdna4

RDNA LDS = 32 banks x 4 B. Column-strided reads in a wave collide when lanes
hit the same bank phase. Pad the leading dimension by an odd element count
(64+1 floats) or XOR-swizzle the index. `LDS_BANK_CONFLICT` in rocprof is the
proof; also watch `lds`/`smem` in RADV shaderstats for spill regressions.
