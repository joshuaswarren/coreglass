# producer-consumer — amd-rx9070-rdna4

Dedicated producer waves stage tiles into a rotating LDS ring; consumer
waves compute. Synchronize per stage with LDS flag words + `s_waitcnt` for
the memory ordering — `__syncthreads` only when the whole block must agree.
Wave-level barriers (`s_barrier`, wave ops) are cheaper than block barriers
when producers and consumers live in different waves of the same block.
