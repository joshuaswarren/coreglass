# producer-consumer — apple-borealis

Split a work-group's simdgroups into producers (stage tiles into a rotating
threadgroup ring) and consumers (compute). Synchronize with threadgroup
flag words + `barrier()` for visibility. AGX offers no hardware async-copy —
the pipeline is ordering, not DMA.
