# producer-consumer — intel-arc-b60-xe2

Split a work-group's sub-groups into producers (stage tiles into a rotating
local ring) and consumers (compute). Synchronize with local flag words +
group_barrier for visibility. Xe offers no hardware async-copy primitive —
the pipeline is ordering, not DMA.
