# async-pipelines — apple-borealis

No cp.async on AGX. The pipeline primitive is double-buffered threadgroup
memory + `barrier()` for visibility and `memoryBarrier()`/`controlBarrier()`
for ordering. Issue the next tile's loads before the current tile's compute
barrier; check ALU issue density and agx_stats GPU busy share.
