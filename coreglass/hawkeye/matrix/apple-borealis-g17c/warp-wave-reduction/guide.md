# warp-wave-reduction — apple-borealis

AGX reductions belong in `subgroupAdd`/`subgroupBroadcast`/shuffle ops, not
threadgroup memory + `barrier()`. Cross the simdgroup boundary only when the
work-group result is needed. One atomic per simdgroup, not per invocation.
