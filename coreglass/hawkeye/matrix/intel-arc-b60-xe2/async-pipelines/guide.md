# async-pipelines — intel-arc-b60-xe2

On Xe the async story is double-buffered local memory + `group_barrier`
ordering, or oneAPI prefetch intrinsics where the compiler exposes them.
The scoreboard does not give NVIDIA-style free async copies — you order
stages explicitly. Check engine activity and EU issue density.
