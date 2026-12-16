# warp-wave-reduction — nvidia-sm120

Warp reductions belong in `__shfl_*_sync`, not shared memory: butterfly
(`xor`) gives every lane the result; down-shift gives lane 0. Only cross the
warp boundary (shared + `__syncthreads`) when the block result is actually
needed. Check shared-load/store instruction counts and barrier stalls.
