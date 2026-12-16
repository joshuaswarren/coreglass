// Hawkeye cell: warp-wave-reduction on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: the reduction never leaves the wave — butterfly shuffles to a
// single lane, one atomicAdd per wave. No LDS, no block barrier.
__global__ void opt_kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    int lane = threadIdx.x & 63;
    float acc = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        acc += x[i];
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) atomicAdd(out, acc);
}
