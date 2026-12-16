// Hawkeye cell: warp-wave-reduction on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: the whole reduction stays inside the warp — butterfly shuffles
// to a single lane, one atomicAdd per warp. No shared memory, no block
// barrier anywhere in the reduction.
__global__ void opt_kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    int lane = threadIdx.x & 31;
    float acc = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        acc += x[i];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) atomicAdd(out, acc);
}
