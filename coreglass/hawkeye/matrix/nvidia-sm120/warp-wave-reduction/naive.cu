// Hawkeye cell: warp-wave-reduction on nvidia-sm120 (SM120 consumer Blackwell).
// Naive block reduce: warp results go through shared memory with a tree of
// __syncthreads — every reduction level pays a barrier and a shared round
// trip.
__global__ void naive_kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    __shared__ float warp_sums[32];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float acc = 0.f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x)
        acc += x[i];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) warp_sums[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 32 / (blockDim.x / 32)) ? warp_sums[lane] : 0.f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (lane == 0) atomicAdd(out, v);
    }
}
