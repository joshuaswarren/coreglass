// Hawkeye cell: warp-wave-reduction on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive block reduce: warp sums go through LDS + __syncthreads tree — every
// level pays a barrier and an LDS round trip.
__global__ void naive_kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    __shared__ float warp_sums[8];
    int tid = threadIdx.x, lane = tid & 63, wid = tid >> 6;   // wave64
    float acc = 0.f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x)
        acc += x[i];
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) acc += __shfl_down(acc, o);
    if (lane == 0) warp_sums[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = lane < 8 ? warp_sums[lane] : 0.f;
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) v += __shfl_down(v, o);
        if (lane == 0) atomicAdd(out, v);
    }
}
