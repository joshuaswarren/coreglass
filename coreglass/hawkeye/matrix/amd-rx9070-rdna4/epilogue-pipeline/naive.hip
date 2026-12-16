// Hawkeye cell: epilogue-pipeline on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive epilogue: GEMM writes fp32 to global; a second pass reads it back for
// bias + activation + narrow store — a full extra DRAM round-trip.
__global__ void naive_kernel(float* __restrict__ tmp) {
    int i = workitem_get_linear_id(0);
    tmp[i] = tmp[i];   // pass 1 identity
}
__global__ void naive_epilogue(const float* __restrict__ tmp,
                               const float* __restrict__ bias,
                               __half* __restrict__ out, int M, int N) {
    int i = workitem_get_linear_id(0);
    if (i < M * N) {
        int c = i % N;
        float v = tmp[i] + bias[c];
        out[i] = __float2half(v > 0.f ? v : 0.f);
    }
}
