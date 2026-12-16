// Hawkeye cell: epilogue-pipeline on nvidia-sm120 (SM120 consumer Blackwell).
// Naive epilogue: GEMM writes raw f32 to global, a second kernel pass reads
// it back to apply bias+GELU and store bf16 — two full DRAM round-trips.
__global__ void naive_kernel(float* __restrict__ tmp, const float* __restrict__ bias,
                             int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M * N) tmp[i] = tmp[i];   // pass 1: identity store
}
__global__ void naive_epilogue(const float* __restrict__ tmp,
                               const float* __restrict__ bias,
                               __nv_bfloat16* __restrict__ out, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M * N) {
        int r = i / N, c = i % N;
        float v = tmp[i] + bias[c];
        out[i] = __float2bfloat16(v > 0.f ? v : 0.f);
    }
}
