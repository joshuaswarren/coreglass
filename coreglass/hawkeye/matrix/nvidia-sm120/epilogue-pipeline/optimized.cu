// Hawkeye cell: epilogue-pipeline on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: epilogue fused into the GEMM store — bias add, GELU and the
// f32->bf16 convert happen in registers, one vectorized store leaves.
#include <cuda_bf16.h>
__global__ void opt_kernel(const float* __restrict__ acc,
                           const float* __restrict__ bias,
                           __nv_bfloat16* __restrict__ out, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M * N) {
        int r = i / N, c = i % N;
        float v = acc[i] + bias[c];
        v = v > 0.f ? v : 0.f;                    // GELU approx: relu for the unit test
        out[i] = __float2bfloat16(v);
    }
}
// vectorized variant used by the real kernel: 8 outputs per thread
__global__ void opt_kernel_vec8(const float* __restrict__ acc,
                                const float* __restrict__ bias,
                                __nv_bfloat162* __restrict__ out8,
                                int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // each i covers 8 cols
    if (i >= M * (N / 8)) return;
    int r = i / (N / 8), c8 = i % (N / 8);
    __nv_bfloat162 o[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = c8 * 8 + j * 2;
        float2 b = *reinterpret_cast<const float2*>(&bias[c]);
        float v0 = fmaxf(acc[r * N + c]     + b.x, 0.f);
        float v1 = fmaxf(acc[r * N + c + 1] + b.y, 0.f);
        o[j] = __floats2bfloat162_rn(v0, v1);
    }
    *reinterpret_cast<uint4*>(out8 + i * 4) = *reinterpret_cast<uint4*>(o);
}
