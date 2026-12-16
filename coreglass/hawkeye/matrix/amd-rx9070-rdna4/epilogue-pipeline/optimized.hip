// Hawkeye cell: epilogue-pipeline on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: bias + activation + fp16 convert fused into the store; one
// vectorized writeback, no second global pass.
#include <hip/hip_fp16.h>
__global__ void opt_kernel(const float* __restrict__ acc,
                           const float* __restrict__ bias,
                           __half* __restrict__ out, int M, int N) {
    int i = workitem_get_linear_id(0);
    if (i >= M * N) return;
    int c = i % N;
    float v = fmaxf(acc[i] + bias[c], 0.f);
    out[i] = __float2half(v);
}
// 2-wide variant: __half2 stores, 4 B per thread
__global__ void opt_kernel_h2(const float* __restrict__ acc,
                              const float* __restrict__ bias,
                              __half2* __restrict__ out2, int M, int N2) {
    int i = workitem_get_linear_id(0);
    if (i >= M * N2) return;
    int c = i % N2;
    __half2 b = *reinterpret_cast<const __half2*>(&bias[c * 2]);
    float v0 = fmaxf(acc[i * 2]     + __half2float(b.x), 0.f);
    float v1 = fmaxf(acc[i * 2 + 1] + __half2float(b.y), 0.f);
    out2[i] = __halves2half2(__float2half(v0), __float2half(v1));
}
