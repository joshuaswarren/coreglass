// Hawkeye cell: multi-unit-coordination on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: 4 independent accumulators + unrolled k + float4 loads — four
// FMA chains in flight per thread; VALU stays issued.
__global__ void opt_kernel(const float4* __restrict__ A4,
                           const float4* __restrict__ B4,
                           float* __restrict__ C, int M, int N, int K4) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < K4; k += 4) {
        float4 a = __ldg(&A4[row * K4 + k]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 b = __ldg(&B4[(k + j) * N4 + col]);
            acc.x = fmaf(a.x, b.x, acc.x); acc.y = fmaf(a.y, b.y, acc.y);
            acc.z = fmaf(a.z, b.z, acc.z); acc.w = fmaf(a.w, b.w, acc.w);
        }
    }
    if (row < M && col < N) C[row * N + col] = acc.x + acc.y + acc.z + acc.w;
}
