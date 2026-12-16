// Hawkeye cell: multi-unit-coordination on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: 4 independent accumulators + unrolled k — four FMA chains in
// flight per thread, plus float4 loads to feed them. The FMA pipe stays
// issued; latency hides behind ILP.
__global__ void opt_kernel(const float4* __restrict__ A4,
                           const float4* __restrict__ B4,
                           float* __restrict__ C, int M, int N, int K4) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < K4; k += 4) {
        float4 a = __ldg(&A4[row * K4 + k]);
        float4 b0 = __ldg(&B4[(k + 0) * N4 + col]);
        float4 b1 = __ldg(&B4[(k + 1) * N4 + col]);
        float4 b2 = __ldg(&B4[(k + 2) * N4 + col]);
        float4 b3 = __ldg(&B4[(k + 3) * N4 + col]);
        acc.x = fmaf(a.x, b0.x, acc.x); acc.y = fmaf(a.y, b0.y, acc.y);
        acc.z = fmaf(a.z, b0.z, acc.z); acc.w = fmaf(a.w, b0.w, acc.w);
        acc.x = fmaf(a.x, b1.x, acc.x); acc.y = fmaf(a.y, b1.y, acc.y);
        acc.z = fmaf(a.z, b1.z, acc.z); acc.w = fmaf(a.w, b1.w, acc.w);
        acc.x = fmaf(a.x, b2.x, acc.x); acc.y = fmaf(a.y, b2.y, acc.y);
        acc.z = fmaf(a.z, b2.z, acc.z); acc.w = fmaf(a.w, b2.w, acc.w);
        acc.x = fmaf(a.x, b3.x, acc.x); acc.y = fmaf(a.y, b3.y, acc.y);
        acc.z = fmaf(a.z, b3.z, acc.z); acc.w = fmaf(a.w, b3.w, acc.w);
    }
    if (row < M && col < N) C[row * N + col] = acc.x + acc.y + acc.z + acc.w;
}
