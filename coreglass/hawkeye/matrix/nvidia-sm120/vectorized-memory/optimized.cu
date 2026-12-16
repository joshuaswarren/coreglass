// Hawkeye cell: vectorized-memory on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: float4 vector ops — 16 B per load/store, 4 elements per FMA.
// __ldg hints read-only x; y stays a normal streaming store.
__global__ void opt_kernel(float4* __restrict__ y4, const float4* __restrict__ x4,
                           float4 a4, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 x = __ldg(&x4[i]);
        float4 y = y4[i];
        y4[i] = make_float4(a4.x * x.x + y.x, a4.y * x.y + y.y,
                            a4.z * x.z + y.z, a4.w * x.w + y.w);
    }
}
