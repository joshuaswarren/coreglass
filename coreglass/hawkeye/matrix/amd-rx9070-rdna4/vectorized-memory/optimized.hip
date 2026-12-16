// Hawkeye cell: vectorized-memory on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: float4 — 16 B per transaction, four elements per instruction.
// __ldg keeps x in the read-only path; y streams normally.
__global__ void opt_kernel(float4* __restrict__ y4, const float4* __restrict__ x4,
                           float4 a4, int n4) {
    int i = workitem_get_linear_id(0);
    if (i < n4) {
        float4 x = __ldg(&x4[i]);
        float4 y = y4[i];
        y4[i] = make_float4(a4.x * x.x + y.x, a4.y * x.y + y.y,
                            a4.z * x.z + y.z, a4.w * x.w + y.w);
    }
}
