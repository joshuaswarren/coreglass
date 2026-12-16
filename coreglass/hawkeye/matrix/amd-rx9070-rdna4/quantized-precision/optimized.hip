// Hawkeye cell: quantized-precision on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: int8 operands packed 4-per-word; __builtin_amdgcn_sdot4 or a
// manual byte unpack + integer MAC does the dot on the integer pipe. fp32
// accumulators keep the numerics honest.
__global__ void opt_kernel(const signed char* __restrict__ xq,
                           const signed char* __restrict__ wq,
                           const float* __restrict__ xs,
                           const float* __restrict__ ws,
                           float* __restrict__ out, int n) {
    int i = workitem_get_linear_id(0);
    if (i >= n) return;
    const signed char* x = xq + i * 4;
    const signed char* w = wq + i * 4;
    int acc = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        acc += (int)x[k] * (int)w[k];       // integer MAC; sdot4 where available
    out[i] = (float)acc * xs[i] * ws[i];
}
