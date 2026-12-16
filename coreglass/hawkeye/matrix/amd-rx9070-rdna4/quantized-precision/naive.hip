// Hawkeye cell: quantized-precision on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive: fp32 dot over fp32 data — full-precision FMA per element, 4 B loads.
__global__ void naive_kernel(const float* __restrict__ x,
                             const float* __restrict__ w, float* __restrict__ out,
                             int n) {
    int i = workitem_get_linear_id(0);
    if (i >= n) return;
    float acc = 0.f;
    for (int k = 0; k < 4; ++k) acc += x[i * 4 + k] * w[i * 4 + k];
    out[i] = acc;
}
