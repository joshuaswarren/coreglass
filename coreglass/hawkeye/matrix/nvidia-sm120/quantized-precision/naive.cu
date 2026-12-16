// Hawkeye cell: quantized-precision on nvidia-sm120 (SM120 consumer Blackwell).
// Naive: fp32 dot over fp32 data — every element costs a full-precision FMA
// and a 4-byte load. The narrow-format path is never touched.
__global__ void naive_kernel(const float* __restrict__ x,
                             const float* __restrict__ w, float* __restrict__ out,
                             int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float acc = 0.f;
        for (int k = 0; k < 4; ++k) acc += x[i * 4 + k] * w[i * 4 + k];
        out[i] = acc;
    }
}
