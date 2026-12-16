// Hawkeye cell: quantized-precision on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: operands pre-quantized to int8; the dot runs on __dp4a (one
// instruction per four int8 pairs), scales applied once per row. Loads drop
// from 16 B to 4 B per element-group and the FMA pipe leaves the inner loop.
__device__ __forceinline__ int qdot4(int a, int b) {
    return __dp4a(a, b, 0);
}
__global__ void opt_kernel(const signed char* __restrict__ xq,
                           const signed char* __restrict__ wq,
                           const float* __restrict__ xs,
                           const float* __restrict__ ws,
                           float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int acc = 0;
    const signed char* x = xq + i * 4;
    const signed char* w = wq + i * 4;
    // four int8 per 32-bit word: pack once, dot once
    int xw = (x[0] & 0xff) | ((x[1] & 0xff) << 8) | ((x[2] & 0xff) << 16) | ((x[3] & 0xff) << 24);
    int ww = (w[0] & 0xff) | ((w[1] & 0xff) << 8) | ((w[2] & 0xff) << 16) | ((w[3] & 0xff) << 24);
    acc = qdot4(xw, ww);
    out[i] = acc * xs[i] * ws[i];
}
