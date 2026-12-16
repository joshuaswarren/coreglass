// Hawkeye cell: multi-unit-coordination on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive: one accumulator chain — every FMA depends on the previous result,
// so the VALU pipe waits on its own latency each iteration.
__global__ void naive_kernel(const float* __restrict__ A,
                             const float* __restrict__ B, float* __restrict__ C,
                             int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc = fmaf(A[row * K + k], B[k * N + col], acc);
    if (row < M && col < N) C[row * N + col] = acc;
}
