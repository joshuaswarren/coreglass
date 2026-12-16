// Hawkeye cell: mma-unit on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive GEMM: scalar FMA chain per output on fp32 data. The matrix units
// (WMMA) are never touched; VALU/FMA pipes do all the math.
__global__ void naive_kernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc = fmaf(A[row * K + k], B[k * N + col], acc);
    C[row * N + col] = acc;
}
