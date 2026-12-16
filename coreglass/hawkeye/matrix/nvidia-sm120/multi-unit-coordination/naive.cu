// Hawkeye cell: multi-unit-coordination on nvidia-sm120 (SM120 consumer Blackwell).
// Naive: a single accumulator chain — every FMA depends on the previous one,
// so the FMA pipe waits on its own latency every iteration.
__global__ void naive_kernel(const float* __restrict__ A,
                             const float* __restrict__ B, float* __restrict__ C,
                             int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (int k = 0; k < K; ++k)
        acc = fmaf(A[row * K + k], B[k * N + col], acc);   // serial dependency
    if (row < M && col < N) C[row * N + col] = acc;
}
