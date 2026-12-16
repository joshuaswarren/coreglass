// Hawkeye cell: mma-unit on nvidia-sm120 (SM120 consumer Blackwell).
// Naive GEMM: one scalar FMA chain per output, bf16 loads widened per use.
// No tensor-core path; the FMA pipe is the only math on the chip engaged.
#include <cuda_bf16.h>
__global__ void naive_kernel(const __nv_bfloat16* __restrict__ A,
                             const __nv_bfloat16* __restrict__ B,
                             float* __restrict__ C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k)
        acc = fmaf(__bfloat162float(A[row * K + k]), __bfloat162float(B[k * N + col]), acc);
    C[row * N + col] = acc;
}
