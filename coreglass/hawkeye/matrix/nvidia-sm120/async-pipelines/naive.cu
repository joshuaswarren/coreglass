// Hawkeye cell: async-pipelines on nvidia-sm120 (SM120 consumer Blackwell).
// Naive tile pipeline: cp.async issued then immediately waited — every stage
// pays the full global->shared latency before math starts.
#include <cuda_bf16.h>
__global__ void naive_kernel(const __nv_bfloat16* __restrict__ A,
                             const __nv_bfloat16* __restrict__ B,
                             float* __restrict__ C) {
    __shared__ __nv_bfloat16 As[64][72];
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty * 32 + tx; i < 64 * 64; i += 256) {
        int r = i / 64, c = i % 64;
        As[r][c] = A[r * 64 + c];          // synchronous shared write path
    }
    __syncthreads();
    float acc = 0.f;
    for (int k = 0; k < 64; ++k) acc += __bfloat162float(As[ty][k]);
    if (tx < 64) C[ty * 64 + tx] = acc;
}
