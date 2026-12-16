// Hawkeye cell: producer-consumer on nvidia-sm120 (SM120 consumer Blackwell).
// Naive: every warp both copies its tile slice and computes — producer and
// consumer phases serialize behind the same __syncthreads.
#include <cuda_bf16.h>
__global__ void naive_kernel(const __nv_bfloat16* __restrict__ A,
                             float* __restrict__ C) {
    __shared__ __nv_bfloat16 tile[64][64];
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty * 32 + tx; i < 64 * 64; i += 256) {
        int r = i / 64, c = i % 64;
        tile[r][c] = A[r * 64 + c];
    }
    __syncthreads();
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 64; ++k) acc += __bfloat162float(tile[ty][k]);
    if (tx < 64) C[ty * 64 + tx] = acc;
}
