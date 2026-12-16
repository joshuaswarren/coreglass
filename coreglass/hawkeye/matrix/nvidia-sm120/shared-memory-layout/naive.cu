// Hawkeye cell: shared-memory-layout on nvidia-sm120 (SM120 consumer Blackwell).
// Naive tile staging: [BK][BN] bf16 in shared with no padding. Threads in a
// warp read consecutive k for fixed n -> 2-byte accesses hit the same banks.
#include <cuda_bf16.h>
__global__ void naive_kernel(const __nv_bfloat16* __restrict__ A,
                             const __nv_bfloat16* __restrict__ B,
                             float* __restrict__ C) {
    __shared__ __nv_bfloat16 tile[64][64];
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty * 32 + tx; i < 64 * 64; i += 256) {
        int r = i / 64, c = i % 64;
        tile[r][c] = A[r * 64 + c];
    }
    __syncthreads();
    // conflict-prone read: warp lanes stride by 1 element = same 4-byte bank
    float acc = 0.f;
    for (int k = 0; k < 64; ++k)
        acc += __bfloat162float(tile[ty][k]) * __bfloat162float(tile[k][tx]);
    if (tx < 64 && ty < 64) C[ty * 64 + tx] = acc;
}
