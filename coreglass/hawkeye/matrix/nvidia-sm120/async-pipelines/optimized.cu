// Hawkeye cell: async-pipelines on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: cp.async.cg 16B per thread into a 2-stage ring; tile t+1 is in
// flight while tile t computes. __pipeline_wait_prior + __syncthreads is the
// only synchronization per tile.
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
__global__ void opt_kernel(const __nv_bfloat16* __restrict__ A,
                           const __nv_bfloat16* __restrict__ B,
                           float* __restrict__ C) {
    (void)B;
    alignas(16) __shared__ __nv_bfloat16 As[2][64][16];
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;
    int stride = blockDim.x * blockDim.y;
    auto cp_tile = [&](int stage, int tile) {
        // Each 64x8 bf16 tile is 64 rows of 16 bytes (8 bf16 elements).
        for (int r = tid; r < 64; r += stride) {
            __pipeline_memcpy_async(&As[stage][r][0], &A[r * 64 + tile * 8], 16);
        }
        __pipeline_commit();
    };
    // prologue: issue tile 0 into stage 0
    cp_tile(0, 0);
    float acc = 0.f;
    for (int t = 0; t < 8; ++t) {
        if (t + 1 < 8) {
            cp_tile((t + 1) & 1, t + 1);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        for (int k = 0; k < 8; ++k) {
            acc += __bfloat162float(As[t & 1][ty][k]);
        }
        __syncthreads();
    }
    if (ty < 64 && tx < 64) C[ty * 64 + tx] = acc;
}
