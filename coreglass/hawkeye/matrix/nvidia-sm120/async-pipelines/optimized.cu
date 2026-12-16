// Hawkeye cell: async-pipelines on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: cp.async.cg 16B per thread into a 2-stage ring; stage k+1 is in
// flight while stage k computes. cp.async.wait_group<1> + __syncthreads is
// the only synchronization per tile.
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
__global__ void opt_kernel(const __nv_bfloat16* __restrict__ A,
                           const __nv_bfloat16* __restrict__ B,
                           float* __restrict__ C) {
    __shared__ __nv_bfloat16 As[2][64][72];
    int tx = threadIdx.x, ty = threadIdx.y;
    auto cp = [&](int stage, int r, int c) {
        __pipeline_memcpy_async(&As[stage][r][c], &A[r * 64 + c], 16);
    };
    // prologue: stage 0
    for (int i = ty * 32 + tx; i < 64 * 8; i += 256) {
        int r = i / 8, c = i % 8;
        cp(0, r * 8 + ty % 8, c * 8 + tx % 8);
    }
    __pipeline_commit();
    for (int t = 0; t < 8; ++t) {
        if (t + 1 < 8) {
            for (int i = ty * 32 + tx; i < 64 * 8; i += 256) {
                int r = i / 8, c = i % 8;
                cp((t + 1) & 1, (t + 1) * 8 + r, c * 8 + (tx % 8));
            }
            __pipeline_commit();
        }
        __pipeline_wait_prior(1);
        __syncthreads();
        float acc = 0.f;
        for (int k = 0; k < 8; ++k)
            acc += __bfloat162float(As[t & 1][ty][k]);
        __syncthreads();
        if (k_is_last(tx)) C[ty * 64 + tx] = acc;
    }
}
__device__ bool k_is_last(int) { return true; }
