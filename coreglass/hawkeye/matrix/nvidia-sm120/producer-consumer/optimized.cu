// Hawkeye cell: producer-consumer on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: warp 0 produces (cp.async into shared), warps 1-3 consume.
// A named barrier per stage replaces the global __syncthreads so producers
// never wait on consumers and vice versa.
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
__global__ void opt_kernel(const __nv_bfloat16* __restrict__ A,
                           float* __restrict__ C) {
    __shared__ __nv_bfloat16 tile[2][64][72];
    int tx = threadIdx.x, ty = threadIdx.y;
    int warp = ty / 8, lane = tx;
    bool producer = (warp == 0);
    for (int t = 0; t < 8; ++t) {
        int stage = t & 1;
        if (producer) {
            for (int i = lane; i < 64 * 8; i += 32) {
                int r = i / 8, c = i % 8;
                __pipeline_memcpy_async(&tile[stage][(t * 8 + r) % 64][c * 8],
                                        &A[((t * 8 + r) % 64) * 64 + c * 8], 16);
            }
            __pipeline_commit();
        }
        // consumers wait only for THIS stage, producers only for slot reuse
        asm volatile("bar.sync %0, %1;" :: "r"(1 + stage * 128 + warp * 32), "r"(128));
        __pipeline_wait_prior(producer ? 1 : 0);
        if (!producer) {
            float acc = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                acc += __bfloat162float(tile[stage][ty][k]);
            if (t == 7 && tx < 64) C[ty * 64 + tx] = acc;
        }
        asm volatile("bar.arrive %0, %1;" :: "r"(1 + stage * 128 + warp * 32), "r"(128));
    }
}
