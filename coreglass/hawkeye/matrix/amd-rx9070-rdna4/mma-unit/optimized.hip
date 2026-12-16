// Hawkeye cell: mma-unit on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: WMMA tile on __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 —
// the RDNA matrix path. Operands are fp16 in LDS; accumulators stay f32.
#include <hip/hip_fp16.h>
__global__ void opt_kernel(const __half* __restrict__ A,
                           const __half* __restrict__ B,
                           float* __restrict__ C, int M, int N, int K) {
    __shared__ __half As[16][16 + 8];
    __shared__ __half Bs[16][16 + 8];
    int tx = threadIdx.x, ty = threadIdx.y;   // 64 threads = 2 waves
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
    int warp = (ty * 32 + tx) / 64;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = ty * 32 + tx; i < 16 * 16; i += 64) {
            int r = i / 16, c = i % 16;
            As[r][c] = A[(blockIdx.y * 16 + r) * K + k0 + c];
            Bs[r][c] = B[(k0 + c) * N + blockIdx.x * 16 + r];
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(af, &As[0][0], 16 + 8);
        wmma::load_matrix_sync(bf, &Bs[0][0], 16 + 8);
        wmma::mma_sync(acc, af, bf, acc);
        __syncthreads();
    }
    wmma::store_matrix_sync(&C[(blockIdx.y * 16) * N + blockIdx.x * 16],
                            acc, N, wmma::mem_row_major);
}
