// Hawkeye cell: mma-unit on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: warp-tile GEMM on mma.sync.aligned.m16n8k16.f32.bf16.
// A/B fragments arrive via ldmatrix.x4; C accumulates in f32 fragments and
// is stored once per warp tile. Tensor pipe does the multiply; FMA pipe idles.
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;

__device__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                        const void* p) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__global__ void opt_kernel(const __nv_bfloat16* __restrict__ A,
                           const __nv_bfloat16* __restrict__ B,
                           float* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 64;   // block tile
    __shared__ __nv_bfloat16 As[BK][BM + 8];
    __shared__ __nv_bfloat16 Bs[BK][BN + 8];
    int tx = threadIdx.x, ty = threadIdx.y;      // 32x8 threads -> 4 warps
    int warp = ty / 8, lane = tx + (ty % 8) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
    for (auto& a : acc) wmma::fill_fragment(a, 0.f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        // cooperative load of the A and B tiles into padded shared memory
        for (int i = ty * 32 + tx; i < BM * BK; i += blockDim.x * blockDim.y) {
            int r = i / BK, c = i % BK;
            As[c][r] = A[(blockIdx.y * BM + r) * K + k0 + c];
            Bs[c][r] = B[(k0 + c) * N + blockIdx.x * BN + r];
        }
        __syncthreads();
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                           wmma::row_major> af[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                           wmma::col_major> bf[4];
            // each warp owns a 16x16 output slice of the 128x128 tile
            int wr = (warp / 2) * 16 + (lane / 16) * 8;
            int wc = (warp % 2) * 64 + (lane % 16) * 4;
            wmma::load_matrix_sync(af[0], &As[ks][wr],     BM + 8);
            wmma::load_matrix_sync(af[1], &As[ks][wr + 8], BM + 8);
            wmma::load_matrix_sync(bf[0], &Bs[ks][wc],     BN + 8);
            wmma::load_matrix_sync(bf[1], &Bs[ks][wc + 8], BN + 8);
            wmma::load_matrix_sync(af[2], &As[ks + 8][wr],     BM + 8);
            wmma::load_matrix_sync(af[3], &As[ks + 8][wr + 8], BM + 8);
            wmma::load_matrix_sync(bf[2], &Bs[ks][wc + 16],    BN + 8);
            wmma::load_matrix_sync(bf[3], &Bs[ks][wc + 24],    BN + 8);
            wmma::mma_sync(acc[0], af[0], bf[0], acc[0]);
            wmma::mma_sync(acc[1], af[1], bf[1], acc[1]);
            wmma::mma_sync(acc[2], af[2], bf[2], acc[2]);
            wmma::mma_sync(acc[3], af[3], bf[3], acc[3]);
        }
        __syncthreads();
    }
    // epilogue: store the four 16x16 accumulators
    int wr = (warp / 2) * 16 + (lane / 16) * 8;
    int wc = (warp % 2) * 64 + (lane % 16) * 4;
    wmma::store_matrix_sync(&C[(blockIdx.y * BM + wr) * N + blockIdx.x * BN + wc],
                            acc[0], N, wmma::mem_row_major);
    wmma::store_matrix_sync(&C[(blockIdx.y * BM + wr + 8) * N + blockIdx.x * BN + wc],
                            acc[1], N, wmma::mem_row_major);
    wmma::store_matrix_sync(&C[(blockIdx.y * BM + wr) * N + blockIdx.x * BN + wc + 16],
                            acc[2], N, wmma::mem_row_major);
    wmma::store_matrix_sync(&C[(blockIdx.y * BM + wr + 8) * N + blockIdx.x * BN + wc + 16],
                            acc[3], N, wmma::mem_row_major);
}
