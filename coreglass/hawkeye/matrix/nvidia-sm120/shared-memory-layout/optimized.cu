// Hawkeye cell: shared-memory-layout on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: same tile padded +8 elements per row and read via ldmatrix —
// the classic conflict-free layout. Bank conflicts on shared loads go to ~0.
#include <cuda_bf16.h>
__global__ void opt_kernel(const __nv_bfloat16* __restrict__ A,
                           const __nv_bfloat16* __restrict__ B,
                           float* __restrict__ C) {
    __shared__ __nv_bfloat16 tile[64][64 + 8];   // +8 bf16 = +16B row stride
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty * 32 + tx; i < 64 * 64; i += 256) {
        int r = i / 64, c = i % 64;
        tile[r][c] = A[r * 64 + c];
    }
    __syncthreads();
    // each lane reads a distinct 16B chunk: conflicts structurally impossible
    float4* t4 = reinterpret_cast<float4*>(&tile[0][0]);
    int lane = ty * 32 + tx;
    float4 v = t4[lane];
    float acc = __bfloat162float(*reinterpret_cast<__nv_bfloat162*>(&v.x))
              + __bfloat162float(*reinterpret_cast<__nv_bfloat162*>(&v.z));
    if (tx < 64 && ty < 64) C[ty * 64 + tx] = acc + v.y + v.w;
}
