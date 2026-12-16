// Hawkeye cell: shared-memory-layout on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive LDS staging: [64][64] fp32 with no padding — wave lanes reading a
// column stride hit the same LDS bank phase.
__global__ void naive_kernel(const float* __restrict__ A,
                             float* __restrict__ C) {
    __shared__ float tile[64][64];
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty * 64 + tx; i < 64 * 64; i += 64 * 64 / 256)
        tile[i / 64][i % 64] = A[i];
    __syncthreads();
    float acc = 0.f;
    for (int k = 0; k < 64; ++k) acc += tile[ty][k] * tile[k][tx];
    if (tx < 64 && ty < 64) C[ty * 64 + tx] = acc;
}
