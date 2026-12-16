// Hawkeye cell: producer-consumer on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive: every wave both stages its tile slice and computes — copy and math
// phases serialize behind one __syncthreads per stage.
__global__ void naive_kernel(const float* __restrict__ A,
                             float* __restrict__ C) {
    __shared__ float tile[64][64];
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty * 64 + tx; i < 64 * 64; i += 256) {
        int r = i / 64, c = i % 64;
        tile[r][c] = A[r * 64 + c];
    }
    __syncthreads();
    float acc = 0.f;
    for (int k = 0; k < 64; ++k) acc += tile[ty][k];
    if (tx < 64) C[ty * 64 + tx] = acc;
}
