// Hawkeye cell: persistent-scheduling on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive: one block per output tile; grid sized to tiles. Prologue cost per
// tile, no work stealing on tail imbalance.
__global__ void naive_kernel(const float* __restrict__ A,
                             const float* __restrict__ B, float* __restrict__ C,
                             int M, int N, int K, int tiles_x, int tiles_y) {
    int tx = blockIdx.x % tiles_x, ty = blockIdx.y % tiles_y;
    int row = ty * 16 + threadIdx.y, col = tx * 16 + threadIdx.x;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    if (row < M && col < N) C[row * N + col] = acc;
}
