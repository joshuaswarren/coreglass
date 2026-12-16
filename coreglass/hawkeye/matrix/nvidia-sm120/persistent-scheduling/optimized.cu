// Hawkeye cell: persistent-scheduling on nvidia-sm120 (SM120 consumer Blackwell).
// Optimized: persistent grid — fixed block count grid-strides over tiles.
// Prologue cost is paid once per block, not once per tile, and tail imbalance
// disappears because finished blocks pick up remaining tiles.
__global__ void opt_kernel(const float* __restrict__ A,
                           const float* __restrict__ B, float* __restrict__ C,
                           int M, int N, int K, int tiles_x, int tiles_y,
                           int tiles_total) {
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int tile = blockIdx.y * gridDim.x + blockIdx.x; tile < tiles_total;
         tile += gridDim.x * gridDim.y) {
        int txi = tile % tiles_x, tyi = tile / tiles_x;
        int row = tyi * 16 + ty, col = txi * 16 + tx;
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        if (row < M && col < N) C[row * N + col] = acc;
    }
}
