// Hawkeye cell: persistent-scheduling on nvidia-sm120 (SM120 consumer Blackwell).
// Naive: one thread block per output tile — grid sized to the tile count.
// Every block pays prologue (parameter load, shared init, first-tile fetch)
// and there is no work stealing when tiles finish unevenly.
__global__ void naive_kernel(const float* __restrict__ A,
                             const float* __restrict__ B, float* __restrict__ C,
                             int M, int N, int K, int tiles_x, int tiles_y) {
    int tx = blockIdx.x % tiles_x, ty = blockIdx.y % tiles_y;
    int row = ty * 16 + threadIdx.y, col = tx * 16 + threadIdx.x;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    if (row < M && col < N) C[row * N + col] = acc;
}
