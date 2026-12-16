// Hawkeye cell: vectorized-memory on nvidia-sm120 (SM120 consumer Blackwell).
// Naive saxpy: one float per thread per transaction — 4 B loads/stores,
// one element of ILP per instruction issue.
__global__ void naive_kernel(float* __restrict__ y, const float* __restrict__ x,
                             float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
