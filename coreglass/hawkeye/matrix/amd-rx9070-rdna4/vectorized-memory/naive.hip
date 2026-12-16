// Hawkeye cell: vectorized-memory on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Naive: one float per thread — 4 B transactions, one FMA of ILP per issue.
__global__ void naive_kernel(float* __restrict__ y, const float* __restrict__ x,
                             float a, int n) {
    int i = workitem_get_linear_id(0);
    if (i < n) y[i] = a * x[i] + y[i];
}
