// Hawkeye cell: async-pipelines on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: double-buffered LDS — stage k+1 loads while stage k computes.
// RDNA has no cp.async; the pipeline rides the memory scoreboard:
// s_waitcnt vmcnt(N) orders outstanding vector-memory ops.
__global__ void opt_kernel(const float* __restrict__ A,
                           float* __restrict__ C) {
    __shared__ float tile[2][64][72];
    int tx = threadIdx.x, ty = threadIdx.y;
    int stage = 0;
    // prologue: stage 0 into buffer 0
    for (int i = ty * 64 + tx; i < 64 * 8; i += 256) {
        int r = i / 8, c = i % 8;
        tile[0][r][c * 8] = A[r * 64 + c * 8];
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    for (int t = 0; t < 8; ++t) {
        if (t + 1 < 8) {
            // issue next tile into the other buffer (scoreboarded, no wait)
            for (int i = ty * 64 + tx; i < 64 * 8; i += 256) {
                int r = i / 8, c = i % 8;
                tile[(t + 1) & 1][r][c * 8] = A[((t + 1) * 8 + r) * 64 + c * 8];
            }
        }
        // compute on current stage while next stage is in flight
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc += tile[t & 1][ty][k];
        __syncthreads();
        if (t + 1 < 8) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
        }
        if (t == 7 && tx < 64) C[ty * 64 + tx] = acc;
    }
}
