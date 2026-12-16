// Hawkeye cell: producer-consumer on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: wave 0 produces into a rotating LDS ring; waves 1+ consume.
// A shared flag word per stage replaces the block barrier so producers only
// wait on slot reuse.
__global__ void opt_kernel(const float* __restrict__ A,
                           float* __restrict__ C) {
    __shared__ float tile[2][64][72];
    __shared__ unsigned flags[2];
    int tx = threadIdx.x, ty = threadIdx.y;
    int wave = (ty * 64 + tx) / 64;   // 64-thread waves
    bool producer = (wave == 0);
    if (threadIdx.x == 0 && threadIdx.y == 0) { flags[0] = 0; flags[1] = 0; }
    __syncthreads();
    for (int t = 0; t < 8; ++t) {
        int stage = t & 1;
        if (producer) {
            for (int i = ty * 64 + tx; i < 64 * 8; i += 64) {
                int r = i / 8, c = i % 8;
                tile[stage][(t * 8 + r) % 64][c * 8] = A[((t * 8 + r) % 64) * 64 + c * 8];
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __threadfence_block();
            atomicAdd(&flags[stage], 1u);
        } else {
            // spin on the stage flag (producer count = 1 wave)
            while (atomicAdd(&flags[stage], 0u) == 0u) { }
            __threadfence_block();
            float acc = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc += tile[stage][ty][k];
            if (t == 7 && tx < 64) C[ty * 64 + tx] = acc;
            atomicSub(&flags[stage], 1u);   // release the slot
        }
        __syncthreads();
    }
}
