// Hawkeye cell: shared-memory-layout on amd-rx9070-rdna4 (RDNA4 gfx1201, HIP).
// Optimized: padded stride (64+1 floats) rotates each row off the same bank
// phase; reads go through float4 where alignment allows.
__global__ void opt_kernel(const float* __restrict__ A,
                           float* __restrict__ C) {
    __shared__ float tile[64][64 + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty * 64 + tx; i < 64 * 64; i += 256) {
        int r = i / 64, c = i % 64;
        tile[r][c] = A[r * 64 + c];
    }
    __syncthreads();
    float4* t4 = reinterpret_cast<float4*>(&tile[0][0]);
    float4 v = t4[(ty * 64 + tx) / 4];
    float acc = v.x + v.y + v.z + v.w;
    if (tx < 64 && ty < 64) C[ty * 64 + tx] = acc;
}
