// Hawkeye cell: multi-unit-coordination on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: 4 independent accumulators + unrolled k — four FMA chains in
// flight per work-item; EU stays issued.
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(const float* A, const float* B, float* C,
                int M, int N, int K, queue& q) {
    q.parallel_for(nd_range<2>({M / 16, N / 16}, {16, 16}), [=](nd_item<2> it) {
        int row = it.get_global_id(0), col = it.get_global_id(1);
        float4 acc = float4(0.f, 0.f, 0.f, 0.f);
        for (int k = 0; k + 3 < K; k += 4) {
            acc.x += A[row * K + k]     * B[(k) * N + col];
            acc.y += A[row * K + k + 1] * B[(k + 1) * N + col];
            acc.z += A[row * K + k + 2] * B[(k + 2) * N + col];
            acc.w += A[row * K + k + 3] * B[(k + 3) * N + col];
        }
        C[row * N + col] = acc.x + acc.y + acc.z + acc.w;
    });
}
