// Hawkeye cell: mma-unit on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive GEMM: scalar fp32 FMA per output element. The XMX matrix engines
// (joint_matrix) are never touched; SIMD FMA does all the math.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(const float* A, const float* B, float* C,
                  int M, int N, int K, queue& q) {
    q.parallel_for(range<2>(M, N), [=](id<2> ij) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += A[ij[0] * K + k] * B[k * N + ij[1]];
        C[ij[0] * N + ij[1]] = acc;
    });
}
