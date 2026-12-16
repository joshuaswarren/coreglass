// Hawkeye cell: multi-unit-coordination on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive: one accumulator chain — every FMA depends on the previous result,
// so the EU waits on its own latency each iteration.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(const float* A, const float* B, float* C,
                  int M, int N, int K, queue& q) {
    q.parallel_for(nd_range<2>({M / 16, N / 16}, {16, 16}), [=](nd_item<2> it) {
        int row = it.get_global_id(0), col = it.get_global_id(1);
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    });
}
