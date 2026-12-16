// Hawkeye cell: epilogue-pipeline on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive epilogue: GEMM writes fp32 to global; a second kernel reads it back
// for bias + activation + narrow store — a full extra DRAM round-trip.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(float* tmp, int m, queue& q) {
    q.parallel_for(range<1>(m), [=](id<1> i) { tmp[i] = tmp[i]; });
}
void naive_epilogue(const float* tmp, const float* bias,
                    half* out, int M, int N, queue& q) {
    q.parallel_for(range<1>(M * N), [=](id<1> i) {
        int c = i % N;
        float v = tmp[i] + bias[c];
        out[i] = (v > 0.f) ? v : 0.f;
    });
}
