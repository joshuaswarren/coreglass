// Hawkeye cell: epilogue-pipeline on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: bias + ReLU + fp16 convert fused into the store; one vectorized
// writeback, no second global pass.
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(const float* acc, const float* bias, half* out,
                int M, int N, queue& q) {
    q.parallel_for(range<1>(M * N), [=](id<1> i) {
        int c = i % N;
        float v = acc[i] + bias[c];
        out[i] = (v > 0.f) ? v : 0.f;
    });
}
