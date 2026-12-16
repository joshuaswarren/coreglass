// Hawkeye cell: quantized-precision on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive: fp32 dot over fp32 data — full-precision FMA per element, 4 B loads.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(const float* x, const float* w, float* out, int n, queue& q) {
    q.parallel_for(range<1>(n), [=](id<1> i) {
        float acc = 0.f;
        for (int k = 0; k < 4; ++k) acc += x[i * 4 + k] * w[i * 4 + k];
        out[i] = acc;
    });
}
