// Hawkeye cell: quantized-precision on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: int8 operands unpacked to int, integer dot, fp32 scale fixup.
// Xe SIMD handles the int8->int path natively; loads shrink 4x.
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(const char* xq, const char* wq, const float* xs, const float* ws,
                float* out, int n, queue& q) {
    q.parallel_for(range<1>(n), [=](id<1> i) {
        int acc = 0;
        for (int k = 0; k < 4; ++k)
            acc += (int)xq[i * 4 + k] * (int)wq[i * 4 + k];
        out[i] = (float)acc * xs[i] * ws[i];
    });
}
