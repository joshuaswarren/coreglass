// Hawkeye cell: vectorized-memory on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: float4 — 16 B per work-item, four elements per instruction.
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(float4* y4, const float4* x4, float4 a4, int n4, queue& q) {
    q.parallel_for(range<1>(n4), [=](id<1> i) {
        if (i < n4) {
            float4 x = x4[i];
            float4 y = y4[i];
            y4[i] = float4(a4.x * x.x + y.x, a4.y * x.y + y.y,
                           a4.z * x.z + y.z, a4.w * x.w + y.w);
        }
    });
}
