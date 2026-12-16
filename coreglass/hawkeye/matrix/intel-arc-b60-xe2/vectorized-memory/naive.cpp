// Hawkeye cell: vectorized-memory on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive: one float per work-item — 4 B transactions, one FMA of ILP per issue.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(float* y, const float* x, float a, int n, queue& q) {
    q.parallel_for(range<1>(n), [=](id<1> i) {
        if (i < n) y[i] = a * x[i] + y[i];
    });
}
