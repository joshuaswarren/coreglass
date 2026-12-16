// Hawkeye cell: shared-memory-layout on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive local-memory staging: [64][64] fp32, column-strided access pattern
// collides on the Xe shared-memory banks.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(const float* A, float* C, queue& q) {
    q.parallel_for(nd_range<2>({8, 8}, {8, 8}), [=](nd_item<2> it) {
        local_accessor<float, 1> tile(range<1>(64 * 64), it.get_group());
        int tx = it.get_local_id(1), ty = it.get_local_id(0);
        for (int i = ty * 64 + tx; i < 64 * 64; i += 64)
            tile[i] = A[i];
        group_barrier(it.get_group());
        float acc = 0.f;
        for (int k = 0; k < 64; ++k)
            acc += tile[ty * 64 + k] * tile[k * 64 + tx];
        C[it.get_global_id(0) * 64 + it.get_global_id(1)] = acc;
    });
}
