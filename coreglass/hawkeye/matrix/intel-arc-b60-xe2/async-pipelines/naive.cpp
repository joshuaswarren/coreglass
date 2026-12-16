// Hawkeye cell: async-pipelines on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive: local tile staged inside the kernel per k-step — every stage waits
// the full global->local latency before compute.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(const float* A, float* C, queue& q) {
    q.parallel_for(nd_range<2>({8, 8}, {8, 8}), [=](nd_item<2> it) {
        local_accessor<float, 2> tile(range<2>(64, 64), it.get_group());
        int tx = it.get_local_id(1), ty = it.get_local_id(0);
        for (int i = ty * 64 + tx; i < 64 * 64; i += 64) {
            int r = i / 64, c = i % 64;
            tile[r][c] = A[r * 64 + c];
        }
        group_barrier(it.get_group());
        float acc = 0.f;
        for (int k = 0; k < 64; ++k) acc += tile[ty][k];
        C[it.get_global_id(0) * 64 + it.get_global_id(1)] = acc;
    });
}
