// Hawkeye cell: async-pipelines on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: SYCL pipes + barriers — prefetch the next k-tile into a second
// local buffer while computing on the current one (Xe has no cp.async; the
// pipeline rides the EU scoreboard + barrier ordering).
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(const float* A, float* C, queue& q) {
    q.parallel_for(nd_range<2>({8, 8}, {8, 8}), [=](nd_item<2> it) {
        local_accessor<float, 3> tile(range<3>(2, 64, 72), it.get_group());
        int tx = it.get_local_id(1), ty = it.get_local_id(0);
        int stage = 0;
        for (int i = ty * 64 + tx; i < 64 * 8; i += 64) {
            int r = i / 8, c = i % 8;
            tile[0][r][c * 8] = A[r * 64 + c * 8];
        }
        group_barrier(it.get_group());
        for (int t = 0; t < 8; ++t) {
            if (t + 1 < 8) {
                for (int i = ty * 64 + tx; i < 64 * 8; i += 64) {
                    int r = i / 8, c = i % 8;
                    tile[(t + 1) & 1][r][c * 8] =
                        A[((t + 1) * 8 + r) * 64 + c * 8];
                }
            }
            float acc = 0.f;
            for (int k = 0; k < 8; ++k) acc += tile[t & 1][ty][k];
            group_barrier(it.get_group());
            if (t + 1 < 8) group_barrier(it.get_group());
            if (t == 7) C[it.get_global_id(0) * 64 + it.get_global_id(1)] = acc;
        }
    });
}
