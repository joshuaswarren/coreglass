// Hawkeye cell: async-pipelines on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: double-buffered local_accessor allocated on the command-group
// handler — prefetch tile t+1 into the alternate buffer while accumulating
// tile t across all 8 K-tiles.
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(const float* A, float* C, queue& q) {
    q.submit([&](handler& h) {
        local_accessor<float, 3> tile(range<3>(2, 64, 9), h);
        h.parallel_for(nd_range<2>({8, 8}, {8, 8}), [=](nd_item<2> it) {
            int tx = it.get_local_id(1), ty = it.get_local_id(0);
            int tid = ty * 8 + tx;
            for (int i = tid; i < 64 * 8; i += 64) {
                int r = i / 8, c = i % 8;
                tile[0][r][c] = A[r * 64 + c];
            }
            group_barrier(it.get_group());
            float acc = 0.f;
            for (int t = 0; t < 8; ++t) {
                if (t + 1 < 8) {
                    int next_stage = (t + 1) & 1;
                    int next_col = (t + 1) * 8;
                    for (int i = tid; i < 64 * 8; i += 64) {
                        int r = i / 8, c = i % 8;
                        tile[next_stage][r][c] = A[r * 64 + next_col + c];
                    }
                }
                int stage = t & 1;
                for (int k = 0; k < 8; ++k) acc += tile[stage][ty][k];
                group_barrier(it.get_group());
            }
            C[it.get_global_id(0) * 64 + it.get_global_id(1)] = acc;
        });
    });
}
