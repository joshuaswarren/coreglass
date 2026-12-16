// Hawkeye cell: producer-consumer on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: sub-group split — producer sub-groups stage into a rotating
// local ring while consumer sub-groups compute; per-stage flag words in
// local memory replace the group barrier for the hot path.
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(const float* A, float* C, queue& q) {
    q.parallel_for(nd_range<2>({8, 8}, {8, 8}), [=](nd_item<2> it) {
        local_accessor<float, 3> tile(range<3>(2, 64, 72), it.get_group());
        local_accessor<unsigned, 1> flags(range<1>(2), it.get_group());
        int tx = it.get_local_id(1), ty = it.get_local_id(0);
        int sg = it.get_local_linear_id() / 16;   // 16-wide sub-groups
        bool producer = (sg == 0);
        if (it.get_local_linear_id() == 0) { flags[0] = 0; flags[1] = 0; }
        group_barrier(it.get_group());
        for (int t = 0; t < 8; ++t) {
            int stage = t & 1;
            if (producer) {
                for (int i = ty * 64 + tx; i < 64 * 8; i += 16) {
                    int r = i / 8, c = i % 8;
                    tile[stage][(t * 8 + r) % 64][c * 8] =
                        A[((t * 8 + r) % 64) * 64 + c * 8];
                }
                group_barrier(it.get_group());
                if (it.get_local_linear_id() == 0) flags[stage] = 1;
            } else {
                group_barrier(it.get_group());
                while (flags[stage] != 1u) { }
                float acc = 0.f;
                for (int k = 0; k < 8; ++k) acc += tile[stage][ty][k];
                if (t == 7) C[it.get_global_id(0) * 64 + it.get_global_id(1)] = acc;
                if (it.get_local_linear_id() == 0) flags[stage] = 0;
            }
            group_barrier(it.get_group());
        }
    });
}
