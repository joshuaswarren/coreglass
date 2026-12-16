// Hawkeye cell: warp-wave-reduction on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: the reduction never leaves the sub-group — butterfly shuffle
// to one lane, one atomic add per sub-group. No local memory, no barrier.
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(const float* x, float* out, int n, queue& q) {
    q.parallel_for(nd_range<1>(128), [=](nd_item<1> it) {
        float acc = 0.f;
        for (int i = it.get_group_linear_id() * 128 + it.get_local_linear_id();
             i < n; i += 128 * 8)
            acc += x[i];
        sub_group sg16 = it.get_sub_group();
        for (int o = 8; o > 0; o >>= 1)
            acc += sg16.shuffle_xor(acc, o);
        if (it.get_local_linear_id() % 16 == 0)
            atomic_ref<float, memory_order_relaxed,
                       memory_scope_device>(out[0]).fetch_add(acc);
    });
}
