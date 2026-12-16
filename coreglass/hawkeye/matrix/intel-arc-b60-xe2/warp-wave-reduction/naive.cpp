// Hawkeye cell: warp-wave-reduction on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive block reduce: sub-group sums go through local memory +
// group_barrier tree — every level pays a barrier and a local round trip.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(const float* x, float* out, int n, queue& q) {
    q.parallel_for(nd_range<1>(128), [=](nd_item<1> it) {
        local_accessor<float, 1> partial(range<1>(8), it.get_group());
        int sg = it.get_local_linear_id() / 16;
        float acc = 0.f;
        for (int i = it.get_group_linear_id() * 128 + it.get_local_linear_id();
             i < n; i += 128 * 8 * 16)
            acc += x[i];
        // sub_group reduce
        sub_group sg16 = it.get_sub_group();
        for (int o = 8; o > 0; o >>= 1)
            acc += sg16.shuffle_down(acc, o);
        if (it.get_local_linear_id() % 16 == 0) partial[sg] = acc;
        group_barrier(it.get_group());
        if (sg == 0 && it.get_local_linear_id() / 16 < 8) {
            float v = partial[it.get_local_linear_id() / 16];
            for (int o = 8; o > 0; o >>= 1) v += sg16.shuffle_down(v, o);
            if (it.get_local_linear_id() == 0) atomic_ref<float, memory_order_relaxed,
                memory_scope_device>(out[0]).fetch_add(v);
        }
    });
}
