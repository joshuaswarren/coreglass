// Hawkeye cell: persistent-scheduling on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Naive: one work-group per output tile; grid sized to tiles. Prologue cost
// per tile, no work stealing on tail imbalance.
#include <sycl/sycl.hpp>
using namespace sycl;
void naive_kernel(const float* A, const float* B, float* C,
                  int M, int N, int K, int tiles_x, int tiles_y, queue& q) {
    q.parallel_for(nd_range<2>({tiles_x, tiles_y}, {16, 16}),
        [=](nd_item<2> it) {
            int tx = it.get_global_id(0), ty = it.get_global_id(1);
            int row = ty * 16 + it.get_local_id(0);
            int col = tx * 16 + it.get_local_id(1);
            float acc = 0.f;
            for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
            if (row < M && col < N) C[row * N + col] = acc;
        });
}
