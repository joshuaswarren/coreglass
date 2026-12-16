// Hawkeye cell: persistent-scheduling on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: persistent grid-stride over tiles — fixed work-group count
// fills the device; prologue amortized, tail imbalance gone.
#include <sycl/sycl.hpp>
using namespace sycl;
void opt_kernel(const float* A, const float* B, float* C,
                int M, int N, int K, int tiles_x, int tiles_y,
                int tiles_total, queue& q) {
    int wg = 256;   // persistent work-group count
    q.parallel_for(nd_range<1>(wg), [=](nd_item<1> it) {
        int tx = it.get_local_id() % 16, ty = it.get_local_id() / 16;
        for (int tile = it.get_global_id(0); tile < tiles_total; tile += wg) {
            int txi = tile % tiles_x, tyi = tile / tiles_x;
            int row = tyi * 16 + ty, col = txi * 16 + tx;
            float acc = 0.f;
            for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
            if (row < M && col < N) C[row * N + col] = acc;
        }
    });
}
