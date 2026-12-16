// Hawkeye cell: mma-unit on intel-arc-b60-xe2 (Xe2 Battlemage, SYCL).
// Optimized: joint_matrix tiles through the XMX path. SYCL's
// ext::oneapi::experimental::matrix API lowers to Xe matrix instructions;
// fp16 storage with fp32 accumulate.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
using namespace sycl;
using namespace sycl::ext::oneapi::experimental::matrix;
void opt_kernel(const half* A, const half* B, float* C,
                int M, int N, int K, queue& q) {
    constexpr size_t TM = 16, TN = 16, TK = 16;
    q.parallel_for(nd_range<2>({M / TM, N / TN}, {TM / 8, TN / 8}),
        [=](nd_item<2> it) {
            joint_matrix<sub_group, half, matrix_use::A, TM, TK, layout::row_major> a;
            joint_matrix<sub_group, half, matrix_use::B, TK, TN, layout::row_major> b;
            joint_matrix<sub_group, float, matrix_use::accumulator, TM, TN> c;
            for (int k = 0; k < K; k += TK) {
                joint_matrix_load(q.get_sub_group(), a, A, K);
                joint_matrix_load(q.get_sub_group(), b, B, N);
                joint_matrix_mad(q.get_sub_group(), c, a, b, c);
            }
            joint_matrix_store(q.get_sub_group(), c, C, N);
        });
}
