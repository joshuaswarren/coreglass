/* One-thread fp64 roofline probes for tools/bench_xray_roofline.py. AVX2 and FMA, x86-64 Linux only.
 *
 * usage: bench_xray_roofline MIB ROUNDS
 * One line per timed run: "<name> <flops> <bytes> <seconds>". The rounds interleave all probes, so a busy
 * machine slows each of them alike. Bytes are counted from the array sizes, not read from a DRAM counter. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

#define LANES 12 /* vectors in flight: 2 FMA units x 4-5 cycles of latency, and room to spare */
#define DEGREE 32
#define FMA_LOOPS 20000000L

static volatile double sink;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static double total(const __m256d *v, int n) {
    double lane[4], sum = 0;
    for (int i = 0; i < n; i++) {
        _mm256_storeu_pd(lane, v[i]);
        sum += lane[0] + lane[1] + lane[2] + lane[3];
    }
    return sum;
}

static double *array(size_t n, double value) {
    size_t size = (n * sizeof(double) + (1 << 21) - 1) >> 21 << 21;
    double *p = aligned_alloc(1 << 21, size);
    if (!p) { perror("aligned_alloc"); exit(1); }
    madvise(p, size, MADV_HUGEPAGE);
    for (size_t i = 0; i < n; i++) p[i] = value + 1e-9 * (double)(i & 1023);
    return p;
}

/* Registers only: the compute roof. */
static void fma_peak(void) {
    __m256d v[LANES], x = _mm256_set1_pd(0.5), c = _mm256_set1_pd(0.25);
    for (int k = 0; k < LANES; k++) v[k] = _mm256_set1_pd(k);
    for (long i = 0; i < FMA_LOOPS; i++) {
#pragma GCC unroll 12
        for (int k = 0; k < LANES; k++) v[k] = _mm256_fmadd_pd(v[k], x, c);
        __asm__ volatile("" : "+x"(x), "+x"(c)); /* keep the loop */
    }
    sink = total(v, LANES);
}

/* One read stream. */
static void read_one(const double *a, size_t n) {
    __m256d v[8];
    for (int k = 0; k < 8; k++) v[k] = _mm256_setzero_pd();
    for (size_t i = 0; i < n; i += 32)
#pragma GCC unroll 8
        for (int k = 0; k < 8; k++) v[k] = _mm256_add_pd(v[k], _mm256_load_pd(a + i + 4 * k));
    sink = total(v, 8);
}

/* Two read streams. */
static void read_two(const double *a, const double *b, size_t n) {
    __m256d v[8];
    for (int k = 0; k < 8; k++) v[k] = _mm256_setzero_pd();
    for (size_t i = 0; i < n; i += 32)
#pragma GCC unroll 8
        for (int k = 0; k < 8; k++)
            v[k] = _mm256_add_pd(_mm256_add_pd(v[k], _mm256_load_pd(a + i + 4 * k)), _mm256_load_pd(b + i + 4 * k));
    sink = total(v, 8);
}

/* STREAM triad with non-temporal stores, so no line of the target is read first. */
static void triad(double *a, const double *b, const double *c, size_t n) {
    __m256d s = _mm256_set1_pd(3.0);
    for (size_t i = 0; i < n; i += 4)
        _mm256_stream_pd(a + i, _mm256_fmadd_pd(s, _mm256_load_pd(c + i), _mm256_load_pd(b + i)));
    _mm_sfence();
    sink = a[n - 1];
}

/* Kernel under test: dot product, 2 FLOP for 16 bytes. */
static void dot(const double *a, const double *b, size_t n) {
    __m256d v[8];
    for (int k = 0; k < 8; k++) v[k] = _mm256_setzero_pd();
    for (size_t i = 0; i < n; i += 32)
#pragma GCC unroll 8
        for (int k = 0; k < 8; k++)
            v[k] = _mm256_fmadd_pd(_mm256_load_pd(a + i + 4 * k), _mm256_load_pd(b + i + 4 * k), v[k]);
    sink = total(v, 8);
}

/* Kernel under test: a degree-32 polynomial of each element, summed. 65 FLOP for 8 bytes. */
static void horner(const double *a, size_t n) {
    __m256d sum = _mm256_setzero_pd(), c = _mm256_set1_pd(0.25);
    for (size_t i = 0; i < n; i += 4 * LANES) {
        __m256d v[LANES];
#pragma GCC unroll 12
        for (int k = 0; k < LANES; k++) v[k] = c;
        for (int d = 0; d < DEGREE; d++)
#pragma GCC unroll 12
            for (int k = 0; k < LANES; k++) v[k] = _mm256_fmadd_pd(v[k], _mm256_load_pd(a + i + 4 * k), c);
#pragma GCC unroll 12
        for (int k = 0; k < LANES; k++) sum = _mm256_add_pd(sum, v[k]);
    }
    sink = total(&sum, 1);
}

#define TIMED(name, flops, bytes, call) do { \
        double start = now(); call; double seconds = now() - start; \
        if (round) printf("%s %.0f %.0f %.9f\n", name, (double)(flops), (double)(bytes), seconds); \
    } while (0)

int main(int argc, char **argv) {
    long mib = argc == 3 ? atol(argv[1]) : 0, rounds = argc == 3 ? atol(argv[2]) : 0;
    if (mib < 1 || rounds < 1) { fprintf(stderr, "usage: %s MIB ROUNDS\n", argv[0]); return 2; }
    size_t n = (size_t)mib * 1048576 / 8 / 96 * 96; /* a multiple of each block: 4, 32 and 48 doubles */
    double *a = array(n, 0.5), *b = array(n, 0.25), *c = array(n, 0.125);
    for (long round = 0; round <= rounds; round++) { /* round 0 warms up and is not printed */
        TIMED("fma_peak", 2.0 * 4 * LANES * FMA_LOOPS, 0, fma_peak());
        TIMED("read_one", n, 8.0 * n, read_one(a, n));
        TIMED("read_two", 2.0 * n, 16.0 * n, read_two(a, b, n));
        TIMED("triad", 2.0 * n, 24.0 * n, triad(c, a, b, n));
        TIMED("dot", 2.0 * n, 16.0 * n, dot(a, b, n));
        TIMED("horner32", (2.0 * DEGREE + 1) * n, 8.0 * n, horner(a, n));
    }
    return 0;
}
