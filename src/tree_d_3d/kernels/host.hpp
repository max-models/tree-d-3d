// Shared pieces of the C++ host kernels: vectors of eight doubles and the near field.
//
// GCC and Clang lower the vectors to what the CPU has (AVX-512, AVX2, NEON, SSE).
#ifndef TREE_D_3D_HOST_HPP
#define TREE_D_3D_HOST_HPP

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifdef __AVX__
#include <immintrin.h>
#endif

constexpr int LANES = 8;
typedef double vec __attribute__((vector_size(64)));
typedef double vec_u __attribute__((vector_size(64), aligned(8), may_alias));
typedef int64_t veci __attribute__((vector_size(64)));

static inline vec load(const double *p) { return *(const vec_u *)p; }
static inline void store(double *p, vec v) { *(vec_u *)p = v; }
static inline vec splat(double a) { return vec{a, a, a, a, a, a, a, a}; }
static inline double total(vec v) {
    return ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
}
// Memory for `n` values, to be given back with free: as it is, zeroed, on a cache line.
template <typename T>
static inline T *allocate(int64_t n) {
    return static_cast<T *>(malloc(sizeof(T) * (size_t)n));
}
template <typename T>
static inline T *zeros(int64_t n) {
    return static_cast<T *>(calloc((size_t)n, sizeof(T)));
}
template <typename T>
static inline T *aligned(int64_t n) {
    return static_cast<T *>(aligned_alloc(64, sizeof(T) * (size_t)n));
}

static inline int64_t round_up(int64_t n) { return (n + LANES - 1) / LANES * LANES; }

// 1 / x to round-off; with `zeros`, 0 where x is 0
static inline vec inverse(vec x, const int zeros) {
#ifdef __AVX512F__
    const __m512d one = _mm512_set1_pd(1.0);
    __m512d y = _mm512_rcp14_pd((__m512d)x);
    if (zeros)
        y = _mm512_maskz_mov_pd(
            _mm512_cmp_pd_mask((__m512d)x, _mm512_setzero_pd(), _CMP_NEQ_OQ), y);
    y = _mm512_fmadd_pd(y, _mm512_fnmadd_pd((__m512d)x, y, one), y);
    y = _mm512_fmadd_pd(y, _mm512_fnmadd_pd((__m512d)x, y, one), y);
    return (vec)y;
#else
    const vec y = 1.0 / x;
    return zeros ? (vec)((veci)y & (x != 0.0)) : y;
#endif
}

// 1 / sqrt(x) to round-off; with `zeros`, 0 where x is 0
static inline vec inverse_sqrt(vec x, const int zeros) {
#ifdef __AVX512F__
    const __m512d one = _mm512_set1_pd(1.0), half = _mm512_set1_pd(0.5);
    const __m512d c = _mm512_set1_pd(0.375), d = _mm512_set1_pd(0.3125);
    __m512d y = _mm512_rsqrt14_pd((__m512d)x);
    if (zeros)
        y = _mm512_maskz_mov_pd(
            _mm512_cmp_pd_mask((__m512d)x, _mm512_setzero_pd(), _CMP_NEQ_OQ), y);
    // one step of fourth order: y (1 + e / 2 + 3 e^2 / 8 + 5 e^3 / 16), e = 1 - x y^2
    const __m512d e = _mm512_fnmadd_pd(_mm512_mul_pd((__m512d)x, y), y, one);
    return (vec)_mm512_fmadd_pd(
        _mm512_mul_pd(y, e), _mm512_fmadd_pd(_mm512_fmadd_pd(d, e, c), e, half), y);
#else
    vec y;
#ifdef __AVX__
    for (int i = 0; i < LANES; i += 4)
        _mm256_storeu_pd((double *)&y + i, _mm256_sqrt_pd(_mm256_loadu_pd((double *)&x + i)));
#else
    for (int i = 0; i < LANES; i++) y[i] = sqrt(x[i]);
#endif
    y = 1.0 / y;
    return zeros ? (vec)((veci)y & (x != 0.0)) : y;
#endif
}

// x^(-3/2) to round-off; with `zeros`, 0 where x is 0
static inline vec inverse_cube(vec x, const int zeros) {
#ifdef __AVX512F__
    const __m512d a = _mm512_set1_pd(1.5), b = _mm512_set1_pd(1.875), c = _mm512_set1_pd(2.1875);
    __m512d y = _mm512_rsqrt14_pd((__m512d)x);
    if (zeros)
        y = _mm512_maskz_mov_pd(
            _mm512_cmp_pd_mask((__m512d)x, _mm512_setzero_pd(), _CMP_NEQ_OQ), y);
    // y^3 (1 + 3 e / 2 + 15 e^2 / 8 + 35 e^3 / 16), e = 1 - x y^2
    const __m512d y2 = _mm512_mul_pd(y, y), y3 = _mm512_mul_pd(y2, y);
    const __m512d e = _mm512_fnmadd_pd((__m512d)x, y2, _mm512_set1_pd(1.0));
    return (vec)_mm512_fmadd_pd(
        _mm512_mul_pd(y3, e), _mm512_fmadd_pd(_mm512_fmadd_pd(c, e, b), e, a), y3);
#else
    const vec y = inverse_sqrt(x, zeros);
    return y * y * y;
#endif
}

// log(x) for normal x > 0, and 0 where x is 0 (fdlibm's polynomial, about 1 ulp)
static inline vec logarithm(vec x) {
    veci some = x != 0.0;
    veci bits = (veci)x;
    veci e = (bits - 0x3fe6a09e667f3bcdLL) >> 52;
    vec m = (vec)(bits - (e << 52));
    vec k = __builtin_convertvector(e, vec);
    vec f = m - 1.0;
    vec s = f / (2.0 + f);
    vec z = s * s, w = z * z;
    vec even = w * (3.999999999940941908e-01 +
                    w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
    vec odd = z * (6.666666666666735130e-01 +
                   w * (2.857142874366239149e-01 +
                        w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
    vec half = 0.5 * f * f;
    vec value = k * 6.93147180369123816490e-01 -
                ((half - (s * (half + even + odd) + k * 1.90821492927058770002e-10)) - f);
    return (vec)((veci)value & some);
}

// The splitting cells of `[lo, hi)`, into `parents`; their number. Their children follow each
// other in the next level, four by four.
static inline int64_t splitting(const int64_t *child, int64_t lo, int64_t hi,
                                int64_t *parents) {
    int64_t n = 0;
    for (int64_t node = lo; node < hi; node++)
        if (child[node] >= 0) parents[n++] = node;
    return n;
}

#ifdef _OPENMP
#include <omp.h>
static inline int threads(void) { return omp_get_max_threads(); }
#else
static inline int threads(void) { return 1; }
#endif

// Rows by node of `pairs[:count]`, as the `pair_csr` kernel: `row` (nodes + 1) becomes the
// offsets, `partner` the partners in pair order. Every thread counts and places its run of
// the pairs.
static inline void pair_rows(const int64_t *__restrict pairs, int64_t count, int mutual,
                             int64_t nodes, int64_t *__restrict row, int64_t *__restrict partner) {
    const int64_t parts = count < 20000 ? 1 : threads();
    int64_t *cursor = zeros<int64_t>(parts * nodes + 1);
#pragma omp parallel for schedule(static, 1) if (parts > 1)
    for (int64_t t = 0; t < parts; t++) {
        int64_t *__restrict n = cursor + t * nodes;
        for (int64_t p = count * t / parts; p < count * (t + 1) / parts; p++) {
            const int64_t a = pairs[2 * p], b = pairs[2 * p + 1];
            n[a]++;
            if (mutual && a != b) n[b]++;
        }
    }
    int64_t offset = 0;
    for (int64_t n = 0; n < nodes; n++) {
        row[n] = offset;
        for (int64_t t = 0; t < parts; t++) {
            const int64_t size = cursor[t * nodes + n];
            cursor[t * nodes + n] = offset;
            offset += size;
        }
    }
    row[nodes] = offset;
#pragma omp parallel for schedule(static, 1) if (parts > 1)
    for (int64_t t = 0; t < parts; t++) {
        int64_t *__restrict n = cursor + t * nodes;
        for (int64_t p = count * t / parts; p < count * (t + 1) / parts; p++) {
            const int64_t a = pairs[2 * p], b = pairs[2 * p + 1];
            partner[n[a]++] = b;
            if (mutual && a != b) partner[n[b]++] = a;
        }
    }
    free(cursor);
}

#endif
