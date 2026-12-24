/* Shared pieces of the C host kernels: vectors of eight doubles and the near field.
 *
 * GCC and Clang lower the vectors to what the CPU has (AVX-512, AVX2, NEON, SSE). */
#ifndef TREE_D_3D_HOST_H
#define TREE_D_3D_HOST_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX__
#include <immintrin.h>
#endif

#define LANES 8
typedef double vec __attribute__((vector_size(64)));
typedef double vec_u __attribute__((vector_size(64), aligned(8), may_alias));
typedef int64_t veci __attribute__((vector_size(64)));

typedef float vecf __attribute__((vector_size(64)));
typedef float vecf_u __attribute__((vector_size(64), aligned(4), may_alias));
typedef int32_t vecs __attribute__((vector_size(64)));
typedef int32_t vecs_u __attribute__((vector_size(64), aligned(4), may_alias));

static inline vec load(const double *p) { return *(const vec_u *)p; }
static inline void store(double *p, vec v) { *(vec_u *)p = v; }
static inline vec splat(double a) { return (vec){a, a, a, a, a, a, a, a}; }
static inline double total(vec v) {
    return ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
}
static inline vecf loadf(const float *p) { return *(const vecf_u *)p; }
static inline vecs loadi(const int32_t *p) { return *(const vecs_u *)p; }
static inline void storef(float *p, vecf v) { *(vecf_u *)p = v; }
static inline vecf splatf(float a) { return (vecf){0} + a; }
static inline int64_t round_up(int64_t n) { return (n + LANES - 1) / LANES * LANES; }

/* 1 / x to round-off; with `zeros`, 0 where x is 0 */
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

/* 1 / sqrt(x) to round-off; with `zeros`, 0 where x is 0 */
static inline vec inverse_sqrt(vec x, const int zeros) {
#ifdef __AVX512F__
    const __m512d one = _mm512_set1_pd(1.0), half = _mm512_set1_pd(0.5);
    __m512d y = _mm512_rsqrt14_pd((__m512d)x);
    if (zeros)
        y = _mm512_maskz_mov_pd(
            _mm512_cmp_pd_mask((__m512d)x, _mm512_setzero_pd(), _CMP_NEQ_OQ), y);
    for (int step = 0; step < 2; step++) {
        __m512d e = _mm512_fnmadd_pd(_mm512_mul_pd((__m512d)x, y), y, one);
        y = _mm512_fmadd_pd(_mm512_mul_pd(y, half), e, y);
    }
    return (vec)y;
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

/* 1 / sqrt(x) for x > 0 in single precision */
static inline vecf inverse_sqrtf(vecf x) {
#ifdef __AVX512F__
    const __m512 y = _mm512_rsqrt14_ps((__m512)x);
    const __m512 e = _mm512_fnmadd_ps(_mm512_mul_ps((__m512)x, y), y, _mm512_set1_ps(1.0f));
    return (vecf)_mm512_fmadd_ps(_mm512_mul_ps(y, _mm512_set1_ps(0.5f)), e, y);
#else
    vecf y;
#ifdef __AVX__
    for (int i = 0; i < 2 * LANES; i += 8)
        _mm256_storeu_ps((float *)&y + i, _mm256_sqrt_ps(_mm256_loadu_ps((float *)&x + i)));
#else
    for (int i = 0; i < 2 * LANES; i++) y[i] = sqrtf(x[i]);
#endif
    return 1.0f / y;
#endif
}

static inline vecf smaller(vecf a, vecf b) {
#ifdef __AVX512F__
    return (vecf)_mm512_min_ps((__m512)a, (__m512)b);
#else
    const vecs less = a < b;
    return (vecf)(((vecs)a & less) | ((vecs)b & ~less));
#endif
}

/* log(x) for normal x > 0, and 0 where x is 0 (fdlibm's polynomial, about 1 ulp) */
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

/* The splitting cells of `[lo, hi)`, into `parents`; their number. Their children follow each
 * other in the next level, four by four. */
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

/* Rows by node of `pairs[:count]`, as the `pair_csr` kernel: `row` (nodes + 1) becomes the
 * offsets, `partner` the partners in pair order. Every thread counts and places its run of
 * the pairs. */
static inline void pair_rows(const int64_t *restrict pairs, int64_t count, int mutual,
                             int64_t nodes, int64_t *restrict row, int64_t *restrict partner) {
    const int64_t parts = count < 20000 ? 1 : threads();
    int64_t *cursor = calloc((size_t)(parts * nodes + 1), sizeof *cursor);
#pragma omp parallel for schedule(static, 1) if (parts > 1)
    for (int64_t t = 0; t < parts; t++) {
        int64_t *restrict n = cursor + t * nodes;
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
        int64_t *restrict n = cursor + t * nodes;
        for (int64_t p = count * t / parts; p < count * (t + 1) / parts; p++) {
            const int64_t a = pairs[2 * p], b = pairs[2 * p + 1];
            partner[n[a]++] = b;
            if (mutual && a != b) partner[n[b]++] = a;
        }
    }
    free(cursor);
}

#endif
