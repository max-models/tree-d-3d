/* Shared pieces of the C host kernels: vectors of eight doubles and the near field.
 *
 * GCC and Clang lower the vectors to what the CPU has (AVX-512, AVX2, NEON, SSE). */
#ifndef TREE_D_3D_HOST_H
#define TREE_D_3D_HOST_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

#define LANES 8
typedef double vec __attribute__((vector_size(64)));
typedef double vec_u __attribute__((vector_size(64), aligned(8), may_alias));
typedef int64_t veci __attribute__((vector_size(64)));

static inline vec load(const double *p) { return *(const vec_u *)p; }
static inline void store(double *p, vec v) { *(vec_u *)p = v; }
static inline vec splat(double a) { return (vec){a, a, a, a, a, a, a, a}; }
static inline double total(vec v) {
    return ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
}
static inline int64_t round_up(int64_t n) { return (n + LANES - 1) / LANES * LANES; }

/* 1 / x, and 0 where x is 0 (to round-off) */
static inline vec inverse(vec x) {
#ifdef __AVX512F__
    const __m512d one = _mm512_set1_pd(1.0);
    __mmask8 some = _mm512_cmp_pd_mask((__m512d)x, _mm512_setzero_pd(), _CMP_NEQ_OQ);
    __m512d y = _mm512_maskz_rcp14_pd(some, (__m512d)x);
    y = _mm512_fmadd_pd(y, _mm512_fnmadd_pd((__m512d)x, y, one), y);
    y = _mm512_fmadd_pd(y, _mm512_fnmadd_pd((__m512d)x, y, one), y);
    return (vec)y;
#else
    veci some = x != 0.0;
    return (vec)((veci)(1.0 / x) & some);
#endif
}

/* 1 / sqrt(x), and 0 where x is 0 (to round-off) */
static inline vec inverse_sqrt(vec x) {
#ifdef __AVX512F__
    const __m512d one = _mm512_set1_pd(1.0), half = _mm512_set1_pd(0.5);
    __mmask8 some = _mm512_cmp_pd_mask((__m512d)x, _mm512_setzero_pd(), _CMP_NEQ_OQ);
    __m512d y = _mm512_maskz_rsqrt14_pd(some, (__m512d)x);
    for (int step = 0; step < 2; step++) {
        __m512d e = _mm512_fnmadd_pd(_mm512_mul_pd((__m512d)x, y), y, one);
        y = _mm512_fmadd_pd(_mm512_mul_pd(y, half), e, y);
    }
    return (vec)y;
#else
    vec y;
    for (int i = 0; i < LANES; i++) y[i] = 1.0 / sqrt(x[i]);
    veci some = x != 0.0;
    return (vec)((veci)y & some);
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

/* The leaves next to every cell, itself included, as rows: those of cell `n` are
 * `(*neighbours)[row[n]:row[n + 1]]`. Returns `row`; free both. */
static inline int64_t *near_rows(const int64_t *pairs, int64_t count, int64_t nodes,
                                 int64_t **neighbours) {
    int64_t *row = malloc(sizeof *row * (size_t)(nodes + 1));
    *neighbours = malloc(sizeof **neighbours * (size_t)(2 * count + 1));
    pair_rows(pairs, count, 1, nodes, row, *neighbours);
    return row;
}

/* The sources near one leaf in contiguous arrays, padded with zero charges. */
typedef struct {
    double *x, *y, *q;
    int64_t capacity;
} Sources;

static inline void reserve(Sources *near, int64_t size) {
    if (size <= near->capacity) return;
    free(near->x);
    near->capacity = round_up(2 * size);
    near->x = aligned_alloc(64, sizeof(double) * 3 * (size_t)near->capacity);
    near->y = near->x + near->capacity;
    near->q = near->y + near->capacity;
}

/* Gather the sources of the leaves `list[:size]`; `*self` is where leaf `node` starts. */
static inline int64_t gather(Sources *near, const int64_t *list, int64_t size, int64_t node,
                      const double *x, const double *y, const double *q,
                      const int64_t *start, const int64_t *end, int64_t *self) {
    int64_t n = 0;
    for (int64_t i = 0; i < size; i++) n += end[list[i]] - start[list[i]];
    reserve(near, n + LANES);
    n = 0;
    for (int64_t i = 0; i < size; i++) {
        int64_t first = start[list[i]], length = end[list[i]] - first;
        if (list[i] == node) *self = n;
        for (int64_t j = 0; j < length; j++) {
            near->x[n + j] = x[first + j];
            near->y[n + j] = y[first + j];
            near->q[n + j] = q[first + j];
        }
        n += length;
    }
    for (; n % LANES; n++) {
        near->x[n] = near->x[0];
        near->y[n] = near->y[0];
        near->q[n] = 0.0;
    }
    return n;
}

#endif
