/* Sums over the monomials x^a y^b, a + b <= p, of the particles of a leaf, for the C versions
 * of the Coulomb kernels. The powers of x and of y are tabulated for sixteen particles at a
 * time, and the coefficients are summed row by row (a), so that no monomial waits for the one
 * before it. */
#ifndef TREE_D_3D_CARTESIAN_H
#define TREE_D_3D_CARTESIAN_H

#include "host.h"

/* The first `n` (up to 8) values from `p`, less `centre`, then zeros. */
static inline vec load_first(const double *p, int64_t n, double centre) {
#ifdef __AVX512F__
    const __mmask8 mask = n < LANES ? (__mmask8)((1 << (n > 0 ? n : 0)) - 1) : 0xff;
    return (vec)_mm512_maskz_sub_pd(mask, _mm512_maskz_loadu_pd(mask, p), _mm512_set1_pd(centre));
#else
    vec v = splat(0.0);
    for (int64_t i = 0; i < n && i < LANES; i++) v[i] = p[i] - centre;
    return v;
#endif
}

/* `p[index[i]]` in the same way. */
static inline vec gather_first(const double *p, const int64_t *index, int64_t n, double centre) {
#ifdef __AVX512F__
    const __mmask8 mask = n < LANES ? (__mmask8)((1 << (n > 0 ? n : 0)) - 1) : 0xff;
    const __m512d v = _mm512_mask_i64gather_pd(
        _mm512_setzero_pd(), mask, _mm512_maskz_loadu_epi64(mask, index), p, 8);
    return (vec)_mm512_maskz_sub_pd(mask, v, _mm512_set1_pd(centre));
#else
    vec v = splat(0.0);
    for (int64_t i = 0; i < n && i < LANES; i++) v[i] = p[index[i]] - centre;
    return v;
#endif
}

/* The first `n` (1 to 8) values to `p`. */
static inline void store_first(double *p, int64_t n, vec v) {
#ifdef __AVX512F__
    _mm512_mask_storeu_pd(p, n < LANES ? (__mmask8)((1 << n) - 1) : 0xff, (__m512d)v);
#else
    memcpy(p, &v, sizeof(double) * (size_t)(n < LANES ? n : LANES));
#endif
}

/* The place of coefficient (a, b) in the order of `ex`, `ey`; returns the total degree. */
static inline int64_t places(const int64_t *ex, const int64_t *ey, int64_t size, int64_t *at) {
    int64_t degree = 0;
    for (int64_t i = 0; i < size; i++)
        if (ex[i] > degree) degree = ex[i];
    for (int64_t i = 0; i < size; i++) at[ex[i] * (degree + 1) + ey[i]] = i;
    return degree;
}

/* `power[2 a + g]` is u[g]^a. */
static inline void powers(const vec *u, int64_t degree, vec *power) {
    power[0] = power[1] = splat(1.0);
    for (int g = 0; g < 2 && degree; g++) power[2 + g] = u[g];
    for (int64_t a = 2; a <= degree; a++)
        for (int g = 0; g < 2; g++)
            power[2 * a + g] = power[2 * (a / 2) + g] * power[2 * (a - a / 2) + g];
}

#endif
