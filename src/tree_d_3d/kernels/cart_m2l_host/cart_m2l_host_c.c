/* The C version of the `cart_m2l_host` kernel: `cart_m2l_host_pyccel.py` holds the reference
 * and the arguments. A cell takes eight of its partners at a time. */
#include "../host.h"

void cart_m2l_host(int64_t *row_start, const int64_t *row_start_shape, int64_t *sources,
                   const int64_t *sources_shape, double *dst_center,
                   const int64_t *dst_center_shape, double *src_center,
                   const int64_t *src_center_shape, double *moments,
                   const int64_t *moments_shape, double softening, int64_t *ex,
                   const int64_t *ex_shape, int64_t *ey, const int64_t *ey_shape, int64_t *rec,
                   const int64_t *rec_shape, int64_t *m2l, const int64_t *m2l_shape,
                   double *m2l_coef, const int64_t *m2l_coef_shape, double *local,
                   const int64_t *local_shape) {
    const int64_t size = moments_shape[1], terms = m2l_shape[0];
    const int64_t nodes = row_start_shape[0] - 1;
    const double eps2 = softening * softening;
#pragma omp parallel
    {
        vec coef[size], mom[size], acc[size];
#pragma omp for schedule(dynamic, 64)
        for (int64_t dst = 0; dst < nodes; dst++) {
            if (row_start[dst + 1] == row_start[dst]) continue;
            for (int64_t i = 0; i < size; i++) acc[i] = splat(0.0);
            for (int64_t e = row_start[dst]; e < row_start[dst + 1]; e += LANES) {
                vec tx, ty;
                for (int64_t lane = 0; lane < LANES; lane++) {
                    /* missing partners repeat the first one, without its moments */
                    const int here = e + lane < row_start[dst + 1];
                    const int64_t src = sources[here ? e + lane : e];
                    tx[lane] = dst_center[2 * dst] - src_center[2 * src];
                    ty[lane] = dst_center[2 * dst + 1] - src_center[2 * src + 1];
                    const double *a = moments + src * size;
                    double *to = (double *)mom + lane;
                    for (int64_t i = 0; i < size; i++) to[i * LANES] = here ? a[i] : 0.0;
                }
                const vec inv = inverse_sqrt(tx * tx + ty * ty + eps2), inv2 = inv * inv;
                coef[0] = inv;
                for (int64_t i = 1; i < size; i++) {
                    const double n = (double)(ex[i] + ey[i]);
                    const int64_t *from = rec + 4 * i;
                    vec s = splat(0.0), t = s;
                    if (from[0] >= 0) s += tx * coef[from[0]];
                    if (from[1] >= 0) s += ty * coef[from[1]];
                    if (from[2] >= 0) t += coef[from[2]];
                    if (from[3] >= 0) t += coef[from[3]];
                    coef[i] = (s * (-(2.0 * n - 1.0) / n) + t * (-(n - 1.0) / n)) * inv2;
                }
                for (int64_t t = 0; t < terms; t++)
                    acc[m2l[3 * t]] += m2l_coef[t] * mom[m2l[3 * t + 1]] * coef[m2l[3 * t + 2]];
            }
            for (int64_t i = 0; i < size; i++) local[dst * size + i] += total(acc[i]);
        }
    }
}
