/* The C version of the `fmm_evaluate_host` kernel: `fmm_evaluate_host_pyccel.py` holds the
 * reference and the arguments. The far field takes eight particles of a leaf at a time, the near
 * field (`near.h`) eight sources. */
#define NEAR_LOGARITHMIC
#include "../near.h"

/* `phi - i E / 2` of a leaf's expansion at its particles, eight at a time */
static inline void far_field(const double *restrict re, const double *restrict im,
                             int64_t order, double cx, double cy, const double *x,
                             const double *y, int64_t n, double *phi, double *ex, double *ey) {
    for (int64_t k = 0; k < n; k += LANES) {
        double bx[LANES] = {0}, by[LANES] = {0};
        int64_t m = n - k < LANES ? n - k : LANES;
        for (int64_t i = 0; i < m; i++) {
            bx[i] = x[k + i] - cx;
            by[i] = y[k + i] - cy;
        }
        vec ux = load(bx), uy = load(by);
        vec wr = splat(re[order]), wi = splat(im[order]);
        vec dr = splat(0.0), di = splat(0.0);
        for (int64_t l = order - 1; l >= 0; l--) {
            vec next = dr * ux - di * uy + wr;
            di = dr * uy + di * ux + wi;
            dr = next;
            next = wr * ux - wi * uy + re[l];
            wi = wr * uy + wi * ux + im[l];
            wr = next;
        }
        for (int64_t i = 0; i < m; i++) {
            phi[k + i] = -2.0 * wr[i];
            ex[k + i] = 2.0 * dr[i];
            ey[k + i] = -2.0 * di[i];
        }
    }
}

void fmm_evaluate_host(double *spos, const int64_t *spos_shape, double *scharge,
                       const int64_t *scharge_shape, int64_t node_count, double *node_center,
                       const int64_t *node_center_shape, int64_t *node_start,
                       const int64_t *node_start_shape, int64_t *node_end,
                       const int64_t *node_end_shape, int64_t *node_child,
                       const int64_t *node_child_shape, double *local_re,
                       const int64_t *local_re_shape, double *local_im,
                       const int64_t *local_im_shape, int64_t *pairs,
                       const int64_t *pairs_shape, int64_t count, double softening,
                       int64_t with_potential, double *phi, const int64_t *phi_shape,
                       double *field, const int64_t *field_shape, int64_t *status,
                       const int64_t *status_shape) {
    const int64_t size = local_re_shape[1];
    const double *x = spos, *y = spos + spos_shape[1];
    double *ex = field, *ey = field + field_shape[1];
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t node = 0; node < node_count; node++) {
        const int64_t first = node_start[node], n = node_end[node] - first;
        if (node_child[node] >= 0 || !n) continue;
        far_field(local_re + node * size, local_im + node * size, size - 1,
                  node_center[2 * node], node_center[2 * node + 1], x + first, y + first, n,
                  phi + first, ex + first, ey + first);
    }
    const Near near = {.nodes = node_count, .start = node_start, .end = node_end,
                       .child = node_child, .x = x, .y = y, .q = scharge, .phi = phi, .ex = ex,
                       .ey = ey, .eps2 = softening * softening,
                       .potential = with_potential != 0};
    const int64_t failed = near_field(&near, pairs, count);
    if (failed) status[0] = failed;
}
