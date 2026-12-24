/* The C version of the `fmm_evaluate_host` kernel: `fmm_evaluate_host_pyccel.py` holds the
 * reference and the arguments. Each leaf is written by its own iteration, which sums the
 * near field over all its neighbours (every pair from both sides), eight sources at a time. */
#include "../host.h"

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
            phi[k + i] += -2.0 * wr[i];
            ex[k + i] += 2.0 * dr[i];
            ey[k + i] -= 2.0 * di[i];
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
    const double eps2 = softening * softening;
    int64_t *neighbours;
    int64_t *row = near_rows(pairs, count, node_count, &neighbours);
    int64_t failed = 0;
#pragma omp parallel reduction(max : failed)
    {
        Sources near = {0};
#pragma omp for schedule(dynamic, 16)
        for (int64_t node = 0; node < node_count; node++) {
            const int64_t first = node_start[node], n = node_end[node] - first;
            if (node_child[node] >= 0 || !n) continue;
            far_field(local_re + node * size, local_im + node * size, size - 1,
                      node_center[2 * node], node_center[2 * node + 1], x + first, y + first,
                      n, phi + first, ex + first, ey + first);
            int64_t self = -1;
            const int64_t sources =
                gather(&near, neighbours + row[node], row[node + 1] - row[node], node, x, y,
                       scharge, node_start, node_end, &self);
            for (int64_t k = first; k < first + n; k++) {
                const double charge = scharge[k];
                if (self >= 0) near.q[self + k - first] = 0.0;
                vec p = splat(0.0), fx = p, fy = p;
                veci hit = {0};
                for (int64_t j = 0; j < sources; j += LANES) {
                    vec q = load(near.q + j);
                    vec dx = x[k] - load(near.x + j), dy = y[k] - load(near.y + j);
                    vec r2 = dx * dx + dy * dy + eps2;
                    vec weight = q * inverse(r2);
                    fx += weight * dx;
                    fy += weight * dy;
                    if (with_potential) p += q * logarithm(r2);
                    if (eps2 == 0.0) hit |= (r2 == 0.0) & (q != 0.0);
                }
                if (self >= 0) near.q[self + k - first] = charge;
                phi[k] -= total(p);
                ex[k] += 2.0 * total(fx);
                ey[k] += 2.0 * total(fy);
                if (eps2 == 0.0 && charge != 0.0)
                    for (int i = 0; i < LANES; i++)
                        if (hit[i]) failed = k + 1;
            }
        }
        free(near.x);
    }
    if (failed) status[0] = failed;
    free(row);
    free(neighbours);
}
