/* The C version of the `cart_evaluate_host` kernel: `cart_evaluate_host_pyccel.py` holds the
 * reference and the arguments. Each leaf is written by its own iteration, which sums the
 * near field over all its neighbours (every pair from both sides), eight sources at a time. */
#include "../host.h"

void cart_evaluate_host(double *spos, const int64_t *spos_shape, double *scharge,
                        const int64_t *scharge_shape, int64_t node_count, double *node_center,
                        const int64_t *node_center_shape, int64_t *node_start,
                        const int64_t *node_start_shape, int64_t *node_end,
                        const int64_t *node_end_shape, int64_t *node_child,
                        const int64_t *node_child_shape, double *local,
                        const int64_t *local_shape, int64_t *mono_parent,
                        const int64_t *mono_parent_shape, int64_t *mono_dir,
                        const int64_t *mono_dir_shape, int64_t *ex, const int64_t *ex_shape,
                        int64_t *ey, const int64_t *ey_shape, int64_t *grad,
                        const int64_t *grad_shape, int64_t *pairs, const int64_t *pairs_shape,
                        int64_t count, double softening, double *phi, const int64_t *phi_shape,
                        double *field, const int64_t *field_shape, int64_t *status,
                        const int64_t *status_shape) {
    const int64_t size = local_shape[1];
    const double *x = spos, *y = spos + spos_shape[1];
    double *field_x = field, *field_y = field + field_shape[1];
    const double eps2 = softening * softening;
    int64_t *neighbours;
    int64_t *row = near_rows(pairs, count, node_count, &neighbours);
    int64_t failed = 0;
#pragma omp parallel reduction(max : failed)
    {
        Sources near = {0};
        vec mono[size];
#pragma omp for schedule(dynamic, 16)
        for (int64_t node = 0; node < node_count; node++) {
            const int64_t first = node_start[node], n = node_end[node] - first;
            if (node_child[node] >= 0 || !n) continue;
            const double *coef = local + node * size;
            for (int64_t k = first; k < first + n; k += LANES) {
                double bx[LANES] = {0}, by[LANES] = {0};
                const int64_t m = first + n - k < LANES ? first + n - k : LANES;
                for (int64_t i = 0; i < m; i++) {
                    bx[i] = x[k + i] - node_center[2 * node];
                    by[i] = y[k + i] - node_center[2 * node + 1];
                }
                const vec u[2] = {load(bx), load(by)};
                vec p = splat(coef[0]), gx = splat(0.0), gy = gx;
                mono[0] = splat(1.0);
                for (int64_t i = 1; i < size; i++) {
                    mono[i] = mono[mono_parent[i]] * u[mono_dir[i] != 0];
                    p += coef[i] * mono[i];
                    if (grad[2 * i] >= 0) gx += ((double)ex[i] * coef[i]) * mono[grad[2 * i]];
                    if (grad[2 * i + 1] >= 0)
                        gy += ((double)ey[i] * coef[i]) * mono[grad[2 * i + 1]];
                }
                for (int64_t i = 0; i < m; i++) {
                    phi[k + i] += p[i];
                    field_x[k + i] -= gx[i];
                    field_y[k + i] -= gy[i];
                }
            }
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
                    const vec q = load(near.q + j);
                    const vec dx = x[k] - load(near.x + j), dy = y[k] - load(near.y + j);
                    const vec r2 = dx * dx + dy * dy + eps2;
                    const vec inv = inverse_sqrt(r2);
                    const vec part = q * inv, weight = part * (inv * inv);
                    p += part;
                    fx += weight * dx;
                    fy += weight * dy;
                    if (eps2 == 0.0) hit |= (r2 == 0.0) & (q != 0.0);
                }
                if (self >= 0) near.q[self + k - first] = charge;
                phi[k] += total(p);
                field_x[k] += total(fx);
                field_y[k] += total(fy);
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
