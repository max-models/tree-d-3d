/* The C version of the `cart_evaluate_host` kernel: `cart_evaluate_host_pyccel.py` holds the
 * reference and the arguments. The far field takes eight particles of a leaf at a time, the near
 * field (`near.h`) eight sources. */
#include "../near.h"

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
                        int64_t count, double softening, int64_t with_potential, int64_t single, double *phi,
                        const int64_t *phi_shape, double *field, const int64_t *field_shape,
                        int64_t *status, const int64_t *status_shape) {
    const int64_t size = local_shape[1];
    const double *x = spos, *y = spos + spos_shape[1];
    double *field_x = field, *field_y = field + field_shape[1];
#pragma omp parallel
    {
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
                    phi[k + i] = p[i];
                    field_x[k + i] = -gx[i];
                    field_y[k + i] = -gy[i];
                }
            }
        }
    }
    const Near near = {.nodes = node_count, .start = node_start, .end = node_end,
                       .child = node_child, .x = x, .y = y, .q = scharge, .phi = phi,
                       .ex = field_x, .ey = field_y, .eps2 = softening * softening,
                       .potential = with_potential != 0, .single = single != 0};
    const int64_t failed = near_field(&near, pairs, count);
    if (failed) status[0] = failed;
}
