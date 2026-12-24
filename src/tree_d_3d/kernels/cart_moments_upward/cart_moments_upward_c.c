/* The C version of the `cart_moments_upward` kernel: `cart_moments_upward_pyccel.py` holds the
 * reference and the arguments. A leaf takes sixteen particles at a time; the shifts to the
 * parents take the children of two cells together. */
#include "../cartesian.h"

void cart_moments_upward(double *pos, const int64_t *pos_shape, double *charge,
                         const int64_t *charge_shape, int64_t *perm, const int64_t *perm_shape,
                         int64_t *levels, const int64_t *levels_shape, double *node_center,
                         const int64_t *node_center_shape, int64_t *node_start,
                         const int64_t *node_start_shape, int64_t *node_end,
                         const int64_t *node_end_shape, int64_t *node_child,
                         const int64_t *node_child_shape, int64_t *mono_parent,
                         const int64_t *mono_parent_shape, int64_t *mono_dir,
                         const int64_t *mono_dir_shape, int64_t *shift,
                         const int64_t *shift_shape, double *shift_coef,
                         const int64_t *shift_coef_shape, double *moments,
                         const int64_t *moments_shape) {
    const int64_t size = moments_shape[1], nodes = levels[levels_shape[0] - 1];
    const int64_t terms = shift_shape[0];
    const double *x = pos, *y = pos + pos_shape[1];
    int64_t *parents = malloc(sizeof *parents * (size_t)nodes);
    /* the exponents of the coefficients, from their parents */
    int64_t ex[size], ey[size];
    ex[0] = ey[0] = 0;
    for (int64_t i = 1; i < size; i++) {
        ex[i] = ex[mono_parent[i]] + (mono_dir[i] == 0);
        ey[i] = ey[mono_parent[i]] + (mono_dir[i] != 0);
    }
    int64_t at[size * size + 1];
    const int64_t degree = places(ex, ey, size, at), row = degree + 1;
#pragma omp parallel
    {
        vec sum[size], px[2 * row], py[2 * row];
#pragma omp for schedule(dynamic, 64)
        for (int64_t node = 0; node < nodes; node++) {
            if (node_child[node] >= 0) continue;
            for (int64_t i = 0; i < size; i++) sum[i] = splat(0.0);
            for (int64_t k = node_start[node]; k < node_end[node]; k += 2 * LANES) {
                vec q[2], u[2], v[2];
                for (int g = 0; g < 2; g++) {
                    const int64_t from = k + g * LANES, n = node_end[node] - from;
                    q[g] = gather_first(charge, perm + from, n, 0.0);
                    u[g] = gather_first(x, perm + from, n, node_center[2 * node]);
                    v[g] = gather_first(y, perm + from, n, node_center[2 * node + 1]);
                }
                powers(u, degree, px);
                powers(v, degree, py);
                for (int64_t a = 0; a < row; a++) {
                    const vec first = q[0] * px[2 * a], second = q[1] * px[2 * a + 1];
                    for (int64_t b = 0; a + b < row; b++)
                        sum[at[a * row + b]] += first * py[2 * b] + second * py[2 * b + 1];
                }
            }
            for (int64_t i = 0; i < size; i++) moments[node * size + i] = total(sum[i]);
        }
    }
    for (int64_t level = levels_shape[0] - 2; level >= 0; level--) {
        const int64_t n_parents =
            splitting(node_child, levels[level], levels[level + 1], parents);
#pragma omp parallel for schedule(static) if (n_parents > 16)
        for (int64_t p = 0; p < n_parents; p += 2) {
            const int64_t first = node_child[parents[p]], two = p + 1 < n_parents;
            vec mono[size], sum[size], child[size], u[2] = {splat(0.0), splat(0.0)};
            for (int64_t c = 0; c < (two ? 8 : 4); c++)
                for (int axis = 0; axis < 2; axis++)
                    u[axis][c] = node_center[2 * (first + c) + axis] -
                                 node_center[2 * parents[p + c / 4] + axis];
            mono[0] = splat(1.0);
            for (int64_t i = 0; i < size; i++) {
                double a[LANES] = {0};
                for (int64_t c = 0; c < (two ? 8 : 4); c++) a[c] = moments[(first + c) * size + i];
                child[i] = load(a);
                sum[i] = splat(0.0);
                if (i) mono[i] = mono[mono_parent[i]] * u[mono_dir[i] != 0];
            }
            for (int64_t t = 0; t < terms; t++)
                sum[shift[3 * t]] += shift_coef[t] * child[shift[3 * t + 1]] * mono[shift[3 * t + 2]];
            for (int64_t part = 0; part <= two; part++)
                for (int64_t i = 0; i < size; i++)
                    moments[parents[p + part] * size + i] =
                        sum[i][4 * part] + sum[i][4 * part + 1] + sum[i][4 * part + 2] +
                        sum[i][4 * part + 3];
        }
    }
    free(parents);
}
