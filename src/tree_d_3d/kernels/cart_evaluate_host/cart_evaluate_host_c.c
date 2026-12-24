/* The C version of the `cart_evaluate_host` kernel: `cart_evaluate_host_pyccel.py` holds the
 * reference and the arguments. The far field takes eight particles of a leaf at a time, the near
 * field (`near.h`) eight sources. */
#include "../cartesian.h"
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
                        int64_t count, double softening, int64_t with_potential, double *phi,
                        const int64_t *phi_shape, double *field, const int64_t *field_shape,
                        int64_t *status, const int64_t *status_shape) {
    const int64_t size = local_shape[1];
    const double *x = spos, *y = spos + spos_shape[1];
    double *field_x = field, *field_y = field + field_shape[1];
    int64_t at[size * size + 1];
    const int64_t degree = places(ex, ey, size, at), row = degree + 1;
#pragma omp parallel
    {
        vec px[2 * row], py[2 * row], dx[2 * row], dy[2 * row];
        double c[row * row];
#pragma omp for schedule(dynamic, 16)
        for (int64_t node = 0; node < node_count; node++) {
            const int64_t end = node_end[node];
            if (node_child[node] >= 0) continue;
            for (int64_t a = 0; a < row; a++)
                for (int64_t b = 0; a + b < row; b++)
                    c[a * row + b] = local[node * size + at[a * row + b]];
            for (int64_t k = node_start[node]; k < end; k += 2 * LANES) {
                vec u[2], v[2];
                for (int g = 0; g < 2; g++) {
                    const int64_t from = k + g * LANES;
                    u[g] = load_first(x + from, end - from, node_center[2 * node]);
                    v[g] = load_first(y + from, end - from, node_center[2 * node + 1]);
                }
                powers(u, degree, px);
                powers(v, degree, py);
                for (int g = 0; g < 2; g++) {
                    dx[g] = dy[g] = splat(0.0);
                    for (int64_t a = 1; a < row; a++) {
                        dx[2 * a + g] = (double)a * px[2 * a - 2 + g];
                        dy[2 * a + g] = (double)a * py[2 * a - 2 + g];
                    }
                }
                vec p0 = splat(0.0), p1 = p0, gx0 = p0, gx1 = p0, gy0 = p0, gy1 = p0;
                for (int64_t a = 0; a < row; a++) {
                    vec s0 = splat(0.0), s1 = s0, d0 = s0, d1 = s0; /* sum over b, and its d/dy */
                    for (int64_t b = 0; a + b < row; b++) {
                        const vec coef = splat(c[a * row + b]);
                        s0 += coef * py[2 * b];
                        s1 += coef * py[2 * b + 1];
                        d0 += coef * dy[2 * b];
                        d1 += coef * dy[2 * b + 1];
                    }
                    p0 += px[2 * a] * s0;
                    p1 += px[2 * a + 1] * s1;
                    gx0 += dx[2 * a] * s0;
                    gx1 += dx[2 * a + 1] * s1;
                    gy0 += px[2 * a] * d0;
                    gy1 += px[2 * a + 1] * d1;
                }
                const int64_t n = end - k, m = n - LANES;
                store_first(phi + k, n, p0);
                store_first(field_x + k, n, -gx0);
                store_first(field_y + k, n, -gy0);
                if (m <= 0) continue;
                store_first(phi + k + LANES, m, p1);
                store_first(field_x + k + LANES, m, -gx1);
                store_first(field_y + k + LANES, m, -gy1);
            }
        }
    }
    const Near near = {.nodes = node_count, .start = node_start, .end = node_end,
                       .child = node_child, .x = x, .y = y, .q = scharge, .phi = phi,
                       .ex = field_x, .ey = field_y, .eps2 = softening * softening,
                       .potential = with_potential != 0};
    const int64_t failed = near_field(&near, pairs, count);
    if (failed) status[0] = failed;
}
