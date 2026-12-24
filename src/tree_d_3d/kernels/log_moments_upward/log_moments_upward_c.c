/* The C version of the `log_moments_upward` kernel: `log_moments_upward_pyccel.py` holds the
 * reference and the arguments. A leaf takes eight particles at a time; the shifts to the
 * parents take the children of two cells together. */
#include "../host.h"

void log_moments_upward(double *pos, const int64_t *pos_shape, double *charge,
                        const int64_t *charge_shape, int64_t *perm, const int64_t *perm_shape,
                        int64_t *levels, const int64_t *levels_shape, double *node_center,
                        const int64_t *node_center_shape, int64_t *node_start,
                        const int64_t *node_start_shape, int64_t *node_end,
                        const int64_t *node_end_shape, int64_t *node_child,
                        const int64_t *node_child_shape, double *binomial,
                        const int64_t *binomial_shape, double *node_qabs,
                        const int64_t *node_qabs_shape, double *moment_re,
                        const int64_t *moment_re_shape, double *moment_im,
                        const int64_t *moment_im_shape) {
    const int64_t size = moment_re_shape[1], nodes = levels[levels_shape[0] - 1];
    const double *x = pos, *y = pos + pos_shape[1];
    int64_t *parents = malloc(sizeof *parents * (size_t)nodes);
#pragma omp parallel
    {
        vec sr[size], si[size];
#pragma omp for schedule(dynamic, 64)
        for (int64_t node = 0; node < nodes; node++) {
            if (node_child[node] >= 0) continue;
            const double cx = node_center[2 * node], cy = node_center[2 * node + 1];
            double qabs = 0.0;
            for (int64_t n = 0; n < size; n++) sr[n] = si[n] = splat(0.0);
            for (int64_t k = node_start[node]; k < node_end[node]; k += LANES) {
                double q[LANES] = {0}, dx[LANES] = {0}, dy[LANES] = {0};
                for (int64_t i = 0; i < LANES && k + i < node_end[node]; i++) {
                    const int64_t j = perm[k + i];
                    q[i] = charge[j];
                    dx[i] = x[j] - cx;
                    dy[i] = y[j] - cy;
                    qabs += fabs(q[i]);
                }
                const vec ux = load(dx), uy = load(dy);
                vec pr = load(q), pi = splat(0.0);
                for (int64_t n = 0; n < size; n++) {
                    sr[n] += pr;
                    si[n] += pi;
                    const vec next = pr * ux - pi * uy;
                    pi = pr * uy + pi * ux;
                    pr = next;
                }
            }
            for (int64_t n = 0; n < size; n++) {
                moment_re[node * size + n] = total(sr[n]);
                moment_im[node * size + n] = total(si[n]);
            }
            node_qabs[node] = qabs;
        }
    }
    for (int64_t level = levels_shape[0] - 2; level >= 0; level--) {
        const int64_t n_parents =
            splitting(node_child, levels[level], levels[level + 1], parents);
#pragma omp parallel for schedule(static) if (n_parents > 16)
        for (int64_t p = 0; p < n_parents; p += 2) {
            const int64_t first = node_child[parents[p]], two = p + 1 < n_parents;
            const int64_t n_children = two ? 8 : 4;
            vec ar[size], ai[size], sx = splat(0.0), sy = sx;
            for (int64_t c = 0; c < n_children; c++) {
                const int64_t parent = parents[p + c / 4];
                sx[c] = node_center[2 * (first + c)] - node_center[2 * parent];
                sy[c] = node_center[2 * (first + c) + 1] - node_center[2 * parent + 1];
            }
            for (int64_t n = 0; n < size; n++) {
                double re[LANES] = {0}, im[LANES] = {0};
                for (int64_t c = 0; c < n_children; c++) {
                    re[c] = moment_re[(first + c) * size + n];
                    im[c] = moment_im[(first + c) * size + n];
                }
                ar[n] = load(re);
                ai[n] = load(im);
            }
            /* pass i turns sum q u^(n - i) (u + s)^i into the next i, for every n > i */
            for (int64_t i = 0; i + 1 < size; i++)
                for (int64_t n = size - 1; n > i; n--) {
                    ar[n] += sx * ar[n - 1] - sy * ai[n - 1];
                    ai[n] += sx * ai[n - 1] + sy * ar[n - 1];
                }
            for (int64_t part = 0; part <= two; part++) {
                const int64_t parent = parents[p + part], at = 4 * part;
                double *re = moment_re + parent * size, *im = moment_im + parent * size;
                for (int64_t n = 0; n < size; n++) {
                    re[n] = ar[n][at] + ar[n][at + 1] + ar[n][at + 2] + ar[n][at + 3];
                    im[n] = ai[n][at] + ai[n][at + 1] + ai[n][at + 2] + ai[n][at + 3];
                }
                node_qabs[parent] = node_qabs[first + at] + node_qabs[first + at + 1] +
                                    node_qabs[first + at + 2] + node_qabs[first + at + 3];
            }
        }
    }
    free(parents);
}
