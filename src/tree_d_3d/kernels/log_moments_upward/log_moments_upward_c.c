/* The C version of the `log_moments_upward` kernel: `log_moments_upward_pyccel.py` holds the
 * reference and the arguments. A leaf takes eight particles at a time. */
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
    const int64_t size = moment_re_shape[1], columns = binomial_shape[1];
    const double *x = pos, *y = pos + pos_shape[1];
#pragma omp parallel
    for (int64_t level = levels_shape[0] - 2; level >= 0; level--) {
#pragma omp for schedule(dynamic, 32)
        for (int64_t node = levels[level]; node < levels[level + 1]; node++) {
            const double cx = node_center[2 * node], cy = node_center[2 * node + 1];
            double *restrict re = moment_re + node * size, *restrict im = moment_im + node * size;
            const int64_t first = node_child[node];
            double qabs = 0.0;
            memset(re, 0, sizeof(double) * (size_t)size);
            memset(im, 0, sizeof(double) * (size_t)size);
            if (first < 0) {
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
                        re[n] += total(pr);
                        im[n] += total(pi);
                        const vec next = pr * ux - pi * uy;
                        pi = pr * uy + pi * ux;
                        pr = next;
                    }
                }
            } else {
                for (int64_t child = first; child < first + 4; child++) {
                    qabs += node_qabs[child];
                    if (node_end[child] == node_start[child]) continue;
                    const double sx = node_center[2 * child] - cx;
                    const double sy = node_center[2 * child + 1] - cy;
                    const double *restrict ar = moment_re + child * size;
                    const double *restrict ai = moment_im + child * size;
                    double pr[size], pi[size];
                    pr[0] = 1.0;
                    pi[0] = 0.0;
                    for (int64_t n = 1; n < size; n++) {
                        pr[n] = pr[n - 1] * sx - pi[n - 1] * sy;
                        pi[n] = pr[n - 1] * sy + pi[n - 1] * sx;
                    }
                    for (int64_t n = 0; n < size; n++) {
                        const double *c = binomial + n * columns;
                        double sum_re = 0.0, sum_im = 0.0;
                        for (int64_t m = 0; m <= n; m++) {
                            sum_re += c[m] * (ar[m] * pr[n - m] - ai[m] * pi[n - m]);
                            sum_im += c[m] * (ar[m] * pi[n - m] + ai[m] * pr[n - m]);
                        }
                        re[n] += sum_re;
                        im[n] += sum_im;
                    }
                }
            }
            node_qabs[node] = qabs;
        }
    }
}
