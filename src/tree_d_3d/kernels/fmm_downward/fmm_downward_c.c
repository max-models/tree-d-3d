/* The C version of the `fmm_downward` kernel: `fmm_downward_pyccel.py` holds the reference and
 * the arguments. The children of two cells are shifted to together. */
#include "../host.h"

void fmm_downward(int64_t first_node, int64_t last_node, double *node_center,
                  const int64_t *node_center_shape, int64_t *node_child,
                  const int64_t *node_child_shape, double *binomial,
                  const int64_t *binomial_shape, double *power_re,
                  const int64_t *power_re_shape, double *power_im,
                  const int64_t *power_im_shape, double *local_re,
                  const int64_t *local_re_shape, double *local_im,
                  const int64_t *local_im_shape) {
    const int64_t size = local_re_shape[1];
    int64_t *parents = malloc(sizeof *parents * (size_t)(last_node - first_node + 1));
    const int64_t n_parents = splitting(node_child, first_node, last_node, parents);
#pragma omp parallel for schedule(static) if (n_parents > 16)
    for (int64_t p = 0; p < n_parents; p += 2) {
        const int64_t first = node_child[parents[p]];
        const int64_t n_children = p + 1 < n_parents ? 8 : 4;
        vec br[size], bi[size], sx = splat(0.0), sy = sx;
        for (int64_t c = 0; c < n_children; c++) {
            const int64_t parent = parents[p + c / 4];
            sx[c] = node_center[2 * (first + c)] - node_center[2 * parent];
            sy[c] = node_center[2 * (first + c) + 1] - node_center[2 * parent + 1];
        }
        const int64_t a = parents[p] * size;
        const int64_t b = parents[n_children == 8 ? p + 1 : p] * size;
        for (int64_t l = 0; l < size; l++) {
            const double ar = local_re[a + l], cr = local_re[b + l];
            const double ai = local_im[a + l], ci = local_im[b + l];
            br[l] = (vec){ar, ar, ar, ar, cr, cr, cr, cr};
            bi[l] = (vec){ai, ai, ai, ai, ci, ci, ci, ci};
        }
        for (int64_t i = 0; i + 1 < size; i++)
            for (int64_t l = size - 2; l >= i; l--) {
                br[l] += sx * br[l + 1] - sy * bi[l + 1];
                bi[l] += sx * bi[l + 1] + sy * br[l + 1];
            }
        for (int64_t c = 0; c < n_children; c++)
            for (int64_t l = 0; l < size; l++) {
                local_re[(first + c) * size + l] += br[l][c];
                local_im[(first + c) * size + l] += bi[l][c];
            }
    }
    free(parents);
}
