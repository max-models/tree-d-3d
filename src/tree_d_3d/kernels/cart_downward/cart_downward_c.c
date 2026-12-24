/* The C version of the `cart_downward` kernel: `cart_downward_pyccel.py` holds the reference
 * and the arguments. The children of two cells are shifted to together. */
#include "../host.h"

void cart_downward(int64_t *levels, const int64_t *levels_shape, double *node_center,
                   const int64_t *node_center_shape, int64_t *node_child,
                   const int64_t *node_child_shape, int64_t *mono_parent,
                   const int64_t *mono_parent_shape, int64_t *mono_dir,
                   const int64_t *mono_dir_shape, int64_t *shift, const int64_t *shift_shape,
                   double *shift_coef, const int64_t *shift_coef_shape, double *local,
                   const int64_t *local_shape) {
    const int64_t size = local_shape[1], terms = shift_shape[0];
    int64_t *parents = malloc(sizeof *parents * (size_t)(levels[levels_shape[0] - 1] + 1));
    for (int64_t level = 0; level < levels_shape[0] - 2; level++) {
        const int64_t n_parents =
            splitting(node_child, levels[level], levels[level + 1], parents);
#pragma omp parallel for schedule(static) if (n_parents > 16)
        for (int64_t p = 0; p < n_parents; p += 2) {
            const int64_t first = node_child[parents[p]];
            const int64_t n_children = p + 1 < n_parents ? 8 : 4;
            const double *a = local + parents[p] * size;
            const double *b = local + parents[n_children == 8 ? p + 1 : p] * size;
            vec mono[size], sum[size], from[size], u[2] = {splat(0.0), splat(0.0)};
            for (int64_t c = 0; c < n_children; c++)
                for (int axis = 0; axis < 2; axis++)
                    u[axis][c] = node_center[2 * (first + c) + axis] -
                                 node_center[2 * parents[p + c / 4] + axis];
            mono[0] = splat(1.0);
            for (int64_t i = 0; i < size; i++) {
                from[i] = (vec){a[i], a[i], a[i], a[i], b[i], b[i], b[i], b[i]};
                sum[i] = splat(0.0);
                if (i) mono[i] = mono[mono_parent[i]] * u[mono_dir[i] != 0];
            }
            for (int64_t t = 0; t < terms; t++)
                sum[shift[3 * t + 1]] +=
                    shift_coef[t] * from[shift[3 * t]] * mono[shift[3 * t + 2]];
            for (int64_t c = 0; c < n_children; c++)
                for (int64_t i = 0; i < size; i++) local[(first + c) * size + i] += sum[i][c];
        }
    }
    free(parents);
}
