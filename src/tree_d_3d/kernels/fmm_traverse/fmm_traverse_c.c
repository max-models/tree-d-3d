/* The C version of the `fmm_traverse` kernel: `fmm_traverse_pyccel.py` holds the reference and
 * the arguments. Every thread sorts out its run of the frontier, counts, and then writes at
 * its offsets, so the lists have the serial order. */
#include "../host.h"

enum { SKIP, SELF, SPLIT_SELF, FAR, NEAR, SPLIT_A, SPLIT_B };

void fmm_traverse(double *node_center, const int64_t *node_center_shape, double *node_half,
                  const int64_t *node_half_shape, int64_t *node_start,
                  const int64_t *node_start_shape, int64_t *node_end,
                  const int64_t *node_end_shape, int64_t *node_child,
                  const int64_t *node_child_shape, double theta, int64_t *frontier,
                  const int64_t *frontier_shape, int64_t n_frontier, int64_t *next_frontier,
                  const int64_t *next_frontier_shape, int64_t *m2l, const int64_t *m2l_shape,
                  int64_t *p2p, const int64_t *p2p_shape, int64_t *counts,
                  const int64_t *counts_shape) {
    const int64_t parts = n_frontier < 2000 ? 1 : threads();
    unsigned char *kind = malloc((size_t)n_frontier + 1);
    int64_t(*found)[3] = calloc((size_t)parts, sizeof *found);
#pragma omp parallel for schedule(static, 1) if (parts > 1)
    for (int64_t t = 0; t < parts; t++) {
        int64_t far = 0, near = 0, next = 0;
        for (int64_t k = n_frontier * t / parts; k < n_frontier * (t + 1) / parts; k++) {
            const int64_t a = frontier[2 * k], b = frontier[2 * k + 1];
            const int leaf_a = node_child[a] < 0, leaf_b = node_child[b] < 0;
            if (node_end[a] == node_start[a] || node_end[b] == node_start[b]) {
                kind[k] = SKIP;
            } else if (a == b) {
                kind[k] = leaf_a ? SELF : SPLIT_SELF;
                near += leaf_a;
                next += leaf_a ? 0 : 10;
            } else {
                const double dx = node_center[2 * a] - node_center[2 * b];
                const double dy = node_center[2 * a + 1] - node_center[2 * b + 1];
                const double radii = sqrt(2.0) * (node_half[a] + node_half[b]);
                if (radii < theta * sqrt(dx * dx + dy * dy)) {
                    kind[k] = FAR;
                    far++;
                } else if (leaf_a && leaf_b) {
                    kind[k] = NEAR;
                    near++;
                } else {
                    kind[k] = leaf_b || (!leaf_a && node_half[a] >= node_half[b]) ? SPLIT_A
                                                                                  : SPLIT_B;
                    next += 4;
                }
            }
        }
        found[t][0] = far;
        found[t][1] = near;
        found[t][2] = next;
    }
    for (int64_t t = 0; t < parts; t++)
        for (int i = 0; i < 3; i++) {
            const int64_t size = found[t][i];
            found[t][i] = counts[i];
            counts[i] += size;
        }
    if (counts[0] > m2l_shape[0] || counts[1] > p2p_shape[0] ||
        counts[2] > next_frontier_shape[0]) {
        counts[3] = -1; /* the counts are the sizes needed; the caller starts again */
        free(kind);
        free(found);
        return;
    }
#pragma omp parallel for schedule(static, 1) if (parts > 1)
    for (int64_t t = 0; t < parts; t++) {
        int64_t *far = m2l + 2 * found[t][0], *near = p2p + 2 * found[t][1];
        int64_t *next = next_frontier + 2 * found[t][2];
        for (int64_t k = n_frontier * t / parts; k < n_frontier * (t + 1) / parts; k++) {
            const int64_t a = frontier[2 * k], b = frontier[2 * k + 1];
            switch (kind[k]) {
            case FAR:
                *far++ = a;
                *far++ = b;
                break;
            case SELF:
            case NEAR:
                *near++ = a;
                *near++ = b;
                break;
            case SPLIT_SELF:
                for (int c = 0; c < 4; c++)
                    for (int d = c; d < 4; d++) {
                        *next++ = node_child[a] + c;
                        *next++ = node_child[a] + d;
                    }
                break;
            case SPLIT_A:
                for (int c = 0; c < 4; c++) {
                    *next++ = node_child[a] + c;
                    *next++ = b;
                }
                break;
            case SPLIT_B:
                for (int c = 0; c < 4; c++) {
                    *next++ = a;
                    *next++ = node_child[b] + c;
                }
                break;
            default:
                break;
            }
        }
    }
    free(kind);
    free(found);
}
