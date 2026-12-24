/* The C version of the `quadtree_build` kernel: `quadtree_build_pyccel.py` holds the reference
 * and the arguments. Every splitting cell sorts its own run of particles from one buffer into
 * the other, so the cells of a level are independent; the first cells, which hold most of the
 * particles, are sorted by all threads together. The tree is the same. */
#include "../host.h"

typedef struct {
    double *x, *y;
    int64_t *perm;
} Run;

/* The quadrant of a particle: 0..3 for upper left, upper right, lower left, lower right */
static inline int64_t quadrant_of(double x, double y, double cx, double cy) {
    return (x > cx) + 2 * (y < cy);
}

static inline void count(const Run *from, int64_t lo, int64_t hi, const double *c, int64_t *n) {
    int64_t right = 0, low = 0, both = 0;
    for (int64_t k = lo; k < hi; k++) {
        const int64_t r = from->x[k] > c[0], l = from->y[k] < c[1];
        right += r;
        low += l;
        both += r & l;
    }
    n[0] = hi - lo - right - low + both;
    n[1] = right - both;
    n[2] = low - both;
    n[3] = both;
}

static inline void place(const Run *from, const Run *to, int64_t lo, int64_t hi,
                         const double *c, int64_t *cursor) {
    for (int64_t k = lo; k < hi; k++) {
        const double x = from->x[k], y = from->y[k];
        const int64_t slot = cursor[quadrant_of(x, y, c[0], c[1])]++;
        to->x[slot] = x;
        to->y[slot] = y;
        to->perm[slot] = from->perm[k];
    }
}

void quadtree_build(double *sorted_pos, const int64_t *sorted_pos_shape, int64_t leaf_capacity,
                    int64_t max_depth, double *node_center, const int64_t *node_center_shape,
                    double *node_half, const int64_t *node_half_shape, int64_t *node_start,
                    const int64_t *node_start_shape, int64_t *node_end,
                    const int64_t *node_end_shape, int64_t *node_child,
                    const int64_t *node_child_shape, int64_t *node_depth,
                    const int64_t *node_depth_shape, int64_t *perm, const int64_t *perm_shape,
                    int64_t *levels, const int64_t *levels_shape, int64_t *slot_node,
                    const int64_t *slot_node_shape, int64_t *quadrant,
                    const int64_t *quadrant_shape, int64_t *cursor,
                    const int64_t *cursor_shape, double *new_sorted_pos,
                    const int64_t *new_sorted_pos_shape, int64_t *new_perm,
                    const int64_t *new_perm_shape, int64_t *new_slot_node,
                    const int64_t *new_slot_node_shape, int64_t *sizes,
                    const int64_t *sizes_shape) {
    const int64_t n = perm_shape[0], capacity = cursor_shape[0], parts = threads();
    const int64_t large = parts > 1 ? n / (2 * parts) + 4096 : n + 1;
    const Run home = {sorted_pos, sorted_pos + sorted_pos_shape[1], perm};
    const Run away = {new_sorted_pos, new_sorted_pos + new_sorted_pos_shape[1], new_perm};
    int64_t(*pieces)[4] = malloc(sizeof *pieces * (size_t)parts);
#pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; k++) perm[k] = k;
    node_start[0] = 0;
    node_end[0] = n;
    node_depth[0] = 0;
    levels[0] = 0;
    levels[1] = 1;
    int64_t n_levels = 1, lo = 0, hi = 1;
    sizes[2] = 0;
    while (1) {
        const Run *from = n_levels % 2 ? &home : &away, *to = n_levels % 2 ? &away : &home;
        int64_t next = hi;
        for (int64_t node = lo; node < hi; node++) {
            if (node_end[node] - node_start[node] <= leaf_capacity ||
                node_depth[node] >= max_depth) {
                node_child[node] = -1;
                continue;
            }
            if (next + 4 > capacity) {
                sizes[2] = 1;
                free(pieces);
                return;
            }
            node_child[node] = next;
            const double half = 0.5 * node_half[node];
            for (int64_t c = 0; c < 4; c++) {
                node_half[next + c] = half;
                node_depth[next + c] = node_depth[node] + 1;
                node_center[2 * (next + c)] = node_center[2 * node] + (c % 2 ? half : -half);
                node_center[2 * (next + c) + 1] =
                    node_center[2 * node + 1] + (c < 2 ? half : -half);
            }
            next += 4;
        }
        for (int64_t node = lo; node < hi; node++) {
            const int64_t start = node_start[node], size = node_end[node] - start;
            if (node_child[node] < 0 || size < large) continue;
            const double *c = node_center + 2 * node;
#pragma omp parallel for schedule(static, 1)
            for (int64_t t = 0; t < parts; t++)
                count(from, start + size * t / parts, start + size * (t + 1) / parts, c,
                      pieces[t]);
            int64_t slot = start;
            for (int64_t q = 0; q < 4; q++) {
                node_start[node_child[node] + q] = slot;
                for (int64_t t = 0; t < parts; t++) {
                    const int64_t piece = pieces[t][q];
                    pieces[t][q] = slot;
                    slot += piece;
                }
                node_end[node_child[node] + q] = slot;
            }
#pragma omp parallel for schedule(static, 1)
            for (int64_t t = 0; t < parts; t++)
                place(from, to, start + size * t / parts, start + size * (t + 1) / parts, c,
                      pieces[t]);
        }
#pragma omp parallel for schedule(dynamic, 16) if (n > 4096)
        for (int64_t node = lo; node < hi; node++) {
            const int64_t start = node_start[node], end = node_end[node];
            if (node_child[node] < 0) {
                if (from == &away) { /* a finished leaf ends up in the output arrays */
                    const size_t size = (size_t)(end - start);
                    memcpy(home.x + start, away.x + start, size * sizeof(double));
                    memcpy(home.y + start, away.y + start, size * sizeof(double));
                    memcpy(perm + start, new_perm + start, size * sizeof(int64_t));
                }
                continue;
            }
            if (end - start >= large) continue;
            int64_t slots[4], slot = start;
            count(from, start, end, node_center + 2 * node, slots);
            for (int64_t q = 0; q < 4; q++) {
                const int64_t size = slots[q];
                node_start[node_child[node] + q] = slots[q] = slot;
                node_end[node_child[node] + q] = slot += size;
            }
            place(from, to, start, end, node_center + 2 * node, slots);
        }
        if (next == hi) break;
        lo = hi;
        hi = next;
        levels[++n_levels] = hi;
    }
    sizes[0] = hi;
    sizes[1] = n_levels;
    free(pieces);
}
