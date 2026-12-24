/* The C version of the `quadtree_build` kernel: `quadtree_build_pyccel.py` holds the reference
 * and the arguments. A round takes the splitting cells of a level down by up to three levels
 * at once: it counts their particles in the 4^k cells below, splits the cells from the counts,
 * and moves every particle once, from one buffer into the other. The cells are cut into pieces
 * that the threads count and move independently. The tree is the same. */
#include "../host.h"

typedef struct {
    double *x, *y;
    int64_t *perm;
} Run;

/* A piece of the particles of splitting cell `cell` (its place among them). */
typedef struct {
    int64_t cell, first, last;
} Piece;

/* The cell `depth` levels below the one at `(cx, cy)` that holds each particle: two bits per
 * level, 0..3 for upper left, upper right, lower left, lower right. */
static inline __attribute__((always_inline)) void
locate(const double *restrict x, const double *restrict y, int64_t n, double cx, double cy,
       double half, const int depth, unsigned char *restrict code) {
    for (int64_t k = 0; k < n; k++) {
        double px = cx, py = cy, h = half;
        int64_t path = 0;
        for (int d = 0; d < depth; d++) {
            const int64_t right = x[k] > px, low = y[k] < py;
            h *= 0.5;
            px += right ? h : -h;
            py += low ? -h : h;
            path = 4 * path + right + 2 * low;
        }
        code[k] = (unsigned char)path;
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
    const int64_t n = perm_shape[0], capacity = cursor_shape[0];
    const int64_t grain = n / (4 * threads()) + 4096;
    const Run home = {sorted_pos, sorted_pos + sorted_pos_shape[1], perm};
    const Run away = {new_sorted_pos, new_sorted_pos + new_sorted_pos_shape[1], new_perm};
    unsigned char *code = malloc((size_t)n + 1);
    /* per cell of a level: its splitting ancestor of the round and the path from there */
    int64_t *origin = malloc(sizeof *origin * (size_t)capacity);
    int64_t *path = malloc(sizeof *path * (size_t)capacity);
    int64_t *split = malloc(sizeof *split * (size_t)capacity);
    Piece *pieces = NULL;
    int64_t *counts = NULL, *below = NULL;
#pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; k++) perm[k] = k;
    node_start[0] = 0;
    node_end[0] = n;
    node_depth[0] = 0;
    levels[0] = 0;
    levels[1] = 1;
    int64_t n_levels = 1, lo = 0, hi = 1;
    sizes[2] = 0;
#define SPLITS(node)                                                                        \
    (node_end[node] - node_start[node] > leaf_capacity && node_depth[node] < max_depth)
    for (int round = 0;; round++) {
        const Run *from = round % 2 ? &away : &home, *to = round % 2 ? &home : &away;
        int64_t n_split = 0, inside = 0, n_pieces = 0;
        for (int64_t node = lo; node < hi; node++) {
            node_child[node] = -1;
            if (!SPLITS(node)) continue;
            split[n_split++] = node;
            inside += node_end[node] - node_start[node];
            n_pieces += (node_end[node] - node_start[node]) / grain + 1;
        }
        if (!n_split) break;
        int depth = 1;
        while (depth < 3 && depth < max_depth - node_depth[lo] &&
               inside > (leaf_capacity * n_split) << (2 * depth))
            depth++;
        const int64_t bins = 1 << (2 * depth);
        free(pieces);
        free(counts);
        free(below);
        pieces = malloc(sizeof *pieces * (size_t)n_pieces);
        counts = calloc((size_t)(n_pieces * bins), sizeof *counts);
        below = calloc((size_t)(n_split * (bins + 1)), sizeof *below);
        n_pieces = 0;
        for (int64_t c = 0; c < n_split; c++) {
            const int64_t start = node_start[split[c]], size = node_end[split[c]] - start;
            const int64_t parts = size / grain + 1;
            for (int64_t t = 0; t < parts; t++)
                pieces[n_pieces++] =
                    (Piece){c, start + size * t / parts, start + size * (t + 1) / parts};
        }
#pragma omp parallel for schedule(dynamic, 1 + n_pieces / 256) if (n > 4096)
        for (int64_t p = 0; p < n_pieces; p++) {
            const Piece piece = pieces[p];
            const int64_t node = split[piece.cell], first = piece.first;
            const int64_t size = piece.last - first;
            const double cx = node_center[2 * node], cy = node_center[2 * node + 1];
            const double *x = from->x + first, *y = from->y + first, half = node_half[node];
            if (depth == 1)
                locate(x, y, size, cx, cy, half, 1, code + first);
            else if (depth == 2)
                locate(x, y, size, cx, cy, half, 2, code + first);
            else
                locate(x, y, size, cx, cy, half, 3, code + first);
            int64_t *restrict bin = counts + p * bins;
            for (int64_t k = first; k < piece.last; k++) bin[code[k]]++;
        }
        /* below[c][b]: the particles of cell c before bin b */
        for (int64_t p = 0; p < n_pieces; p++)
            for (int64_t b = 0; b < bins; b++)
                below[pieces[p].cell * (bins + 1) + b + 1] += counts[p * bins + b];
        for (int64_t c = 0; c < n_split; c++) {
            int64_t *sum = below + c * (bins + 1);
            for (int64_t b = 0; b < bins; b++) sum[b + 1] += sum[b];
            origin[split[c]] = c;
            path[split[c]] = 0;
        }
        /* the cells of the round, level by level */
        const int64_t made = hi;
        for (int d = 0; d < depth && lo < hi; d++) {
            int64_t next = hi;
            const int64_t width = bins >> (2 * (d + 1)); /* bins in a child */
            for (int64_t node = lo; node < hi; node++) {
                node_child[node] = -1;
                if (!SPLITS(node)) continue;
                if (next + 4 > capacity) {
                    sizes[2] = 1;
                    goto done;
                }
                node_child[node] = next;
                const double half = 0.5 * node_half[node];
                const int64_t c = origin[node], start = node_start[split[c]];
                const int64_t *sum = below + c * (bins + 1);
                for (int64_t q = 0; q < 4; q++) {
                    const int64_t child = next + q, at = 4 * path[node] + q;
                    node_half[child] = half;
                    node_depth[child] = node_depth[node] + 1;
                    node_center[2 * child] = node_center[2 * node] + (q % 2 ? half : -half);
                    node_center[2 * child + 1] =
                        node_center[2 * node + 1] + (q < 2 ? half : -half);
                    node_start[child] = start + sum[at * width];
                    node_end[child] = start + sum[(at + 1) * width];
                    node_child[child] = -1;
                    origin[child] = c;
                    path[child] = at;
                }
                next += 4;
            }
            if (next == hi) { /* nothing splits any more */
                lo = hi;
                break;
            }
            lo = hi;
            hi = next;
            levels[++n_levels] = hi;
        }
        /* The bins of a leaf above the last level are one, so that its particles keep their
         * order: `below` becomes the bin that every bin counts for. */
        for (int64_t c = 0; c < n_split; c++)
            for (int64_t b = 0; b < bins; b++) below[c * (bins + 1) + b] = b;
        for (int64_t node = made; node < lo; node++) {
            if (node_child[node] >= 0) continue;
            const int64_t width = bins >> (2 * (node_depth[node] - node_depth[split[0]]));
            int64_t *bin = below + origin[node] * (bins + 1) + path[node] * width;
            for (int64_t b = 0; b < width; b++) bin[b] = path[node] * width;
        }
        /* from counts to the slots where every piece writes */
        for (int64_t p = 0, q; p < n_pieces; p = q) {
            const int64_t c = pieces[p].cell, *bin = below + c * (bins + 1);
            for (q = p; q < n_pieces && pieces[q].cell == c; q++)
                for (int64_t b = 0; b < bins; b++)
                    if (bin[b] != b) counts[q * bins + bin[b]] += counts[q * bins + b];
            int64_t slot = node_start[split[c]];
            for (int64_t b = 0; b < bins; b++) {
                if (bin[b] != b) continue;
                for (int64_t t = p; t < q; t++) {
                    const int64_t size = counts[t * bins + b];
                    counts[t * bins + b] = slot;
                    slot += size;
                }
            }
        }
#pragma omp parallel if (n > 4096)
        {
#pragma omp for schedule(dynamic, 1 + n_pieces / 256)
            for (int64_t p = 0; p < n_pieces; p++) {
                const int64_t *restrict bin = below + pieces[p].cell * (bins + 1);
                int64_t *restrict slots = counts + p * bins;
                for (int64_t k = pieces[p].first; k < pieces[p].last; k++) {
                    const int64_t slot = slots[bin[code[k]]]++;
                    to->x[slot] = from->x[k];
                    to->y[slot] = from->y[k];
                    to->perm[slot] = from->perm[k];
                }
            }
            if (to == &away) /* the finished leaves belong in the output arrays */
#pragma omp for schedule(static)
                for (int64_t node = made; node < hi; node++) {
                    const int64_t start = node_start[node];
                    const size_t size = (size_t)(node_end[node] - start);
                    if (!size || node_child[node] >= 0 || SPLITS(node)) continue;
                    memcpy(home.x + start, away.x + start, size * sizeof(double));
                    memcpy(home.y + start, away.y + start, size * sizeof(double));
                    memcpy(perm + start, new_perm + start, size * sizeof(int64_t));
                }
        }
    }
    sizes[0] = hi;
    sizes[1] = n_levels;
done:
    free(code);
    free(origin);
    free(path);
    free(split);
    free(pieces);
    free(counts);
    free(below);
}
