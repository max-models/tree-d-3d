// The C++ version of the `m2l_classes` kernel: `m2l_classes_pyccel.py` holds the reference and the
// arguments. Every thread numbers the classes of its run of cells; merged in the order of the
// runs they are numbered as in the serial version.
#include "../host.hpp"

// The number of class `key`, added to `classes` (`*n` of them) if new; -1 when full.
static inline int64_t number(const int64_t key[3], int64_t *__restrict slots, int64_t mask,
                             int64_t *__restrict classes, int64_t *n, int64_t limit) {
    int64_t slot = (key[1] * 73856093 + key[2] * 19349663 + key[0] * 83492791) & mask;
    for (; slots[slot] >= 0; slot = (slot + 1) & mask) {
        const int64_t *c = classes + 3 * slots[slot];
        if (c[0] == key[0] && c[1] == key[1] && c[2] == key[2]) return slots[slot];
    }
    if (*n == limit) return -1;
    memcpy(classes + 3 * *n, key, 3 * sizeof *key);
    slots[slot] = *n;
    return (*n)++;
}

extern "C" void m2l_classes(
    int64_t *row_start, const int64_t *row_start_shape, int64_t *sources,
    const int64_t *sources_shape, double *center, const int64_t *center_shape, double *half,
    const int64_t *half_shape, int64_t *depth, const int64_t *depth_shape, int64_t *slots,
    const int64_t *slots_shape, int64_t *edge_class, const int64_t *edge_class_shape,
    int64_t *classes, const int64_t *classes_shape, int64_t *counts,
    const int64_t *counts_shape) {
    const int64_t nodes = row_start_shape[0] - 1, mask = slots_shape[0] - 1;
    const int64_t half_slots = slots_shape[0] / 2;
    const int64_t limit = classes_shape[0] < half_slots ? classes_shape[0] : half_slots;
    const int64_t edges = row_start[nodes], parts = edges < 20000 ? 1 : threads();
    int64_t *mine = allocate<int64_t>(parts * (4 * limit + mask + 1) + 1);
    int64_t *found = zeros<int64_t>(parts);
    int64_t *cells = allocate<int64_t>(parts + 1);
    int full = 0;
    cells[0] = 0;
    for (int64_t t = 1; t <= parts; t++) {
        cells[t] = cells[t - 1];
        while (cells[t] < nodes && row_start[cells[t]] < edges * t / parts) cells[t]++;
    }
    cells[parts] = nodes;
    // per thread: its hash table, its classes and their final numbers
    const auto table_of = [=](int64_t t) { return mine + t * (4 * limit + mask + 1); };
    const auto classes_of = [=](int64_t t) { return table_of(t) + mask + 1; };
    const auto numbers_of = [=](int64_t t) { return classes_of(t) + 3 * limit; };
#pragma omp parallel for schedule(static, 1) reduction(| : full) if (parts > 1)
    for (int64_t t = 0; t < parts; t++) {
        // once per thread: per edge the captures would be read again (a quarter of the time)
        int64_t *const table = table_of(t), *const own = classes_of(t);
        memset(table, -1, sizeof *mine * (size_t)(mask + 1));
        for (int64_t dst = cells[t]; dst < cells[t + 1] && !full; dst++)
            for (int64_t e = row_start[dst]; e < row_start[dst + 1]; e++) {
                const int64_t src = sources[e];
                const double h = half[src] < half[dst] ? half[src] : half[dst];
                const double dx = center[2 * dst] - center[2 * src];
                const double dy = center[2 * dst + 1] - center[2 * src + 1];
                const int64_t key[3] = {depth[src] - depth[dst],
                                        (int64_t)floor(dx / h + 0.5),
                                        (int64_t)floor(dy / h + 0.5)};
                edge_class[e] = number(key, table, mask, own, &found[t], limit);
                if (edge_class[e] < 0) {
                    full = 1;
                    break;
                }
            }
    }
    int64_t n = 0;
    for (int64_t t = 0; t < parts && !full; t++)
        for (int64_t c = 0; c < found[t] && !full; c++) {
            numbers_of(t)[c] = number(classes_of(t) + 3 * c, slots, mask, classes, &n, limit);
            full = numbers_of(t)[c] < 0;
        }
    if (full) {
        counts[1] = 1;
    } else {
        counts[0] = n;
#pragma omp parallel for schedule(static, 1) if (parts > 1)
        for (int64_t t = 1; t < parts; t++) {
            const int64_t *const numbers = numbers_of(t);
            for (int64_t e = row_start[cells[t]]; e < row_start[cells[t + 1]]; e++)
                edge_class[e] = numbers[edge_class[e]];
        }
    }
    free(mine);
    free(found);
    free(cells);
}
