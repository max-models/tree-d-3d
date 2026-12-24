/* The C version of the `fmm_m2l_table_host` kernel: `fmm_m2l_table_host_pyccel.py` holds the
 * reference and the arguments. The rows of the tables are padded to whole vectors, so a
 * cell's sums stay in registers over all of its partners. */
#include "../host.h"

/* The sums of one cell: `b` (real, then imaginary) from `n` partners, `W` vectors a row. */
#define CELL(W)                                                                             \
    static void cell_##W(const double *restrict tables, const double *restrict moments,     \
                         int64_t size, const int64_t *restrict sources,                     \
                         const int64_t *restrict classes, int64_t n, double *restrict b) {  \
        vec re[W], im[W];                                                                   \
        for (int i = 0; i < W; i++) re[i] = im[i] = splat(0.0);                             \
        for (int64_t e = 0; e < n; e++) {                                                   \
            const double *table = tables + classes[e] * size * 2 * W * LANES;               \
            const double *a = moments + 2 * size * sources[e];                              \
            for (int64_t k = 0; k < size; k++, table += 2 * W * LANES) {                    \
                const vec ar = splat(a[2 * k]), ai = splat(a[2 * k + 1]);                   \
                for (int i = 0; i < W; i++) {                                               \
                    const vec tr = load(table + i * LANES);                                 \
                    const vec ti = load(table + (W + i) * LANES);                           \
                    re[i] += tr * ar;                                                       \
                    im[i] += tr * ai;                                                       \
                    re[i] -= ti * ai;                                                       \
                    im[i] += ti * ar;                                                       \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        for (int i = 0; i < W; i++) {                                                       \
            store(b + i * LANES, re[i]);                                                    \
            store(b + (W + i) * LANES, im[i]);                                              \
        }                                                                                   \
    }
CELL(1)
CELL(2)
CELL(3)
CELL(4)
CELL(5)
CELL(6)
CELL(7)
CELL(8)
CELL(9)
typedef void (*Cell)(const double *restrict, const double *restrict, int64_t,
                     const int64_t *restrict, const int64_t *restrict, int64_t,
                     double *restrict);
static const Cell CELLS[] = {cell_1, cell_2, cell_3, cell_4, cell_5,
                             cell_6, cell_7, cell_8, cell_9};
#define MAX_SIZE (9 * LANES)

void fmm_m2l_table_host(int64_t *row_start, const int64_t *row_start_shape, int64_t *sources,
                        const int64_t *sources_shape, int64_t *edge_class,
                        const int64_t *edge_class_shape, double *table_re,
                        const int64_t *table_re_shape, double *table_im,
                        const int64_t *table_im_shape, double *radius,
                        const int64_t *radius_shape, double *moment_re,
                        const int64_t *moment_re_shape, double *moment_im,
                        const int64_t *moment_im_shape, double *local_re,
                        const int64_t *local_re_shape, double *local_im,
                        const int64_t *local_im_shape) {
    const int64_t size = moment_re_shape[1], nodes = row_start_shape[0] - 1;
    const int64_t classes = table_re_shape[0], width = round_up(size);
    if (size > MAX_SIZE) abort(); /* MAX_ORDER of the tree is 64 */
    const Cell cell = CELLS[width / LANES - 1];
    double *tables = aligned_alloc(64, sizeof(double) * (size_t)(2 * classes * size * width + 8));
    double *moments = aligned_alloc(64, sizeof(double) * (size_t)round_up(2 * nodes * size));
#pragma omp parallel
    {
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < classes; c++)
            for (int64_t k = 0; k < size; k++) {
                double *row = tables + (c * size + k) * 2 * width;
                memset(row, 0, sizeof(double) * (size_t)(2 * width));
                memcpy(row, table_re + (c * size + k) * size, sizeof(double) * (size_t)size);
                memcpy(row + width, table_im + (c * size + k) * size,
                       sizeof(double) * (size_t)size);
            }
        /* moments in units of the powers of their cell's circumradius */
#pragma omp for schedule(static)
        for (int64_t n = 0; n < nodes; n++) {
            const double shrink = 1.0 / radius[n];
            double scale = 1.0;
            for (int64_t k = 0; k < size; k++, scale *= shrink) {
                moments[2 * (n * size + k)] = moment_re[n * size + k] * scale;
                moments[2 * (n * size + k) + 1] = moment_im[n * size + k] * scale;
            }
        }
#pragma omp for schedule(dynamic, 64)
        for (int64_t n = 0; n < nodes; n++) {
            const int64_t first = row_start[n], count = row_start[n + 1] - first;
            if (!count) continue;
            double b[2 * MAX_SIZE];
            cell(tables, moments, size, sources + first, edge_class + first, count, b);
            double charge = 0.0;
            for (int64_t e = 0; e < count; e++) charge += moment_re[sources[first + e] * size];
            b[0] += charge * log(radius[n]);
            const double shrink = 1.0 / radius[n];
            double scale = 1.0;
            for (int64_t l = 0; l < size; l++, scale *= shrink) {
                local_re[n * size + l] += b[l] * scale;
                local_im[n * size + l] += b[width + l] * scale;
            }
        }
    }
    free(tables);
    free(moments);
}
