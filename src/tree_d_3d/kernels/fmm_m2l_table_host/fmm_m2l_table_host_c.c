/* The C version of the `fmm_m2l_table_host` kernel: `fmm_m2l_table_host_pyccel.py` holds the
 * reference and the arguments. The rows of the tables are padded to whole vectors, so a
 * cell's sums stay in registers over a partner; it sums its partners by mirror image. */
#include "../host.h"

/* The mirror images: the quarter turns, plus four if mirrored. */
enum { IMAGES = 8, MAX_WIDTH = 9 };

/* How an image changes the coefficients `k` (the same for every eight): where the real and
 * the imaginary part change places, and then their signs. */
typedef struct {
    veci swap, re, im;
} Phase;

/* `(-i)^(turn k)` times coefficient `k`, conjugated before or after that. */
static Phase phase(int64_t turn, int before, int after) {
    Phase p;
    for (int64_t k = 0; k < LANES; k++) {
        const int64_t quarter = turn * k % 4; /* (-i)^quarter */
        /* 1: (im, -re), 2: (-re, -im), 3: (-im, re) */
        int re = quarter >= 2, im = quarter == 1 || quarter == 2;
        if (before && quarter % 2) re = !re; /* the imaginary part is there */
        if (before && quarter % 2 == 0) im = !im;
        if (after) im = !im;
        p.swap[k] = quarter % 2 ? -1 : 0;
        p.re[k] = re ? INT64_MIN : 0;
        p.im[k] = im ? INT64_MIN : 0;
    }
    return p;
}

static inline void turned(const Phase *p, vec re, vec im, vec *to_re, vec *to_im) {
    const veci a = (veci)re, b = (veci)im;
    *to_re = (vec)(((a & ~p->swap) | (b & p->swap)) ^ p->re);
    *to_im = (vec)(((b & ~p->swap) | (a & p->swap)) ^ p->im);
}

typedef struct {
    const double *tables, *moments; /* per kind and coefficient, per cell: real, imaginary */
    const int64_t *image;
    int64_t size;
    Phase before[IMAGES], after[IMAGES];
} Translations;

/* The sums of one cell: `b` (real, then imaginary) from `n` partners, `W` vectors a row. */
#define CELL(W)                                                                             \
    static void cell_##W(const Translations *f, const int64_t *restrict sources,            \
                         const int64_t *restrict classes, int64_t n, double *restrict b) {  \
        vec sum[IMAGES][2 * W], from[2 * W], to[2 * W];                                     \
        int used[IMAGES] = {0};                                                             \
        for (int64_t e = 0; e < n; e++) {                                                   \
            const int64_t *image = f->image + 3 * classes[e];                               \
            const int64_t g = image[1] + 4 * image[2];                                      \
            const double *table = f->tables + image[0] * f->size * 2 * W * LANES;           \
            const double *moments = f->moments + 2 * W * LANES * sources[e];                \
            vec re[W], im[W];                                                               \
            _Pragma("GCC unroll 9") for (int i = 0; i < W; i++) {                           \
                turned(f->before + g, load(moments + i * LANES),                            \
                       load(moments + (W + i) * LANES), from + i, from + W + i);            \
                re[i] = used[g] ? sum[g][i] : splat(0.0);                                   \
                im[i] = used[g] ? sum[g][W + i] : splat(0.0);                               \
            }                                                                               \
            const double *a = (const double *)from;                                         \
            for (int64_t k = 0; k < f->size; k++, table += 2 * W * LANES) {                 \
                const vec ar = splat(a[k]), ai = splat(a[W * LANES + k]);                   \
                _Pragma("GCC unroll 9") for (int i = 0; i < W; i++) {                       \
                    const vec tr = load(table + i * LANES);                                 \
                    const vec ti = load(table + (W + i) * LANES);                           \
                    re[i] += tr * ar;                                                       \
                    im[i] += tr * ai;                                                       \
                    re[i] -= ti * ai;                                                       \
                    im[i] += ti * ar;                                                       \
                }                                                                           \
            }                                                                               \
            used[g] = 1;                                                                    \
            for (int i = 0; i < W; i++) sum[g][i] = re[i], sum[g][W + i] = im[i];           \
        }                                                                                   \
        for (int i = 0; i < 2 * W; i++) to[i] = splat(0.0);                                 \
        for (int g = 0; g < IMAGES; g++)                                                    \
            for (int i = 0; i < W && used[g]; i++) {                                        \
                vec re, im;                                                                 \
                turned(f->after + g, sum[g][i], sum[g][W + i], &re, &im);                   \
                to[i] += re;                                                                \
                to[W + i] += im;                                                            \
            }                                                                               \
        memcpy(b, to, sizeof to);                                                           \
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
typedef void (*Cell)(const Translations *, const int64_t *restrict, const int64_t *restrict,
                     int64_t, double *restrict);
static const Cell CELLS[MAX_WIDTH] = {cell_1, cell_2, cell_3, cell_4, cell_5,
                                      cell_6, cell_7, cell_8, cell_9};
#define MAX_SIZE (MAX_WIDTH * LANES)

void fmm_m2l_table_host(int64_t *row_start, const int64_t *row_start_shape, int64_t *sources,
                        const int64_t *sources_shape, int64_t *edge_class,
                        const int64_t *edge_class_shape, int64_t *image,
                        const int64_t *image_shape, double *table_re,
                        const int64_t *table_re_shape, double *table_im,
                        const int64_t *table_im_shape, double *radius,
                        const int64_t *radius_shape, double *moment_re,
                        const int64_t *moment_re_shape, double *moment_im,
                        const int64_t *moment_im_shape, double *local_re,
                        const int64_t *local_re_shape, double *local_im,
                        const int64_t *local_im_shape) {
    const int64_t size = moment_re_shape[1], nodes = row_start_shape[0] - 1;
    const int64_t kinds = table_re_shape[0], width = round_up(size);
    if (size > MAX_SIZE) abort(); /* MAX_ORDER of the tree is 64 */
    const Cell cell = CELLS[width / LANES - 1];
    double *tables = aligned_alloc(64, sizeof(double) * (size_t)(2 * kinds * size * width + 8));
    double *moments = aligned_alloc(64, sizeof(double) * (size_t)(2 * nodes * width + 8));
    Translations f = {.tables = tables, .moments = moments, .image = image, .size = size};
    for (int g = 0; g < IMAGES; g++) {
        f.before[g] = phase(g % 4, 0, g >= 4);
        f.after[g] = phase(g % 4, g >= 4, 0);
    }
#pragma omp parallel
    {
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < kinds; c++)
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
            double scale = 1.0, *to = moments + 2 * n * width;
            memset(to, 0, sizeof(double) * (size_t)(2 * width));
            for (int64_t k = 0; k < size; k++, scale *= shrink) {
                to[k] = moment_re[n * size + k] * scale;
                to[width + k] = moment_im[n * size + k] * scale;
            }
        }
#pragma omp for schedule(dynamic, 64)
        for (int64_t n = 0; n < nodes; n++) {
            const int64_t first = row_start[n], count = row_start[n + 1] - first;
            double b[2 * MAX_SIZE];
            cell(&f, sources + first, edge_class + first, count, b);
            double charge = 0.0;
            for (int64_t e = 0; e < count; e++) charge += moment_re[sources[first + e] * size];
            b[0] += charge * log(radius[n]);
            const double shrink = 1.0 / radius[n];
            double scale = 1.0;
            for (int64_t l = 0; l < size; l++, scale *= shrink) {
                local_re[n * size + l] = b[l] * scale;
                local_im[n * size + l] = b[width + l] * scale;
            }
        }
    }
    free(tables);
    free(moments);
}
