/* The C version of the `cart_m2l_table_host` kernel: `cart_m2l_table_host_pyccel.py` holds the
 * reference and the arguments. Every class and depth in use gets its matrix, a column per
 * moment; a cell sums the columns of four partners side by side. */
#include "../host.h"

/* The matrices `todo[:8]` (class, depth of the destination): the rows of a column are padded
 * to `stride`. */
static void tabulate(const int64_t *todo, int64_t count, const int64_t *classes,
                     double root_half, double eps2, int64_t size, int64_t stride,
                     const int64_t *ex, const int64_t *ey, const int64_t *rec,
                     const int64_t *m2l, int64_t terms, const double *m2l_coef, double *tables) {
    vec tx = splat(0.0), ty = tx, coef[size];
    for (int64_t i = 0; i < LANES; i++) {
        const int64_t *kind = classes + 3 * todo[2 * (i < count ? i : 0)];
        const int64_t down = todo[2 * (i < count ? i : 0) + 1] + (kind[0] > 0 ? kind[0] : 0);
        const double h = ldexp(root_half, -(int)down);
        tx[i] = (double)kind[1] * h;
        ty[i] = (double)kind[2] * h;
    }
    const vec inv = inverse_sqrt(tx * tx + ty * ty + eps2, 0), inv2 = inv * inv;
    coef[0] = inv;
    for (int64_t i = 1; i < size; i++) {
        const double n = (double)(ex[i] + ey[i]);
        const int64_t *from = rec + 4 * i;
        vec s = splat(0.0), t = s;
        if (from[0] >= 0) s += tx * coef[from[0]];
        if (from[1] >= 0) s += ty * coef[from[1]];
        if (from[2] >= 0) t += coef[from[2]];
        if (from[3] >= 0) t += coef[from[3]];
        coef[i] = (s * (-(2.0 * n - 1.0) / n) + t * (-(n - 1.0) / n)) * inv2;
    }
    memset(tables, 0, sizeof(double) * (size_t)(count * size * stride));
    for (int64_t t = 0; t < terms; t++) {
        const vec value = m2l_coef[t] * coef[m2l[3 * t + 2]];
        for (int64_t i = 0; i < count; i++)
            tables[(i * size + m2l[3 * t + 1]) * stride + m2l[3 * t]] = value[i];
    }
}

/* The expansion of one cell, `width` vectors long, from `n` partners; column `a` of a matrix
 * has `rows[a]` vectors that are not zero. */
static inline __attribute__((always_inline)) void
cell(const double *const *tables, const double *const *moments, int64_t n, const int64_t *rows,
     int64_t size, const int64_t width, double *out) {
    vec sum[4][width];
    for (int k = 0; k < 4; k++)
        for (int64_t i = 0; i < width; i++) sum[k][i] = splat(0.0);
    int64_t e = 0;
    for (; e + 4 <= n; e += 4)
        for (int64_t a = 0; a < size; a++)
            for (int64_t i = 0; i < rows[a]; i++)
#pragma GCC unroll 4
                for (int k = 0; k < 4; k++)
                    sum[k][i] += moments[e + k][a] * load(tables[e + k] + (a * width + i) * LANES);
    for (; e < n; e++)
        for (int64_t a = 0; a < size; a++)
            for (int64_t i = 0; i < rows[a]; i++)
                sum[0][i] += moments[e][a] * load(tables[e] + (a * width + i) * LANES);
    double all[width * LANES];
    for (int64_t i = 0; i < width; i++)
        store(all + i * LANES, (sum[0][i] + sum[1][i]) + (sum[2][i] + sum[3][i]));
    memcpy(out, all, sizeof(double) * (size_t)size);
}

void cart_m2l_table_host(int64_t *row_start, const int64_t *row_start_shape, int64_t *sources,
                         const int64_t *sources_shape, int64_t *edge_class,
                         const int64_t *edge_class_shape, int64_t *classes,
                         const int64_t *classes_shape, int64_t *depth,
                         const int64_t *depth_shape, double root_half, double *moments,
                         const int64_t *moments_shape, double softening, int64_t *ex,
                         const int64_t *ex_shape, int64_t *ey, const int64_t *ey_shape,
                         int64_t *rec, const int64_t *rec_shape, int64_t *m2l,
                         const int64_t *m2l_shape, double *m2l_coef,
                         const int64_t *m2l_coef_shape, double *local,
                         const int64_t *local_shape) {
    const int64_t size = moments_shape[1], terms = m2l_shape[0];
    const int64_t nodes = row_start_shape[0] - 1, kinds = classes_shape[0];
    const int64_t width = round_up(size) / LANES, stride = width * LANES;
    int64_t depths = 0, partners = 0, count = 0, rows[size];
    for (int64_t n = 0; n < nodes; n++) {
        if (depth[n] >= depths) depths = depth[n] + 1;
        if (row_start[n + 1] - row_start[n] > partners) partners = row_start[n + 1] - row_start[n];
    }
    for (int64_t a = 0; a < size; a++) rows[a] = 0;
    for (int64_t t = 0; t < terms; t++) {
        const int64_t need = m2l[3 * t] / LANES + 1, a = m2l[3 * t + 1];
        if (need > rows[a]) rows[a] = need;
    }
    char *used = calloc((size_t)(depths * kinds + 1), 1);
    int64_t *number = malloc(sizeof *number * (size_t)(depths * kinds + 1));
    int64_t *todo = malloc(sizeof *todo * (size_t)(2 * depths * kinds + 1));
    double *tables = NULL;
#pragma omp parallel
    {
        const double **from = malloc(sizeof *from * (size_t)(partners + 1));
        const double **with = malloc(sizeof *with * (size_t)(partners + 1));
#pragma omp for schedule(static)
        for (int64_t n = 0; n < nodes; n++)
            for (int64_t e = row_start[n]; e < row_start[n + 1]; e++) {
                char *flag = used + depth[n] * kinds + edge_class[e];
                if (!__atomic_load_n(flag, __ATOMIC_RELAXED))
                    __atomic_store_n(flag, 1, __ATOMIC_RELAXED);
            }
#pragma omp single
        {
            for (int64_t i = 0; i < depths * kinds; i++)
                if (used[i]) {
                    todo[2 * count] = i % kinds;
                    todo[2 * count + 1] = i / kinds;
                    number[i] = count++;
                }
            tables = aligned_alloc(64, sizeof(double) * (size_t)(count * size * stride + LANES));
        }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < count; i += LANES)
            tabulate(todo + 2 * i, count - i < LANES ? count - i : LANES, classes, root_half,
                     softening * softening, size, stride, ex, ey, rec, m2l, terms, m2l_coef,
                     tables + i * size * stride);
#pragma omp for schedule(dynamic, 64)
        for (int64_t n = 0; n < nodes; n++) {
            const int64_t first = row_start[n], m = row_start[n + 1] - first;
            for (int64_t e = 0; e < m; e++) {
                with[e] = tables + number[depth[n] * kinds + edge_class[first + e]] * size * stride;
                from[e] = moments + sources[first + e] * size;
            }
            double *out = local + n * size;
            switch (width) { /* the usual orders with their sums in registers */
            case 1: cell(with, from, m, rows, size, 1, out); break;
            case 2: cell(with, from, m, rows, size, 2, out); break;
            case 3: cell(with, from, m, rows, size, 3, out); break;
            case 4: cell(with, from, m, rows, size, 4, out); break;
            default: cell(with, from, m, rows, size, width, out);
            }
        }
        free(from);
        free(with);
    }
    free(used);
    free(number);
    free(todo);
    free(tables);
}
