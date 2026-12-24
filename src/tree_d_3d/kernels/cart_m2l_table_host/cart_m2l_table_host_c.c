/* The C version of the `cart_m2l_table_host` kernel: `cart_m2l_table_host_pyccel.py` holds the
 * reference and the arguments. The offsets of the classes are mirror images of those with
 * `x >= y >= 0`, and so are their matrices: with the coefficients `(a, b)` swapped to `(b, a)`
 * where `|y| > |x|`, and signs `(-1)^a` and `(-1)^b` for negative `x` and `y`. So a matrix is
 * tabulated per depth for one offset out of eight, which fits the first cache, and a cell sums
 * its partners by mirror image. */
#include "../host.h"

/* The matrices `todo[:8]` (class, depth of the destination). Eight rows at a time, `block`,
 * lie together without the columns after their last nonzero one: `length` numbers in all, those
 * of block `i` from `offset[i]` on. */
static void tabulate(const int64_t *todo, int64_t count, const int64_t *classes,
                     double root_half, double eps2, int64_t size, int64_t length,
                     const int64_t *offset, const int64_t *ex, const int64_t *ey, const int64_t *rec,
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
    memset(tables, 0, sizeof(double) * (size_t)(count * length));
    for (int64_t t = 0; t < terms; t++) {
        const vec value = m2l_coef[t] * coef[m2l[3 * t + 2]];
        for (int64_t i = 0; i < count; i++)
            tables[i * length + offset[m2l[3 * t] / LANES] + m2l[3 * t + 1] * LANES +
                   m2l[3 * t] % LANES] = value[i];
    }
}

/* The eight mirror images: bit 0 swaps x and y, bits 1 and 2 are the signs of x and y. */
enum { IMAGES = 8 };

/* The expansion of one cell, `width` vectors long, from `n` partners with the matrices
 * `tables`, the moments `moments` (swapped where the image is) and the images `image`; block
 * `i` of a matrix has `columns[i]` columns, a multiple of four (the padding is zero). */
static inline __attribute__((always_inline)) void
cell(const double *const *tables, const double *const *moments, const unsigned char *image,
     int64_t n, const int64_t *columns, const vec *sign, const int64_t *swap, int64_t size,
     const int64_t width, double *out) {
    vec sum[IMAGES][width];
    int used[IMAGES] = {0};
    for (int64_t e = 0; e < n; e++) {
        const int g = image[e];
        if (!used[g]) {
            used[g] = 1;
            for (int64_t i = 0; i < width; i++) sum[g][i] = splat(0.0);
        }
        vec signed_moments[width];
        for (int64_t i = 0; i < width; i++)
            signed_moments[i] = (vec)((veci)load(moments[e] + i * LANES) ^
                                      (veci)sign[g * width + i]);
        const double *m = (const double *)signed_moments, *table = tables[e];
        /* four columns at a time (the padding of the moments and the matrix is zero), in the
         * rows that the first of them has */
        for (int64_t i = 0; i < width; i++) {
            vec s0 = splat(0.0), s1 = s0, s2 = s0, s3 = s0;
            for (int64_t a = 0; a < columns[i]; a += 4, table += 4 * LANES) {
                s0 += m[a] * load(table);
                s1 += m[a + 1] * load(table + LANES);
                s2 += m[a + 2] * load(table + 2 * LANES);
                s3 += m[a + 3] * load(table + 3 * LANES);
            }
            sum[g][i] += (s0 + s1) + (s2 + s3);
        }
    }
    vec straight[width], swapped[width];
    for (int64_t i = 0; i < width; i++) straight[i] = swapped[i] = splat(0.0);
    for (int g = 0; g < IMAGES; g++)
        for (int64_t i = 0; i < width && used[g]; i++) {
            const vec value = (vec)((veci)sum[g][i] ^ (veci)sign[g * width + i]);
            if (g & 1)
                swapped[i] += value;
            else
                straight[i] += value;
        }
    for (int64_t b = 0; b < size; b++)
        out[b] = ((const double *)straight)[b] + ((const double *)swapped)[swap[b]];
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
    /* the classes by their offset with x >= y >= 0 */
    int64_t *mirror = malloc(sizeof *mirror * (size_t)(3 * kinds + 1));
    int64_t *kind = malloc(sizeof *kind * (size_t)(kinds + 1)), n_mirror = 0;
    unsigned char *image = malloc((size_t)kinds + 1);
    for (int64_t c = 0; c < kinds; c++) {
        const int64_t dd = classes[3 * c], x = classes[3 * c + 1], y = classes[3 * c + 2];
        const int64_t ax = x < 0 ? -x : x, ay = y < 0 ? -y : y;
        const int64_t key[3] = {dd, ax > ay ? ax : ay, ax > ay ? ay : ax};
        image[c] = (unsigned char)((ay > ax) + 2 * (x < 0) + 4 * (y < 0));
        int64_t i = 0;
        while (i < n_mirror && memcmp(mirror + 3 * i, key, sizeof key)) i++;
        if (i == n_mirror) memcpy(mirror + 3 * n_mirror++, key, sizeof key);
        kind[c] = i;
    }
    int64_t depths = 0, partners = 0, count = 0, length = 0;
    int64_t columns[width], offset[width], swap[size];
    for (int64_t n = 0; n < nodes; n++) {
        if (depth[n] >= depths) depths = depth[n] + 1;
        if (row_start[n + 1] - row_start[n] > partners) partners = row_start[n + 1] - row_start[n];
    }
    for (int64_t i = 0; i < width; i++) columns[i] = 0;
    for (int64_t t = 0; t < terms; t++) {
        const int64_t i = m2l[3 * t] / LANES, need = m2l[3 * t + 1] / 4 * 4 + 4;
        if (need > columns[i]) columns[i] = need;
    }
    for (int64_t i = 0; i < width; i++) {
        offset[i] = length;
        length += columns[i] * LANES;
    }
    /* the sign bits of every image, for coefficients in its own (swapped) order */
    vec sign[IMAGES * width];
    memset(sign, 0, sizeof sign);
    for (int64_t i = 0; i < size; i++) {
        for (int64_t k = 0; k < size; k++)
            if (ex[k] == ey[i] && ey[k] == ex[i]) swap[i] = k;
        for (int g = 0; g < IMAGES; g++) {
            const int64_t a = g & 1 ? ey[i] : ex[i], b = g & 1 ? ex[i] : ey[i];
            if (((g & 2) && a % 2) != ((g & 4) && b % 2))
                ((double *)(sign + g * width))[i] = -0.0;
        }
    }
    /* the moments, and swapped */
    double *both = aligned_alloc(64, sizeof(double) * (size_t)(2 * nodes * stride + LANES));
    char *used = calloc((size_t)(depths * n_mirror + 1), 1);
    int64_t *number = malloc(sizeof *number * (size_t)(depths * n_mirror + 1));
    int64_t *todo = malloc(sizeof *todo * (size_t)(2 * depths * n_mirror + 1));
    double *tables = NULL;
#pragma omp parallel
    {
        const double **from = malloc(sizeof *from * (size_t)(partners + 1));
        const double **with = malloc(sizeof *with * (size_t)(partners + 1));
        unsigned char *as = malloc((size_t)partners + 1);
#pragma omp for schedule(static)
        for (int64_t n = 0; n < nodes; n++) {
            double *to = both + 2 * n * stride;
            memset(to, 0, sizeof(double) * (size_t)(2 * stride));
            memcpy(to, moments + n * size, sizeof(double) * (size_t)size);
            for (int64_t a = 0; a < size; a++) to[stride + a] = moments[n * size + swap[a]];
            for (int64_t e = row_start[n]; e < row_start[n + 1]; e++) {
                char *flag = used + depth[n] * n_mirror + kind[edge_class[e]];
                if (!__atomic_load_n(flag, __ATOMIC_RELAXED))
                    __atomic_store_n(flag, 1, __ATOMIC_RELAXED);
            }
        }
#pragma omp single
        {
            for (int64_t i = 0; i < depths * n_mirror; i++)
                if (used[i]) {
                    todo[2 * count] = i % n_mirror;
                    todo[2 * count + 1] = i / n_mirror;
                    number[i] = count++;
                }
            tables = aligned_alloc(64, sizeof(double) * (size_t)(count * length + LANES));
        }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < count; i += LANES)
            tabulate(todo + 2 * i, count - i < LANES ? count - i : LANES, mirror, root_half,
                     softening * softening, size, length, offset, ex, ey, rec, m2l, terms, m2l_coef,
                     tables + i * length);
#pragma omp for schedule(dynamic, 64)
        for (int64_t n = 0; n < nodes; n++) {
            const int64_t first = row_start[n], m = row_start[n + 1] - first;
            for (int64_t e = 0; e < m; e++) {
                const int64_t c = edge_class[first + e];
                as[e] = image[c];
                with[e] = tables + number[depth[n] * n_mirror + kind[c]] * length;
                from[e] = both + (2 * sources[first + e] + (as[e] & 1)) * stride;
            }
            double *out = local + n * size;
            switch (width) { /* the usual orders with their sums in registers */
            case 1: cell(with, from, as, m, columns, sign, swap, size, 1, out); break;
            case 2: cell(with, from, as, m, columns, sign, swap, size, 2, out); break;
            case 3: cell(with, from, as, m, columns, sign, swap, size, 3, out); break;
            case 4: cell(with, from, as, m, columns, sign, swap, size, 4, out); break;
            default: cell(with, from, as, m, columns, sign, swap, size, width, out);
            }
        }
        free(from);
        free(with);
        free(as);
    }
    free(mirror);
    free(kind);
    free(image);
    free(both);
    free(used);
    free(number);
    free(todo);
    free(tables);
}
