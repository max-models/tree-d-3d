/* The near field of the C host kernels: every pair of particles in neighbouring leaves.
 *
 * The leaves, in tree order, are cut into blocks, and a block is one thread's. A pair of
 * leaves in one block is summed once, for both of them; a pair in two blocks is summed by
 * each for its own leaf, so no thread writes another's particles.
 *
 * The Coulomb sums can be done in single precision (`single`), with twice the pairs per vector
 * and about 1e-7 of error: the positions become 32-bit integers on a grid over the leaf and its
 * neighbours, whose differences are exact. A leaf with a pair too close for the grid is summed
 * in double precision. */
#ifndef TREE_D_3D_NEAR_H
#define TREE_D_3D_NEAR_H

#include "host.h"

typedef struct {
    int64_t nodes;
    const int64_t *start, *end, *child; /* particles and first child of every cell */
    const double *x, *y, *q;            /* the particles, in tree order */
    double *phi, *ex, *ey;              /* what is added to */
    double eps2;
    int potential, single;
} Near;

/* Sources in contiguous arrays, and what they receive; `single` is the same on the grid. */
typedef struct {
    double *x, *y, *q, *phi, *fx, *fy;
    int32_t *ix, *iy;
    float *iq, *iphi, *ifx, *ify;
    int64_t capacity, size, padded;
} Buffer;

static inline void reserve(Buffer *b, int64_t size) {
    if (size <= b->capacity) return;
    free(b->x);
    const int64_t n = b->capacity = (2 * size + 63) / 64 * 64;
    b->x = aligned_alloc(64, (6 * sizeof(double) + 6 * sizeof(float)) * (size_t)n);
    b->y = b->x + n;
    b->q = b->y + n;
    b->phi = b->q + n;
    b->fx = b->phi + n;
    b->fy = b->fx + n;
    b->ix = (int32_t *)(b->fy + n);
    b->iy = b->ix + n;
    b->iq = (float *)(b->iy + n);
    b->iphi = b->iq + n;
    b->ifx = b->iphi + n;
    b->ify = b->ifx + n;
}

static inline void append(Buffer *b, const Near *f, int64_t leaf) {
    const int64_t first = f->start[leaf], n = f->end[leaf] - first;
    memcpy(b->x + b->size, f->x + first, sizeof(double) * (size_t)n);
    memcpy(b->y + b->size, f->y + first, sizeof(double) * (size_t)n);
    memcpy(b->q + b->size, f->q + first, sizeof(double) * (size_t)n);
    b->size += n;
}

/* Whole vectors of `room` sources, and one to spare: charges of zero. */
static inline void pad(Buffer *b, int64_t room) {
    b->padded = (b->size / room + 2) * room;
    for (int64_t j = b->size; j < b->padded; j++) {
        b->x[j] = b->x[0];
        b->y[j] = b->y[0];
        b->q[j] = 0.0;
    }
}

static const veci LANE = {0, 1, 2, 3, 4, 5, 6, 7};
static const vecs LANEF = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

/* What a target receives. */
typedef struct {
    double phi, fx, fy;
    int met;
} Sum;

/* The sum over the sources of `b` from `from` on at `(x, y)`, and with `mutual` the target's
 * `charge` on them. `met`: whether it meets a charge at its own position (looked for with
 * `zeros`). */
static inline __attribute__((always_inline)) Sum
sum(Buffer *b, int64_t from, double x, double y, double charge, double eps2, const int mutual,
    const int logarithmic, const int potential, const int zeros) {
    const double factor = logarithmic ? 2.0 : 1.0;
    const double *restrict bx = b->x, *restrict by = b->y, *restrict bq = b->q;
    double *restrict bphi = b->phi, *restrict bfx = b->fx, *restrict bfy = b->fy;
    const int64_t size = b->size;
    vec p = splat(0.0), fx = p, fy = p;
    veci hit = {0};
    /* whole aligned vectors: the first one without the sources before `from` */
    int64_t j = from / LANES * LANES;
    const veci here = LANE >= from - j;
    vec back = (vec)((veci)splat(factor * charge) & here);
    vec q = (vec)((veci)load(bq + j) & here);
    while (j < size) {
        const vec dx = x - load(bx + j), dy = y - load(by + j);
        const vec r2 = dx * dx + (dy * dy + eps2);
        vec u, v = r2;
        if (logarithmic) {
            u = inverse(r2, zeros);
            if (potential) v = -logarithm(r2);
        } else {
            v = inverse_sqrt(r2, zeros);
            u = v * v * v;
        }
        const vec w = q * u;
        fx += w * dx;
        fy += w * dy;
        if (potential) p += q * v;
        if (mutual) {
            const vec t = back * u;
            store(bfx + j, load(bfx + j) - t * dx);
            store(bfy + j, load(bfy + j) - t * dy);
            if (potential) store(bphi + j, load(bphi + j) + back * (logarithmic ? 0.5 * v : v));
        }
        if (zeros) hit |= (r2 == 0.0) & (q != 0.0);
        j += LANES;
        back = splat(factor * charge);
        q = load(bq + j); /* the padding has a vector to spare */
    }
    Sum s = {potential ? total(p) : 0.0, factor * total(fx), factor * total(fy), 0};
    if (zeros && charge != 0.0)
        for (int i = 0; i < LANES; i++) s.met |= hit[i] != 0;
    return s;
}

/* One function per case, so that every loop holds only its own work. */
typedef Sum (*Summer)(Buffer *, int64_t, double, double, double, double);
#define SUM(M, L, P, Z)                                                                     \
    static __attribute__((noinline)) Sum sum_##M##L##P##Z(                                  \
        Buffer *b, int64_t from, double x, double y, double charge, double eps2) {          \
        return sum(b, from, x, y, charge, eps2, M, L, P, Z);                                \
    }
#ifdef NEAR_LOGARITHMIC
#define SUMS(M) SUM(M, 1, 0, 0) SUM(M, 1, 0, 1) SUM(M, 1, 1, 0) SUM(M, 1, 1, 1)
SUMS(0) SUMS(1)
static const Summer SUMMERS[2][2][2] = {{{sum_0100, sum_0101}, {sum_0110, sum_0111}},
                                        {{sum_1100, sum_1101}, {sum_1110, sum_1111}}};
#else
#define SUMS(M) SUM(M, 0, 0, 0) SUM(M, 0, 0, 1) SUM(M, 0, 1, 0) SUM(M, 0, 1, 1)
SUMS(0) SUMS(1)
static const Summer SUMMERS[2][2][2] = {{{sum_0000, sum_0001}, {sum_0010, sum_0011}},
                                        {{sum_1000, sum_1001}, {sum_1010, sum_1011}}};
#endif

#ifndef NEAR_LOGARITHMIC
/* The particles lie within `GRID` steps of the origin of the grid, and a pair closer than
 * `CLOSE` steps is left to double precision. */
#define GRID 536870912.0 /* 2^29 */
#define CLOSE 1048576.0f /* 2^20 */

/* `sum` on the grid, in steps of it and the charges in units of the largest; `met` when a pair
 * is too close. */
static inline __attribute__((always_inline)) Sum
sum_single(Buffer *b, int64_t from, int32_t x, int32_t y, float charge, float eps2,
           const int mutual, const int potential) {
    const int32_t *restrict bx = b->ix, *restrict by = b->iy;
    const float *restrict bq = b->iq;
    float *restrict bphi = b->iphi, *restrict bfx = b->ifx, *restrict bfy = b->ify;
    const int64_t size = b->size;
    vecf p = splatf(0.0f), fx = p, fy = p, least = splatf(4.0e18f);
    int64_t j = from / (2 * LANES) * (2 * LANES);
    const vecs here = LANEF >= (int32_t)(from - j);
    vecf back = (vecf)((vecs)splatf(charge) & here);
    vecf q = (vecf)((vecs)loadf(bq + j) & here);
    vecf skip = (vecf)((vecs)least & ~here) + eps2; /* the sources left out are far */
    while (j < size) {
        const vecf dx = __builtin_convertvector(x - loadi(bx + j), vecf);
        const vecf dy = __builtin_convertvector(y - loadi(by + j), vecf);
        const vecf r2 = dx * dx + (dy * dy + skip);
        least = smaller(least, r2);
        const vecf v = inverse_sqrtf(r2), u = v * v * v;
        const vecf w = q * u;
        fx += w * dx;
        fy += w * dy;
        if (potential) p += q * v;
        if (mutual) {
            const vecf t = back * u;
            storef(bfx + j, loadf(bfx + j) - t * dx);
            storef(bfy + j, loadf(bfy + j) - t * dy);
            if (potential) storef(bphi + j, loadf(bphi + j) + back * v);
        }
        j += 2 * LANES;
        back = splatf(charge);
        skip = splatf(eps2);
        q = loadf(bq + j);
    }
    Sum s = {0.0, 0.0, 0.0, 0};
    for (int i = 0; i < 2 * LANES; i++) {
        s.phi += p[i];
        s.fx += fx[i];
        s.fy += fy[i];
        s.met |= least[i] < CLOSE * CLOSE;
    }
    return s;
}
typedef Sum (*SingleSummer)(Buffer *, int64_t, int32_t, int32_t, float, float);
#define SINGLE(M, P)                                                                        \
    static __attribute__((noinline)) Sum single_##M##P(                                     \
        Buffer *b, int64_t from, int32_t x, int32_t y, float charge, float eps2) {          \
        return sum_single(b, from, x, y, charge, eps2, M, P);                               \
    }
SINGLE(0, 0) SINGLE(0, 1) SINGLE(1, 0) SINGLE(1, 1)
static const SingleSummer SINGLES[2][2] = {{single_00, single_01}, {single_10, single_11}};

/* The sources of `b` on the grid. */
static inline void to_grid(Buffer *b, double cx, double cy, double steps, double unit) {
    for (int64_t j = 0; j < b->size; j++) {
        b->ix[j] = (int32_t)rint((b->x[j] - cx) * steps);
        b->iy[j] = (int32_t)rint((b->y[j] - cy) * steps);
        b->iq[j] = (float)(b->q[j] * unit);
    }
    for (int64_t j = b->size; j < b->padded; j++) {
        b->ix[j] = b->iy[j] = 1 << 30; /* far from every particle */
        b->iq[j] = 0.0f;
    }
}

/* `leaf_sums` in single precision; false if a pair is too close for it. */
static int leaf_sums_single(const Near *f, Buffer *once, Buffer *own, int64_t n, Sum *sums) {
    double lo[2] = {once->x[0], once->y[0]}, hi[2] = {lo[0], lo[1]}, largest = 0.0;
    for (const Buffer *b = once; b; b = b == once ? own : NULL)
        for (int64_t j = 0; j < b->size; j++) {
            lo[0] = b->x[j] < lo[0] ? b->x[j] : lo[0];
            hi[0] = b->x[j] > hi[0] ? b->x[j] : hi[0];
            lo[1] = b->y[j] < lo[1] ? b->y[j] : lo[1];
            hi[1] = b->y[j] > hi[1] ? b->y[j] : hi[1];
            largest = fabs(b->q[j]) > largest ? fabs(b->q[j]) : largest;
        }
    const double half = 0.5 * fmax(hi[0] - lo[0], hi[1] - lo[1]);
    if (largest == 0.0) return 0;
    const double steps = GRID / half, cx = 0.5 * (lo[0] + hi[0]), cy = 0.5 * (lo[1] + hi[1]);
    const double eps2 = f->eps2 * steps * steps;
    if (!(steps < 1e150 && eps2 < 1e24 && largest > 1e-150)) return 0;
    to_grid(once, cx, cy, steps, 1.0 / largest);
    to_grid(own, cx, cy, steps, 1.0 / largest);
    memset(once->ifx, 0, sizeof(float) * (size_t)once->padded);
    memset(once->ify, 0, sizeof(float) * (size_t)once->padded);
    if (f->potential) memset(once->iphi, 0, sizeof(float) * (size_t)once->padded);
    const SingleSummer first = SINGLES[1][f->potential], second = SINGLES[0][f->potential];
    const double to_phi = largest * steps, to_field = to_phi * steps;
    for (int64_t k = 0; k < n; k++) {
        const int32_t x = once->ix[k], y = once->iy[k];
        const Sum a = first(once, k + 1, x, y, once->iq[k], (float)eps2);
        const Sum b = second(own, 0, x, y, once->iq[k], (float)eps2);
        if (a.met || b.met) return 0;
        sums[k] = (Sum){to_phi * (a.phi + b.phi), to_field * (a.fx + b.fx),
                        to_field * (a.fy + b.fy), 0};
    }
    for (int64_t j = 0; j < once->size; j++) {
        once->fx[j] = to_field * once->ifx[j];
        once->fy[j] = to_field * once->ify[j];
        if (f->potential) once->phi[j] = to_phi * once->iphi[j];
    }
    return 1;
}
#endif

/* What the `n` particles of a leaf, the first sources of `once`, receive (`sums`) and what the
 * sources of `once` do: each of their pairs once, and those with `own` for the leaf alone. */
static void leaf_sums(const Near *f, Buffer *once, Buffer *own, int64_t n, Sum *sums) {
#ifndef NEAR_LOGARITHMIC
    if (f->single && leaf_sums_single(f, once, own, n, sums)) return;
#endif
    const int zeros = f->eps2 == 0.0;
    const Summer first = SUMMERS[1][f->potential][zeros], second = SUMMERS[0][f->potential][zeros];
    memset(once->fx, 0, sizeof(double) * (size_t)once->padded);
    memset(once->fy, 0, sizeof(double) * (size_t)once->padded);
    if (f->potential) memset(once->phi, 0, sizeof(double) * (size_t)once->padded);
    for (int64_t k = 0; k < n; k++) {
        const double x = once->x[k], y = once->y[k], q = once->q[k];
        const Sum a = first(once, k + 1, x, y, q, f->eps2);
        const Sum b = second(own, 0, x, y, q, f->eps2);
        sums[k] = (Sum){a.phi + b.phi, a.fx + b.fx, a.fy + b.fy, a.met | b.met};
    }
}

static inline void receive(const Near *f, const Buffer *b, int64_t from, int64_t leaf) {
    const int64_t first = f->start[leaf], n = f->end[leaf] - first;
    for (int64_t k = 0; k < n; k++) f->ex[first + k] += b->fx[from + k];
    for (int64_t k = 0; k < n; k++) f->ey[first + k] += b->fy[from + k];
    if (f->potential)
        for (int64_t k = 0; k < n; k++) f->phi[first + k] += b->phi[from + k];
}

/* The particles in tree order: the leaves that hold some, into `leaves`; their number. */
static inline int64_t list_leaves(const Near *f, int64_t *leaves) {
    int64_t stack[4 * 128], depth = 0, n = 0; /* max_depth is far below 128 in use */
    int64_t *more = NULL, size = 4 * 128, *top = stack;
    top[depth++] = 0;
    while (depth) {
        const int64_t node = top[--depth];
        if (f->end[node] == f->start[node]) continue;
        if (f->child[node] < 0) {
            leaves[n++] = node;
            continue;
        }
        if (depth + 4 > size) {
            int64_t *larger = malloc(sizeof *larger * (size_t)(2 * size));
            memcpy(larger, top, sizeof *larger * (size_t)depth);
            free(more);
            top = more = larger;
            size *= 2;
        }
        for (int64_t c = 3; c >= 0; c--) top[depth++] = f->child[node] + c;
    }
    free(more);
    return n;
}

/* Add the near field of the leaf pairs `pairs[:count]` (a leaf with itself once). Returns 0,
 * or 1 + a particle at the same position as another charge. */
static int64_t near_field(const Near *f, const int64_t *pairs, int64_t count) {
    int64_t *row = malloc(sizeof *row * (size_t)(f->nodes + 1));
    int64_t *neighbours = malloc(sizeof *neighbours * (size_t)(2 * count + 1));
    int64_t *leaves = malloc(sizeof *leaves * (size_t)f->nodes);
    int64_t *rank = malloc(sizeof *rank * (size_t)f->nodes); /* place in tree order */
    pair_rows(pairs, count, 1, f->nodes, row, neighbours);
    const int64_t n_leaves = list_leaves(f, leaves);
    const int64_t blocks = threads() > 1 && count > 1000 ? 8 * threads() : 1;
    int64_t failed = 0;
    for (int64_t i = 0; i < n_leaves; i++) rank[leaves[i]] = i;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : failed) if (blocks > 1)
    for (int64_t block = 0; block < blocks; block++) {
        const int64_t lo = n_leaves * block / blocks, hi = n_leaves * (block + 1) / blocks;
        Buffer once = {0}, own = {0};
        Sum *sums = NULL;
        int64_t room = 0;
        for (int64_t i = lo; i < hi; i++) {
            const int64_t leaf = leaves[i], first = f->start[leaf], n = f->end[leaf] - first;
            int64_t size = n, self = 0;
            for (int64_t e = row[leaf]; e < row[leaf + 1]; e++)
                size += f->end[neighbours[e]] - f->start[neighbours[e]];
            reserve(&once, size + 5 * LANES);
            reserve(&own, size + 5 * LANES);
            if (n > room) {
                free(sums);
                sums = malloc(sizeof *sums * (size_t)(room = 2 * n));
            }
            once.size = own.size = 0;
            append(&once, f, leaf);
            for (int64_t e = row[leaf]; e < row[leaf + 1]; e++) {
                const int64_t other = neighbours[e], at = rank[other];
                if (at == i)
                    self = 1;
                else if (at > i && at < hi)
                    append(&once, f, other);
                else if (at < lo || at >= hi)
                    append(&own, f, other);
            }
            if (!self) continue; /* the pairs hold every leaf with itself */
            pad(&once, 2 * LANES);
            pad(&own, 2 * LANES);
            leaf_sums(f, &once, &own, n, sums);
            for (int64_t k = 0; k < n; k++) {
                f->ex[first + k] += sums[k].fx;
                f->ey[first + k] += sums[k].fy;
                if (f->potential) f->phi[first + k] += sums[k].phi;
                if (sums[k].met) failed = first + k + 1;
            }
            receive(f, &once, 0, leaf);
            int64_t j = n;
            for (int64_t e = row[leaf]; e < row[leaf + 1]; e++) {
                const int64_t other = neighbours[e];
                if (rank[other] <= i || rank[other] >= hi) continue;
                receive(f, &once, j, other);
                j += f->end[other] - f->start[other];
            }
        }
        free(once.x);
        free(own.x);
        free(sums);
    }
    free(row);
    free(neighbours);
    free(leaves);
    free(rank);
    return failed;
}

#endif
