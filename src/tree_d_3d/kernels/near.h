/* The near field of the C host kernels: every pair of particles in neighbouring leaves.
 *
 * The leaves, in tree order, are cut into blocks, and a block is one thread's. A pair of
 * leaves in one block is summed once, for both of them; a pair in two blocks is summed by
 * each for its own leaf, so no thread writes another's particles. */
#ifndef TREE_D_3D_NEAR_H
#define TREE_D_3D_NEAR_H

#include "host.h"

typedef struct {
    int64_t nodes;
    const int64_t *start, *end, *child; /* particles and first child of every cell */
    const double *x, *y, *q;            /* the particles, in tree order */
    double *phi, *ex, *ey;              /* what is added to */
    double eps2;
    int potential;
} Near;

/* Sources in contiguous arrays, and what they receive. */
typedef struct {
    double *x, *y, *q, *phi, *fx, *fy;
    int64_t capacity, size, padded;
} Buffer;

static inline void reserve(Buffer *b, int64_t size) {
    if (size <= b->capacity) return;
    free(b->x);
    const int64_t n = b->capacity = (2 * size + 63) / 64 * 64;
    b->x = aligned_alloc(64, 6 * sizeof(double) * (size_t)n);
    b->y = b->x + n;
    b->q = b->y + n;
    b->phi = b->q + n;
    b->fx = b->phi + n;
    b->fy = b->fx + n;
}

/* Particles that follow each other. */
typedef struct {
    int64_t first, last;
} Run;

/* Add the particles `[first, last)` to the `n` runs. */
static inline int64_t extend(Run *runs, int64_t n, int64_t first, int64_t last) {
    if (n && runs[n - 1].last == first) {
        runs[n - 1].last = last;
        return n;
    }
    runs[n] = (Run){first, last};
    return n + 1;
}

static inline void append(Buffer *b, const Near *f, Run run) {
    const int64_t first = run.first, n = run.last - first;
    memcpy(b->x + b->size, f->x + first, sizeof(double) * (size_t)n);
    memcpy(b->y + b->size, f->y + first, sizeof(double) * (size_t)n);
    memcpy(b->q + b->size, f->q + first, sizeof(double) * (size_t)n);
    b->size += n;
}

/* Whole vectors of sources, and one to spare: charges of zero. */
static inline void pad(Buffer *b) {
    b->padded = (b->size / LANES + 2) * LANES;
    for (int64_t j = b->size; j < b->padded; j++) {
        b->x[j] = b->x[0];
        b->y[j] = b->y[0];
        b->q[j] = 0.0;
    }
}

static const veci LANE = {0, 1, 2, 3, 4, 5, 6, 7};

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
        } else if (potential) {
            v = inverse_sqrt(r2, zeros);
            u = v * v * v;
        } else {
            u = inverse_cube(r2, zeros);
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

/* What the `n` particles of a leaf, the first sources of `once`, receive (`sums`) and what the
 * sources of `once` do: each of their pairs once, and those with `own` for the leaf alone. */
static void leaf_sums(const Near *f, Buffer *once, Buffer *own, int64_t n, Sum *sums) {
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

static inline void receive(const Near *f, const Buffer *b, int64_t from, Run run) {
    const int64_t first = run.first, n = run.last - first;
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
        Run *runs = NULL;
        int64_t *near = NULL, room = 0, most = 0;
        for (int64_t i = lo; i < hi; i++) {
            const int64_t leaf = leaves[i], first = f->start[leaf], n = f->end[leaf] - first;
            const int64_t entries = row[leaf + 1] - row[leaf];
            if (n > room) {
                free(sums);
                sums = malloc(sizeof *sums * (size_t)(room = 2 * n));
            }
            if (entries > most) {
                most = 2 * entries;
                free(near);
                free(runs);
                near = malloc(sizeof *near * (size_t)most);
                runs = malloc(sizeof *runs * (size_t)(2 * most + 2));
            }
            /* the neighbours in tree order: those that follow each other are one run */
            int64_t size = n;
            for (int64_t e = 0; e < entries; e++) {
                const int64_t other = neighbours[row[leaf] + e], at = rank[other];
                int64_t k = e;
                for (; k && near[k - 1] > at; k--) near[k] = near[k - 1];
                near[k] = at;
                size += f->end[other] - f->start[other];
            }
            Run *both = runs, *alone = runs + most + 1;
            int64_t n_both = extend(both, 0, first, first + n), n_alone = 0;
            for (int64_t e = 0; e < entries; e++) {
                const int64_t at = near[e], from = f->start[leaves[at]], to = f->end[leaves[at]];
                if (at > i && at < hi)
                    n_both = extend(both, n_both, from, to);
                else if (at < lo || at >= hi)
                    n_alone = extend(alone, n_alone, from, to);
            }
            reserve(&once, size + 5 * LANES);
            reserve(&own, size + 5 * LANES);
            once.size = own.size = 0;
            for (int64_t e = 0; e < n_both; e++) append(&once, f, both[e]);
            for (int64_t e = 0; e < n_alone; e++) append(&own, f, alone[e]);
            pad(&once);
            pad(&own);
            leaf_sums(f, &once, &own, n, sums);
            for (int64_t k = 0; k < n; k++) {
                f->ex[first + k] += sums[k].fx;
                f->ey[first + k] += sums[k].fy;
                if (f->potential) f->phi[first + k] += sums[k].phi;
                if (sums[k].met) failed = first + k + 1;
            }
            for (int64_t e = 0, j = 0; e < n_both; j += both[e].last - both[e].first, e++)
                receive(f, &once, j, both[e]);
        }
        free(near);
        free(runs);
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
