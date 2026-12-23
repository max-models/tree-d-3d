// The kernels of the single-precision FMM on the GPU (tree_d_3d/device_fmm.py), one entry
// point per phase.  Compiled per expansion order, with -DORDER=p, and per interaction,
// with -DLOG_KERNEL=1 for line charges.
//
// Lengths are in widths of the root cell and charges in units of the largest one.  The
// arithmetic is float32 without losing digits to large coordinates:
//   * node centres are dyadic, so the difference of two of them (float64) is exact in float32;
//   * a particle is stored relative to the centre of its leaf (`rel`);
//   * expansions are scaled by the half-width h of their cell: moments by h^-n, local
//     coefficients by h^n, so no power of a small cell under- or overflows;
//   * a pair closer than CLOSE cell half-widths is computed from the float64 positions.
//
// Expansions, NC floats per cell:
//   log      a_n = sum q u^n / h^n, (re, im) interleaved, n = 0..p; phi = -2 Re W(u),
//            W = sum b_l (u/h)^l
//   coulomb  Cartesian to total degree p, at n (n + 1) / 2 + b for (a, b), n = a + b:
//            moments divided by a! b!, local coefficients multiplied by a! b!, which
//            removes every binomial from the M2L and the shifts
//
// Every phase writes each output from one thread (rows of an interaction list per cell, one
// thread per particle); only the lists themselves are filled with atomics.

#include "cunumpy/array_view.cuh"
#include "cunumpy/morton.cuh"
#include "tree_d_3d/kernels/barnes_hut.cuh"

#ifndef ORDER
#define ORDER 4
#endif
#ifndef LOG_KERNEL
#define LOG_KERNEL 0
#endif
#if LOG_KERNEL
#define NC (2 * (ORDER + 1))
#else
#define NC ((ORDER + 1) * (ORDER + 2) / 2)
#endif
#define CLOSE (1.0f / 64.0f)

#define THREAD (blockDim.x * (long long)blockIdx.x + threadIdx.x)

__device__ __forceinline__ int at(int a, int b) {
    const int n = a + b;
    return n * (n + 1) / 2 + b;
}

// v^n / n! for n = 0..ORDER
__device__ __forceinline__ void powers(float v, float* out) {
    out[0] = 1.0f;
    for (int n = 1; n <= ORDER; ++n) out[n] = out[n - 1] * v / n;
}

// Positions in root widths, and their Morton keys (32 levels).  status(0) = 1: a position is
// not finite; 2: outside the root cell.
extern "C" __global__ void device_fmm_keys(
    Array2D<double> pos, double x0, double y0, double inv_width,
    CArray2D<double> unit, CArray1D<unsigned long long> key, CArray1D<int> status) {
    const long long i = THREAD;
    if (i >= pos.shape[1]) return;
    const double x = (pos(0, i) - x0) * inv_width;
    const double y = (pos(1, i) - y0) * inv_width;
    if (!(x >= -1e-12 && x <= 1.0 + 1e-12 && y >= -1e-12 && y <= 1.0 + 1e-12)) {
        // x - x is NaN for a coordinate that is not finite
        status(x - x == 0.0 && y - y == 0.0 ? 1 : 0) = 1;
        return;
    }
    unit(0, i) = x;
    unit(1, i) = y;
    key(i) = cunumpy_morton_key2(x, y, 0.0, 0.0, 4294967296.0, 4294967296.0, 32);
}

// First slot in [lo, hi) whose digit (two key bits at `shift`) is at least d.
__device__ __forceinline__ int digit_bound(
    const CArray1D<unsigned long long>& key, int lo, int hi, int shift, unsigned d) {
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (((key(mid) >> shift) & 3ull) < d) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Split the cells [lo, lo + split.size) at `depth`: cell i with split(i) gets four children
// at first + 4 rank(i).
extern "C" __global__ void device_fmm_split(
    CArray1D<unsigned long long> key, int lo, int first, int depth,
    CArray1D<bool> split, CArray1D<int> rank,
    CArray2D<double> center, CArray1D<float> half, CArray1D<int> start, CArray1D<int> end,
    CArray1D<int> child, CArray1D<int> parent) {
    const long long i = THREAD;
    if (i >= split.shape[0]) return;
    const int node = lo + (int)i;
    if (!split(i)) {
        child(node) = -1;
        return;
    }
    const int c0 = first + 4 * rank(i);
    child(node) = c0;
    const int shift = 2 * (31 - depth);
    const float h = 0.5f * half(node);
    int from = start(node);
    for (int d = 0; d < 4; ++d) {
        const int to = d == 3 ? end(node) : digit_bound(key, from, end(node), shift, d + 1);
        const int c = c0 + d;
        start(c) = from;
        end(c) = to;
        half(c) = h;
        parent(c) = node;
        center(c, 0) = center(node, 0) + ((d & 1) ? h : -h);
        center(c, 1) = center(node, 1) + ((d & 2) ? h : -h);
        from = to;
    }
}

// Leaves: the particles in tree order (`sorted`, and `rel`: offset from the leaf centre,
// charge, unused) and the leaf's moments.  Inner cells get zero moments.
extern "C" __global__ void device_fmm_leaves(
    CArray2D<double> unit, Array1D<double> charge, double inv_charge, CArray1D<long long> perm,
    CArray2D<double> center, CArray1D<float> half, CArray1D<int> start, CArray1D<int> end,
    CArray1D<int> child, CArray2D<double> sorted, CArray2D<float> rel, CArray1D<int> leaf_of,
    CArray2D<float> moments) {
    const long long node = THREAD;
    if (node >= child.shape[0]) return;
    float m[NC];
    for (int i = 0; i < NC; ++i) m[i] = 0.0f;
    if (child(node) < 0) {
        const double cx = center(node, 0), cy = center(node, 1);
        const float inv_h = 1.0f / half(node);
        for (int k = start(node); k < end(node); ++k) {
            const long long i = perm(k);
            const double x = unit(0, i), y = unit(1, i);
            sorted(0, k) = x;
            sorted(1, k) = y;
            const float dx = (float)(x - cx), dy = (float)(y - cy);
            const float q = (float)(charge(i) * inv_charge);
            rel(k, 0) = dx;
            rel(k, 1) = dy;
            rel(k, 2) = q;
            rel(k, 3) = 0.0f;
            leaf_of(k) = (int)node;
            const float ux = dx * inv_h, uy = dy * inv_h;
#if LOG_KERNEL
            float re = q, im = 0.0f;
            for (int n = 0; n <= ORDER; ++n) {
                m[2 * n] += re;
                m[2 * n + 1] += im;
                const float next = re * ux - im * uy;
                im = re * uy + im * ux;
                re = next;
            }
#else
            float px[ORDER + 1], py[ORDER + 1];
            powers(ux, px);
            powers(uy, py);
            for (int n = 0; n <= ORDER; ++n)
                for (int b = 0; b <= n; ++b) m[at(n - b, b)] += q * px[n - b] * py[b];
#endif
        }
    }
    for (int i = 0; i < NC; ++i) moments(node, i) = m[i];
}

// Moments of the split cells [lo, hi) from their children.
extern "C" __global__ void device_fmm_m2m(
    int lo, int hi, CArray1D<int> child, CArray1D<int> start, CArray1D<int> end,
    CArray2D<float> binomial, CArray2D<float> moments) {
    const long long node = lo + THREAD;
    if (node >= hi || child(node) < 0) return;
    float m[NC];
    for (int i = 0; i < NC; ++i) m[i] = 0.0f;
    for (int d = 0; d < 4; ++d) {
        const int c = child(node) + d;
        if (end(c) == start(c)) continue;
        // the child's centre in units of this cell's half-width
        const float sx = (d & 1) ? 0.5f : -0.5f, sy = (d & 2) ? 0.5f : -0.5f;
#if LOG_KERNEL
        float s_re[ORDER + 1], s_im[ORDER + 1];
        s_re[0] = 1.0f;
        s_im[0] = 0.0f;
        for (int n = 1; n <= ORDER; ++n) {
            s_re[n] = s_re[n - 1] * sx - s_im[n - 1] * sy;
            s_im[n] = s_re[n - 1] * sy + s_im[n - 1] * sx;
        }
        float scale = 1.0f;
        for (int k = 0; k <= ORDER; ++k) {
            const float a_re = moments(c, 2 * k) * scale, a_im = moments(c, 2 * k + 1) * scale;
            for (int n = k; n <= ORDER; ++n) {
                const float w = binomial(n, k);
                m[2 * n] += w * (a_re * s_re[n - k] - a_im * s_im[n - k]);
                m[2 * n + 1] += w * (a_re * s_im[n - k] + a_im * s_re[n - k]);
            }
            scale *= 0.5f;
        }
#else
        float px[ORDER + 1], py[ORDER + 1];
        powers(sx, px);
        powers(sy, py);
        float scale = 1.0f;
        for (int k = 0; k <= ORDER; ++k) {
            for (int b = 0; b <= k; ++b) {
                const int a = k - b;
                const float v = moments(c, at(a, b)) * scale;
                for (int i = 0; i <= ORDER - k; ++i)
                    for (int j = 0; j <= ORDER - k - i; ++j)
                        m[at(a + i, b + j)] += v * px[i] * py[j];
            }
            scale *= 0.5f;
        }
#endif
    }
    for (int i = 0; i < NC; ++i) moments(node, i) = m[i];
}

__device__ __forceinline__ int reserve(int* count, int n) { return atomicAdd(count, n); }

// One generation of the dual traversal (see fmm_traverse): the frontier's pairs go to the
// M2L list, the P2P list or, split, to the next frontier.  counts: M2L, P2P, overflow, the
// largest frontier, the size of frontier 0, of frontier 1.  The kernel reads the size of its
// frontier, number `from`, itself, so the host launches the generations without waiting for
// them; a frontier larger than the launch counts as overflow.  m2l_rows / p2p_rows count the
// partners of every cell.
extern "C" __global__ void device_fmm_traverse(
    CArray2D<double> center, CArray1D<float> half, CArray1D<int> start, CArray1D<int> end,
    CArray1D<int> child, float theta, CArray2D<int> frontier, int from,
    CArray2D<int> next, CArray2D<int> m2l, CArray2D<int> p2p, CArray1D<int> m2l_rows,
    CArray1D<int> p2p_rows, CArray1D<int> counts) {
    const long long k = THREAD;
    const int n_frontier = counts(4 + from);
    int* n_next = &counts(5 - from);
    if (k == 0) {
        if (n_frontier > counts(3)) counts(3) = n_frontier;
        if (n_frontier > (long long)gridDim.x * blockDim.x) counts(2) = 1;
    }
    // after an overflow the frontier has gaps: the host starts again with longer lists
    if (k >= n_frontier || counts(2) != 0) return;
    const int a = frontier(k, 0), b = frontier(k, 1);
    if (end(a) == start(a) || end(b) == start(b)) return;
    const bool leaf_a = child(a) < 0, leaf_b = child(b) < 0;
    if (a == b && !leaf_a) {
        const int first = child(a);
        int i = reserve(n_next, 10);
        if (i + 10 > next.shape[0]) {
            counts(2) = 1;
            return;
        }
        for (int c = 0; c < 4; ++c)
            for (int d = c; d < 4; ++d) {
                next(i, 0) = first + c;
                next(i, 1) = first + d;
                ++i;
            }
        return;
    }
    if (a != b) {
        const float dx = (float)(center(a, 0) - center(b, 0));
        const float dy = (float)(center(a, 1) - center(b, 1));
        const float radii = 1.41421356f * (half(a) + half(b));
        if (radii * radii < theta * theta * (dx * dx + dy * dy)) {
            const int i = reserve(&counts(0), 1);
            if (i >= m2l.shape[0]) {
                counts(2) = 1;
                return;
            }
            m2l(i, 0) = a;
            m2l(i, 1) = b;
            atomicAdd(&m2l_rows(a), 1);
            atomicAdd(&m2l_rows(b), 1);
            return;
        }
    }
    if (leaf_a && leaf_b) {
        const int i = reserve(&counts(1), 1);
        if (i >= p2p.shape[0]) {
            counts(2) = 1;
            return;
        }
        p2p(i, 0) = a;
        p2p(i, 1) = b;
        atomicAdd(&p2p_rows(a), 1);
        if (a != b) atomicAdd(&p2p_rows(b), 1);
        return;
    }
    const int i = reserve(n_next, 4);
    if (i + 4 > next.shape[0]) {
        counts(2) = 1;
        return;
    }
    const bool split_a = leaf_b || (!leaf_a && half(a) >= half(b));
    const int first = split_a ? child(a) : child(b);
    for (int c = 0; c < 4; ++c) {
        next(i + c, 0) = split_a ? first + c : a;
        next(i + c, 1) = split_a ? b : first + c;
    }
}

// Both directions of the pairs as rows: the partners of cell n end at row_end(n), which
// becomes the start of the row.
extern "C" __global__ void device_fmm_rows(
    CArray2D<int> pairs, long long count, CArray1D<int> row_end, CArray1D<int> partners) {
    const long long k = THREAD;
    if (k >= count) return;
    const int a = pairs(k, 0), b = pairs(k, 1);
    partners(atomicAdd(&row_end(a), -1) - 1) = b;
    if (a != b) partners(atomicAdd(&row_end(b), -1) - 1) = a;
}

// Local expansions from the M2L partners of every cell; cells without partners get zeros.
extern "C" __global__ void device_fmm_m2l(
    CArray1D<int> rows, CArray1D<int> partners, CArray2D<double> center, CArray1D<float> half,
    CArray2D<float> moments, CArray2D<float> coeff, float eps2, CArray2D<float> local) {
    const long long dst = THREAD;
    if (dst >= local.shape[0]) return;
    float sum[NC];
    for (int i = 0; i < NC; ++i) sum[i] = 0.0f;
    const double cx = center(dst, 0), cy = center(dst, 1);
    const float hd = half(dst);
    for (int e = rows(dst); e < rows(dst + 1); ++e) {
        const int src = partners(e);
        const float tx = (float)(cx - center(src, 0));
        const float ty = (float)(cy - center(src, 1));
        const float hs = half(src);
        const float* a = &moments(src, 0);
#if LOG_KERNEL
        const float t2 = tx * tx + ty * ty;
        const float wx = tx / t2, wy = -ty / t2;  // 1 / t
        const float sx = hs * wx, sy = hs * wy, dx = hd * wx, dy = hd * wy;
        // x_k = a_k (h_s / t)^k
        float x_re[ORDER + 1], x_im[ORDER + 1];
        float p_re = 1.0f, p_im = 0.0f;
        for (int k = 1; k <= ORDER; ++k) {
            const float next = p_re * sx - p_im * sy;
            p_im = p_re * sy + p_im * sx;
            p_re = next;
            x_re[k] = a[2 * k] * p_re - a[2 * k + 1] * p_im;
            x_im[k] = a[2 * k] * p_im + a[2 * k + 1] * p_re;
        }
        // b_0 = a_0 ln|t| - sum_k x_k / k; its imaginary part is never used
        float b0 = 0.5f * a[0] * logf(t2);
        for (int k = 1; k <= ORDER; ++k) b0 -= coeff(0, k) * x_re[k];
        sum[0] += b0;
        // b_l = -(-h_d / t)^l (a_0 / l + sum_k C(k + l - 1, l) x_k / k)
        p_re = -1.0f;
        p_im = 0.0f;
        for (int l = 1; l <= ORDER; ++l) {
            const float next = -(p_re * dx - p_im * dy);
            p_im = -(p_re * dy + p_im * dx);
            p_re = next;
            const float* c = &coeff(l, 0);
            float s_re = c[0] * a[0], s_im = 0.0f;
            for (int k = 1; k <= ORDER; ++k) {
                s_re += c[k] * x_re[k];
                s_im += c[k] * x_im[k];
            }
            sum[2 * l] += s_re * p_re - s_im * p_im;
            sum[2 * l + 1] += s_re * p_im + s_im * p_re;
        }
#else
        const float inv_r = 1.0f / sqrtf(tx * tx + ty * ty + eps2);
        const float ux = tx * inv_r, uy = ty * inv_r;
        // D_g = R^n d^g f, by the recurrence of _cartesian.py for A_g = D_g / g!
        float d[NC];
        d[0] = inv_r;
        for (int n = 1; n <= ORDER; ++n)
            for (int j = 0; j <= n; ++j) {
                const int i = n - j;
                float s = 0.0f;
                if (i > 0) s += (2 * n - 1) * ux * i * d[at(i - 1, j)];
                if (j > 0) s += (2 * n - 1) * uy * j * d[at(i, j - 1)];
                if (i > 1) s += (n - 1) * (i * (i - 1)) * d[at(i - 2, j)];
                if (j > 1) s += (n - 1) * (j * (j - 1)) * d[at(i, j - 2)];
                d[at(i, j)] = -s / n;
            }
        const float rs = -hs * inv_r, rd = hd * inv_r;
        float x[NC];
        float p = 1.0f;
        for (int n = 0; n <= ORDER; ++n) {
            for (int j = 0; j <= n; ++j) x[at(n - j, j)] = a[at(n - j, j)] * p;
            p *= rs;
        }
        p = 1.0f;
        for (int n = 0; n <= ORDER; ++n) {
            for (int j = 0; j <= n; ++j) {
                float s = 0.0f;
                for (int m = 0; m <= ORDER - n; ++m)
                    for (int l = 0; l <= m; ++l)
                        s += x[at(m - l, l)] * d[at(n - j + m - l, j + l)];
                sum[at(n - j, j)] += p * s;
            }
            p *= rd;
        }
#endif
    }
    for (int i = 0; i < NC; ++i) local(dst, i) = sum[i];
}

// Add the parent's local expansion to the cells [lo, hi) of one level.
extern "C" __global__ void device_fmm_l2l(
    int lo, int hi, CArray1D<int> child, CArray1D<int> parent, CArray1D<int> start,
    CArray1D<int> end, CArray2D<float> binomial, CArray2D<float> local) {
    const long long node = lo + THREAD;
    if (node >= hi || end(node) == start(node)) return;
    const int up = parent(node);
    const int d = (int)(node - child(up));
    const float sx = (d & 1) ? 0.5f : -0.5f, sy = (d & 2) ? 0.5f : -0.5f;
    const float* b = &local(up, 0);
#if LOG_KERNEL
    float s_re[ORDER + 1], s_im[ORDER + 1];
    s_re[0] = 1.0f;
    s_im[0] = 0.0f;
    for (int n = 1; n <= ORDER; ++n) {
        s_re[n] = s_re[n - 1] * sx - s_im[n - 1] * sy;
        s_im[n] = s_re[n - 1] * sy + s_im[n - 1] * sx;
    }
    float scale = 1.0f;
    for (int m = 0; m <= ORDER; ++m) {
        float re = 0.0f, im = 0.0f;
        for (int l = m; l <= ORDER; ++l) {
            const float w = binomial(l, m);
            re += w * (b[2 * l] * s_re[l - m] - b[2 * l + 1] * s_im[l - m]);
            im += w * (b[2 * l] * s_im[l - m] + b[2 * l + 1] * s_re[l - m]);
        }
        local(node, 2 * m) += scale * re;
        local(node, 2 * m + 1) += scale * im;
        scale *= 0.5f;
    }
#else
    float px[ORDER + 1], py[ORDER + 1];
    powers(sx, px);
    powers(sy, py);
    float scale = 1.0f;
    for (int n = 0; n <= ORDER; ++n) {
        for (int j = 0; j <= n; ++j) {
            float s = 0.0f;
            for (int k = 0; k <= ORDER - n; ++k)
                for (int l = 0; l <= ORDER - n - k; ++l)
                    s += b[at(n - j + k, j + l)] * px[k] * py[l];
            local(node, at(n - j, j)) += scale * s;
        }
        scale *= 0.5f;
    }
#endif
}

// Partner leaves that one thread sums: a longer row goes on in threads of
// device_fmm_long_rows.
#define ROW_CHUNK 64

// The particles in tree order, their leaves and the P2P rows: what a direct sum reads.
struct NearField {
    const double* x;
    const double* y;
    const float* rel;
    const double* center;
    const float* half;
    const int* start;
    const int* end;
    const int* rows;
    const int* partners;
    double eps2;
    bool with_potential;
};

// Add the direct pairs of particle k with ROW_CHUNK partners of its leaf's row, from number
// skip on, to (potential, ex, ey).  False if it met an unsoftened coincident charge.
__device__ __forceinline__ bool near_sum(
    const NearField& f, long long k, int leaf, int skip,
    float& potential, float& ex, float& ey) {
    const float h = f.half[leaf];
    const float x = f.rel[4 * k], y = f.rel[4 * k + 1];
    const double cx = f.center[2 * leaf], cy = f.center[2 * leaf + 1];
    const float eps2 = (float)f.eps2;
    const int from = f.rows[leaf] + skip;
    int to = f.rows[leaf + 1];
    if (to > from + ROW_CHUNK) to = from + ROW_CHUNK;
    for (int e = from; e < to; ++e) {
        const int other = f.partners[e];
        const int stop = f.end[other];
        const float ox = x + (float)(cx - f.center[2 * other]);
        const float oy = y + (float)(cy - f.center[2 * other + 1]);
        const float reach = CLOSE * fmaxf(h, f.half[other]);
        const float close2 = reach * reach;
        float p_sum = 0.0f, ex_sum = 0.0f, ey_sum = 0.0f;
        for (int j = f.start[other]; j < stop; ++j) {
            const float* s = f.rel + 4 * (long long)j;
            const float dx = ox - s[0], dy = oy - s[1];
            const float q = s[2];
            float r2 = dx * dx + dy * dy;
            if (r2 < close2) {
                if (j == k) continue;
                // few pairs: the difference and the softened distance in float64
                const double ddx = f.x[k] - f.x[j];
                const double ddy = f.y[k] - f.y[j];
                const double rr = ddx * ddx + ddy * ddy + f.eps2;
                if (rr == 0.0) {
                    if (f.rel[4 * k + 2] != 0.0f && q != 0.0f) return false;
                    continue;
                }
#if LOG_KERNEL
                if (f.with_potential) p_sum -= q * (float)log(rr);
                ex_sum += q * (float)(2.0 * ddx / rr);
                ey_sum += q * (float)(2.0 * ddy / rr);
#else
                const double inv = 1.0 / sqrt(rr);
                p_sum += q * (float)inv;
                ex_sum += q * (float)(ddx * inv / rr);
                ey_sum += q * (float)(ddy * inv / rr);
#endif
                continue;
            }
            r2 += eps2;
#if LOG_KERNEL
            if (f.with_potential) p_sum -= q * logf(r2);
            const float g = 2.0f * q / r2;
#else
            const float inv = 1.0f / sqrtf(r2);
            p_sum += q * inv;
            const float g = q * inv * inv * inv;
#endif
            ex_sum += g * dx;
            ey_sum += g * dy;
        }
        potential += p_sum;
        ex += ex_sum;
        ey += ey_sum;
    }
    return true;
}

// Potential and field at every particle: its leaf's local expansion and the exact sum over
// the first ROW_CHUNK partners in the leaf's P2P row.  Longer rows (a particle in a large
// leaf beside a dense cluster) are listed in `more` as (particle, partners done), for
// device_fmm_long_rows.  phi and field are in input order and units: phi = phi_scale * (sum +
// log_shift * (charge_sum - q)), field = field_scale * sum.  status: 1 + a particle that met
// an unsoftened coincident charge, and the length of `more`.
extern "C" __global__ void device_fmm_evaluate(
    CArray1D<long long> perm, CArray2D<double> sorted, CArray2D<float> rel,
    CArray1D<int> leaf_of, CArray2D<double> center, CArray1D<float> half, CArray1D<int> start,
    CArray1D<int> end, CArray2D<float> local, CArray1D<int> rows, CArray1D<int> partners,
    double softening, int with_potential, double phi_scale, double field_scale,
    double log_shift, double charge_sum, CArray2D<int> more, CArray1D<double> phi,
    CArray2D<double> field, CArray1D<long long> status) {
    const long long k = THREAD;
    if (k >= perm.shape[0]) return;
    const int leaf = leaf_of(k);
    const float inv_h = 1.0f / half(leaf);
    const float* b = &local(leaf, 0);
    const float ux = rel(k, 0) * inv_h, uy = rel(k, 1) * inv_h;
    float potential = 0.0f, ex = 0.0f, ey = 0.0f;
#if LOG_KERNEL
    // Horner for W and dW/du
    float w_re = b[2 * ORDER], w_im = b[2 * ORDER + 1], d_re = 0.0f, d_im = 0.0f;
    for (int l = ORDER - 1; l >= 0; --l) {
        const float nd = d_re * ux - d_im * uy + w_re;
        d_im = d_re * uy + d_im * ux + w_im;
        d_re = nd;
        const float nw = w_re * ux - w_im * uy + b[2 * l];
        w_im = w_re * uy + w_im * ux + b[2 * l + 1];
        w_re = nw;
    }
    potential = -2.0f * w_re;
    ex = 2.0f * inv_h * d_re;
    ey = -2.0f * inv_h * d_im;
#else
    float px[ORDER + 1], py[ORDER + 1];
    powers(ux, px);
    powers(uy, py);
    for (int n = 0; n <= ORDER; ++n)
        for (int j = 0; j <= n; ++j) {
            const int i = n - j;
            const float t = b[at(i, j)];
            potential += t * px[i] * py[j];
            if (i > 0) ex -= t * px[i - 1] * py[j];
            if (j > 0) ey -= t * px[i] * py[j - 1];
        }
    ex *= inv_h;
    ey *= inv_h;
#endif
    const int partner_count = rows(leaf + 1) - rows(leaf);
    if (partner_count > ROW_CHUNK) {
        const int extra = (partner_count - 1) / ROW_CHUNK;
        const long long at = (long long)atomicAdd(
            reinterpret_cast<unsigned long long*>(&status(1)), (unsigned long long)extra);
        for (int c = 0; c < extra && at + c < more.shape[0]; ++c) {
            more(at + c, 0) = (int)k;
            more(at + c, 1) = (c + 1) * ROW_CHUNK;
        }
    }
    const NearField near = {&sorted(0, 0), &sorted(1, 0), &rel(0, 0), &center(0, 0), &half(0),
                            &start(0), &end(0), rows.data, partners.data,
                            softening * softening, with_potential != 0};
    const long long i = perm(k);
    if (!near_sum(near, k, leaf, 0, potential, ex, ey)) tree_d_3d_report(&status(0), i + 1);
    field(0, i) = field_scale * ex;
    field(1, i) = field_scale * ey;
    if (with_potential)
        phi(i) = phi_scale * (potential + log_shift * (charge_sum - rel(k, 2)));
}

// The rest of the long P2P rows, one thread per entry of `more`.
extern "C" __global__ void device_fmm_long_rows(
    CArray1D<long long> perm, CArray2D<double> sorted, CArray2D<float> rel,
    CArray1D<int> leaf_of, CArray2D<double> center, CArray1D<float> half, CArray1D<int> start,
    CArray1D<int> end, CArray1D<int> rows, CArray1D<int> partners, double softening,
    int with_potential, double phi_scale, double field_scale, CArray2D<int> more,
    long long count, CArray1D<double> phi, CArray2D<double> field, CArray1D<long long> status) {
    const long long t = THREAD;
    if (t >= count) return;
    const long long k = more(t, 0);
    const NearField near = {&sorted(0, 0), &sorted(1, 0), &rel(0, 0), &center(0, 0), &half(0),
                            &start(0), &end(0), rows.data, partners.data,
                            softening * softening, with_potential != 0};
    const long long i = perm(k);
    float potential = 0.0f, ex = 0.0f, ey = 0.0f;
    if (!near_sum(near, k, leaf_of(k), more(t, 1), potential, ex, ey))
        tree_d_3d_report(&status(0), i + 1);
    atomicAdd(&field(0, i), field_scale * ex);
    atomicAdd(&field(1, i), field_scale * ey);
    if (with_potential) atomicAdd(&phi(i), phi_scale * potential);
}
