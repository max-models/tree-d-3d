// The CUDA version (GPU) of the quadtree_moments_upward kernel; quadtree_moments_upward_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Launch once per tree
// level, from the deepest up, with that level's two bounds as levels and
// n_threads=levels(1) - levels(0): one thread per node, which sums its particles (a leaf) or
// shifts its children's moments.

#include "cunumpy/array_view.cuh"

extern "C" __global__
void quadtree_moments_upward(
    Array2D<double> pos,
    Array1D<double> charge,
    Array1D<long long> perm,
    Array1D<long long> levels,
    Array2D<double> node_center,
    Array1D<long long> node_start,
    Array1D<long long> node_end,
    Array1D<long long> node_child,
    Array1D<double> node_q,
    Array1D<double> node_qabs,
    Array2D<double> node_p,
    Array2D<double> node_s
) {
    const long long node = levels(0) + blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (node >= levels(1)) return;
    double q = 0.0, qabs = 0.0, px = 0.0, py = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0;
    const double xmid = node_center(node, 0);
    const double ymid = node_center(node, 1);
    const long long first = node_child(node);
    if (first < 0) {
        for (long long k = node_start(node); k < node_end(node); ++k) {
            const long long j = perm(k);
            const double c = charge(j);
            const double dx = pos(0, j) - xmid;
            const double dy = pos(1, j) - ymid;
            q += c;
            qabs += fabs(c);
            px += c * dx;
            py += c * dy;
            sxx += c * dx * dx;
            sxy += c * dx * dy;
            syy += c * dy * dy;
        }
    } else {
        for (long long child = first; child < first + 4; ++child) {
            const double dx = node_center(child, 0) - xmid;
            const double dy = node_center(child, 1) - ymid;
            const double cq = node_q(child);
            const double cpx = node_p(child, 0);
            const double cpy = node_p(child, 1);
            q += cq;
            qabs += node_qabs(child);
            px += cpx + cq * dx;
            py += cpy + cq * dy;
            sxx += node_s(child, 0) + 2.0 * cpx * dx + cq * dx * dx;
            sxy += node_s(child, 1) + cpx * dy + cpy * dx + cq * dx * dy;
            syy += node_s(child, 2) + 2.0 * cpy * dy + cq * dy * dy;
        }
    }
    node_q(node) = q;
    node_qabs(node) = qabs;
    node_p(node, 0) = px;
    node_p(node, 1) = py;
    node_s(node, 0) = sxx;
    node_s(node, 1) = sxy;
    node_s(node, 2) = syy;
}
