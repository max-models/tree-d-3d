// The CUDA version (GPU) of the octree_moments_upward kernel; launch once per
// level from the deepest up with n_threads = levels(1) - levels(0).

#include "cunumpy/array_view.cuh"

extern "C" __global__
void octree_moments_upward(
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
    double q = 0.0, qabs = 0.0, px = 0.0, py = 0.0, pz = 0.0;
    double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
    const double xm = node_center(node, 0);
    const double ym = node_center(node, 1);
    const double zm = node_center(node, 2);
    const long long first = node_child(node);
    if (first < 0) {
        for (long long k = node_start(node); k < node_end(node); ++k) {
            const long long j = perm(k);
            const double c = charge(j);
            const double dx = pos(0, j) - xm;
            const double dy = pos(1, j) - ym;
            const double dz = pos(2, j) - zm;
            q += c;
            qabs += fabs(c);
            px += c * dx;
            py += c * dy;
            pz += c * dz;
            sxx += c * dx * dx;
            sxy += c * dx * dy;
            sxz += c * dx * dz;
            syy += c * dy * dy;
            syz += c * dy * dz;
            szz += c * dz * dz;
        }
    } else {
        for (long long child = first; child < first + 8; ++child) {
            const double dx = node_center(child, 0) - xm;
            const double dy = node_center(child, 1) - ym;
            const double dz = node_center(child, 2) - zm;
            const double cq = node_q(child);
            const double cpx = node_p(child, 0);
            const double cpy = node_p(child, 1);
            const double cpz = node_p(child, 2);
            q += cq;
            qabs += node_qabs(child);
            px += cpx + cq * dx;
            py += cpy + cq * dy;
            pz += cpz + cq * dz;
            sxx += node_s(child, 0) + 2.0 * cpx * dx + cq * dx * dx;
            sxy += node_s(child, 1) + cpx * dy + cpy * dx + cq * dx * dy;
            sxz += node_s(child, 2) + cpx * dz + cpz * dx + cq * dx * dz;
            syy += node_s(child, 3) + 2.0 * cpy * dy + cq * dy * dy;
            syz += node_s(child, 4) + cpy * dz + cpz * dy + cq * dy * dz;
            szz += node_s(child, 5) + 2.0 * cpz * dz + cq * dz * dz;
        }
    }
    node_q(node) = q;
    node_qabs(node) = qabs;
    node_p(node, 0) = px;
    node_p(node, 1) = py;
    node_p(node, 2) = pz;
    node_s(node, 0) = sxx;
    node_s(node, 1) = sxy;
    node_s(node, 2) = sxz;
    node_s(node, 3) = syy;
    node_s(node, 4) = syz;
    node_s(node, 5) = szz;
}
