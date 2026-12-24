// The CUDA version (GPU) of the octree_moments kernel; one thread per node.

#include "cunumpy/array_view.cuh"

extern "C" __global__
void octree_moments(
    Array2D<double> pos,
    Array1D<double> charge,
    Array1D<long long> perm,
    long long node_count,
    Array2D<double> node_center,
    Array1D<long long> node_start,
    Array1D<long long> node_end,
    Array1D<double> node_q,
    Array1D<double> node_qabs,
    Array2D<double> node_p,
    Array2D<double> node_s
) {
    const long long node = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (node >= node_count) return;
    double q = 0.0, qabs = 0.0, px = 0.0, py = 0.0, pz = 0.0;
    double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
    const double xm = node_center(node, 0);
    const double ym = node_center(node, 1);
    const double zm = node_center(node, 2);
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
