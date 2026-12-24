// The CUDA version (GPU) of the direct_sum_3d kernel; one thread per target.

#include "cunumpy/array_view.cuh"
#include "tree_d_3d/kernels/barnes_hut.cuh"

extern "C" __global__
void direct_sum_3d(
    Array2D<double> targets,
    Array1D<long long> exclude,
    Array2D<double> pos,
    Array1D<double> charge,
    double softening,
    Array1D<double> phi,
    Array2D<double> field,
    Array1D<long long> status
) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= targets.shape[1]) return;
    const double eps2 = softening * softening;
    const double tx = targets(0, i);
    const double ty = targets(1, i);
    const double tz = targets(2, i);
    const long long skip = exclude(i);
    double potential = 0.0, ex = 0.0, ey = 0.0, ez = 0.0;
    for (long long j = 0; j < pos.shape[1]; ++j) {
        const double c = charge(j);
        if (j == skip || c == 0.0) continue;
        const double dx = tx - pos(0, j);
        const double dy = ty - pos(1, j);
        const double dz = tz - pos(2, j);
        const double r2 = dx * dx + dy * dy + dz * dz + eps2;
        if (r2 == 0.0) {
            tree_d_3d_report(&status(0), i + 1);
            return;
        }
        const double inv_r = 1.0 / sqrt(r2);
        const double inv_r3 = inv_r * inv_r * inv_r;
        potential += c * inv_r;
        ex += c * inv_r3 * dx;
        ey += c * inv_r3 * dy;
        ez += c * inv_r3 * dz;
    }
    phi(i) = potential;
    field(0, i) = ex;
    field(1, i) = ey;
    field(2, i) = ez;
}
