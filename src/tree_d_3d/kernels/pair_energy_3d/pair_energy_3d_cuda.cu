// The CUDA version (GPU) of the pair_energy_3d kernel; one thread per particle.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "tree_d_3d/kernels/barnes_hut.cuh"

extern "C" __global__
void pair_energy_3d(
    Array2D<double> pos,
    Array1D<double> charge,
    double softening,
    Array1D<long long> status,
    Array1D<double> energy
) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    const long long n = pos.shape[1];
    if (i >= n) return;
    const double ci = charge(i);
    if (ci == 0.0) return;
    const double eps2 = softening * softening;
    double partial = 0.0;
    for (long long j = i + 1; j < n; ++j) {
        const double cj = charge(j);
        if (cj == 0.0) continue;
        const double dx = pos(0, i) - pos(0, j);
        const double dy = pos(1, i) - pos(1, j);
        const double dz = pos(2, i) - pos(2, j);
        const double r2 = dx * dx + dy * dy + dz * dz + eps2;
        if (r2 == 0.0) {
            tree_d_3d_report(&status(0), 1);
            return;
        }
        partial += cj / sqrt(r2);
    }
    cunumpy_atomic_add(&energy(0), ci * partial);
}
