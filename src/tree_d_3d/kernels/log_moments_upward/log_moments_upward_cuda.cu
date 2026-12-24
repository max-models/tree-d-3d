// The CUDA version (GPU) of the log_moments_upward kernel; log_moments_upward_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments.  Launch once per tree level,
// from the deepest up, with that level's two bounds as levels and
// n_threads=levels(1) - levels(0): one thread per node, which sums its particles (a leaf) or
// shifts its children's moments (M2M).

#include "cunumpy/array_view.cuh"
#include "tree_d_3d/kernels/barnes_hut.cuh"

extern "C" __global__
void log_moments_upward(
    Array2D<double> pos,
    Array1D<double> charge,
    Array1D<long long> perm,
    Array1D<long long> levels,
    Array2D<double> node_center,
    Array1D<long long> node_start,
    Array1D<long long> node_end,
    Array1D<long long> node_child,
    Array2D<double> binomial,
    Array1D<double> node_qabs,
    Array2D<double> moment_re,
    Array2D<double> moment_im
) {
    const long long node = levels(0) + blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (node >= levels(1)) return;
    const long long order = moment_re.shape[1] - 1;
    const double xmid = node_center(node, 0);
    const double ymid = node_center(node, 1);
    double sum_re[TREE_D_3D_MAX_ORDER + 1];
    double sum_im[TREE_D_3D_MAX_ORDER + 1];
    for (long long n = 0; n <= order; ++n) sum_re[n] = sum_im[n] = 0.0;
    double qabs = 0.0;
    const long long first = node_child(node);
    if (first < 0) {
        for (long long k = node_start(node); k < node_end(node); ++k) {
            const long long j = perm(k);
            const double q = charge(j);
            qabs += fabs(q);
            const double dx = pos(0, j) - xmid;
            const double dy = pos(1, j) - ymid;
            double power_re = q, power_im = 0.0;
            for (long long n = 0; n <= order; ++n) {
                sum_re[n] += power_re;
                sum_im[n] += power_im;
                const double next_re = power_re * dx - power_im * dy;
                power_im = power_re * dy + power_im * dx;
                power_re = next_re;
            }
        }
    } else {
        double shift_re[TREE_D_3D_MAX_ORDER + 1];
        double shift_im[TREE_D_3D_MAX_ORDER + 1];
        for (long long child = first; child < first + 4; ++child) {
            if (node_end(child) == node_start(child)) continue;
            qabs += node_qabs(child);
            const double s_re = node_center(child, 0) - xmid;
            const double s_im = node_center(child, 1) - ymid;
            shift_re[0] = 1.0;
            shift_im[0] = 0.0;
            for (long long n = 1; n <= order; ++n) {
                shift_re[n] = shift_re[n - 1] * s_re - shift_im[n - 1] * s_im;
                shift_im[n] = shift_re[n - 1] * s_im + shift_im[n - 1] * s_re;
            }
            for (long long m = 0; m <= order; ++m) {
                const double a_re = moment_re(child, m), a_im = moment_im(child, m);
                for (long long n = m; n <= order; ++n) {
                    const double c = binomial(n, m);
                    sum_re[n] += c * (a_re * shift_re[n - m] - a_im * shift_im[n - m]);
                    sum_im[n] += c * (a_re * shift_im[n - m] + a_im * shift_re[n - m]);
                }
            }
        }
    }
    node_qabs(node) = qabs;
    for (long long n = 0; n <= order; ++n) {
        moment_re(node, n) = sum_re[n];
        moment_im(node, n) = sum_im[n];
    }
}
