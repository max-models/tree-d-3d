// The push of ElectrostaticSimulation.step on the GPU, one thread per particle: the same
// float64 arithmetic as the NumPy code.  half_kick is k_e dt / 2; fixed particles stay.

#include "cunumpy/array_view.cuh"

#define THREAD (blockDim.x * (long long)blockIdx.x + threadIdx.x)

extern "C" __global__ void device_kick(
    CArray2D<double> field, CArray1D<double> charge_to_mass, CArray1D<bool> fixed,
    double half_kick, CArray2D<double> vel) {
    const long long i = THREAD;
    if (i >= vel.shape[1] || fixed(i)) return;
    const double f = half_kick * charge_to_mass(i);
    vel(0, i) += f * field(0, i);
    vel(1, i) += f * field(1, i);
}

extern "C" __global__ void device_kick_drift(
    CArray2D<double> field, CArray1D<double> charge_to_mass, CArray1D<bool> fixed,
    double half_kick, double b_z, double dt, CArray2D<double> pos, CArray2D<double> vel) {
    const long long i = THREAD;
    if (i >= vel.shape[1] || fixed(i)) return;
    const double f = half_kick * charge_to_mass(i);
    const double vx = vel(0, i) + f * field(0, i);
    const double vy = vel(1, i) + f * field(1, i);
    // sinc(angle), (1 - cos(angle)) / angle and the rotation, with the limit angle = 0
    const double angle = charge_to_mass(i) * b_z * dt;
    double c = 1.0, s = 0.0, a = 1.0, b = 0.0;
    if (angle != 0.0) {
        c = cos(angle);
        s = sin(angle);
        const double sh = sin(0.5 * angle);
        a = s / angle;
        b = 2.0 * sh * sh / angle;
    }
    pos(0, i) += dt * (a * vx + b * vy);
    pos(1, i) += dt * (a * vy - b * vx);
    vel(0, i) = c * vx + s * vy;
    vel(1, i) = c * vy - s * vx;
}
