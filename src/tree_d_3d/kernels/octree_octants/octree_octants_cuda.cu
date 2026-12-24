// The CUDA version (GPU) of the octree_octants kernel; one thread per sorted slot.

#include "cunumpy/array_view.cuh"

extern "C" __global__
void octree_octants(
    Array2D<double> pos,
    Array1D<long long> perm,
    Array1D<long long> slot_node,
    Array2D<double> node_center,
    Array1D<long long> node_child,
    Array1D<long long> octant
) {
    const long long k = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (k >= perm.shape[0]) return;
    const long long node = slot_node(k);
    if (node_child(node) < 0) {
        octant(k) = -1;
        return;
    }
    const long long j = perm(k);
    octant(k) = (pos(0, j) > node_center(node, 0) ? 1 : 0)
        + (pos(1, j) < node_center(node, 1) ? 2 : 0)
        + (pos(2, j) > node_center(node, 2) ? 4 : 0);
}
