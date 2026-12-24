"""The Metal version (Apple-silicon GPU, float32) of the ``octree_octants`` kernel."""

from __future__ import annotations

from tree_d_3d._types import Array
from tree_d_3d.kernels import KERNEL_PACKAGE

_SOURCE = """
    uint k = thread_position_in_grid.x;
    if (k >= perm_shape[0]) return;
    int64_t node = slot_node[k];
    if (node_child[node] < 0) {
        octant[k] = -1;
        return;
    }
    int64_t j = perm[k];
    uint n = pos_shape[1];
    octant[k] = (pos[j] > node_center[3 * node] ? 1 : 0)
        + (pos[n + j] < node_center[3 * node + 1] ? 2 : 0)
        + (pos[2 * n + j] > node_center[3 * node + 2] ? 4 : 0);
"""

_KERNEL = KERNEL_PACKAGE.metal_kernel(
    "tree_d_3d_octree_octants",
    _SOURCE,
    inputs=["pos", "perm", "slot_node", "node_center", "node_child"],
    outputs=["octant"],
)


def octree_octants(
    pos: Array,
    perm: Array,
    slot_node: Array,
    node_center: Array,
    node_child: Array,
    octant: Array,
) -> None:
    """The child octant of every sorted particle (-1: its node does not split)."""
    if perm.shape[0]:
        _KERNEL(pos, perm, slot_node, node_center, node_child, out=octant)
