"""The Metal version (Apple-silicon GPU) of the ``octree_scatter`` kernel."""

from __future__ import annotations

from tree_d_3d._types import Array
from tree_d_3d.kernels import KERNEL_PACKAGE

_SOURCE = """
    uint k = thread_position_in_grid.x;
    if (k >= perm_shape[0]) return;
    int64_t q = octant[k];
    int64_t node = slot_node[k];
    if (q < 0) {
        new_perm[k] = perm[k];
        new_slot_node[k] = node;
        return;
    }
    int64_t start = node_start[node];
    int64_t before = start > 0 ? below[(start - 1) * 8 + q] : 0;
    int64_t child = node_child[node] + q;
    int64_t slot = node_start[child] + below[k * 8 + q] - 1 - before;
    new_perm[slot] = perm[k];
    new_slot_node[slot] = child;
"""

_KERNEL = KERNEL_PACKAGE.metal_kernel(
    "tree_d_3d_octree_scatter",
    _SOURCE,
    inputs=["perm", "slot_node", "octant", "below", "node_start", "node_child"],
    outputs=["new_perm", "new_slot_node"],
)


def octree_scatter(
    perm: Array,
    slot_node: Array,
    octant: Array,
    below: Array,
    node_start: Array,
    node_child: Array,
    new_perm: Array,
    new_slot_node: Array,
) -> None:
    """Move every particle of a split node into its child, stably."""
    if perm.shape[0]:
        _KERNEL(
            perm,
            slot_node,
            octant,
            below,
            node_start,
            node_child,
            out=(new_perm, new_slot_node),
        )
