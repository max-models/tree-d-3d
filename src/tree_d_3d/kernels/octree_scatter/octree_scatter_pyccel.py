"""The Pyccel version (CPU) of the ``octree_scatter`` kernel.

``octree_scatter_cuda.cu`` next to this file is the CUDA version, and
``octree_scatter_numpy.py`` the version without Pyccel.
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors


def octree_scatter(
    perm: "int64[:]",
    slot_node: "int64[:]",
    octant: "int64[:]",
    below: "int64[:,:]",
    node_start: "int64[:]",
    node_child: "int64[:]",
    new_perm: "int64[:]",
    new_slot_node: "int64[:]",
) -> None:
    """One level of the octree build: move every particle into its child.

    ``below[k, q]`` counts the slots up to and including ``k`` in octant
    ``q``; the partition is stable, as a serial one.
    """
    # fmt: off
    #$ omp parallel for private(q, node, start, before, child, slot) schedule(dynamic, 4096)
    # fmt: on
    for k in range(perm.shape[0]):
        q = octant[k]
        node = slot_node[k]
        if q < 0:
            new_perm[k] = perm[k]
            new_slot_node[k] = node
            continue
        start = node_start[node]
        before = 0
        if start > 0:
            before = below[start - 1, q]
        child = node_child[node] + q
        slot = node_start[child] + below[k, q] - 1 - before
        new_perm[slot] = perm[k]
        new_slot_node[slot] = child
