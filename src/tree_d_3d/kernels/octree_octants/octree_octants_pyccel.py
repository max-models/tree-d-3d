"""The Pyccel version (CPU) of the ``octree_octants`` kernel.

``octree_octants_cuda.cu`` next to this file is the CUDA version, and
``octree_octants_numpy.py`` the version without Pyccel.
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors


def octree_octants(
    pos: "float[:,:]",
    perm: "int64[:]",
    slot_node: "int64[:]",
    node_center: "float[:,:]",
    node_child: "int64[:]",
    octant: "int64[:]",
) -> None:
    """One level of the octree build: the child octant of every sorted particle.

    ``octant[k]`` is -1 if the node does not split, else 0..7.
    """
    # fmt: off
    #$ omp parallel for private(node, j, q) schedule(dynamic, 4096)
    # fmt: on
    for k in range(perm.shape[0]):
        node = slot_node[k]
        if node_child[node] < 0:
            octant[k] = -1
            continue
        j = perm[k]
        q = 0
        if pos[0, j] > node_center[node, 0]:
            q += 1
        if pos[1, j] < node_center[node, 1]:
            q += 2
        if pos[2, j] > node_center[node, 2]:
            q += 4
        octant[k] = q
