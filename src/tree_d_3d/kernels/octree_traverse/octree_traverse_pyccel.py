"""The Pyccel version (CPU) of the ``octree_traverse`` kernel of the 3D FMM.

Generation-by-generation dual-tree traversal of an octree, producing the M2L
and P2P node-pair lists. Children are 8 per node and the well-separated test
uses the half-diagonal ``sqrt(3) h`` of a cube.
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors

from math import sqrt


def octree_traverse(
    node_center: "float[:,:]",
    node_half: "float[:]",
    node_start: "int64[:]",
    node_end: "int64[:]",
    node_child: "int64[:]",
    theta: float,
    frontier: "int64[:,:]",
    n_frontier: int,
    next_frontier: "int64[:,:]",
    m2l: "int64[:,:]",
    p2p: "int64[:,:]",
    counts: "int64[:]",
) -> None:
    """One generation of the 3D dual-tree traversal."""
    root3 = sqrt(3.0)
    for k in range(n_frontier):
        a = frontier[k, 0]
        b = frontier[k, 1]
        if node_end[a] == node_start[a] or node_end[b] == node_start[b]:
            continue
        leaf_a = node_child[a] < 0
        leaf_b = node_child[b] < 0
        if a == b:
            if leaf_a:
                i = counts[1]
                counts[1] = i + 1
                if i < p2p.shape[0]:
                    p2p[i, 0] = a
                    p2p[i, 1] = a
                else:
                    counts[3] = -1
                continue
            first = node_child[a]
            i = counts[2]
            counts[2] = i + 36
            if i + 36 > next_frontier.shape[0]:
                counts[3] = -1
                continue
            for c in range(8):
                for d in range(c, 8):
                    next_frontier[i, 0] = first + c
                    next_frontier[i, 1] = first + d
                    i += 1
            continue
        dx = node_center[a, 0] - node_center[b, 0]
        dy = node_center[a, 1] - node_center[b, 1]
        dz = node_center[a, 2] - node_center[b, 2]
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        radii = root3 * (node_half[a] + node_half[b])
        if radii < theta * distance:
            i = counts[0]
            counts[0] = i + 1
            if i < m2l.shape[0]:
                m2l[i, 0] = a
                m2l[i, 1] = b
            else:
                counts[3] = -1
            continue
        if leaf_a and leaf_b:
            i = counts[1]
            counts[1] = i + 1
            if i < p2p.shape[0]:
                p2p[i, 0] = a
                p2p[i, 1] = b
            else:
                counts[3] = -1
            continue
        i = counts[2]
        counts[2] = i + 8
        if i + 8 > next_frontier.shape[0]:
            counts[3] = -1
            continue
        if leaf_b or (not leaf_a and node_half[a] >= node_half[b]):
            first = node_child[a]
            for c in range(8):
                next_frontier[i + c, 0] = first + c
                next_frontier[i + c, 1] = b
        else:
            first = node_child[b]
            for c in range(8):
                next_frontier[i + c, 0] = a
                next_frontier[i + c, 1] = first + c
