"""The Pyccel version (CPU) of the ``octree_build`` kernel of the 3D tree build.

``octree_build_numpy.py`` next to this file is the version for machines without
Pyccel. It builds a 3D octree breadth first from ``n`` particles in one call.
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors


def octree_build(
    sorted_pos: "float[:,:]",
    leaf_capacity: int,
    max_depth: int,
    node_center: "float[:,:]",
    node_half: "float[:]",
    node_start: "int64[:]",
    node_end: "int64[:]",
    node_child: "int64[:]",
    node_depth: "int64[:]",
    perm: "int64[:]",
    levels: "int64[:]",
    slot_node: "int64[:]",
    octant: "int64[:]",
    cursor: "int64[:]",
    new_sorted_pos: "float[:,:]",
    new_perm: "int64[:]",
    new_slot_node: "int64[:]",
    sizes: "int64[:]",
) -> None:
    """Build the octree of the ``n`` particles at ``sorted_pos[:, :n]``.

    Node 0 is the root. A node holding more than ``leaf_capacity`` particles
    above ``max_depth`` splits into eight children (octant bits: 1 = ``x >
    xmid``, 2 = ``y < ymid``, 4 = ``z > zmid``), numbered breadth first in
    their parents' order; particles keep their input order within a child.
    On exit ``perm`` gives the tree order, ``levels[:n_levels + 1]`` bounds the
    nodes of each depth, ``sizes[0]`` is the node count and ``sizes[1]`` the
    number of levels. If the node arrays are too small ``sizes[2]`` becomes 1.
    """
    n = perm.shape[0]
    capacity = cursor.shape[0]
    for k in range(n):
        perm[k] = k
        slot_node[k] = 0
    node_start[0] = 0
    node_end[0] = n
    node_depth[0] = 0
    levels[0] = 0
    levels[1] = 1
    n_levels = 1
    lo = 0
    hi = 1
    sizes[2] = 0
    while True:
        count = hi
        for node in range(lo, hi):
            if (
                node_end[node] - node_start[node] > leaf_capacity
                and node_depth[node] < max_depth
            ):
                if count + 8 > capacity:
                    sizes[2] = 1
                    return
                node_child[node] = count
                half = 0.5 * node_half[node]
                for c in range(8):
                    node_half[count + c] = half
                    node_depth[count + c] = node_depth[node] + 1
                    cursor[count + c] = 0
                xm = node_center[node, 0]
                ym = node_center[node, 1]
                zm = node_center[node, 2]
                for c in range(8):
                    node_center[count + c, 0] = xm + (half if c % 2 else -half)
                    node_center[count + c, 1] = ym + (-half if c % 4 >= 2 else half)
                    node_center[count + c, 2] = zm + (half if c >= 4 else -half)
                count += 8
            else:
                node_child[node] = -1
        if count == hi:
            break
        # the octant of every particle in a splitting node, and the child sizes
        for k in range(n):
            node = slot_node[k]
            child = node_child[node]
            if child < 0:
                octant[k] = -1
                continue
            q = 0
            if sorted_pos[0, k] > node_center[node, 0]:
                q += 1
            if sorted_pos[1, k] < node_center[node, 1]:
                q += 2
            if sorted_pos[2, k] > node_center[node, 2]:
                q += 4
            octant[k] = q
            cursor[child + q] += 1
        for node in range(lo, hi):
            child = node_child[node]
            if child < 0:
                continue
            start = node_start[node]
            for q in range(8):
                size = cursor[child + q]
                node_start[child + q] = start
                node_end[child + q] = start + size
                cursor[child + q] = start
                start += size
        for k in range(n):
            q = octant[k]
            if q < 0:
                slot = k
                new_slot_node[slot] = slot_node[k]
            else:
                child = node_child[slot_node[k]] + q
                slot = cursor[child]
                cursor[child] += 1
                new_slot_node[slot] = child
            new_perm[slot] = perm[k]
            new_sorted_pos[0, slot] = sorted_pos[0, k]
            new_sorted_pos[1, slot] = sorted_pos[1, k]
            new_sorted_pos[2, slot] = sorted_pos[2, k]
        for k in range(n):
            perm[k] = new_perm[k]
            slot_node[k] = new_slot_node[k]
            sorted_pos[0, k] = new_sorted_pos[0, k]
            sorted_pos[1, k] = new_sorted_pos[1, k]
            sorted_pos[2, k] = new_sorted_pos[2, k]
        lo = hi
        hi = count
        n_levels += 1
        levels[n_levels] = hi
    sizes[0] = hi
    sizes[1] = n_levels
