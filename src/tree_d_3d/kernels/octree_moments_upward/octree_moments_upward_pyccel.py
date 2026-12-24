"""The Pyccel version (CPU) of the ``octree_moments_upward`` kernel.

Leaves sum their particles; every parent shifts its eight children's moments by
``s = c_child - c_parent`` in one upward pass.
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors


def octree_moments_upward(
    pos: "float[:,:]",
    charge: "float[:]",
    perm: "int64[:]",
    levels: "int64[:]",
    node_center: "float[:,:]",
    node_start: "int64[:]",
    node_end: "int64[:]",
    node_child: "int64[:]",
    node_q: "float[:]",
    node_qabs: "float[:]",
    node_p: "float[:,:]",
    node_s: "float[:,:]",
) -> None:
    """Signed moments of every node about its centre, from the deepest level up."""
    n_levels = levels.shape[0] - 1
    for level in range(n_levels - 1, -1, -1):
        # fmt: off
        #$ omp parallel for private(q, qabs, px, py, pz, sxx, sxy, sxz, syy, syz, szz, xm, ym, zm, k, j, c, dx, dy, dz, first, child, cq, cpx, cpy, cpz) schedule(dynamic, 64)
        # fmt: on
        for node in range(levels[level], levels[level + 1]):
            q = 0.0
            qabs = 0.0
            px = 0.0
            py = 0.0
            pz = 0.0
            sxx = 0.0
            sxy = 0.0
            sxz = 0.0
            syy = 0.0
            syz = 0.0
            szz = 0.0
            xm = node_center[node, 0]
            ym = node_center[node, 1]
            zm = node_center[node, 2]
            first = node_child[node]
            if first < 0:
                for k in range(node_start[node], node_end[node]):
                    j = perm[k]
                    c = charge[j]
                    dx = pos[0, j] - xm
                    dy = pos[1, j] - ym
                    dz = pos[2, j] - zm
                    q += c
                    qabs += abs(c)
                    px += c * dx
                    py += c * dy
                    pz += c * dz
                    sxx += c * dx * dx
                    sxy += c * dx * dy
                    sxz += c * dx * dz
                    syy += c * dy * dy
                    syz += c * dy * dz
                    szz += c * dz * dz
            else:
                for child in range(first, first + 8):
                    dx = node_center[child, 0] - xm
                    dy = node_center[child, 1] - ym
                    dz = node_center[child, 2] - zm
                    cq = node_q[child]
                    cpx = node_p[child, 0]
                    cpy = node_p[child, 1]
                    cpz = node_p[child, 2]
                    q += cq
                    qabs += node_qabs[child]
                    px += cpx + cq * dx
                    py += cpy + cq * dy
                    pz += cpz + cq * dz
                    sxx += node_s[child, 0] + 2.0 * cpx * dx + cq * dx * dx
                    sxy += node_s[child, 1] + cpx * dy + cpy * dx + cq * dx * dy
                    sxz += node_s[child, 2] + cpx * dz + cpz * dx + cq * dx * dz
                    syy += node_s[child, 3] + 2.0 * cpy * dy + cq * dy * dy
                    syz += node_s[child, 4] + cpy * dz + cpz * dy + cq * dy * dz
                    szz += node_s[child, 5] + 2.0 * cpz * dz + cq * dz * dz
            node_q[node] = q
            node_qabs[node] = qabs
            node_p[node, 0] = px
            node_p[node, 1] = py
            node_p[node, 2] = pz
            node_s[node, 0] = sxx
            node_s[node, 1] = sxy
            node_s[node, 2] = sxz
            node_s[node, 3] = syy
            node_s[node, 4] = syz
            node_s[node, 5] = szz
