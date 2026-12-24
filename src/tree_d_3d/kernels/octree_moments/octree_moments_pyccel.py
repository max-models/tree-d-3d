"""The Pyccel version (CPU) of the ``octree_moments`` kernel of the 3D tree.

Moments about every node's centre: charge, absolute charge, dipole and the raw
symmetric second-moment tensor packed as xx, xy, xz, yy, yz, zz.
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors


def octree_moments(
    pos: "float[:,:]",
    charge: "float[:]",
    perm: "int64[:]",
    node_count: int,
    node_center: "float[:,:]",
    node_start: "int64[:]",
    node_end: "int64[:]",
    node_q: "float[:]",
    node_qabs: "float[:]",
    node_p: "float[:,:]",
    node_s: "float[:,:]",
) -> None:
    """Signed moments of every node about its centre; ``node_s`` is xx, xy, xz, yy, yz, zz."""
    # fmt: off
    #$ omp parallel for private(q, qabs, px, py, pz, sxx, sxy, sxz, syy, syz, szz, xm, ym, zm, k, j, c, dx, dy, dz) schedule(dynamic, 64)
    # fmt: on
    for node in range(node_count):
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
