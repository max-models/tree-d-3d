"""The NumPy version of the ``octree_moments_upward`` kernel, vectorized per level."""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import expand


def octree_moments_upward(
    pos,
    charge,
    perm,
    levels,
    node_center,
    node_start,
    node_end,
    node_child,
    node_q,
    node_qabs,
    node_p,
    node_s,
):
    """Signed moments of every node about its centre, from the deepest level up."""
    for level in range(len(levels) - 2, -1, -1):
        nodes = np.arange(levels[level], levels[level + 1], dtype=np.intp)
        n = len(nodes)
        out = np.zeros((11, n))
        first = node_child[nodes]
        leaf = first < 0
        if leaf.any():
            owner, k = expand(node_start[nodes[leaf]], node_end[nodes[leaf]])
            rows = np.flatnonzero(leaf)[owner]
            j = perm[k]
            c = charge[j]
            dx = pos[0, j] - node_center[nodes[rows], 0]
            dy = pos[1, j] - node_center[nodes[rows], 1]
            dz = pos[2, j] - node_center[nodes[rows], 2]
            for i, w in enumerate(
                (
                    c,
                    np.abs(c),
                    c * dx,
                    c * dy,
                    c * dz,
                    c * dx * dx,
                    c * dx * dy,
                    c * dx * dz,
                    c * dy * dy,
                    c * dy * dz,
                    c * dz * dz,
                )
            ):
                out[i] += np.bincount(rows, w, n)
        if (~leaf).any():
            parent = np.flatnonzero(~leaf)
            rows = np.repeat(parent, 8)
            child = (first[parent][:, None] + np.arange(8)).reshape(-1)
            dx = node_center[child, 0] - node_center[nodes[rows], 0]
            dy = node_center[child, 1] - node_center[nodes[rows], 1]
            dz = node_center[child, 2] - node_center[nodes[rows], 2]
            cq = node_q[child]
            cpx, cpy, cpz = node_p[child, 0], node_p[child, 1], node_p[child, 2]
            vals = (
                cq,
                node_qabs[child],
                cpx + cq * dx,
                cpy + cq * dy,
                cpz + cq * dz,
                node_s[child, 0] + 2.0 * cpx * dx + cq * dx * dx,
                node_s[child, 1] + cpx * dy + cpy * dx + cq * dx * dy,
                node_s[child, 2] + cpx * dz + cpz * dx + cq * dx * dz,
                node_s[child, 3] + 2.0 * cpy * dy + cq * dy * dy,
                node_s[child, 4] + cpy * dz + cpz * dy + cq * dy * dz,
                node_s[child, 5] + 2.0 * cpz * dz + cq * dz * dz,
            )
            for i, w in enumerate(vals):
                out[i] += np.bincount(rows, w, n)
        node_q[nodes], node_qabs[nodes] = out[0], out[1]
        node_p[nodes] = out[2:5].T
        node_s[nodes, 0] = out[5]
        node_s[nodes, 1] = out[6]
        node_s[nodes, 2] = out[7]
        node_s[nodes, 3] = out[8]
        node_s[nodes, 4] = out[9]
        node_s[nodes, 5] = out[10]
