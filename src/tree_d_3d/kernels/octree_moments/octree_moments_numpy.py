"""The NumPy version of the ``octree_moments`` kernel."""

from __future__ import annotations

import numpy as np


def octree_moments(
    pos,
    charge,
    perm,
    node_count,
    node_center,
    node_start,
    node_end,
    node_q,
    node_qabs,
    node_p,
    node_s,
):
    """Signed moments of every node about its centre."""
    for node in range(node_count):
        j = perm[node_start[node] : node_end[node]]
        c = charge[j]
        dx = pos[0, j] - node_center[node, 0]
        dy = pos[1, j] - node_center[node, 1]
        dz = pos[2, j] - node_center[node, 2]
        node_q[node] = np.sum(c)
        node_qabs[node] = np.sum(np.abs(c))
        node_p[node, 0] = np.sum(c * dx)
        node_p[node, 1] = np.sum(c * dy)
        node_p[node, 2] = np.sum(c * dz)
        node_s[node, 0] = np.sum(c * dx * dx)
        node_s[node, 1] = np.sum(c * dx * dy)
        node_s[node, 2] = np.sum(c * dx * dz)
        node_s[node, 3] = np.sum(c * dy * dy)
        node_s[node, 4] = np.sum(c * dy * dz)
        node_s[node, 5] = np.sum(c * dz * dz)
