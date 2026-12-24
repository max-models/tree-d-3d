"""The NumPy version of the ``cart3_moments_upward`` kernel."""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import expand, term_matrix


def _monomials3(dx, dy, dz, mono_parent, mono_dir, first=None):
    n_coef = len(mono_parent)
    out = np.empty((len(dx), n_coef))
    out[:, 0] = 1.0 if first is None else first
    for i in range(1, n_coef):
        d = (dx, dy, dz)[int(mono_dir[i])]
        out[:, i] = out[:, mono_parent[i]] * d
    return out


def cart3_moments_upward(
    pos,
    charge,
    perm,
    levels,
    node_center,
    node_start,
    node_end,
    node_child,
    mono_parent,
    mono_dir,
    shift,
    shift_coef,
    moments,
):
    n_coef = moments.shape[1]
    scatter = term_matrix(shift[:, 0], n_coef)
    for level in range(len(levels) - 2, -1, -1):
        nodes = np.arange(levels[level], levels[level + 1], dtype=np.intp)
        out = np.zeros((len(nodes), n_coef))
        first = node_child[nodes]
        leaf = first < 0
        if leaf.any():
            owner, k = expand(node_start[nodes[leaf]], node_end[nodes[leaf]])
            rows = np.flatnonzero(leaf)[owner]
            j = perm[k]
            mono = _monomials3(
                pos[0, j] - node_center[nodes[rows], 0],
                pos[1, j] - node_center[nodes[rows], 1],
                pos[2, j] - node_center[nodes[rows], 2],
                mono_parent,
                mono_dir,
                first=charge[j],
            )
            np.add.at(out, rows, mono)
        if (~leaf).any():
            parent = np.flatnonzero(~leaf)
            rows = np.repeat(parent, 8)
            child = (first[parent][:, None] + np.arange(8)).reshape(-1)
            mono = _monomials3(
                node_center[child, 0] - node_center[nodes[rows], 0],
                node_center[child, 1] - node_center[nodes[rows], 1],
                node_center[child, 2] - node_center[nodes[rows], 2],
                mono_parent,
                mono_dir,
            )
            terms = shift_coef * moments[child][:, shift[:, 1]] * mono[:, shift[:, 2]]
            np.add.at(out, rows, terms @ scatter)
        moments[nodes] = out
