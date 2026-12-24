"""The NumPy version of the ``cart3_downward`` kernel."""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import term_matrix
from tree_d_3d.kernels.cart3_moments_upward.cart3_moments_upward_numpy import (
    _monomials3,
)


def cart3_downward(
    levels, node_center, node_child, mono_parent, mono_dir, shift, shift_coef, local
):
    n_coef = local.shape[1]
    scatter = term_matrix(shift[:, 1], n_coef)
    for level in range(len(levels) - 2):
        nodes = np.arange(levels[level], levels[level + 1], dtype=np.intp)
        parent = nodes[node_child[nodes] >= 0]
        if not len(parent):
            continue
        rows = np.repeat(parent, 8)
        child = (node_child[parent][:, None] + np.arange(8)).reshape(-1)
        mono = _monomials3(
            node_center[child, 0] - node_center[rows, 0],
            node_center[child, 1] - node_center[rows, 1],
            node_center[child, 2] - node_center[rows, 2],
            mono_parent,
            mono_dir,
        )
        terms = shift_coef * local[rows][:, shift[:, 0]] * mono[:, shift[:, 2]]
        local[child] += terms @ scatter
