"""The NumPy version of the ``cart3_m2l_host`` kernel."""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import chunks, expand, term_matrix


def cart3_m2l_host(
    row_start,
    sources,
    dst_center,
    src_center,
    moments,
    softening,
    ex,
    ey,
    ez,
    rec,
    m2l,
    m2l_coef,
    local,
):
    n_coef = moments.shape[1]
    n_nodes = row_start.shape[0] - 1
    eps2 = softening * softening
    scatter = term_matrix(m2l[:, 0], n_coef)
    dst_all, edge_all = expand(row_start[:-1], row_start[1:])
    for part in chunks(np.full(len(edge_all), max(len(m2l), 1))):
        dst, src = dst_all[part], np.asarray(sources[edge_all[part]], dtype=np.intp)
        tx = dst_center[dst, 0] - src_center[src, 0]
        ty = dst_center[dst, 1] - src_center[src, 1]
        tz = dst_center[dst, 2] - src_center[src, 2]
        r2 = tx * tx + ty * ty + tz * tz + eps2
        coef = np.empty((len(dst), n_coef))
        coef[:, 0] = 1.0 / np.sqrt(r2)
        for i in range(1, n_coef):
            n = ex[i] + ey[i] + ez[i]
            s = np.zeros(len(dst))
            if rec[i, 0] >= 0:
                s += (2 * n - 1) * tx * coef[:, rec[i, 0]]
            if rec[i, 1] >= 0:
                s += (2 * n - 1) * ty * coef[:, rec[i, 1]]
            if rec[i, 2] >= 0:
                s += (2 * n - 1) * tz * coef[:, rec[i, 2]]
            if rec[i, 3] >= 0:
                s += (n - 1) * coef[:, rec[i, 3]]
            if rec[i, 4] >= 0:
                s += (n - 1) * coef[:, rec[i, 4]]
            if rec[i, 5] >= 0:
                s += (n - 1) * coef[:, rec[i, 5]]
            coef[:, i] = -s / (n * r2)
        terms = m2l_coef * moments[src][:, m2l[:, 1]] * coef[:, m2l[:, 2]]
        total = np.zeros((n_nodes, n_coef))
        np.add.at(total, dst, terms @ scatter)
        local += total
