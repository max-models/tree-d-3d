"""The version of the ``cart_m2l_table_host`` kernel for machines without Pyccel.

``cart_m2l_host_numpy.py`` with the offsets of the cells from the classes of the pairs.
"""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import chunks, expand, term_matrix


def cart_m2l_table_host(
    row_start,
    sources,
    edge_class,
    classes,
    depth,
    root_half,
    moments,
    softening,
    ex,
    ey,
    rec,
    m2l,
    m2l_coef,
    local,
):
    """The local expansion of every cell ``n`` from cells ``sources[row_start[n]:row_start[n + 1]]``.

    See ``cart_m2l_table_host_pyccel``.
    """
    n_coef = moments.shape[1]
    eps2 = softening * softening
    local[...] = 0.0
    scatter = term_matrix(m2l[:, 0], n_coef)
    dst_all, edge_all = expand(row_start[:-1], row_start[1:])
    for part in chunks(np.full(len(edge_all), max(len(m2l), 1))):
        dst, edge = dst_all[part], edge_all[part]
        src = np.asarray(sources[edge], dtype=np.intp)
        kind = classes[edge_class[edge]]
        h = root_half * 0.5 ** (depth[dst] + np.maximum(kind[:, 0], 0))
        tx, ty = kind[:, 1] * h, kind[:, 2] * h
        r2 = tx * tx + ty * ty + eps2
        coef = np.empty((len(dst), n_coef))
        coef[:, 0] = 1.0 / np.sqrt(r2)
        for i in range(1, n_coef):
            n = ex[i] + ey[i]
            s = np.zeros(len(dst))
            if rec[i, 0] >= 0:
                s += (2 * n - 1) * tx * coef[:, rec[i, 0]]
            if rec[i, 1] >= 0:
                s += (2 * n - 1) * ty * coef[:, rec[i, 1]]
            if rec[i, 2] >= 0:
                s += (n - 1) * coef[:, rec[i, 2]]
            if rec[i, 3] >= 0:
                s += (n - 1) * coef[:, rec[i, 3]]
            coef[:, i] = -s / (n * r2)
        terms = m2l_coef * moments[src][:, m2l[:, 1]] * coef[:, m2l[:, 2]]
        np.add.at(local, dst, terms @ scatter)
