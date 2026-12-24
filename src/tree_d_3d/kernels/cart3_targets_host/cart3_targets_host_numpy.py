"""The NumPy version of the ``cart3_targets_host`` kernel."""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import leaf_particles, target_pairs
from tree_d_3d.kernels.cart3_moments_upward.cart3_moments_upward_numpy import (
    _monomials3,
)


def cart3_targets_host(
    tpos,
    texclude,
    t_count,
    t_center,
    t_start,
    t_end,
    t_child,
    local,
    mono_parent,
    mono_dir,
    ex_pow,
    ey_pow,
    ez_pow,
    grad,
    row_start,
    partners,
    spos,
    scharge,
    sindex,
    s_start,
    s_end,
    softening,
    phi,
    field,
):
    eps2 = softening * softening
    n = len(phi)
    leaf, k = leaf_particles(t_count, t_start, t_end, t_child)
    mono = _monomials3(
        tpos[0, k] - t_center[leaf, 0],
        tpos[1, k] - t_center[leaf, 1],
        tpos[2, k] - t_center[leaf, 2],
        mono_parent,
        mono_dir,
    )
    pot = np.zeros(n)
    exf = np.zeros(n)
    eyf = np.zeros(n)
    ezf = np.zeros(n)
    pot[k] = np.sum(local[leaf] * mono, axis=1)
    for i in range(local.shape[1]):
        if grad[i, 0] >= 0:
            exf[k] -= ex_pow[i] * local[leaf, i] * mono[:, grad[i, 0]]
        if grad[i, 1] >= 0:
            eyf[k] -= ey_pow[i] * local[leaf, i] * mono[:, grad[i, 1]]
        if grad[i, 2] >= 0:
            ezf[k] -= ez_pow[i] * local[leaf, i] * mono[:, grad[i, 2]]
    bad = np.zeros(n, dtype=bool)
    for i, j in target_pairs(
        t_start, t_end, t_child, t_count, row_start, partners, s_start, s_end
    ):
        c = scharge[j]
        use = (c != 0.0) & (sindex[j] != texclude[i])
        i, j, c = i[use], j[use], c[use]
        dx = tpos[0, i] - spos[0, j]
        dy = tpos[1, i] - spos[1, j]
        dz = tpos[2, i] - spos[2, j]
        r2 = dx * dx + dy * dy + dz * dz + eps2
        coincident = r2 == 0.0
        if coincident.any():
            bad[i[coincident]] = True
            keep = ~coincident
            i, c, dx, dy, dz, r2 = (a[keep] for a in (i, c, dx, dy, dz, r2))
        inv_r = 1.0 / np.sqrt(r2)
        cr3 = c * inv_r**3
        pot += np.bincount(i, c * inv_r, n)
        exf += np.bincount(i, cr3 * dx, n)
        eyf += np.bincount(i, cr3 * dy, n)
        ezf += np.bincount(i, cr3 * dz, n)
    phi[k] = np.where(bad[k], 1.0e300, pot[k])
    field[0, k] = exf[k]
    field[1, k] = eyf[k]
    field[2, k] = ezf[k]
