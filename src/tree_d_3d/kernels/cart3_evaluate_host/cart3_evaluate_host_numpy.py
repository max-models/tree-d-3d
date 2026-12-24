"""The NumPy version of the ``cart3_evaluate_host`` kernel."""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import leaf_particles, near_pairs
from tree_d_3d.kernels.cart3_moments_upward.cart3_moments_upward_numpy import (
    _monomials3,
)


def cart3_evaluate_host(
    spos,
    scharge,
    node_count,
    node_center,
    node_start,
    node_end,
    node_child,
    local,
    mono_parent,
    mono_dir,
    ex,
    ey,
    ez,
    grad,
    pairs,
    count,
    softening,
    phi,
    field,
    status,
):
    eps2 = softening * softening
    n = len(phi)
    nf = field.shape[1]  # Pyccel's layout may keep a spare column
    leaf, k = leaf_particles(node_count, node_start, node_end, node_child)
    mono = _monomials3(
        spos[0, k] - node_center[leaf, 0],
        spos[1, k] - node_center[leaf, 1],
        spos[2, k] - node_center[leaf, 2],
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
            exf[k] -= ex[i] * local[leaf, i] * mono[:, grad[i, 0]]
        if grad[i, 1] >= 0:
            eyf[k] -= ey[i] * local[leaf, i] * mono[:, grad[i, 1]]
        if grad[i, 2] >= 0:
            ezf[k] -= ez[i] * local[leaf, i] * mono[:, grad[i, 2]]
    for ka, kb in near_pairs(node_start, node_end, pairs, count):
        qi = scharge[ka]
        qj = scharge[kb]
        dx = spos[0, ka] - spos[0, kb]
        dy = spos[1, ka] - spos[1, kb]
        dz = spos[2, ka] - spos[2, kb]
        r2 = dx * dx + dy * dy + dz * dz + eps2
        zero = r2 == 0.0
        if zero.any():
            live = zero & (qi[zero] != 0.0) & (qj[zero] != 0.0)
            if live.any():
                status[0] = int(ka[zero][np.argmax(live)]) + 1
                return
            keep = ~zero
            ka, kb, qi, qj, dx, dy, dz, r2 = (
                a[keep] for a in (ka, kb, qi, qj, dx, dy, dz, r2)
            )
        inv_r = 1.0 / np.sqrt(r2)
        inv_r3 = inv_r**3
        pot += np.bincount(ka, qj * inv_r, n) + np.bincount(kb, qi * inv_r, n)
        for axis, d in enumerate((dx, dy, dz)):
            f = qj * inv_r3 * d
            field[axis] += np.bincount(ka, f, nf) - np.bincount(kb, qi * inv_r3 * d, nf)
    phi += pot
    field[0, :n] += exf
    field[1, :n] += eyf
    field[2, :n] += ezf
