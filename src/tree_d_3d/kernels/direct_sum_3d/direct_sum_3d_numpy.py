"""The NumPy version of the ``direct_sum_3d`` kernel, blocked over targets."""

from __future__ import annotations

import numpy as np

CHUNK = 256


def direct_sum_3d(
    targets,
    exclude,
    pos,
    charge,
    softening,
    phi,
    field,
    status,
):
    """All-pairs 3D Coulomb potential and field at targets."""
    eps2 = softening * softening
    for start in range(0, targets.shape[1], CHUNK):
        block = targets[:, start : start + CHUNK]
        d = block[:, :, None] - pos[:, None, :]
        r2 = np.einsum("kij,kij->ij", d, d) + eps2
        c = np.broadcast_to(charge, r2.shape).copy()
        skip = exclude[start : start + CHUNK]
        rows = np.flatnonzero(skip >= 0)
        c[rows, skip[rows]] = 0.0
        bad = (c != 0.0) & (r2 == 0.0)
        if bad.any():
            status[0] = start + int(np.argmax(bad.any(axis=1))) + 1
            return
        r2 = np.where(c != 0.0, r2, 1.0)
        inv_r = 1.0 / np.sqrt(r2)
        stop = start + r2.shape[0]
        phi[start:stop] = np.sum(c * inv_r, axis=1)
        field[:, start:stop] = np.einsum("ij,kij->ki", c * inv_r**3, d)
