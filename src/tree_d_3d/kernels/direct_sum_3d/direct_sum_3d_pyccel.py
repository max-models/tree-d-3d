"""The Pyccel version (CPU) of the ``direct_sum_3d`` kernel.

All-pairs softened 3D Coulomb potential and field at targets, without ``k_e``.
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors

from math import sqrt


def direct_sum_3d(
    targets: "float[:,:]",
    exclude: "int64[:]",
    pos: "float[:,:]",
    charge: "float[:]",
    softening: float,
    phi: "float[:]",
    field: "float[:,:]",
    status: "int64[:]",
) -> None:
    """All-pairs potential and field at targets; same conventions as the octree."""
    eps2 = softening * softening
    num_targets = targets.shape[1]
    num_sources = pos.shape[1]
    num_bad = 0
    # fmt: off
    #$ omp parallel for private(tx, ty, tz, skip, potential, ex, ey, ez, bad, j, c, dx, dy, dz, r2, inv_r, inv_r3) reduction(+:num_bad) schedule(dynamic, 8)
    # fmt: on
    for i in range(num_targets):
        tx = targets[0, i]
        ty = targets[1, i]
        tz = targets[2, i]
        skip = exclude[i]
        potential = 0.0
        ex = 0.0
        ey = 0.0
        ez = 0.0
        bad = False
        for j in range(num_sources):
            c = charge[j]
            if j == skip or c == 0.0:
                continue
            dx = tx - pos[0, j]
            dy = ty - pos[1, j]
            dz = tz - pos[2, j]
            r2 = dx * dx + dy * dy + dz * dz + eps2
            if r2 == 0.0:
                bad = True
                break
            inv_r = 1.0 / sqrt(r2)
            inv_r3 = inv_r * inv_r * inv_r
            potential += c * inv_r
            ex += c * inv_r3 * dx
            ey += c * inv_r3 * dy
            ez += c * inv_r3 * dz
        if bad:
            num_bad += 1
            phi[i] = 1.0e300
        else:
            phi[i] = potential
            field[0, i] = ex
            field[1, i] = ey
            field[2, i] = ez
    if num_bad > 0:
        for i in range(num_targets):
            if phi[i] == 1.0e300:
                phi[i] = 0.0
                status[0] = i + 1
                return
