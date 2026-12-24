"""The Pyccel version (CPU) of the ``kick_forces`` kernel of the simulation step.

``kick_forces_numpy.py`` next to this file is the version for machines without Pyccel,
with the same arguments; the folder's ``__init__.py`` declares the kernel (see
`tree_d_3d.kernels`).
"""

# ruff: noqa: F821 -- "float[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors


def kick_forces(
    vel_x: "float[:]",
    vel_y: "float[:]",
    electric_x: "float[:]",
    electric_y: "float[:]",
    charges: "float[:]",
    masses: "float[:]",
    fixed: "bool[:]",
    B_z: float,
    dt: float,
    force_x: "float[:]",
    force_y: "float[:]",
) -> None:
    """Half an electric kick of the mobile particles, and the total force on every one.

    ``electric_x``, ``electric_y`` are the electric force; ``force_x``, ``force_y`` become it plus the
    magnetic force at the new velocity.
    """
    n = charges.shape[0]
    # fmt: off
    #$ omp parallel for private(kick)
    # fmt: on
    for k in range(n):
        if not fixed[k]:
            kick = 0.5 * dt / masses[k]
            vel_x[k] += kick * electric_x[k]
            vel_y[k] += kick * electric_y[k]
        force_x[k] = electric_x[k] + charges[k] * B_z * vel_y[k]
        force_y[k] = electric_y[k] - charges[k] * B_z * vel_x[k]
