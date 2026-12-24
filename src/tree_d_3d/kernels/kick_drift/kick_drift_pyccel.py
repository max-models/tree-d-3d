"""The Pyccel version (CPU) of the ``kick_drift`` kernel of the simulation step.

``kick_drift_numpy.py`` next to this file is the version for machines without Pyccel,
with the same arguments; the folder's ``__init__.py`` declares the kernel (see
`tree_d_3d.kernels`).
"""

# ruff: noqa: F821 -- "float[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors

from math import cos, sin


def kick_drift(
    x: "float[:]",
    y: "float[:]",
    vel_x: "float[:]",
    vel_y: "float[:]",
    electric_x: "float[:]",
    electric_y: "float[:]",
    charges: "float[:]",
    masses: "float[:]",
    fixed: "bool[:]",
    B_z: float,
    dt: float,
) -> None:
    """Half an electric kick, then the exact cyclotron drift, of the mobile particles.

    ``electric_x``, ``electric_y`` are the electric force. The drift's integrals of the rotation by
    ``angle = q B_z dt / m`` are written with ``sin(h) / h``, ``h = angle / 2``, so they
    hold down to ``B_z = 0``.
    """
    n = charges.shape[0]
    # fmt: off
    #$ omp parallel for private(kick, vx, vy, half, sinc, c, s, along, across)
    # fmt: on
    for k in range(n):
        if fixed[k]:
            continue
        kick = 0.5 * dt / masses[k]
        vx = vel_x[k] + kick * electric_x[k]
        vy = vel_y[k] + kick * electric_y[k]
        half = 0.5 * charges[k] / masses[k] * B_z * dt
        if half == 0.0:
            x[k] += dt * vx
            y[k] += dt * vy
            vel_x[k] = vx
            vel_y[k] = vy
            continue
        c = cos(half)
        s = sin(half)
        sinc = s / half
        # sin(2 h) / (2 h) and (1 - cos(2 h)) / (2 h)
        along = sinc * c
        across = sinc * s
        x[k] += dt * (along * vx + across * vy)
        y[k] += dt * (along * vy - across * vx)
        vel_x[k] = (c * c - s * s) * vx + 2.0 * s * c * vy
        vel_y[k] = (c * c - s * s) * vy - 2.0 * s * c * vx
