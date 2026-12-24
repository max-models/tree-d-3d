"""The version of the ``kick_drift`` kernel for machines without Pyccel."""

from __future__ import annotations

import numpy as np


def kick_drift(
    x, y, vel_x, vel_y, electric_x, electric_y, charges, masses, fixed, B_z, dt
):
    """Half an electric kick, then the exact cyclotron drift: see ``kick_drift_pyccel``."""
    mobile = ~fixed
    kick = 0.5 * dt / masses[mobile]
    vx = vel_x[mobile] + kick * electric_x[mobile]
    vy = vel_y[mobile] + kick * electric_y[mobile]
    angle = charges[mobile] / masses[mobile] * B_z * dt
    c, s = np.cos(angle), np.sin(angle)
    # stable integrals of the rotation, including the B = 0 limit
    a = np.sinc(angle / np.pi)
    b = 0.5 * angle * np.sinc(angle / (2 * np.pi)) ** 2
    x[mobile] += dt * (a * vx + b * vy)
    y[mobile] += dt * (a * vy - b * vx)
    vel_x[mobile] = c * vx + s * vy
    vel_y[mobile] = c * vy - s * vx
