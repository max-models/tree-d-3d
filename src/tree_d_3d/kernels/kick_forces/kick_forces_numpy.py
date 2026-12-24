"""The version of the ``kick_forces`` kernel for machines without Pyccel."""

from __future__ import annotations


def kick_forces(
    vel_x,
    vel_y,
    electric_x,
    electric_y,
    charges,
    masses,
    fixed,
    B_z,
    dt,
    force_x,
    force_y,
):
    """Half an electric kick, and the total forces: see ``kick_forces_pyccel``."""
    mobile = ~fixed
    kick = 0.5 * dt / masses[mobile]
    vel_x[mobile] += kick * electric_x[mobile]
    vel_y[mobile] += kick * electric_y[mobile]
    force_x[:] = electric_x + charges * B_z * vel_y
    force_y[:] = electric_y - charges * B_z * vel_x
