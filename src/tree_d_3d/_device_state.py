"""The particles of a simulation on the GPU, between the steps that need them on the host."""

from __future__ import annotations

import cunumpy as xp
import numpy as np

from tree_d_3d._utils import _host
from tree_d_3d.device_fmm import DEVICE_LEAF_CAPACITY, DeviceFMM
from tree_d_3d.kernels.device_push import kick, kick_drift
from tree_d_3d.quad import Quad


class DeviceParticles:
    """Positions, velocities and fields of every particle as device arrays.

    `field` and `phi` are the raw sums of `DeviceFMM` (without ``k_e``) at `positions`, or
    None when they have to be computed. The arrays are copies, never views of the host's.
    """

    def _set_rest(self, velocities, masses, charges, fixed) -> None:
        self.velocities = xp.array(velocities)
        self.masses = xp.array(masses)
        self.charges = xp.array(charges)
        self.fixed = xp.array(fixed)
        self.charge_to_mass = self.charges / self.masses
        #: number of charged particles, for the choice of the field method
        self.charged = int(np.count_nonzero(charges))

    def __init__(self, positions, velocities, masses, charges, fixed) -> None:
        self.field = None
        self.phi = None
        self.solver: DeviceFMM | None = None
        #: each particle's row in the host arrays, or None if they are the same
        self.rows = None
        self._settings: tuple | None = None
        self.positions = xp.array(positions)
        self._set_rest(velocities, masses, charges, fixed)

    def update(self, positions, velocities, masses, charges, fixed) -> None:
        """Take the host's arrays; the fields stay if positions and charges are the same."""
        new_positions, new_charges = xp.array(positions), xp.array(charges)
        same = bool(
            (new_positions == self.positions).all()
            & (new_charges == self.charges).all()
        )
        if not same:
            self.field = self.phi = None
        self.positions = new_positions
        self._set_rest(velocities, masses, charges, fixed)

    def keep(self, rows) -> None:
        """Drop the other particles; the host arrays keep them until they are read."""
        self.positions = xp.take(self.positions, rows, axis=1)
        self.velocities = xp.take(self.velocities, rows, axis=1)
        self.masses, self.charges = self.masses[rows], self.charges[rows]
        self.fixed = self.fixed[rows]
        self.charge_to_mass = self.charge_to_mass[rows]
        self.charged = int(xp.count_nonzero(self.charges))
        self.rows = rows if self.rows is None else self.rows[rows]
        self.field = self.phi = None

    def extent(self) -> np.ndarray:
        """``[[x_min, y_min], [x_max, y_max]]`` of the particles; NaN if one is not finite."""
        return _host(xp.stack((self.positions.min(axis=1), self.positions.max(axis=1))))

    def compute_fields(
        self,
        bounds: Quad,
        *,
        theta: float,
        softening: float,
        potential: bool,
        kernel: str,
        order: int,
        leaf_capacity: int | None,
        max_depth: int,
        symmetric: bool,
    ) -> None:
        """Fill `field` (and `phi`) unless they hold for these parameters already."""
        solver = (kernel, order, leaf_capacity, max_depth, symmetric)
        settings = (theta, softening, *solver)
        if settings != self._settings:
            self.field = self.phi = None
            if self._settings is None or solver != self._settings[2:]:
                self.solver = DeviceFMM(
                    kernel=kernel,
                    order=order,
                    leaf_capacity=leaf_capacity or DEVICE_LEAF_CAPACITY,
                    max_depth=max_depth,
                    symmetric=symmetric,
                )
            self._settings = settings
        if self.field is not None and (self.phi is not None or not potential):
            return
        assert self.solver is not None
        self.solver.build(self.positions, self.charges, bounds)
        phi, self.field = self.solver.fmm(
            theta=theta, softening=softening, potential=potential
        )
        self.phi = phi if potential else None

    def kick_drift(self, k_e: float, b_z: float, dt: float) -> None:
        """Electric half-kick and exact cyclotron drift over ``dt``."""
        n = self.positions.shape[1]
        kick_drift(
            self.field,
            self.charge_to_mass,
            self.fixed,
            0.5 * dt * k_e,
            b_z,
            dt,
            self.positions,
            self.velocities,
            n_threads=n,
        )
        self.field = self.phi = None

    def kick(self, k_e: float, dt: float) -> None:
        """Electric half-kick."""
        kick(
            self.field,
            self.charge_to_mass,
            self.fixed,
            0.5 * dt * k_e,
            self.velocities,
            n_threads=self.positions.shape[1],
        )

    def electric(self, k_e: float) -> np.ndarray:
        """The electric force on every particle, on the host; zero if not computed."""
        if self.field is None:
            return np.zeros(self.positions.shape)
        return _host(k_e * self.charges * self.field)
