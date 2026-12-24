"""Charged particles, alone or adopted by a simulation."""

from __future__ import annotations

import numpy as np
from methodcard import method

from tree_d_3d._utils import _finite


@method(
    equations={
        "weight": r"m = w\, m_1, \qquad q = w\, q_1, \qquad \frac{q}{m} = \frac{q_1}{m_1}",
    },
    assumptions=(
        r"$m_1$, $q_1$ per physical particle; a macroparticle of weight $w > 0$ keeps the charge-to-mass ratio",
        r"a fixed source has zero velocity and never moves",
    ),
)
class ChargedBody:
    """A physical particle or weighted macroparticle in consistent units.

    Input mass and charge are per physical particle. Weight multiplies both,
    preserving q/m; stored mass and charge are the totals. A fixed source
    stays immobile. SI inputs give SI outputs.

    State lives in arrays. A simulation adopts its bodies, after which
    ``pos``, ``vel`` and ``force`` are views of columns of the simulation's
    ``(2, N)`` arrays, and reading or assigning any attribute reads or writes
    them. While a simulation runs on the GPU, an attribute read brings the arrays
    back to the host: read it again after a step instead of keeping the view.
    """

    pos = property(
        lambda self: self._state("_pos")[:, self._index],
        lambda self, value: self._state("_pos").__setitem__(
            (slice(None), self._index), value
        ),
    )
    vel = property(
        lambda self: self._state("_vel")[:, self._index],
        lambda self, value: self._state("_vel").__setitem__(
            (slice(None), self._index), value
        ),
    )
    force = property(
        lambda self: self._state("_force")[:, self._index],
        lambda self, value: self._state("_force").__setitem__(
            (slice(None), self._index), value
        ),
    )
    mass = property(
        lambda self: float(self._state("_mass")[self._index]),
        lambda self, value: self._state("_mass").__setitem__(self._index, value),
    )
    charge = property(
        lambda self: float(self._state("_charge")[self._index]),
        lambda self, value: self._state("_charge").__setitem__(self._index, value),
    )
    fixed = property(
        lambda self: bool(self._state("_fixed")[self._index]),
        lambda self, value: self._state("_fixed").__setitem__(self._index, value),
    )

    def _bind(self, pos, vel, force, mass, charge, fixed, index, owner=None) -> None:
        self._owner = owner
        self._pos, self._vel, self._force = pos, vel, force
        self._mass, self._charge, self._fixed = mass, charge, fixed
        self._index = index

    def __init__(
        self,
        x: float,
        y: float,
        vx: float = 0.0,
        vy: float = 0.0,
        mass: float = 1.0,
        charge: float = 1.0,
        *,
        weight: float = 1.0,
        fixed: bool = False,
        z: float | None = None,
        vz: float = 0.0,
    ) -> None:
        if z is None:
            pos = np.array([[x], [y]], dtype=float)
            vel = np.array([[vx], [vy]], dtype=float)
        else:
            pos = np.array([[x], [y], [z]], dtype=float)
            vel = np.array([[vx], [vy], [vz]], dtype=float)
        if not np.all(np.isfinite([pos, vel])):
            raise ValueError("Particle position and velocity must be finite")
        self.weight = _finite("weight", weight, positive=True)
        total_mass = _finite("mass", mass, positive=True) * self.weight
        total_charge = _finite("charge", charge) * self.weight
        _finite("weighted mass", total_mass, positive=True)
        _finite("weighted charge", total_charge)
        if fixed and np.any(vel):
            raise ValueError("A fixed source must have zero velocity")
        self._bind(
            pos,
            vel,
            np.zeros_like(pos),
            np.array([total_mass]),
            np.array([total_charge]),
            np.array([bool(fixed)]),
            0,
        )

    @classmethod
    def from_position(
        cls,
        position,
        velocity=None,
        *,
        mass: float = 1.0,
        charge: float = 1.0,
        weight: float = 1.0,
        fixed: bool = False,
    ) -> ChargedBody:
        """A 2D or 3D body from position (and optionally velocity) sequences."""
        pos = np.asarray(position, dtype=float).reshape(-1)
        vel = (
            np.zeros_like(pos)
            if velocity is None
            else np.asarray(velocity, dtype=float).reshape(-1)
        )
        if pos.shape[0] not in (2, 3) or vel.shape != pos.shape:
            raise ValueError("position and velocity must have 2 or 3 components")
        if pos.shape[0] == 2:
            return cls(
                pos[0], pos[1], vel[0], vel[1], mass, charge, weight=weight, fixed=fixed
            )
        return cls(
            pos[0],
            pos[1],
            vel[0],
            vel[1],
            mass,
            charge,
            weight=weight,
            fixed=fixed,
            z=pos[2],
            vz=vel[2],
        )

    def _state(self, name: str) -> np.ndarray:
        """The array ``name`` that holds this body, brought back from the GPU if needed."""
        if self._owner is not None:
            self._owner._settle()
        return getattr(self, name)

    def reset_force(self) -> None:
        self.force.fill(0.0)

    def add_force(self, fx: float, fy: float, fz: float = 0.0) -> None:
        if self.force.shape[0] == 2:
            self.force += (fx, fy)
        else:
            self.force += (fx, fy, fz)
