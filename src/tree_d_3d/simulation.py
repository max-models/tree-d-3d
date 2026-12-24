"""Time integration of charged particles in a plane, with fields from the flat tree."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from maybempi import collectives
from methodcard import ConvergenceProblem, Rule, method

from tree_d_3d._device_state import DeviceParticles
from tree_d_3d._profiling import _PROFILE_TAGS
from tree_d_3d._utils import _check, _device, _finite, _host
from tree_d_3d.bodies import ChargedBody
from tree_d_3d.constants import K_E
from tree_d_3d.cube import Cube
from tree_d_3d.device_fmm import MAX_DEVICE_ORDER, DeviceFMM
from tree_d_3d.flat_tree import COULOMB_ORDER, FlatQuadtree, direct_field
from tree_d_3d.kernels import _kernels
from tree_d_3d.octree import COULOMB_ORDER as COULOMB3D_ORDER
from tree_d_3d.octree import FlatOctree
from tree_d_3d.quad import Quad

if TYPE_CHECKING:
    from simgeometry.shapes import Shape

#: ``method="auto"`` sums pairs directly up to this many charged particles.
DIRECT_THRESHOLD: int = 1000


_METHODS = ("auto", "tree", "direct", "fmm")
_PRECISIONS = ("float32", "float64")

#: Particles per leaf of the FMM's tree on the CPU, the fastest for uniform and clustered
#: particles.
FMM_LEAF_CAPACITY = {"log": 96, "coulomb": 96}
#: ``(theta, order)`` of the FMM on the CPU. The translations are cheap next to the near
#: field, so more terms and fewer near cells take less time than ``theta = 0.5`` with order
#: 18 (log) or 4 (coulomb), and are at least as accurate.
FMM_THETA_ORDER = {"log": (0.71, 28), "coulomb": (0.71, 8)}

# name -> (axis, sign): a particle is beyond the wall when
# sign * (coordinate - wall) > 0.
_WALLS = {"x_min": (0, -1), "x_max": (0, 1), "y_min": (1, -1), "y_max": (1, 1)}
_WALLS_3D = {
    **_WALLS,
    "z_min": (2, -1),
    "z_max": (2, 1),
}


def _parse_walls(
    walls: Mapping[str, float], dimension: int = 2
) -> list[tuple[str, int, int, float]]:
    table = _WALLS_3D if dimension == 3 else _WALLS
    unknown = set(walls) - set(table)
    if unknown:
        raise ValueError(
            f"Unknown absorbing walls {sorted(unknown)}; use {list(table)}"
        )
    parsed = [
        (name, *table[name], _finite(name, walls[name]))
        for name in table
        if name in walls
    ]
    pairs = (("x_min", "x_max"), ("y_min", "y_max"))
    if dimension == 3:
        pairs += (("z_min", "z_max"),)
    for low, high in pairs:
        if low in walls and high in walls and not walls[low] < walls[high]:
            raise ValueError(f"{low} must be below {high}")
    return parsed


def _parse_objects(objects: Mapping[str, Shape]) -> dict[str, Shape]:
    for name, shape in objects.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Absorbing objects need nonempty string names")
        if name in _WALLS:
            raise ValueError(f"{name!r} is a wall name; name the object differently")
        if getattr(shape, "ndim", None) != 2 or not hasattr(shape, "contains_points"):
            raise ValueError(
                f"Absorbing object {name!r} must be a 2D simgeometry shape"
            )
    return dict(objects)


class AbsorbedParticles:
    """Particles removed at absorbing walls and objects, in removal order.

    Positions and velocities are taken just after the drift that crossed the
    wall or entered the object, so positions lie up to one step beyond the
    boundary; ``wall`` names the wall or object; ``time`` is the end of
    that step. ``position`` and ``velocity`` are ``(2, M)`` (component-major).
    The bodies themselves are kept in `bodies`, detached from the
    simulation.
    """

    def __init__(self) -> None:
        self.bodies: list[ChargedBody] = []
        self.time = np.zeros(0)
        self.wall = np.zeros(0, dtype=str)
        self.position = np.zeros((2, 0))
        self.velocity = np.zeros((2, 0))
        self.mass = np.zeros(0)
        self.charge = np.zeros(0)

    def record(self, bodies, *, time, walls, positions, velocities, masses, charges):
        if self.position.shape[1] == 0 and positions.shape[0] != self.position.shape[0]:
            self.position = np.zeros((positions.shape[0], 0))
            self.velocity = np.zeros((velocities.shape[0], 0))
        self.bodies.extend(bodies)
        self.time = np.append(self.time, np.full(len(bodies), time))
        self.wall = np.append(self.wall, np.asarray(walls, dtype=str))
        self.position = np.hstack((self.position, positions))
        self.velocity = np.hstack((self.velocity, velocities))
        self.mass = np.append(self.mass, masses)
        self.charge = np.append(self.charge, charges)

    @property
    def total_charge(self) -> float:
        return float(np.sum(self.charge))

    @property
    def kinetic_energy(self) -> float:
        """Kinetic energy carried out through the walls."""
        return float(0.5 * np.sum(self.mass * np.sum(self.velocity**2, axis=0)))

    def counts(self) -> dict[str, int]:
        """Number of particles absorbed at each wall and object."""
        names, counts = np.unique(self.wall, return_counts=True)
        return {str(name): int(count) for name, count in zip(names, counts)}

    def charges(self) -> dict[str, float]:
        """Charge absorbed at each wall and object (per electrode, its collected current times the run time)."""
        return {
            str(name): float(np.sum(self.charge[self.wall == name]))
            for name in np.unique(self.wall)
        }

    def __len__(self) -> int:
        return len(self.bodies)


def _particle_array(name: str, doc: str) -> property:
    """A particle array of the simulation, on the host and current whenever it is read.

    Whoever reads it may also write to it, so the GPU takes the arrays again before
    the next step.
    """

    def get(self) -> np.ndarray:
        self._expose()
        return getattr(self, name)

    def put(self, value) -> None:
        self._expose()
        setattr(self, name, value)

    return property(get, put, doc=doc)


def _drift_rules() -> dict:
    """The SymPy rule of the exact gyration drift: one particle, no field (for the tests)."""
    import sympy

    vx, vy, b_z, dt = sympy.symbols("vx vy B_z dt", real=True)
    angle = b_z * dt
    rule = dt * (sympy.sin(angle) / angle * vx + (1 - sympy.cos(angle)) / angle * vy)

    def call(vx, vy, B_z, dt):
        body = ChargedBody(0.0, 0.0, vx, vy)
        simulation = ElectrostaticSimulation(
            [body], Quad(0.0, 0.0, 1.0), dt=dt, B_z=B_z
        )
        simulation.step()
        return float(body.pos[0])

    ranges = {"vx": (-1.0, 1.0), "vy": (-1.0, 1.0), "B_z": (0.1, 3.0)}
    return {"drift": Rule(rule, call, ranges | {"dt": (0.1, 1.0)})}


def _orbit_problem() -> ConvergenceProblem:
    """A circular orbit about a fixed softened charge in a magnetic field.

    An electron (``q = -1``, ``m = 1``) at radius 1 about a fixed ion, ``k_e = 1``,
    ``epsilon = 0.1``, ``B_z = 0.7``: the electric and magnetic forces both point inward,
    so the orbit is circular for ``v^2 = F_e + v B_z``, ``F_e = (1 + epsilon^2)^{-3/2}``.
    The error is the distance to the exact position after ``t = 2``.
    """
    softening, b_z, time = 0.1, 0.7, 2.0
    attraction = (1 + softening**2) ** (-1.5)
    speed = 0.5 * (b_z + np.sqrt(b_z**2 + 4 * attraction))
    exact = np.array([np.cos(speed * time), np.sin(speed * time)])

    def error(dt: float) -> float:
        electron = ChargedBody(1.0, 0.0, vy=speed, charge=-1.0)
        ion = ChargedBody(0.0, 0.0, fixed=True)
        simulation = ElectrostaticSimulation(
            [electron, ion],
            Quad(0.0, 0.0, 2.0),
            theta=0.0,
            k_e=1.0,
            softening=softening,
            dt=dt,
            B_z=b_z,
        )
        for _ in range(round(time / dt)):
            simulation.step()
        return float(np.linalg.norm(electron.pos - exact))

    return ConvergenceProblem(error, steps=[0.04, 0.02, 0.01, 0.005])


def _pair_energy_rules() -> dict:
    """The SymPy rules of the exact pair energy of two charges (for the tests)."""
    import sympy

    x, q1, q2, k_e, eps, r_0 = sympy.symbols("x q1 q2 k_e eps r_0", positive=True)
    coulomb = k_e * q1 * q2 / sympy.sqrt(x**2 + eps**2)
    log = -k_e * q1 * q2 * sympy.log((x**2 + eps**2) / r_0**2)

    def energy(kernel: str):
        def call(x, q1, q2, k_e, eps, r_0=1.0):
            bodies = [ChargedBody(0.0, 0.0, charge=q1), ChargedBody(x, 0.0, charge=q2)]
            simulation = ElectrostaticSimulation(
                bodies,
                Quad(0.0, 0.0, 4.0),
                k_e=k_e,
                softening=eps,
                kernel=kernel,
                reference_radius=r_0,
            )
            return simulation.get_potential_energy(exact=True)

        return call

    ranges = {"x": (0.2, 3.0), "eps": (0.0, 0.5), "r_0": (0.5, 2.0)}
    return {
        "coulomb_pairs": Rule(coulomb, energy("coulomb"), ranges),
        "log_pairs": Rule(log, energy("log"), ranges),
    }


@method(
    equations={
        "motion": r"m_i \dot{\mathbf v}_i = q_i\big(\mathbf E(\mathbf r_i) + \mathbf v_i \times B_z\hat{\mathbf z}\big), \qquad \dot{\mathbf r}_i = \mathbf v_i, \qquad \mathbf E(\mathbf r_i) = k_e\, \mathbf E_\mathrm{raw}(\mathbf r_i;\, j \ne i)",
        "energy": r"K = \frac12\sum_i m_i v_i^2, \qquad U = \frac12\sum_i q_i \phi_i",
        "momentum": r"\mathbf P = \sum_i m_i \mathbf v_i, \qquad L_z = \sum_i m_i (x_i v_{y,i} - y_i v_{x,i})",
        "absorption": r"\text{removed after a drift if } s\,(x_\mathrm{axis} - x_\mathrm{wall}) > 0, \text{ or if the chord } \mathbf r^n \to \mathbf r^{n+1} \text{ enters an object}",
        "method": r"\texttt{auto}: \text{direct if } \theta = 0 \text{ or } N_\mathrm{charged} \le N_\mathrm{direct}; \text{ else the FMM (log, } \theta < 1\text{), else the tree walk}",
    },
    assumptions=(
        r"free space, nonrelativistic, a uniform static $B_z$; the self-field is excluded ($j \ne i$); fixed sources never move",
        r"finite-$\theta$ forces are not pairwise symmetric (except the FMM with `symmetric=True`): momentum and energy are conserved to the tree error",
        r"absorbing walls and objects only remove particles: no image charges, no wall potential",
    ),
    components=(
        "tree_d_3d.simulation.ElectrostaticSimulation.step",
        "tree_d_3d.simulation.ElectrostaticSimulation.get_potential_energy",
        "tree_d_3d.bodies.ChargedBody",
        "tree_d_3d.flat_tree.direct_field",
        "tree_d_3d.flat_tree.FlatQuadtree.evaluate",
        "tree_d_3d.flat_tree.FlatQuadtree.fmm",
    ),
)
class ElectrostaticSimulation:
    """Isolated, nonrelativistic electrostatic N-body dynamics in a plane.

    Bounds are the initial tree extent, not physical walls. Without
    ``absorbing_walls`` all sources are retained. Symmetric electric kicks around an exact uniform-B drift give a
    second-order scheme, reducing to velocity Verlet when B=0. Positions and
    velocities are synchronized. Resolve close encounters and oscillations
    by reducing dt; softening changes the interaction below that length scale.

    ``method`` selects the field evaluation: ``"tree"`` (Barnes-Hut at
    ``theta``), ``"direct"`` (exact all-pairs sum), or ``"auto"``, which sums
    directly for ``theta == 0`` or at most ``direct_threshold`` charged
    particles, where that is exact and faster. Fields are cached and reused while positions, charges and
    parameters are unchanged, so one step costs one field evaluation.

    ``absorbing_walls`` maps any of ``x_min``, ``x_max``, ``y_min`` and
    ``y_max`` to a wall coordinate. A particle that ends a drift beyond a wall
    is removed before the end-of-step field evaluation and stops acting as a
    source; see `absorbed`. Walls only remove particles: the field
    stays free-space, with no image charges or wall potential.

    ``absorbing_objects`` maps names to 2D `simgeometry` shapes (a
    ``Circle``, ``Polygon``, ``Aperture2D``, ...). A particle that ends a drift
    inside one is removed the same way and recorded under its name; an
    inverted shape absorbs everything outside it, such as a round chamber
    wall. The whole step is tested, not just its end, so a particle cannot
    jump over a plate thinner than ``|v| dt``: it is absorbed by the object
    whose boundary its step crosses first (``Polygon`` and ``Aperture2D``
    exactly, by simgeometry's compiled swept polygon kernel; other shapes by
    their ``crossings``). The step is the straight chord from the old to the
    new position: with ``B_z`` it lies within ``|v| dt theta / 8`` of the
    gyration arc, ``theta`` the gyration angle per step. Like walls,
    objects do not change the field: for electrodes, pair them with
    `tree_d_3d.BoundaryIntegralElectrodes`.

    ``kernel="log"`` makes every particle an infinite line charge per unit
    length along z, the interaction of 2D Cartesian PIC, instead of a point
    charge in the plane. Its pair energy is ``-2 k_e q_i q_j ln(r / r_0)``
    with ``r_0 = reference_radius``, which shifts the potential energy but
    not the forces. ``method="fmm"`` is the O(N) fast multipole method of
    `FlatQuadtree.fmm`, which ``"auto"`` selects above ``direct_threshold``
    for ``theta < 1`` (for point charges in one process only, and on the GPU
    in float32 only: otherwise it walks the tree). ``order`` is the expansion order: complex
    terms for line charges, the total degree of the Cartesian terms for point charges. With
    neither ``theta`` nor ``order`` given, the FMM on the CPU takes both from
    `FMM_THETA_ORDER`; otherwise ``theta`` defaults to 0.5 and ``order`` to
    18 (log) or `tree_d_3d.flat_tree.COULOMB_ORDER`.
    ``leaf_capacity`` defaults to `FMM_LEAF_CAPACITY` for the FMM and 8 otherwise. In 3D
    (a `Cube`) the FMM defaults to theta 0.5, `tree_d_3d.octree.COULOMB_ORDER` and leaves of 32.

    Finite-theta forces are not pairwise symmetric: check energy and momentum
    convergence.

    On the CuPy backend, above ``direct_threshold`` and for ``theta < 1``, the
    particles stay on the GPU from step to step and `tree_d_3d.device_fmm.DeviceFMM`
    computes their fields in float32 (``precision=None`` or ``"float32"``; positions
    and velocities stay float64). Reading ``positions``, a body's ``pos`` or any other
    particle attribute brings the particles back to the host, and the next step takes
    them to the GPU again: read the attribute again after a step before using or
    changing it, since an array kept from before is out of date and changes to it are
    lost. Absorption runs on the GPU too. ``precision="float64"`` keeps
    the particles on the host and uses `FlatQuadtree`.

    ``comm``, an MPI communicator, shares the particles out over its ranks: each
    rank passes its own bodies, gathers everyone's to build the whole tree and
    evaluates its own (`maybempi.collectives`). The diagnostics are sums over the
    ranks, so every rank must call them.
    """

    positions = _particle_array("_positions", "Positions ``(2, N)`` or ``(3, N)``.")
    velocities = _particle_array("_velocities", "Velocities ``(2, N)`` or ``(3, N)``.")
    forces = _particle_array(
        "_forces", "Total forces ``(2, N)`` or ``(3, N)`` of the last step."
    )
    masses = _particle_array("_masses", "Masses ``(N,)``.")
    charges = _particle_array("_charges", "Charges ``(N,)``.")
    fixed = _particle_array("_fixed", "Whether each particle never moves, ``(N,)``.")

    def _set_forces(self) -> None:
        """The total force from the electric one and the velocities."""
        vel = self._velocities
        if self._dimension == 2:
            self._forces[:] = self._electric + self._charges * self.B_z * np.stack(
                (vel[1], -vel[0])
            )
        else:
            self._forces[:] = self._electric + self._charges * self.B_z * np.stack(
                (vel[1], -vel[0], np.zeros_like(vel[0]))
            )

    def _keep_rows(self, rows: np.ndarray) -> None:
        """Drop the other particles from the host arrays; `_bind_bodies` does the bodies."""
        for name in ("_positions", "_velocities", "_forces"):
            setattr(self, name, np.take(getattr(self, name), rows, axis=1))
        for name in ("_masses", "_charges", "_fixed"):
            setattr(self, name, getattr(self, name)[rows])
        self._members = rows if self._members is None else self._members[rows]
        self._sources = None

    def _pull(self) -> None:
        """Bring the host arrays up to date with the particles on the GPU."""
        device = self._device
        if device is None or not self._device_ahead:
            return
        self._device_ahead = False
        if device.rows is not None:
            self._keep_rows(_host(device.rows))
            device.rows = None
        self._positions[...] = _host(device.positions)
        self._velocities[...] = _host(device.velocities)
        self._electric = device.electric(self.k_e)
        self._set_forces()

    def _point_bodies(self) -> None:
        for i, body in enumerate(self._bodies):
            body._bind(
                self._positions,
                self._velocities,
                self._forces,
                self._masses,
                self._charges,
                self._fixed,
                i,
                self,
            )
        self._bound = len(self._bodies)

    def _bind_bodies(self) -> None:
        """Drop the absorbed bodies and point the others at their columns.

        Left until someone looks at the bodies: it takes a Python loop over all of them.
        """
        if self._members is None:
            return
        self._bodies = [self._bodies[i] for i in self._members]
        self._members = None
        self._point_bodies()

    def _adopt(self) -> None:
        """Move body state into ``(2, N)`` or ``(3, N)`` arrays and point bodies at columns."""
        self._pull()
        self._bind_bodies()
        n = len(self._bodies)
        bounds_dim = 3 if isinstance(self.bounds, Cube) else 2
        if self._bodies:
            first = np.asarray(self._bodies[0].pos).reshape(-1)
            dimension = first.shape[0]
            if dimension not in (2, 3):
                raise ValueError("Particles must have 2 or 3 position components")
            for body in self._bodies:
                if np.asarray(body.pos).reshape(-1).shape[0] != dimension:
                    raise ValueError("All particles must have the same dimension")
            if dimension != bounds_dim:
                raise ValueError(
                    "The bounds must match the particle dimension "
                    f"(got {dimension}D particles and {bounds_dim}D bounds)"
                )
        else:
            dimension = bounds_dim
        self._dimension = dimension

        def columns(name):
            rows = np.array(
                [np.asarray(getattr(b, name)).reshape(-1) for b in self._bodies],
                dtype=float,
            )
            return np.ascontiguousarray(rows.reshape(n, dimension).T)

        self._positions = columns("pos")
        self._velocities = columns("vel")
        self._forces = columns("force")
        self._masses = np.array([b.mass for b in self._bodies], dtype=float)
        self._charges = np.array([b.charge for b in self._bodies], dtype=float)
        self._fixed = np.array([b.fixed for b in self._bodies], dtype=bool)
        self._point_bodies()
        self._electric = np.zeros((dimension, n))
        self._potential = np.zeros(n)
        self._potential_done = False
        # whether the potential was asked for since the last step: then the next one has it
        self._potential_read = False
        self._field_state = None
        self._sources = None
        self._fixed_fields_done = False
        self._tree = None
        self._device = None
        self._device_ahead = False
        self._host_touched = True

    @staticmethod
    def _polygon_times(packed, slot, start, end) -> np.ndarray:
        """Where along each step it met the polygon object in its slot, on the host."""
        from simgeometry.kernels.polygon_hits import object_hit_times

        time = np.zeros(len(slot))
        begin = end if start is None else start
        vertices, offsets = _host(packed.vertices), _host(packed.offsets)
        for k in np.unique(slot):
            rows = slot == k
            time[rows] = object_hit_times(
                vertices,
                offsets,
                int(packed.first_host[k]),
                int(packed.last_host[k]),
                int(packed.inverted_host[k]),
                begin[0, rows],
                begin[1, rows],
                end[0, rows],
                end[1, rows],
                np.full(int(rows.sum()), start is not None),
            )
        return time

    def _entered_objects(self, end, start):
        """The index of the object each particle entered first along its step (-1: none).

        ``Polygon`` and ``Aperture2D`` objects are tested together by
        simgeometry's swept polygon kernel (exact along the step), the other
        shapes by their ``crossings`` (exact for circles, axis-aligned boxes and
        polygonal shapes, sampled otherwise) and ``contains_points``. Where a
        step meets both kinds, the earlier crossing wins.
        """
        from simgeometry.polygon_objects import polygon_objects

        n = end.shape[1]
        shapes = list(self._objects.values())
        # the other shapes: parameter of the first crossing along the step, 0 for
        # an end inside without one, 2 for no hit (the polygon kernel's convention)
        packed = polygon_objects(shapes)
        polygon_index = () if packed is None else packed.index
        others = [k for k in range(len(shapes)) if k not in polygon_index]
        moved = begin = stop = None
        if start is not None and others:
            moved = xp.flatnonzero(xp.any(start != end, axis=0))
            begin, stop = xp.take(start, moved, axis=1), xp.take(end, moved, axis=1)
        other_time = xp.full(n, 2.0)
        other = xp.full(n, -1)
        for index in others:
            time = xp.where(shapes[index].contains_points(end), 0.0, 2.0)
            if moved is not None and moved.size:
                hits = shapes[index].crossings(begin, stop)
                time[moved] = xp.where(hits.hit, hits.fraction, time[moved])
            earlier = time < other_time
            other_time = xp.where(earlier, time, other_time)
            other = xp.where(earlier, index, other)
        if packed is None:
            return other
        slot = packed.absorb(end, xp.ones(n, dtype=bool), start=start)
        polygon = xp.where(slot >= 0, xp.asarray(np.asarray(packed.index))[slot], -1)
        # steps that met both a polygon object and another shape
        both = xp.flatnonzero((slot >= 0) & (other >= 0))
        polygon_time = xp.zeros(n)
        if both.size:
            polygon_time[both] = xp.asarray(
                self._polygon_times(
                    packed,
                    _host(slot[both]),
                    None if start is None else _host(xp.take(start, both, axis=1)),
                    _host(xp.take(end, both, axis=1)),
                )
            )
        take = (polygon >= 0) & (
            (other < 0)
            | (polygon_time < other_time)
            | ((polygon_time == other_time) & (polygon < other))
        )
        return xp.where(take, polygon, other)

    def _absorbers(self, end, start=None):
        """What absorbs each particle: an index into walls, then objects, or -1.

        ``end`` and ``start`` are arrays of the active backend. The deepest wall crossed,
        else the object entered. With ``start`` (the positions before the drift) a particle
        also enters an object when its step crosses the object's boundary.
        """
        n = end.shape[1]
        depth = xp.zeros(n)
        absorber = xp.full(n, -1)
        for index, (_, axis, sign, value) in enumerate(self._walls):
            beyond = sign * (end[axis] - value)
            absorber = xp.where(beyond > depth, index, absorber)
            depth = xp.maximum(depth, beyond)
        if self._objects:
            entered = self._entered_objects(end, start)
            free = (absorber < 0) & (entered >= 0)
            absorber = xp.where(free, len(self._walls) + entered, absorber)
        return absorber

    def _parse_precision(self, precision: str | None) -> str:
        """The precision of the FMM: by default float32 on the GPU, else float64."""
        if self._dimension == 3:
            if precision == "float32":
                raise ValueError("precision='float32' is for the 2D GPU FMM only")
            if precision is not None and precision not in _PRECISIONS:
                raise ValueError(f"precision must be one of {_PRECISIONS}")
            return "float64"
        gpu = xp.get_backend() == "cupy" and not collectives.is_parallel(self.comm)
        fits = self.order <= MAX_DEVICE_ORDER[self.kernel]
        if precision is None:
            return "float32" if gpu and fits else "float64"
        if precision not in _PRECISIONS:
            raise ValueError(f"precision must be one of {_PRECISIONS}")
        if precision == "float32":
            if not gpu:
                raise ValueError(
                    "precision='float32' needs the CuPy backend and one process"
                )
            if not fits:
                raise ValueError(
                    f"precision='float32' takes orders up to {MAX_DEVICE_ORDER[self.kernel]}"
                )
        return precision

    def __init__(
        self,
        bodies: Sequence[ChargedBody],
        bounds: Quad | Cube,
        theta: float | None = None,
        k_e: float = K_E,
        softening: float = 0.0,
        dt: float = 1e-12,
        B_z: float = 0.0,
        *,
        leaf_capacity: int | None = None,
        max_depth: int = 48,
        method: str = "auto",
        direct_threshold: int = DIRECT_THRESHOLD,
        absorbing_walls: Mapping[str, float] | None = None,
        absorbing_objects: Mapping[str, Shape] | None = None,
        kernel: str = "coulomb",
        order: int | None = None,
        reference_radius: float = 1.0,
        symmetric: bool = False,
        square: bool | None = None,
        comm=None,
        precision: str | None = None,
    ) -> None:
        self._bodies = list(bodies)
        #: rows of `_bodies` that are left, if bodies were absorbed since `_bind_bodies`
        self._members: np.ndarray | None = None
        #: whether a caller holds `_bodies`, and so may change it
        self._bodies_shared = False
        #: the MPI communicator over which the particles are shared out (``None``: one process)
        self.comm = comm
        if len({id(b) for b in self._bodies}) != len(self._bodies):
            raise ValueError("Each particle must be a distinct object")
        if isinstance(bounds, Cube):
            if kernel != "coulomb":
                raise ValueError("3D simulations support only kernel='coulomb'")
            self._dimension = 3
            FlatOctree(
                np.zeros((3, 0)),
                np.zeros(0),
                bounds,
                leaf_capacity=8 if leaf_capacity is None else leaf_capacity,
                max_depth=max_depth,
                order=order,
                symmetric=symmetric,
            )
        else:
            self._dimension = 2
            FlatQuadtree(
                np.zeros((2, 0)),
                np.zeros(0),
                bounds,
                leaf_capacity=8 if leaf_capacity is None else leaf_capacity,
                max_depth=max_depth,
                kernel=kernel,
                order=order,
                symmetric=symmetric,
                square=square,
            )
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}")
        if theta is None:
            theta = 0.5
            if (
                order is None
                and self._dimension == 2
                and method in ("auto", "fmm")
                and not symmetric
                and xp.get_backend() == "numpy"
                and (kernel == "log" or not collectives.is_parallel(comm))
            ):
                theta, order = FMM_THETA_ORDER[kernel]
        if method == "fmm" and not 0 < theta < 1:
            raise ValueError("method='fmm' needs 0 < theta < 1")
        self.kernel = kernel
        if order is None:
            if self._dimension == 3:
                order = COULOMB3D_ORDER
            else:
                order = 18 if kernel == "log" else COULOMB_ORDER
        self.order = int(order)
        #: symmetric FMM truncation: exactly antisymmetric pair forces (``kernel="log"``).
        self.symmetric = bool(symmetric)
        #: FMM translations optimal on square cells (``kernel="log"``, NumPy arrays).
        #: ``None``: where they are available.
        self.square = square
        self.reference_radius = _finite(
            "reference_radius", reference_radius, positive=True
        )
        if (
            isinstance(direct_threshold, bool)
            or int(direct_threshold) != direct_threshold
            or direct_threshold < 0
        ):
            raise ValueError("direct_threshold must be a nonnegative integer")
        self.bounds = bounds
        self.theta = _finite("theta", theta, minimum=0)
        self.k_e = _finite("k_e", k_e, minimum=0)
        self.softening = _finite("softening", softening, minimum=0)
        self.dt = _finite("dt", dt, positive=True)
        self.B_z = _finite("B_z", B_z)
        self.leaf_capacity = leaf_capacity
        self.max_depth = max_depth
        self.method = method
        self.direct_threshold = int(direct_threshold)
        self.current_time = 0.0
        self.iteration = 0
        self.precision = self._parse_precision(precision)
        self._walls = _parse_walls(absorbing_walls or {}, self._dimension)
        self._objects = _parse_objects(absorbing_objects or {})
        if self._dimension == 3 and self._objects:
            raise NotImplementedError(
                "absorbing_objects are 2D simgeometry shapes; 3D absorbing "
                "objects are not implemented"
            )
        #: the particles on the GPU (`_on_device`), and whether they are ahead of the host's
        self._device: DeviceParticles | None = None
        self._device_ahead = False
        self._adopt()
        #: Removed particles with their state just after crossing a wall.
        self.absorbed = AbsorbedParticles()
        if self.num_particles and bool(
            (self._absorbers(_device(self._positions)) >= 0).any()
        ):
            raise ValueError(
                "Particles must start inside the absorbing walls and outside the "
                "absorbing objects"
            )

    @property
    def bodies(self) -> list[ChargedBody]:
        """The bodies in the simulation, without the absorbed ones.

        Reading it brings the particles back from the GPU. The next step adopts bodies
        that are added to the list or removed from it.
        """
        self._pull()
        self._bind_bodies()
        self._bodies_shared = True
        return self._bodies

    def _expose(self) -> None:
        """Before anyone outside reads or writes the host arrays."""
        self._pull()
        self._host_touched = True

    def _settle(self) -> None:
        """Before anyone outside reads or writes a body."""
        self._expose()
        self._bind_bodies()

    @bodies.setter
    def bodies(self, bodies: Sequence[ChargedBody]) -> None:
        self._settle()
        self._bodies = list(bodies)
        self._bodies_shared = False
        self._bound = -1

    def _leave_device(self) -> None:
        """Continue on the host: its arrays become the particles' only state."""
        if self._device is None:
            return
        self._pull()
        self._device = None
        self._field_state = None
        self._tree = None

    def _charged(self) -> int:
        if self._device is not None and not self._host_touched:
            return self._device.charged
        return int(np.count_nonzero(self._charges))

    def _choose_method(self, charged: int) -> str:
        """The field method for a number of charged particles."""
        if self.method != "auto":
            return self.method
        if self.theta == 0 or charged <= self.direct_threshold:
            return "direct"
        # the Coulomb FMM runs in one process, on the GPU in float32 only; otherwise the
        # tree walk does (MPI ranks share its targets)
        coulomb_fmm = (
            xp.get_backend() != "cupy" or self.precision == "float32"
        ) and not collectives.is_parallel(self.comm)
        if self.theta < 1 and (self.kernel == "log" or coulomb_fmm):
            return "fmm"
        return "tree"

    def _on_device(self) -> bool:
        """Whether the steps run on the GPU: the single-precision FMM on the CuPy backend."""
        if (
            self._dimension != 2
            or self.precision != "float32"
            or xp.get_backend() != "cupy"
            or collectives.is_parallel(self.comm)
        ):
            return False
        charged = self._charged()
        return bool(charged) and self._choose_method(charged) == "fmm"

    def _to_device(self) -> DeviceParticles:
        """The particles on the GPU, with the host's changes since the last step."""
        arrays = (
            self._positions,
            self._velocities,
            self._masses,
            self._charges,
            self._fixed,
        )
        if self._device is None or (
            self._host_touched and self._device.positions.shape != self._positions.shape
        ):
            self._device = DeviceParticles(*arrays)
        elif self._host_touched:
            self._device.update(*arrays)
        self._host_touched = False
        return self._device

    def _cover(self, low: np.ndarray, high: np.ndarray) -> None:
        """Enlarge the bounds to hold ``low`` to ``high``, the particles' extent."""
        if not np.all(np.isfinite((low, high))):
            raise ValueError("Particle positions must be finite; reduce dt")
        b = self.bounds
        if isinstance(b, Quad):
            lo = np.minimum(low, [b.xmid - b.half, b.ymid - b.half])
            hi = np.maximum(high, [b.xmid + b.half, b.ymid + b.half])
            if np.any(lo < (b.xmid - b.half, b.ymid - b.half)) or np.any(
                hi > (b.xmid + b.half, b.ymid + b.half)
            ):
                center = lo / 2 + hi / 2
                half = np.max(hi / 2 - lo / 2) * (1 + 1e-12)
                self.bounds = Quad(float(center[0]), float(center[1]), float(half))
            return
        lo_b = np.array([b.xmid - b.half, b.ymid - b.half, b.zmid - b.half])
        hi_b = np.array([b.xmid + b.half, b.ymid + b.half, b.zmid + b.half])
        lo, hi = np.minimum(low, lo_b), np.maximum(high, hi_b)
        if np.any(lo < lo_b) or np.any(hi > hi_b):
            center = lo / 2 + hi / 2
            half = np.max(hi / 2 - lo / 2) * (1 + 1e-12)
            self.bounds = Cube(
                float(center[0]), float(center[1]), float(center[2]), float(half)
            )

    def _device_fields(self, potential: bool) -> DeviceParticles:
        """The fields of the particles on the GPU."""
        device = self._to_device()
        if device.field is None or (potential and device.phi is None):
            self._cover(*device.extent())
        assert isinstance(self.bounds, Quad)  # 3D runs on the host
        device.compute_fields(
            self.bounds,
            theta=self.theta,
            softening=self.softening,
            potential=potential,
            kernel=self.kernel,
            order=self.order,
            leaf_capacity=self.leaf_capacity,
            max_depth=self.max_depth,
            symmetric=self.symmetric,
        )
        self._tree = device.solver
        return device

    def _record_absorbed(self, rows, absorber, positions, velocities, forces) -> None:
        """Record the particles in ``rows`` of the host arrays, which still hold them."""
        names = [wall[0] for wall in self._walls] + list(self._objects)
        if self._bodies_shared:
            # rows index into `_bodies` from here on: keep them safe from the caller
            self._bodies = list(self._bodies)
            self._bodies_shared = False
        members = rows if self._members is None else self._members[rows]
        bodies = [self._bodies[i] for i in members]
        masses, charges, fixed = (
            self._masses[rows],
            self._charges[rows],
            self._fixed[rows],
        )
        self.absorbed.record(
            bodies,
            time=self.current_time + self.dt,
            walls=[names[k] for k in absorber],
            positions=positions,
            velocities=velocities,
            masses=masses,
            charges=charges,
        )
        for i, body in enumerate(bodies):
            # Detach, so the body keeps its state at absorption.
            body._bind(
                positions[:, i : i + 1].copy(),
                velocities[:, i : i + 1].copy(),
                forces[:, i : i + 1].copy(),
                masses[i : i + 1].copy(),
                charges[i : i + 1].copy(),
                fixed[i : i + 1].copy(),
                0,
            )

    def _absorb(self, start: np.ndarray | None = None) -> None:
        """Remove particles beyond a wall or inside an object and record them.

        ``start`` holds the positions before the drift, for the swept object test.
        """
        if not (self._walls or self._objects) or not self.num_particles:
            return
        absorber = _host(
            self._absorbers(
                _device(self._positions), None if start is None else _device(start)
            )
        )
        gone = np.flatnonzero(absorber >= 0)
        if not gone.size:
            return
        self._record_absorbed(
            gone,
            absorber[gone],
            self._positions[:, gone],
            self._velocities[:, gone],
            self._forces[:, gone],
        )
        self._keep_rows(np.flatnonzero(absorber < 0))
        self._field_state = None
        self._tree = None

    def _device_absorb(self, device: DeviceParticles, start, before) -> None:
        """`_absorb` on the GPU: only the absorbed particles come to the host.

        ``before`` holds the field and velocities at the start of the step, for the force
        that an absorbed body keeps.
        """
        absorber = self._absorbers(device.positions, start)
        gone = xp.flatnonzero(absorber >= 0)
        if not gone.size:
            return
        rows = gone if device.rows is None else device.rows[gone]
        rows = _host(rows)
        field, velocities = (_host(xp.take(a, gone, axis=1)) for a in before)
        forces = self._charges[rows] * (
            self.k_e * field + self.B_z * np.stack((velocities[1], -velocities[0]))
        )
        self._record_absorbed(
            rows,
            _host(absorber[gone]),
            _host(xp.take(device.positions, gone, axis=1)),
            _host(xp.take(device.velocities, gone, axis=1)),
            forces,
        )
        device.keep(xp.flatnonzero(absorber < 0))

    def _kick_z(self) -> None:
        """Half an electric kick along z; the kernels push x and y."""
        mobile = ~self._fixed
        kick = 0.5 * self.dt / self._masses[mobile]
        self._velocities[2, mobile] += kick * self._electric[2, mobile]

    def _final_kick(self) -> None:
        """The second electric half-kick, and the total forces, on the host."""
        if self.num_particles:
            _kernels().kick_forces(
                *self._velocities[:2],
                *self._electric[:2],
                self._charges,
                self._masses,
                self._fixed,
                self.B_z,
                self.dt,
                *self._forces[:2],
            )
            if self._dimension == 3:
                self._kick_z()
                self._forces[2] = self._electric[2]

    def _device_step(self) -> DeviceFMM | FlatQuadtree | FlatOctree | None:
        """`step` with the particles on the GPU."""
        device = self._device_fields(potential=False)
        absorbing = bool(self._walls or self._objects)
        start = device.positions.copy() if self._objects else None
        before = (device.field, device.velocities.copy()) if absorbing else None
        device.kick_drift(self.k_e, self.B_z, self.dt)
        self._device_ahead = True
        if absorbing:
            self._device_absorb(device, start, before)
        if not self._on_device():
            # absorption left too few charges for the FMM
            self._leave_device()
            tree = self.compute_fields(include_fixed=False, potential=False)
            self._final_kick()
            return tree
        device = self._device_fields(potential=False)
        device.kick(self.k_e, self.dt)
        self._device_ahead = True
        return self._tree

    @property
    def num_particles(self) -> int:
        if self._device is not None and self._device_ahead:
            return self._device.positions.shape[1]
        return self._positions.shape[1]

    @property
    def absorbing_walls(self) -> dict[str, float]:
        return {name: value for name, _, _, value in self._walls}

    @property
    def absorbing_objects(self) -> dict[str, Shape]:
        return dict(self._objects)

    def _resolve_method(self, charges: np.ndarray | None = None) -> str:
        """The field method; ``charges`` are all ranks' (default: this rank's)."""
        return self._choose_method(
            int(np.count_nonzero(self._charges if charges is None else charges))
        )

    def _parameters(self) -> tuple:
        return (
            self.theta,
            self.softening,
            self.k_e,
            self.method,
            self.direct_threshold,
            self.leaf_capacity,
            self.max_depth,
            self.kernel,
            self.order,
            self.reference_radius,
        )

    def _state_of_fields(self) -> tuple:
        """What the fields of now belong to; the tree has copies of the particles."""
        tree = self._tree
        if (
            isinstance(tree, FlatQuadtree)
            and isinstance(tree.pos, np.ndarray)
            and not collectives.is_parallel(self.comm)
        ):
            pos, charge = tree.pos, tree.charge
        else:
            pos, charge = self._positions.copy(), self._charges.copy()
        return pos, charge, self._fixed.copy(), self._parameters()

    def _fields_current(self) -> bool:
        """Whether the cached fields still hold: on every rank, since all ranks' particles act."""
        state = self._field_state
        current = state is not None
        if state is not None:
            pos, charge, fixed, params = state
            current = (
                params == self._parameters()
                and np.array_equal(pos, self._positions)
                and np.array_equal(charge, self._charges)
                and np.array_equal(fixed, self._fixed)
            )
        if collectives.is_parallel(self.comm):
            return collectives.allsum(self.comm, int(not current)) == 0
        return current

    def _all_sources(self) -> tuple[np.ndarray, np.ndarray, int]:
        """Every rank's positions and charges, and the index of this rank's first particle.

        With one process, the particles themselves. Every rank gets the same arrays, so
        every rank builds the same tree (`maybempi.collectives`).
        """
        if not collectives.is_parallel(self.comm):
            return self._positions, self._charges, 0
        positions, offset = collectives.gather_columns(self.comm, self._positions)
        charges, _ = collectives.gather_columns(self.comm, self._charges)
        return positions, charges, offset

    def _expand_bounds(self, points: np.ndarray | None = None) -> None:
        points = self._positions if points is None else points
        if not points.shape[1]:
            return
        self._cover(points.min(axis=1), points.max(axis=1))

    def _make_tree(self, sources) -> FlatQuadtree | FlatOctree:
        positions, charges, _ = sources
        leaf = self.leaf_capacity
        if leaf is None:
            leaf = 8
            if self._resolve_method(charges) == "fmm":
                three = isinstance(self.bounds, Cube)
                leaf = 32 if three else FMM_LEAF_CAPACITY[self.kernel]
        if isinstance(self.bounds, Cube):
            return FlatOctree(
                positions,
                charges,
                self.bounds,
                leaf_capacity=leaf,
                max_depth=self.max_depth,
                order=self.order,
                symmetric=self.symmetric,
                comm=self.comm,
            )
        return FlatQuadtree(
            positions,
            charges,
            self.bounds,
            leaf_capacity=leaf,
            max_depth=self.max_depth,
            kernel=self.kernel,
            order=self.order,
            symmetric=self.symmetric,
            square=self.square,
            comm=self.comm,
        )

    def build_tree(self) -> FlatQuadtree | FlatOctree:
        """Build a tree, enlarging its extent without dropping particles.

        With a communicator, the tree of every rank's particles (collective).
        """
        if len(self._bodies) != self._bound:
            self._adopt()
        self._pull()
        sources = self._all_sources()
        self._expand_bounds(sources[0])
        return self._make_tree(sources)

    def _line_offset(self, targets: np.ndarray) -> np.ndarray:
        """Raw-potential shift for the line-charge reference radius r_0."""
        everyone = self._sources[1] if self._sources is not None else self._charges
        others = np.sum(everyone) - self._charges[targets]
        return 2 * np.log(self.reference_radius) * others

    def _device_line_offset(self, device: DeviceParticles):
        """`_line_offset` of every particle, on the GPU; 0 for point charges."""
        if self.kernel != "log" or self.reference_radius == 1.0:
            return 0.0
        others = device.charges.sum() - device.charges
        return 2 * float(np.log(self.reference_radius)) * others

    def _evaluate_targets(self, targets: np.ndarray) -> None:
        """Fill the cached force and potential (if `_potential_done`) at ``targets``."""
        if self.k_e == 0 or not len(targets):
            return
        assert self._sources is not None  # set by compute_fields
        positions, charges, offset = self._sources
        if self._tree is not None:
            assert isinstance(self._tree, (FlatQuadtree, FlatOctree))
            phi, field = self._tree.evaluate(
                self._positions[:, targets],
                exclude=offset + targets,
                theta=self.theta,
                softening=self.softening,
                potential=self._potential_done,
            )
        else:
            phi, field = direct_field(
                self._positions[:, targets],
                positions,
                charges,
                softening=self.softening,
                exclude=offset + targets,
                kernel=self.kernel,
            )
        phi, field = _host(phi), _host(field)
        if self.kernel == "log":
            phi = phi + self._line_offset(targets)
        self._potential[targets] = self.k_e * phi
        self._electric[:, targets] = self.k_e * self._charges[None, targets] * field

    @sp.profile("tree_d_3d.simulation.compute_fields", tags=_PROFILE_TAGS)
    def compute_fields(
        self, include_fixed: bool = True, potential: bool = True
    ) -> FlatQuadtree | FlatOctree | DeviceFMM | None:
        """Electric force and potential on every particle, reusing a cache.

        Fixed particles never move, so stepping skips them as targets
        (``include_fixed=False``) and their force and potential stay zero
        until they are asked for; they always act as sources. A later call
        with ``include_fixed=True`` fills them in from the same tree.
        ``potential=False`` may skip the potential where it costs extra (the
        FMM, and the logarithms of the line-charge kernel's tree sums); a later call
        with ``potential=True`` computes the fields again with it.
        Returns the tree used, or None for direct summation.
        """
        if len(self._bodies) != self._bound:
            self._adopt()
        if self._on_device():
            device = self._device_fields(potential)
            self._pull()
            self._electric = device.electric(self.k_e)
            if device.phi is not None:
                self._potential = self.k_e * _host(
                    device.phi + self._device_line_offset(device)
                )
            return self._tree
        self._leave_device()
        if potential:
            self._potential_read = True
        if potential and not self._potential_done and self._field_state is not None:
            self._field_state = None
        if self._fields_current():
            if include_fixed and not self._fixed_fields_done:
                self._evaluate_targets(np.flatnonzero(self._charges * self._fixed))
                self._fixed_fields_done = True
            return self._tree
        self._sources = self._all_sources()
        self._expand_bounds(self._sources[0])
        n = self.num_particles
        self._tree = None
        method = self._resolve_method(self._sources[1])
        self._potential_done = (
            potential
            or method == "direct"
            or (method == "tree" and self.kernel != "log")
        )
        if method in ("tree", "fmm"):
            self._tree = self._make_tree(self._sources)
        if method == "fmm":
            # The FMM yields every particle's field at once, fixed ones too; with
            # several ranks they share its work and each keeps its own particles.
            if self.k_e != 0 and np.any(self._sources[1] != 0):
                assert self._tree is not None
                phi, field = self._tree.fmm(
                    theta=self.theta,
                    softening=self.softening,
                    potential=self._potential_done,
                )
                own = slice(self._sources[2], self._sources[2] + n)
                phi, field = _host(phi)[own], _host(field)[:, own]
                if self._potential_done:
                    if self.kernel == "log":
                        phi = phi + self._line_offset(np.arange(n))
                    phi = self.k_e * phi
                self._potential = phi
                field *= self.k_e * self._charges
                self._electric = field
            else:
                self._electric, self._potential = (
                    np.zeros((self._dimension, n)),
                    np.zeros(n),
                )
            self._fixed_fields_done = True
            self._field_state = self._state_of_fields()
            return self._tree
        self._electric, self._potential = np.zeros((self._dimension, n)), np.zeros(n)
        charged = self._charges != 0
        mobile = charged & (include_fixed | ~self._fixed)
        self._evaluate_targets(np.flatnonzero(mobile))
        self._fixed_fields_done = bool(
            include_fixed or not np.any(charged & self._fixed)
        )
        self._field_state = self._state_of_fields()
        return self._tree

    @method(
        equations={
            "half_kick": r"\mathbf v^- = \mathbf v^n + \frac{\Delta t}{2m}\, q\mathbf E^n, \qquad \mathbf v^{n+1} = \mathbf v^+ + \frac{\Delta t}{2m}\, q\mathbf E^{n+1}",
            "drift": r"\mathbf r^{n+1} = \mathbf r^n + \Delta t\left[\frac{\sin\alpha}{\alpha}\, \mathbf v^- + \frac{1 - \cos\alpha}{\alpha}\, (v^-_y, -v^-_x)\right], \qquad \alpha = \frac{q}{m} B_z \Delta t",
            "rotation": r"\mathbf v^+ = R(-\alpha)\, \mathbf v^- = \big(v^-_x\cos\alpha + v^-_y\sin\alpha,\ v^-_y\cos\alpha - v^-_x\sin\alpha\big)",
        },
        order=2,
        assumptions=(
            r"the drift is the exact solution of $\dot{\mathbf v} = (qB_z/m)(v_y, -v_x)$ over $\Delta t$ and its time integral, written with $\operatorname{sinc}\alpha$ and $\frac{\alpha}{2}\operatorname{sinc}^2\frac{\alpha}{2}$ so the $B_z \to 0$ limit is exact: velocity Verlet at $B_z = 0$",
            r"explicit: $\Delta t$ must resolve close encounters and the plasma period; the magnetic rotation is exact for any $\alpha$",
            r"one field evaluation per step (cached); particles are absorbed after the drift, before the end-of-step fields",
        ),
        symbolic=_drift_rules,
        problem=_orbit_problem,
    )
    @sp.profile("tree_d_3d.simulation.step", tags=_PROFILE_TAGS)
    def step(
        self, dt: float | None = None
    ) -> FlatQuadtree | FlatOctree | DeviceFMM | None:
        """Electric half-kick, exact cyclotron drift, electric half-kick.

        Returns the tree used for the end-of-step forces, or None when the
        fields were summed directly (`build_tree` gives a `FlatQuadtree` of the
        particles in every case). Forces on fixed particles are not
        evaluated here and read as zero; call `compute_fields` for them.
        """
        self.dt = _finite("dt", self.dt if dt is None else dt, positive=True)
        if len(self._bodies) != self._bound:
            self._adopt()
        if self._on_device():
            tree = self._device_step()
            self.current_time += self.dt
            self.iteration += 1
            return tree
        self.compute_fields(include_fixed=False, potential=False)
        if self._walls or self._objects:
            self._set_forces()  # an absorbed body keeps the force at the start of its step
        start = self._positions.copy() if self._objects else None
        if self.num_particles:
            _kernels().kick_drift(
                *self._positions[:2],
                *self._velocities[:2],
                *self._electric[:2],
                self._charges,
                self._masses,
                self._fixed,
                self.B_z,
                self.dt,
            )
            if self._dimension == 3:
                # B_z leaves the motion along z alone
                self._kick_z()
                mobile = ~self._fixed
                self._positions[2, mobile] += self.dt * self._velocities[2, mobile]
            if not self._fixed.all():
                self._field_state = None  # the particles have moved
        self._absorb(start)
        tree = self.compute_fields(include_fixed=False, potential=self._potential_read)
        self._potential_read = False
        self._final_kick()
        self.current_time += self.dt
        self.iteration += 1
        return tree

    def get_kinetic_energy(self) -> float:
        self._pull()
        local = float(0.5 * np.sum(self._masses * np.sum(self._velocities**2, axis=0)))
        return float(collectives.allsum(self.comm, local))

    @method(
        equations={
            "field_energy": r"U = \frac12\sum_i q_i \phi_i \qquad \text{(the field evaluation of the forces)}",
            "coulomb_pairs": r"U = k_e \sum_{i<j} \frac{q_i q_j}{\sqrt{r_{ij}^2 + \varepsilon^2}}",
            "log_pairs": r"U = -k_e \sum_{i<j} q_i q_j \ln\frac{r_{ij}^2 + \varepsilon^2}{r_0^2}",
        },
        assumptions=(
            r"without the self-energy; `exact=True` sums all pairs, $O(N^2)$; otherwise exact for direct sums and accurate to the tree error",
            r"$r_0$ = `reference_radius` shifts the log energy, not the forces",
        ),
        symbolic=_pair_energy_rules,
    )
    def get_potential_energy(self, exact: bool = False) -> float:
        """Pair energy for the force kernel, excluding self-energy.

        By default this is ``0.5 * sum(q_i * phi_i)`` from the field
        evaluation used for the forces: exact when the fields are summed
        directly, and accurate to the tree error otherwise. It comes at no extra
        cost where the steps sum the potential anyway. The FMM and the line-charge
        kernel's tree sums skip it unless it was read since the step before: read after
        every step it costs one more field evaluation the first time only, read now and
        then one each time.
        ``exact=True`` sums all pairs, which costs O(N squared).
        """
        if self.k_e == 0:
            return 0.0
        self._pull()
        if collectives.is_parallel(self.comm):
            # collective: every rank takes part, with or without particles of its own
            if not exact:
                self.compute_fields()
                local = float(0.5 * self._charges @ self._potential)
            else:
                positions, charges, offset = self._all_sources()
                mine = offset + np.arange(self.num_particles)
                phi, _ = direct_field(
                    self._positions,
                    positions,
                    charges,
                    softening=self.softening,
                    exclude=mine,
                    kernel=self.kernel,
                )
                phi = _host(phi)
                if self.kernel == "log":
                    phi = phi + 2 * np.log(self.reference_radius) * (
                        np.sum(charges) - self._charges
                    )
                local = float(0.5 * self.k_e * self._charges @ phi)
            return float(collectives.allsum(self.comm, local))
        if not self.num_particles:
            return 0.0
        if not exact:
            self.compute_fields()
            return float(0.5 * self._charges @ self._potential)
        if self.kernel == "log":
            everyone = np.arange(self.num_particles)
            phi, _ = direct_field(
                self._positions,
                self._positions,
                self._charges,
                softening=self.softening,
                exclude=everyone,
                kernel="log",
            )
            phi = _host(phi) + self._line_offset(everyone)
            return float(0.5 * self.k_e * self._charges @ phi)
        status = xp.zeros(1, dtype=np.int64)
        energy = xp.zeros(1)
        kernel_name = "pair_energy_3d" if self._dimension == 3 else "pair_energy"
        getattr(_kernels(), kernel_name)(
            _device(self._positions),
            _device(self._charges),
            self.softening,
            status,
            energy,
        )
        _check(status)
        return float(self.k_e * float(energy[0]))

    def get_total_energy(self, exact: bool = False) -> float:
        return self.get_kinetic_energy() + self.get_potential_energy(exact)

    def get_total_charge(self) -> float:
        self._pull()
        return float(collectives.allsum(self.comm, float(np.sum(self._charges))))

    def get_center_of_mass(self) -> np.ndarray:
        self._pull()
        local = np.append(self._positions @ self._masses, np.sum(self._masses))
        weighted = collectives.allsum(self.comm, local)
        dim = self._dimension
        if not weighted[dim]:
            return np.zeros(dim)
        return weighted[:dim] / weighted[dim]

    def get_momentum(self) -> np.ndarray:
        self._pull()
        dim = self._dimension
        local = self._velocities @ self._masses if len(self._masses) else np.zeros(dim)
        return collectives.allsum(self.comm, np.asarray(local, dtype=float))

    def get_angular_momentum(self) -> float:
        """Mechanical angular momentum about the origin (z component)."""
        self._pull()
        x, y = self._positions
        vx, vy = self._velocities
        local = float(np.sum(self._masses * (x * vy - y * vx)))
        return float(collectives.allsum(self.comm, local))
