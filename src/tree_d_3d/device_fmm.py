"""The fast multipole method in single precision on the GPU, for both kernels.

`DeviceFMM` computes what `tree_d_3d.flat_tree.FlatQuadtree.fmm` computes, the potential and
field of charges in a plane at the charges themselves, for CuPy arrays and in float32: the
rate at which a GPU does float64 arithmetic is 1/2 (data centre) to 1/64 (consumer) of its
float32 rate. Differences of positions are formed without loss (relative to the cells, and in
float64 for close pairs), so the round-off, about 1e-6 of the field, stays below the
truncation error of the expansions for ``theta`` near 0.5 up to about order 12.

`FlatQuadtree` remains the float64 tree, on the CPU and the GPU: use it for the products of an
iterative solver, for targets other than the charges and for higher accuracy.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import scope_profiler as sp

from tree_d_3d._profiling import _PROFILE_TAGS
from tree_d_3d._utils import _check, _finite, _host, _points
from tree_d_3d.flat_tree import (
    _KERNELS,
    COULOMB_ORDER,
    LOG_ORDER,
    _binomial_table,
    _m2l_coefficients,
)
from tree_d_3d.kernels.device_fmm import phase
from tree_d_3d.quad import Quad

#: Particles per leaf of the GPU's tree, the fastest for uniform and clustered particles.
DEVICE_LEAF_CAPACITY = 32

#: The levels of a Morton key, and so the deepest cells.
MAX_DEVICE_DEPTH = 32

#: The highest expansion orders: float32 holds no more digits (and no larger factorials).
MAX_DEVICE_ORDER = {"coulomb": 16, "log": 40}


class DeviceFMM:
    """The FMM of charges in a plane on the GPU, in float32.

    `build` sorts the particles into a quadtree and sums the cells' moments; `fmm` returns
    the raw potential and field at every particle, without ``k_e``. The object keeps the sizes
    of its lists, so use one for all steps of a simulation. ``kernel``, ``order``,
    ``symmetric`` and the conventions are those of
    `tree_d_3d.flat_tree.FlatQuadtree.fmm`.
    """

    def __init__(
        self,
        *,
        kernel: str = "coulomb",
        order: int | None = None,
        leaf_capacity: int = DEVICE_LEAF_CAPACITY,
        max_depth: int = MAX_DEVICE_DEPTH,
        symmetric: bool = False,
    ) -> None:
        if kernel not in _KERNELS:
            raise ValueError(f"kernel must be one of {_KERNELS}")
        if order is None:
            order = LOG_ORDER if kernel == "log" else COULOMB_ORDER
        for name, value in (
            ("order", order),
            ("leaf_capacity", leaf_capacity),
            ("max_depth", max_depth),
        ):
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if order > MAX_DEVICE_ORDER[kernel]:
            raise ValueError(
                f"order must be at most {MAX_DEVICE_ORDER[kernel]} in float32, got {order}"
            )
        self.kernel = kernel
        self.order = int(order)
        self.leaf_capacity = int(leaf_capacity)
        self.max_depth = min(int(max_depth), MAX_DEVICE_DEPTH)
        self.symmetric = bool(symmetric)
        self.node_count = 0
        self.num_particles = 0
        self._log = kernel == "log"
        self._coefficients = (
            2 * (self.order + 1)
            if self._log
            else (self.order + 1) * (self.order + 2) // 2
        )
        self._binomial = xp.asarray(
            _binomial_table(self.order + 1), dtype=np.float32, order="C"
        )
        table = (
            _m2l_coefficients(self.order, self.symmetric).T if self._log else [[0.0]]
        )
        self._m2l_table = xp.asarray(np.ascontiguousarray(table), dtype=np.float32)
        # list sizes per cell, raised when a list overflows
        self._per_cell = np.array([20.0, 16.0, 12.0])
        # threads of a traversal generation (0: not known yet), and their number
        self._frontier = 0
        self._generations = 8
        # room for the parts of long direct sums, raised when it is too small
        self._long_rows = 1024

    def _run(self, name: str, *args, n_threads: int) -> None:
        phase(name, self.order, self._log)(*args, n_threads=n_threads)

    def _split_cells(self, key, n: int) -> None:
        """The cells, level by level: a cell's particles are a run of the sorted keys."""
        capacity = 8 * (n // self.leaf_capacity + 8)
        types = {
            "center": ((2,), np.float64),
            "half": ((), np.float32),
            "start": ((), np.int32),
            "end": ((), np.int32),
            "child": ((), np.int32),
            "parent": ((), np.int32),
        }
        cells = {k: xp.empty((capacity, *s), dtype=t) for k, (s, t) in types.items()}
        cells["center"][0] = 0.5
        cells["half"][0] = 0.5
        cells["start"][0] = 0
        cells["end"][0] = n
        cells["parent"][0] = -1
        levels = [0, 1]
        while True:
            lo, hi = levels[-2], levels[-1]
            split = (cells["end"][lo:hi] - cells["start"][lo:hi]) > self.leaf_capacity
            if len(levels) - 2 >= self.max_depth:
                split[:] = False
            through = xp.cumsum(split, dtype=np.int32)
            n_split = int(through[-1])
            count = hi + 4 * n_split
            if count > capacity:
                capacity = 2 * count
                for name, old in cells.items():
                    new = xp.empty((capacity, *old.shape[1:]), dtype=old.dtype)
                    new[:hi] = old[:hi]
                    cells[name] = new
            if not n_split:
                cells["child"][lo:hi] = -1
                break
            self._run(
                "split",
                key,
                lo,
                hi,
                len(levels) - 2,
                split,
                through - split,
                *cells.values(),
                n_threads=hi - lo,
            )
            levels.append(count)
        self.levels = np.asarray(levels)
        self.node_count = hi
        self._cells = {name: array[:hi] for name, array in cells.items()}

    @sp.profile("tree_d_3d.device_fmm.build", tags=_PROFILE_TAGS)
    def build(self, positions, charges, root_quad: Quad) -> None:
        """Sort the particles ``(2, N)`` into cells within ``root_quad``, with their moments."""
        positions = _points(positions, "positions")
        charges = xp.asarray(charges, dtype=float).reshape(-1)
        n = positions.shape[1]
        if charges.shape[0] != n:
            raise ValueError("positions and charges must have the same length")
        self.num_particles = n
        self._lists: dict = {}
        self._width = 2.0 * _finite("half_size", root_quad.half, positive=True)
        if not n:
            self.node_count = 1
            return
        unit = xp.empty((2, n))
        key = xp.empty(n, dtype=np.uint64)
        status = xp.zeros(2, dtype=np.int32)
        self._run(
            "keys",
            positions,
            root_quad.xmid - root_quad.half,
            root_quad.ymid - root_quad.half,
            1.0 / self._width,
            unit,
            key,
            status,
            n_threads=n,
        )
        largest = xp.abs(charges).max()
        self._charge_sum = charges.sum()
        summary = _host(
            xp.stack((status[0], status[1], largest, self._charge_sum)).astype(float)
        )
        if summary[0]:
            raise ValueError("Particle position must be finite")
        if summary[1]:
            raise ValueError("Particle lies outside tree bounds")
        self._charge_unit = float(summary[2]) or 1.0
        self._charge_sum = float(summary[3]) / self._charge_unit
        self.perm = xp.argsort(key)
        self._split_cells(key[self.perm], n)
        cells = self._cells
        self._sorted = xp.empty((2, n))
        self._rel = xp.empty((n, 4), dtype=np.float32)
        self._leaf_of = xp.empty(n, dtype=np.int32)
        self._moments = xp.empty(
            (self.node_count, self._coefficients), dtype=np.float32
        )
        self._run(
            "leaves",
            unit,
            charges,
            1.0 / self._charge_unit,
            self.perm,
            cells["center"],
            cells["half"],
            cells["start"],
            cells["end"],
            cells["child"],
            self._sorted,
            self._rel,
            self._leaf_of,
            self._moments,
            n_threads=self.node_count,
        )
        for lo, hi in reversed(list(zip(self.levels[:-2], self.levels[1:-1]))):
            self._run(
                "m2m",
                int(lo),
                int(hi),
                cells["child"],
                cells["start"],
                cells["end"],
                self._binomial,
                self._moments,
                n_threads=int(hi - lo),
            )

    def _interaction_lists(self, theta: float):
        """The M2L and P2P partners of every cell, as rows: ``(rows, partners)`` each."""
        if theta in self._lists:
            return self._lists[theta]
        cells = self._cells
        n_rows = self.node_count + 1
        while True:
            capacity = (self._per_cell * self.node_count).astype(int) + 64
            m2l, p2p, *frontiers = (
                xp.empty((int(capacity[k]), 2), dtype=np.int32) for k in (0, 1, 2, 2)
            )
            m2l_rows, p2p_rows = (xp.zeros(n_rows, dtype=np.int32) for _ in range(2))
            # M2L, P2P, overflow, largest frontier, sizes of the two frontiers
            counts = xp.zeros(6, dtype=np.int32)
            frontiers[0][0] = 0
            counts[4] = 1
            n_threads = min(int(capacity[2]), self._frontier or int(capacity[2]))
            generation = [
                phase("traverse", self.order, self._log).bind(
                    *(cells[k] for k in ("center", "half", "start", "end", "child")),
                    theta,
                    frontiers[k],
                    k,
                    frontiers[1 - k],
                    m2l,
                    p2p,
                    m2l_rows,
                    p2p_rows,
                    counts,
                    n_threads=n_threads,
                )
                for k in (0, 1)
            ]
            done = 0
            while True:
                # as many generations as the last time, then two by two until none is left
                for _ in range(max(self._generations - done, 2)):
                    counts[5 - done % 2] = 0
                    generation[done % 2].launch()
                    done += 1
                sizes = _host(counts)
                if sizes[2] or not sizes[4 + done % 2]:
                    break
            if not sizes[2]:
                self._generations = done
                self._frontier = int(1.25 * sizes[3]) + 128
                break
            # the frontier that overflowed last is not in sizes[3] yet
            frontier = max(sizes[3:])
            found = np.array([sizes[0], sizes[1], frontier]) / self.node_count
            full = found * self.node_count > capacity - 10
            self._per_cell = np.where(full, 2.0 * found, self._per_cell)
            self._frontier = 0
        self.fmm_pairs = (int(sizes[0]), int(sizes[1]))
        lists = []
        for pairs, size, rows in (
            (m2l, self.fmm_pairs[0], m2l_rows),
            (p2p, self.fmm_pairs[1], p2p_rows),
        ):
            rows = xp.cumsum(rows, dtype=np.int32)
            partners = xp.empty(max(2 * size, 1), dtype=np.int32)
            if size:
                self._run("rows", pairs, size, rows, partners, n_threads=size)
            lists.append((rows, partners))
        self._lists[theta] = lists
        return lists

    @sp.profile("tree_d_3d.device_fmm.fmm", tags=_PROFILE_TAGS)
    def fmm(
        self, *, theta: float = 0.5, softening: float = 0.0, potential: bool = True
    ):
        """Raw potential ``(N,)`` and field ``(2, N)`` at every particle, in input order.

        As `tree_d_3d.flat_tree.FlatQuadtree.fmm`: float64 arrays, of float32 accuracy,
        without ``k_e`` and without the particle's own charge. ``potential=False``
        returns zeros for the potential.
        """
        theta = _finite("theta", theta, minimum=0)
        if not 0 < theta < 1:
            raise ValueError("FMM theta must lie in (0, 1)")
        softening = _finite("softening", softening, minimum=0) / self._width
        n = self.num_particles
        phi = xp.zeros(n)
        if not n:
            return phi, xp.zeros((2, 0))
        field = xp.empty((2, n))
        cells = self._cells
        (m2l_rows, m2l_partners), (p2p_rows, p2p_partners) = self._interaction_lists(
            theta
        )
        local = xp.empty((self.node_count, self._coefficients), dtype=np.float32)
        self._run(
            "m2l",
            m2l_rows,
            m2l_partners,
            cells["center"],
            cells["half"],
            self._moments,
            self._m2l_table,
            softening * softening,
            local,
            n_threads=self.node_count,
        )
        for lo, hi in zip(self.levels[1:-1], self.levels[2:]):
            self._run(
                "l2l",
                int(lo),
                int(hi),
                cells["child"],
                cells["parent"],
                cells["start"],
                cells["end"],
                self._binomial,
                local,
                n_threads=int(hi - lo),
            )
        unit, width = self._charge_unit, self._width
        particles = (
            self.perm,
            self._sorted,
            self._rel,
            self._leaf_of,
            cells["center"],
            cells["half"],
            cells["start"],
            cells["end"],
        )
        near = (p2p_rows, p2p_partners, softening, 1 if potential else 0)
        scales = (
            unit if self._log else unit / width,
            unit / width if self._log else unit / width**2,
        )
        while True:
            more = xp.empty((self._long_rows, 2), dtype=np.int32)
            status = xp.zeros(2, dtype=np.int64)
            self._run(
                "evaluate",
                *particles,
                local,
                *near,
                *scales,
                # ln r^2 = ln (r / width)^2 + 2 ln width
                -2.0 * float(np.log(width)) if self._log else 0.0,
                self._charge_sum,
                more,
                phi,
                field,
                status,
                n_threads=n,
            )
            summary = _host(status)
            _check(summary)
            count = int(summary[1])
            if count <= self._long_rows:
                break
            self._long_rows = count + count // 2
        if count:
            self._run(
                "long_rows",
                *particles,
                *near,
                *scales,
                more,
                count,
                phi,
                field,
                status,
                n_threads=count,
            )
            _check(_host(status))
        return phi, field
