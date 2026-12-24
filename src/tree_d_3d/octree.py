"""The flat octree: free-space electrostatics of point charges in three dimensions.

`FlatOctree` is the 3D counterpart of `FlatQuadtree`: an array octree whose
cells hold signed charge, dipole and raw second-moment (quadrupole) moments for
the Barnes-Hut walk, and Cartesian Taylor moments for the fast multipole method.
The kernels are ``tree_d_3d.kernels.<name>`` (``octree_octants``,
``evaluate_octree``, ...); every source and target position has shape
``(3, N)`` (component-major) and fields have shape ``(3, N)``.

The cell geometry is a `Cube`; a node split has eight children, numbered
``[x > x_mid] + 2 [y < y_mid] + 4 [z > z_mid]``.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from maybempi import collectives

from tree_d_3d import _cartesian3d
from tree_d_3d._profiling import _PROFILE_TAGS
from tree_d_3d._utils import _check, _device, _finite, _host, _points
from tree_d_3d.constants import K_E
from tree_d_3d.cube import Cube
from tree_d_3d.kernels import _kernels

#: Highest expansion order of the 3D FMM kernels.
MAX_ORDER = 64

#: Default total degree of the 3D Cartesian Coulomb FMM.
COULOMB_ORDER = 4

#: build the tree in one ``octree_build`` call on the CPU
_HOST_BUILD = True

_NODE_ARRAYS = (
    "node_center",
    "node_half",
    "node_start",
    "node_end",
    "node_child",
    "node_depth",
)

_CACHE: dict = {}


def _compiled_host_build(kernels) -> bool:
    """Whether ``octree_build`` runs compiled: else the level kernels are faster."""
    host = getattr(kernels.octree_build, "host_kernel", None)
    return host is None or host.kernel.selected() != "numpy"


class FlatOctreeNode:
    """Read-only view of one node of a `FlatOctree`."""

    def __init__(self, tree: FlatOctree, index: int) -> None:
        self.tree = tree
        self.index = index

    @property
    def cube(self) -> Cube:
        x, y, z = self.tree.node_center[self.index]
        return Cube(
            float(x), float(y), float(z), float(self.tree.node_half[self.index])
        )

    @property
    def count(self) -> int:
        return int(self.tree.node_end[self.index] - self.tree.node_start[self.index])

    @property
    def total_charge(self) -> float:
        return float(self.tree.node_q[self.index])

    @property
    def total_abs_charge(self) -> float:
        return float(self.tree.node_qabs[self.index])

    @property
    def dipole(self) -> np.ndarray:
        return _host(self.tree.node_p[self.index]).copy()

    @property
    def second_moment(self) -> np.ndarray:
        sxx, sxy, sxz, syy, syz, szz = (
            float(v) for v in _host(self.tree.node_s[self.index])
        )
        return np.array([[sxx, sxy, sxz], [sxy, syy, syz], [sxz, syz, szz]])

    @property
    def particles(self) -> np.ndarray:
        tree = self.tree
        start, end = int(tree.node_start[self.index]), int(tree.node_end[self.index])
        return _host(tree.perm[start:end])

    def is_external(self) -> bool:
        return int(self.tree.node_child[self.index]) < 0

    @property
    def children(self) -> tuple[FlatOctreeNode | None, ...]:
        first = int(self.tree.node_child[self.index])
        if first < 0:
            return (None,) * 8
        return tuple(FlatOctreeNode(self.tree, first + k) for k in range(8))


def _morton_order_3d(targets: np.ndarray) -> np.ndarray:
    """An order of 3D targets in which consecutive ones are close (10-bit Morton key)."""
    lo = targets.min(axis=1, keepdims=True)
    span = float(np.max(targets.max(axis=1, keepdims=True) - lo))
    cells = ((targets - lo) * ((1023.0 / span) if span > 0 else 0.0)).astype(np.uint64)
    key = np.zeros(targets.shape[1], dtype=np.uint64)
    for axis, shift in ((0, 0), (1, 1), (2, 2)):
        v = np.minimum(cells[axis], np.uint64(1023))
        v = (v | (v << np.uint64(16))) & np.uint64(0x030000FF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x0300F00F)
        v = (v | (v << np.uint64(4))) & np.uint64(0x030C30C3)
        v = (v | (v << np.uint64(2))) & np.uint64(0x09249249)
        key |= v << np.uint64(shift)
    return np.argsort(key, kind="stable")


class FlatOctree:
    """Array octree for point charges in three dimensions.

    ``positions`` is ``(3, N)`` (component-major) and ``charges`` ``(N,)``;
    both are copied, so rebuild after moving or changing a source. The walk
    and FMM use the softened 3D Coulomb kernel with the same conventions as
    `FlatQuadtree` (``kernel="coulomb"``), without ``k_e``. The tree splits
    cells with more than ``leaf_capacity`` particles into eight children until
    ``max_depth``. ``comm`` is an MPI communicator whose ranks share the
    moments and FMM work as in `FlatQuadtree`.
    """

    def _empty(self, root: Cube) -> None:
        self._traversals: dict = {}
        self._sorted = None
        self._cart_moments = None
        self.perm = self._xp.empty(0, dtype=np.int64)
        self.node_count = 1
        self.node_center = self._xp.array(
            [[root.xmid, root.ymid, root.zmid]], dtype=float
        )
        self.node_half = self._xp.array([root.half], dtype=float)
        self.node_start = self._xp.zeros(1, dtype=np.int64)
        self.node_end = self._xp.zeros(1, dtype=np.int64)
        self.node_child = self._xp.full(1, -1, dtype=np.int64)
        self.node_depth = self._xp.zeros(1, dtype=np.int64)
        self.levels = np.array([0, 1])
        self.node_q = self._xp.zeros(1)
        self.node_qabs = self._xp.zeros(1)
        self.node_p = self._xp.zeros((1, 3))
        self.node_s = self._xp.zeros((1, 6))

    def _build_host(self, root: Cube, capacity: int) -> int:
        """`_build` on the CPU in one ``octree_build`` call."""
        n = self.pos.shape[1]
        perm, slot_node, octant, new_perm, new_slot_node = (
            np.empty(n, dtype=np.int64) for _ in range(5)
        )
        new_sorted_pos = np.empty((3, n + 1))
        sizes = np.zeros(3, dtype=np.int64)
        while True:
            sorted_pos = np.zeros((3, n + 1))
            sorted_pos[:, :n] = self.pos
            self.node_center = np.empty((capacity, 3))
            self.node_half = np.empty(capacity)
            self.node_start = np.empty(capacity, dtype=np.int64)
            self.node_end = np.empty(capacity, dtype=np.int64)
            self.node_child = np.empty(capacity, dtype=np.int64)
            self.node_depth = np.empty(capacity, dtype=np.int64)
            self.node_center[0] = (root.xmid, root.ymid, root.zmid)
            self.node_half[0] = root.half
            levels = np.empty(capacity + 1, dtype=np.int64)
            self._kernels.octree_build(
                sorted_pos,
                self.leaf_capacity,
                self.max_depth,
                self.node_center,
                self.node_half,
                self.node_start,
                self.node_end,
                self.node_child,
                self.node_depth,
                perm,
                levels,
                slot_node,
                octant,
                np.empty(capacity, dtype=np.int64),
                new_sorted_pos,
                new_perm,
                new_slot_node,
                sizes,
            )
            if not sizes[2]:
                break
            capacity *= 2
        self.perm = perm
        self.levels = levels[: sizes[1] + 1].copy()
        self._sorted_pos = sorted_pos
        return int(sizes[0])

    def _build(self, root: Cube) -> int:
        """Split nodes level by level; returns the node count."""
        x, k = self._xp, self._kernels
        n = self.pos.shape[1]
        capacity = 8 * (2 * n // self.leaf_capacity + 16)
        if _HOST_BUILD and isinstance(self.pos, np.ndarray) and _compiled_host_build(k):
            return self._build_host(root, capacity)
        self.node_center = x.empty((capacity, 3))
        self.node_half = x.empty(capacity)
        self.node_start = x.empty(capacity, dtype=np.int64)
        self.node_end = x.empty(capacity, dtype=np.int64)
        self.node_child = x.empty(capacity, dtype=np.int64)
        self.node_depth = x.empty(capacity, dtype=np.int64)
        self.node_center[0, 0] = root.xmid
        self.node_center[0, 1] = root.ymid
        self.node_center[0, 2] = root.zmid
        self.node_half[0] = root.half
        self.node_start[0] = 0
        self.node_end[0] = n
        self.node_depth[0] = 0
        perm = x.arange(n, dtype=np.int64)
        slot_node = x.zeros(n, dtype=np.int64)
        new_perm = x.empty(n, dtype=np.int64)
        new_slot_node = x.empty(n, dtype=np.int64)
        octant = x.empty(n, dtype=np.int64)
        octants = x.arange(8)
        x_sign = x.asarray([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
        y_sign = x.asarray([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
        z_sign = x.asarray([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
        levels = [0, 1]
        while True:
            lo, hi = levels[-2], levels[-1]
            size = self.node_end[lo:hi] - self.node_start[lo:hi]
            split = (size > self.leaf_capacity) & (
                self.node_depth[lo:hi] < self.max_depth
            )
            n_split = int(split.sum())
            if not n_split:
                self.node_child[lo:hi] = -1
                break
            count = hi + 8 * n_split
            if count > capacity:
                capacity = max(2 * capacity, count)
                for name in _NODE_ARRAYS:
                    old = getattr(self, name)
                    new = x.empty((capacity, *old.shape[1:]), dtype=old.dtype)
                    new[:hi] = old[:hi]
                    setattr(self, name, new)
            rank = x.cumsum(split, dtype=np.int64) - split
            self.node_child[lo:hi] = x.where(split, hi + 8 * rank, -1)
            parents = lo + x.flatnonzero(split)
            children = self.node_child[parents][:, None] + octants
            half = 0.5 * self.node_half[parents][:, None]
            self.node_half[children] = half
            self.node_depth[children] = self.node_depth[parents][:, None] + 1
            for axis, signs in enumerate((x_sign, y_sign, z_sign)):
                self.node_center[children, axis] = (
                    self.node_center[parents, axis][:, None] + signs * half
                )
            k.octree_octants(
                self.pos, perm, slot_node, self.node_center, self.node_child, octant
            )
            below = x.cumsum(octant[:, None] == octants, axis=0, dtype=np.int64)
            start = self.node_start[parents]
            before = below[x.maximum(start - 1, 0)] * (start > 0)[:, None]
            in_child = below[self.node_end[parents] - 1] - before
            child_start = start[:, None] + x.cumsum(in_child, axis=1) - in_child
            self.node_start[children] = child_start
            self.node_end[children] = child_start + in_child
            k.octree_scatter(
                perm,
                slot_node,
                octant,
                below,
                self.node_start,
                self.node_child,
                new_perm,
                new_slot_node,
            )
            perm, new_perm = new_perm, perm
            slot_node, new_slot_node = new_slot_node, slot_node
            levels.append(count)
        self.perm = perm
        self.levels = np.asarray(levels)
        return hi

    def _share(self, work) -> slice:
        """This rank's contiguous run of items with about an even share of ``work``."""
        work = np.asarray(_host(work), dtype=float)
        if not collectives.is_parallel(self.comm):
            return slice(0, work.size)
        ranks, me = collectives.size(self.comm), collectives.rank(self.comm)
        cumulative = np.cumsum(work)
        total = cumulative[-1] if work.size else 0.0
        cuts = np.searchsorted(cumulative, total * np.arange(1, ranks) / ranks)
        bounds = np.concatenate(([0], cuts, [work.size]))
        return slice(int(bounds[me]), int(bounds[me + 1]))

    def _moment_share(self) -> slice:
        return self._share(self.node_end - self.node_start)

    def _gather_moments(self, share: slice, outputs: tuple) -> None:
        if not collectives.is_parallel(self.comm):
            return
        columns = [np.asarray(out).reshape(self.node_count, -1) for out in outputs]
        mine = np.concatenate([c[share] for c in columns], axis=1)
        gathered, _ = collectives.gather_columns(self.comm, mine.T)
        first = 0
        for out, column in zip(outputs, columns):
            width = column.shape[1]
            out[...] = gathered[first : first + width].T.reshape(out.shape)
            first += width

    def _upward(self, kernel, *arrays) -> None:
        """Run a moments kernel from the leaves up; on the GPU one launch per level."""
        levels = np.asarray(self.levels, dtype=np.int64)
        common = (self.node_center, self.node_start, self.node_end, self.node_child)
        particles = (self.pos, self.charge, self.perm)
        if isinstance(self.pos, np.ndarray):
            kernel(*particles, levels, *common, *arrays)
            return
        bounds = self._xp.asarray(levels)
        for depth in range(len(levels) - 2, -1, -1):
            kernel(
                *particles,
                bounds[depth : depth + 2],
                *common,
                *arrays,
                n_threads=int(levels[depth + 1] - levels[depth]),
            )

    def _moments(self) -> None:
        """The cells' charges and multipole moments from ``self.charge``."""
        count = self.node_count
        with sp.region("tree_d_3d.octree.moments", tags=_PROFILE_TAGS):
            self.node_q = self._xp.empty(count)
            self.node_qabs = self._xp.empty(count)
            self.node_p = self._xp.empty((count, 3))
            self.node_s = self._xp.empty((count, 6))
            self._stack = self._xp.empty(
                7 * int(self.node_depth.max()) + 8, dtype=np.int64
            )
            upward = not (
                isinstance(self.pos, np.ndarray) and collectives.is_parallel(self.comm)
            )
            share = slice(0, 0) if upward else self._moment_share()
            outputs = (self.node_q, self.node_qabs, self.node_p, self.node_s)
            if upward:
                self._upward(self._kernels.octree_moments_upward, *outputs)
            elif share.stop > share.start:
                self._kernels.octree_moments(
                    self.pos,
                    self.charge,
                    self.perm,
                    share.stop - share.start,
                    self.node_center[share],
                    self.node_start[share],
                    self.node_end[share],
                    *(out[share] for out in outputs),
                    n_threads=share.stop - share.start,
                )
            if not upward:
                self._gather_moments(share, outputs)

    def __init__(
        self,
        positions,
        charges,
        root_cube: Cube,
        *,
        leaf_capacity: int = 8,
        max_depth: int = 48,
        compiled: bool = True,
        kernel: str = "coulomb",
        order: int | None = None,
        symmetric: bool = False,
        comm=None,
    ) -> None:
        if kernel != "coulomb":
            raise ValueError(
                "FlatOctree supports only kernel='coulomb' (3D point charges)"
            )
        if order is None:
            order = COULOMB_ORDER
        if isinstance(order, bool) or int(order) != order or order < 1:
            raise ValueError("order must be a positive integer")
        if order > MAX_ORDER:
            raise ValueError(f"order must be at most {MAX_ORDER}, got {order}")
        self.kernel = "coulomb"
        self.order = int(order)
        self.comm = comm if compiled else None
        self.symmetric = bool(symmetric)
        self._compiled = bool(compiled)
        self._xp = xp if compiled else np
        _finite("half_size", root_cube.half, positive=True)
        _finite("xmid", root_cube.xmid)
        _finite("ymid", root_cube.ymid)
        _finite("zmid", root_cube.zmid)
        for name, value in (("leaf_capacity", leaf_capacity), ("max_depth", max_depth)):
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.pos = _points(
            positions, "positions", compiled=compiled, dimension=3
        ).copy()
        self.charge = _device(charges, compiled=compiled).reshape(-1).copy()
        n = self.pos.shape[1]
        if len(self.charge) != n:
            raise ValueError("positions and charges must have the same length")
        if not bool(self._xp.all(self._xp.isfinite(self.pos))):
            raise ValueError("Particle position must be finite")
        h = root_cube.half
        lo = self._xp.asarray(
            [[root_cube.xmid - h], [root_cube.ymid - h], [root_cube.zmid - h]]
        )
        hi = self._xp.asarray(
            [[root_cube.xmid + h], [root_cube.ymid + h], [root_cube.zmid + h]]
        )
        if bool(self._xp.any(self.pos < lo)) or bool(self._xp.any(self.pos > hi)):
            raise ValueError("Particle lies outside tree bounds")
        self.leaf_capacity = int(leaf_capacity)
        self.max_depth = int(max_depth)
        self._kernels = _kernels(compiled)
        if not n:
            self._empty(root_cube)
            return
        with sp.region("tree_d_3d.octree.build", tags=_PROFILE_TAGS):
            count = self._build(root_cube)
            self.node_count = int(count)
            for name in _NODE_ARRAYS:
                setattr(self, name, getattr(self, name)[:count].copy())
        self._traversals = {}
        self._sorted = None
        self._cart_moments = None
        self._moments()

    def set_charges(self, charges) -> None:
        """New charges ``(N,)`` for the same particles, without rebuilding the tree."""
        charges = _device(charges, compiled=self._compiled).reshape(-1)
        if charges.shape[0] != self.pos.shape[1]:
            raise ValueError("charges must have one entry per particle")
        self.charge[...] = charges
        self._sorted = None
        self._cart_moments = None
        if self.pos.shape[1]:
            self._moments()

    @property
    def root(self) -> FlatOctreeNode:
        return FlatOctreeNode(self, 0)

    def collect_nodes(self) -> list[FlatOctreeNode]:
        """Views of every node that holds at least one particle."""
        occupied = _host(self._xp.flatnonzero(self.node_end > self.node_start))
        return [FlatOctreeNode(self, int(i)) for i in occupied]

    def _sorted_sources(self):
        """The sources' positions and charges in tree order (``perm``)."""
        if self._sorted is None:
            spos = getattr(self, "_sorted_pos", None)
            if spos is None:
                n = self.pos.shape[1]
                spos = np.zeros((3, n + 1))
                spos[:, :n] = self.pos[:, self.perm]
            self._sorted = (spos, np.ascontiguousarray(self.charge[self.perm]))
        return self._sorted

    def evaluate(
        self, targets, *, exclude=None, theta=0.5, softening=0.0, potential=True
    ):
        """Potential ``(M,)`` and field ``(3, M)`` at ``targets`` ``(3, M)``, without ``k_e``."""
        targets = _points(targets, "targets", compiled=self._compiled, dimension=3)
        n_targets = targets.shape[1]
        if exclude is None:
            exclude = self._xp.full(n_targets, -1, dtype=np.int64)
        exclude = _device(exclude, np.int64, compiled=self._compiled)
        phi = self._xp.zeros(n_targets)
        field = self._xp.zeros((3, n_targets))
        status = self._xp.zeros(1, dtype=np.int64)
        n_sources = self.pos.shape[1]
        if n_sources and n_targets:
            if isinstance(self.pos, np.ndarray):
                order = _morton_order_3d(targets)
                # one spare column: Pyccel takes a (3, 1) array for a Fortran-ordered one
                nwork = n_targets + (1 if n_targets == 1 else 0)
                sorted_targets = np.zeros((3, nwork))
                sorted_targets[:, :n_targets] = targets[:, order]
                if n_targets == 1:
                    span = max(float(self.node_half[0]), 1.0)
                    sorted_targets[:, 1] = self.node_center[0] + 1000.0 * span
                sorted_exclude = np.full(nwork, -1, dtype=np.int64)
                sorted_exclude[:n_targets] = _host(exclude)[order]
                phi_sorted = np.empty(nwork)
                field_sorted = np.empty((3, nwork))
                self._kernels.evaluate_octree(
                    sorted_targets,
                    sorted_exclude,
                    self.pos,
                    self.charge,
                    self.perm,
                    self.node_center,
                    self.node_half,
                    self.node_start,
                    self.node_end,
                    self.node_child,
                    self.node_q,
                    self.node_qabs,
                    self.node_p,
                    self.node_s,
                    float(theta),
                    float(softening),
                    self._stack,
                    phi_sorted,
                    field_sorted,
                    status,
                )
                _check(status)
                phi[order] = phi_sorted[:n_targets]
                field[:, order] = field_sorted[:, :n_targets]
            else:
                self._kernels.evaluate_octree(
                    targets,
                    exclude,
                    self.pos,
                    self.charge,
                    self.perm,
                    self.node_center,
                    self.node_half,
                    self.node_start,
                    self.node_end,
                    self.node_child,
                    self.node_q,
                    self.node_qabs,
                    self.node_p,
                    self.node_s,
                    float(theta),
                    float(softening),
                    self._stack,
                    phi,
                    field,
                    status,
                )
                _check(status)
        if not potential:
            phi[...] = 0.0
        return phi, field

    def _cartesian_moments(self) -> np.ndarray:
        """The Cartesian multipole moments of every cell (`tree_d_3d._cartesian3d`)."""
        if self._cart_moments is None:
            tables = _cartesian3d.tables(self.order)
            moments = np.empty((self.node_count, _cartesian3d.size(self.order)))
            self._kernels.cart3_moments_upward(
                self.pos,
                self.charge,
                self.perm,
                np.asarray(self.levels, dtype=np.int64),
                self.node_center,
                self.node_start,
                self.node_end,
                self.node_child,
                tables["mono_parent"],
                tables["mono_dir"],
                tables["shift"],
                tables["shift_coef"],
                moments,
            )
            self._cart_moments = moments
        return self._cart_moments

    def _traverse(self, theta: float):
        """The M2L and P2P node-pair lists of the dual-tree traversal, and their sizes."""
        capacity = np.array([64, 64, 40]) * self.node_count + 64
        while True:
            m2l = np.empty((capacity[0], 2), dtype=np.int64)
            p2p = np.empty((capacity[1], 2), dtype=np.int64)
            frontier = np.zeros((capacity[2], 2), dtype=np.int64)
            next_frontier = np.empty((capacity[2], 2), dtype=np.int64)
            counts = np.zeros(4, dtype=np.int64)
            n_frontier = 1
            sizes = np.zeros(4, dtype=np.int64)
            while n_frontier:
                counts[2] = 0
                self._kernels.octree_traverse(
                    self.node_center,
                    self.node_half,
                    self.node_start,
                    self.node_end,
                    self.node_child,
                    theta,
                    frontier,
                    n_frontier,
                    next_frontier,
                    m2l,
                    p2p,
                    counts,
                    n_threads=n_frontier,
                )
                sizes = _host(counts)
                if sizes[3]:
                    break
                n_frontier = int(sizes[2])
                frontier, next_frontier = next_frontier, frontier
            if not sizes[3]:
                return m2l, p2p, sizes
            capacity = np.maximum(2 * capacity, sizes[:3])

    def _m2l_rows(self, theta: float, m2l, share: slice):
        key = ("m2l_rows", theta, share.start, share.stop)
        if key not in self._traversals:
            rows = np.zeros(self.node_count + 1, dtype=np.int64)
            count = share.stop - share.start
            partners = np.empty(max(2 * count, 1), dtype=np.int64)
            cursor = np.empty(self.node_count, dtype=np.int64)
            self._kernels.pair_csr(m2l[share], count, 1, rows, partners, cursor)
            self._traversals[key] = (rows, partners)
        return self._traversals[key]

    def fmm(
        self, *, theta: float = 0.5, softening: float = 0.0, potential: bool = True
    ):
        """Potential and field at every source by the 3D Cartesian FMM.

        Runs on the CPU (NumPy arrays). The Cartesian expansions of the
        softened Coulomb kernel are truncated to total degree ``order``.
        """
        theta = _finite("theta", theta, minimum=0)
        if not 0 < theta < 1:
            raise ValueError("FMM theta must lie in (0, 1)")
        softening = _finite("softening", softening, minimum=0)
        n = self.pos.shape[1]
        phi = self._xp.zeros(n)
        field = self._xp.zeros((3, n))
        if not n:
            return phi, field
        if not isinstance(self.pos, np.ndarray):
            raise NotImplementedError("the 3D FMM runs on the CPU (NumPy arrays)")
        k = self._kernels
        if theta not in self._traversals:
            self._traversals[theta] = self._traverse(theta)
        m2l, p2p, sizes = self._traversals[theta]
        tables = _cartesian3d.tables(self.order)
        local = np.zeros((self.node_count, _cartesian3d.size(self.order)))
        if sizes[0]:
            rows, partners = self._m2l_rows(theta, m2l, slice(0, int(sizes[0])))
            k.cart3_m2l_host(
                rows,
                partners,
                self.node_center,
                self.node_center,
                self._cartesian_moments(),
                softening,
                tables["ex"],
                tables["ey"],
                tables["ez"],
                tables["rec"],
                tables["m2l"],
                tables["m2l_coef"],
                local,
            )
        k.cart3_downward(
            np.asarray(self.levels, dtype=np.int64),
            self.node_center,
            self.node_child,
            tables["mono_parent"],
            tables["mono_dir"],
            tables["shift"],
            tables["shift_coef"],
            local,
        )
        spos, scharge = self._sorted_sources()
        phi_sorted = np.zeros(n)
        field_sorted = np.zeros((3, n + 1))
        status = np.zeros(1, dtype=np.int64)
        k.cart3_evaluate_host(
            spos,
            scharge,
            self.node_count,
            self.node_center,
            self.node_start,
            self.node_end,
            self.node_child,
            local,
            tables["mono_parent"],
            tables["mono_dir"],
            tables["ex"],
            tables["ey"],
            tables["ez"],
            tables["grad"],
            p2p,
            int(sizes[1]),
            softening,
            phi_sorted,
            field_sorted,
            status,
        )
        if int(status[0]):
            status[0] = self.perm[int(status[0]) - 1] + 1
        _check(status)
        phi[self.perm] = phi_sorted
        field[:, self.perm] = field_sorted[:, :n]
        self.fmm_pairs = (int(sizes[0]), int(sizes[1]))
        if not potential:
            phi[...] = 0.0
        return phi, field

    def _dual_lists(self, tree: FlatOctree, theta: float):
        depth = int(tree.node_depth.max()) + int(self.node_depth.max())
        stack = np.empty((7 * depth + 8, 2), dtype=np.int64)
        capacity = np.array([64, 64]) * (tree.node_count + self.node_count) + 64
        counts = np.zeros(3, dtype=np.int64)
        while True:
            m2l = np.empty((capacity[0], 2), dtype=np.int64)
            p2p = np.empty((capacity[1], 2), dtype=np.int64)
            self._kernels.dual_traverse3(
                tree.node_center,
                tree.node_half,
                tree.node_start,
                tree.node_end,
                tree.node_child,
                self.node_center,
                self.node_half,
                self.node_start,
                self.node_end,
                self.node_child,
                theta,
                stack,
                m2l,
                p2p,
                counts,
            )
            if not counts[2]:
                break
            capacity = np.maximum(2 * capacity, counts[:2] + 64)
        rows = []
        for pairs, size in ((m2l, int(counts[0])), (p2p, int(counts[1]))):
            start = np.zeros(tree.node_count + 1, dtype=np.int64)
            partners = np.empty(max(size, 1), dtype=np.int64)
            cursor = np.empty(tree.node_count, dtype=np.int64)
            self._kernels.pair_csr(pairs, size, 0, start, partners, cursor)
            rows.append((start, partners, size))
        return rows

    def _target_plan(self, targets: np.ndarray, theta: float, leaf: int):
        key = ("targets", theta, leaf)
        cached = self._traversals.get(key)
        if cached is not None and np.array_equal(cached[0], targets):
            return cached[1], cached[2]
        m = targets.shape[1]
        lo, hi = targets.min(axis=1), targets.max(axis=1)
        centre = 0.5 * (lo + hi)
        half = 0.5 * float(np.max(hi - lo)) * (1 + 1e-12) + 1e-300
        tree = FlatOctree(
            targets,
            np.zeros(m),
            Cube(float(centre[0]), float(centre[1]), float(centre[2]), half),
            leaf_capacity=leaf,
            max_depth=self.max_depth,
            compiled=self._compiled,
        )
        lists = self._dual_lists(tree, theta)
        self._traversals[key] = (targets.copy(), tree, lists)
        return tree, lists

    def fmm_at(
        self,
        targets,
        *,
        exclude=None,
        theta: float = 0.5,
        softening: float = 0.0,
        potential: bool = True,
        leaf_capacity: int | None = None,
    ):
        """Potential and field at arbitrary 3D targets by the Cartesian FMM (CPU)."""
        theta = _finite("theta", theta, minimum=0)
        if not 0 < theta < 1:
            raise ValueError("FMM theta must lie in (0, 1)")
        softening = _finite("softening", softening, minimum=0)
        targets = _points(targets, "targets", compiled=self._compiled, dimension=3)
        if not isinstance(targets, np.ndarray) or not isinstance(self.pos, np.ndarray):
            raise NotImplementedError("fmm_at runs on the CPU (NumPy arrays)")
        if not bool(np.all(np.isfinite(targets))):
            raise ValueError("targets must be finite")
        m, n = targets.shape[1], self.pos.shape[1]
        phi, field = np.zeros(m), np.zeros((3, m))
        if not m or not n:
            return phi, field
        exclude = (
            np.full(m, -1, dtype=np.int64)
            if exclude is None
            else np.asarray(exclude, dtype=np.int64).reshape(-1)
        )
        leaf = self.leaf_capacity if leaf_capacity is None else int(leaf_capacity)
        tree, lists = self._target_plan(targets, theta, leaf)
        (m2l_rows, m2l_partners, n_m2l), (p2p_rows, p2p_partners, _) = lists
        tables = _cartesian3d.tables(self.order)
        local = np.zeros((tree.node_count, _cartesian3d.size(self.order)))
        if n_m2l:
            self._kernels.cart3_m2l_host(
                m2l_rows,
                m2l_partners,
                tree.node_center,
                self.node_center,
                self._cartesian_moments(),
                softening,
                tables["ex"],
                tables["ey"],
                tables["ez"],
                tables["rec"],
                tables["m2l"],
                tables["m2l_coef"],
                local,
            )
        self._kernels.cart3_downward(
            np.asarray(tree.levels, dtype=np.int64),
            tree.node_center,
            tree.node_child,
            tables["mono_parent"],
            tables["mono_dir"],
            tables["shift"],
            tables["shift_coef"],
            local,
        )
        tpos, _ = tree._sorted_sources()
        texclude = np.ascontiguousarray(exclude[tree.perm])
        spos, scharge = self._sorted_sources()
        phi_sorted = np.empty(m)
        field_sorted = np.empty((3, m + 1))
        self._kernels.cart3_targets_host(
            tpos,
            texclude,
            tree.node_count,
            tree.node_center,
            tree.node_start,
            tree.node_end,
            tree.node_child,
            local,
            tables["mono_parent"],
            tables["mono_dir"],
            tables["ex"],
            tables["ey"],
            tables["ez"],
            tables["grad"],
            p2p_rows,
            p2p_partners,
            spos,
            scharge,
            self.perm,
            self.node_start,
            self.node_end,
            softening,
            phi_sorted,
            field_sorted,
        )
        phi[tree.perm] = phi_sorted
        field[:, tree.perm] = field_sorted[:, :m]
        bad = np.flatnonzero(phi == 1.0e300)
        if bad.size:
            _check(np.array([bad[0] + 1], dtype=np.int64))
        if not potential:
            phi[...] = 0.0
        return phi, field

    def field_at(
        self,
        positions,
        *,
        theta: float = 0.5,
        k_e: float = K_E,
        softening: float = 0.0,
    ):
        """Potential, shape (n,), and electric field, shape (3, n), at probes (3, n)."""
        theta = _finite("theta", theta, minimum=0)
        k_e = _finite("k_e", k_e, minimum=0)
        softening = _finite("softening", softening, minimum=0)
        positions = _points(
            positions, "positions", compiled=self._compiled, dimension=3
        )
        if not bool(self._xp.all(self._xp.isfinite(positions))):
            raise ValueError("positions must be finite")
        if k_e == 0:
            n = positions.shape[1]
            return self._xp.zeros(n), self._xp.zeros((3, n))
        phi, field = self.evaluate(positions, theta=theta, softening=softening)
        return k_e * phi, k_e * field


def direct_field_3d(
    targets,
    pos,
    charge,
    *,
    softening=0.0,
    exclude=None,
    compiled=True,
):
    """Exact 3D potential ``(M,)`` and field ``(3, M)`` without ``k_e``."""
    module = xp if compiled else np
    targets = _points(targets, "targets", compiled=compiled, dimension=3)
    pos = _points(pos, "pos", compiled=compiled, dimension=3)
    charge = _device(charge, compiled=compiled)
    n_targets = targets.shape[1]
    if exclude is None:
        exclude = module.full(n_targets, -1, dtype=np.int64)
    exclude = _device(exclude, np.int64, compiled=compiled)
    if not n_targets or not pos.shape[1]:
        return module.zeros(n_targets), module.zeros((3, n_targets))
    k = _kernels(compiled)
    phi = module.zeros(n_targets)
    field = module.zeros((3, n_targets))
    status = module.zeros(1, dtype=np.int64)
    if isinstance(targets, np.ndarray) and n_targets == 1:
        # one spare column: Pyccel takes a (3, 1) array for a Fortran-ordered one
        lo = pos.min(axis=1)
        span = max(float(np.max(pos.max(axis=1) - lo)), 1.0)
        work_targets = np.zeros((3, 2))
        work_targets[:, 0] = targets[:, 0]
        work_targets[:, 1] = lo + 1000.0 * span
        work_exclude = np.array([exclude[0], -1], dtype=np.int64)
        work_phi = np.zeros(2)
        work_field = np.zeros((3, 2))
        k.direct_sum_3d(
            work_targets,
            work_exclude,
            pos,
            charge,
            softening,
            work_phi,
            work_field,
            status,
        )
        _check(status)
        phi[0] = work_phi[0]
        field[:, 0] = work_field[:, 0]
        return phi, field
    k.direct_sum_3d(targets, exclude, pos, charge, softening, phi, field, status)
    _check(status)
    return phi, field
