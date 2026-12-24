"""The readable object octree: the reference implementation of `FlatOctree`."""

from __future__ import annotations

from typing import Any

import numpy as np
from methodcard import method

from tree_d_3d._utils import _finite
from tree_d_3d.constants import K_E
from tree_d_3d.cube import Cube


class ReferenceOctreeNode:
    """Bucket node of the 3D object tree with signed moments about its centre."""

    def __init__(self, cube: Cube) -> None:
        self.cube = cube
        self.bodies = []
        self.count = 0
        self.total_charge = 0.0
        self.total_abs_charge = 0.0
        self.dipole = np.zeros(3)
        self.second_moment = np.zeros((3, 3))
        self.children_nodes: tuple[Any, ...] = (None,) * 8

    def is_external(self) -> bool:
        return self.children_nodes[0] is None

    @property
    def children(self):
        return self.children_nodes


@method(
    equations={
        "insert": r"\text{a leaf splits above } N_\mathrm{leaf} \text{ (below } d_\mathrm{max}\text{)}; \quad Q, \mathbf p, \mathsf S \mathrel{+}= q, \ q\mathbf d, \ q\,\mathbf d\mathbf d^{\mathsf T}",
        "multipole": r"\phi \mathrel{+}= \frac{Q}{\rho} + \frac{\mathbf p\cdot\mathbf R}{\rho^3} + \frac12\left(\frac{3\,\mathbf R^{\mathsf T}\mathsf S\mathbf R}{\rho^5} - \frac{\operatorname{tr}\mathsf S}{\rho^3}\right)",
    },
    assumptions=(
        r"one particle at a time in Python; the same tree, moments and opening rule as `FlatOctree`",
        r"an excluded body away from the probe makes the sum exact ($\theta = 0$)",
    ),
)
class ReferenceOctree:
    """Bounded-depth octree of point charges with moments through quadrupole order."""

    def __init__(
        self, root_cube: Cube, *, leaf_capacity: int = 8, max_depth: int = 48
    ) -> None:
        _finite("half_size", root_cube.half, positive=True)
        _finite("xmid", root_cube.xmid)
        _finite("ymid", root_cube.ymid)
        _finite("zmid", root_cube.zmid)
        for name, value in (("leaf_capacity", leaf_capacity), ("max_depth", max_depth)):
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.root_cube = root_cube
        self.root = ReferenceOctreeNode(root_cube)
        self.leaf_capacity = int(leaf_capacity)
        self.max_depth = int(max_depth)
        self._identities = set()

    def _insert(self, node: ReferenceOctreeNode, body, depth: int) -> None:
        c = node.cube
        offset = np.asarray(body.pos, dtype=float) - np.array([c.xmid, c.ymid, c.zmid])
        node.total_abs_charge += abs(body.charge)
        node.total_charge += body.charge
        node.dipole += body.charge * offset
        node.second_moment += body.charge * np.outer(offset, offset)
        node.count += 1
        if node.is_external():
            if len(node.bodies) < self.leaf_capacity or depth >= self.max_depth:
                node.bodies.append(body)
                return
            node.children_nodes = tuple(
                ReferenceOctreeNode(child) for child in c.octants()
            )
            previous = node.bodies
            node.bodies = []
            for existing in previous:
                self._put_into_child(node, existing, depth)
        self._put_into_child(node, body, depth)

    def insert(self, body) -> None:
        """Insert an object with a 3-component ``pos`` and a ``charge``."""
        if not np.all(np.isfinite(body.pos)):
            raise ValueError("Particle position must be finite")
        if not self.root.cube.contains(*body.pos):
            raise ValueError("Particle lies outside tree bounds")
        if id(body) in self._identities:
            raise ValueError("Cannot insert the same particle twice")
        self._identities.add(id(body))
        self._insert(self.root, body, 0)

    def _put_into_child(self, node, body, depth: int) -> None:
        x, y, z = body.pos
        q = (
            (1 if x > node.cube.xmid else 0)
            + (2 if y < node.cube.ymid else 0)
            + (4 if z > node.cube.zmid else 0)
        )
        self._insert(node.children_nodes[q], body, depth + 1)

    def _evaluate(self, node, position, theta, softening, exclude):
        if node is None or node.total_abs_charge == 0:
            return 0.0, np.zeros(3)
        if node.is_external():
            sources = [b for b in node.bodies if b is not exclude and b.charge != 0]
            if not sources:
                return 0.0, np.zeros(3)
            delta = position - np.array([b.pos for b in sources])
            r2 = np.einsum("ij,ij->i", delta, delta) + softening**2
            if np.any(r2 == 0):
                raise ValueError("Coincident charges require positive softening")
            inv_r = 1 / np.sqrt(r2)
            charges = np.array([b.charge for b in sources])
            return float(charges @ inv_r), np.sum(
                (charges * inv_r**3)[:, None] * delta, axis=0
            )
        c = node.cube
        r = position - np.array([c.xmid, c.ymid, c.zmid])
        distance = float(np.linalg.norm(r))
        inside = c.contains(*position)
        if not inside and 2 * c.half < theta * distance:
            inv_r = 1 / np.sqrt(distance**2 + softening**2)
            pr = float(node.dipole @ r)
            sr = node.second_moment @ r
            rsr = float(r @ sr)
            trace = float(np.trace(node.second_moment))
            potential = (
                node.total_charge * inv_r
                + pr * inv_r**3
                + 0.5 * (3 * rsr * inv_r**5 - trace * inv_r**3)
            )
            field = (
                node.total_charge * r * inv_r**3
                + 3 * pr * r * inv_r**5
                - node.dipole * inv_r**3
                + 7.5 * rsr * r * inv_r**7
                - 3 * sr * inv_r**5
                - 1.5 * trace * r * inv_r**5
            )
            return potential, field
        potential, field = 0.0, np.zeros(3)
        for child in node.children_nodes:
            phi, electric = self._evaluate(child, position, theta, softening, exclude)
            potential += phi
            field += electric
        return potential, field

    def field_at(
        self,
        position,
        *,
        theta: float = 0.5,
        k_e: float = K_E,
        softening: float = 0.0,
        exclude=None,
    ):
        """Return ``(potential, electric field)`` at a 3-component position."""
        point = np.asarray(position, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("position must be a finite three-vector")
        theta = _finite("theta", theta, minimum=0)
        k_e = _finite("k_e", k_e, minimum=0)
        softening = _finite("softening", softening, minimum=0)
        if exclude is not None and not np.array_equal(point, np.asarray(exclude.pos)):
            theta = 0.0
        if k_e == 0:
            return 0.0, np.zeros(3)
        phi, electric = self._evaluate(self.root, point, theta, softening, exclude)
        return k_e * phi, k_e * electric

    def collect_nodes(self) -> list[ReferenceOctreeNode]:
        nodes = []

        def collect(node):
            if node is not None and node.count:
                nodes.append(node)
                for child in node.children_nodes:
                    collect(child)

        collect(self.root)
        return nodes
