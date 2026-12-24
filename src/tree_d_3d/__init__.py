"""Tree Dynamics in 3D: Barnes-Hut trees and fast multipole methods for charged particles.

The particles move in a plane for now on `FlatQuadtree`; full 3D point charges
are on `FlatOctree`.

* `FlatQuadtree` and `direct_field`: fields of point charges (the 3D
  Coulomb kernel) or line charges (``kernel="log"``, the 2D Poisson kernel) at
  arbitrary targets, by tree walk, FMM or direct sum, on NumPy or CuPy arrays.
* `FlatOctree`, `Cube` and `direct_field_3d`: the same for point charges at
  arbitrary 3D positions, on the octree, with Barnes-Hut, FMM and direct sums.
* `DeviceFMM`: the FMM of both kernels in single precision on the GPU (CuPy).
* `ElectrostaticSimulation`: time integration of `ChargedBody`
  particles with an optional uniform magnetic field, absorbing walls and absorbing
  `simgeometry` shapes.
* `ReferenceQuadtree`: a readable object tree computing the same as the flat tree.
* `GroundedStripField`: line charges between two grounded plates, by
  conformal mapping and the FMM.
* `BoundaryIntegralElectrodes`: conductors at prescribed potentials, by the
  single-layer boundary-integral (panel) method, with `conductors_from_shape`
  panelling any 2D `simgeometry` shape, in free space, periodic along y
  (`periodic_log_kernel`) or beside a Neumann or Dirichlet `Face`.
* `conformal_defects`, `loop_defects` and `remove_net_force_and_torque`: exact
  identities of the self-field, as an O(N) test of tree and FMM fields without a
  direct sum, and forces that keep linear and angular momentum.
* `tree_d_3d.gravity`: the classic gravitational Barnes-Hut N-body code.

The compiled kernels are in `tree_d_3d.kernels`.

The solvers carry scope-profiler regions, tagged ``"tree_d_3d"``. The tag is opt-in, so
they record nothing unless the application enables it, for example with
``scope_profiler.setup(enable_tags=["tree_d_3d"])``.
"""

import scope_profiler as sp

from tree_d_3d._profiling import PROFILE_TAG
from tree_d_3d.bodies import ChargedBody
from tree_d_3d.constants import K_E
from tree_d_3d.cube import Cube
from tree_d_3d.device_fmm import DeviceFMM
from tree_d_3d.electrodes import (
    BoundaryIntegralElectrodes,
    Conductor,
    Face,
    TabulatedField,
    conductors_from_shape,
    periodic_log_kernel,
    segment_field,
)
from tree_d_3d.flat_tree import FlatNode, FlatQuadtree, direct_field
from tree_d_3d.identities import (
    conformal_defects,
    loop_defects,
    remove_net_force_and_torque,
)
from tree_d_3d.kernels import kernels_compiled
from tree_d_3d.octree import FlatOctree, FlatOctreeNode, direct_field_3d
from tree_d_3d.octree_reference import ReferenceOctree, ReferenceOctreeNode
from tree_d_3d.quad import Quad
from tree_d_3d.reference import ReferenceNode, ReferenceQuadtree
from tree_d_3d.simulation import AbsorbedParticles, ElectrostaticSimulation
from tree_d_3d.strip import GroundedStripField

sp.register_opt_in_tag(PROFILE_TAG)

__version__ = "0.2.0"  # x-release-please-version

__all__ = [
    "K_E",
    "PROFILE_TAG",
    "AbsorbedParticles",
    "BoundaryIntegralElectrodes",
    "ChargedBody",
    "Conductor",
    "Cube",
    "DeviceFMM",
    "ElectrostaticSimulation",
    "Face",
    "FlatNode",
    "FlatOctree",
    "FlatOctreeNode",
    "FlatQuadtree",
    "GroundedStripField",
    "Quad",
    "ReferenceNode",
    "ReferenceOctree",
    "ReferenceOctreeNode",
    "ReferenceQuadtree",
    "TabulatedField",
    "conductors_from_shape",
    "conformal_defects",
    "direct_field",
    "direct_field_3d",
    "kernels_compiled",
    "loop_defects",
    "periodic_log_kernel",
    "remove_net_force_and_torque",
    "segment_field",
]
