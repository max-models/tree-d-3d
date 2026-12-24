"""The version of the ``octree_octants`` kernel for machines without Pyccel."""

from tree_d_3d.kernels.octree_octants.octree_octants_pyccel import octree_octants

__all__ = ["octree_octants"]
