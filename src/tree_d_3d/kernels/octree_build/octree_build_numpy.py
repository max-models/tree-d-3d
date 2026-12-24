"""The version of the ``octree_build`` kernel for machines without Pyccel."""

from tree_d_3d.kernels.octree_build.octree_build_pyccel import octree_build

__all__ = ["octree_build"]
