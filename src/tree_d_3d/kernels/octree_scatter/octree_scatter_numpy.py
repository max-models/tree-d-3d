"""The version of the ``octree_scatter`` kernel for machines without Pyccel."""

from tree_d_3d.kernels.octree_scatter.octree_scatter_pyccel import octree_scatter

__all__ = ["octree_scatter"]
