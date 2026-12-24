"""The version of the ``evaluate_octree`` kernel for machines without Pyccel."""

from tree_d_3d.kernels.evaluate_octree.evaluate_octree_pyccel import evaluate_octree

__all__ = ["evaluate_octree"]
