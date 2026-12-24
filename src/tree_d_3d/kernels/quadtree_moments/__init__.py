"""The quadtree_moments kernel of the tree: Pyccel, NumPy and Metal versions.

Every cell sums its own particles, so MPI ranks can share the cells. In one process and on
the GPU, ``quadtree_moments_upward`` does the work.
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
