"""The quadtree_moments_upward kernel of the tree: Pyccel, NumPy and CUDA versions with
the same arguments.

The charges, dipoles and second moments of every cell in one upward pass: the leaves
sum their particles, the other cells shift their children's moments, so each particle
is read once instead of once per level. The CUDA version does one
level per launch. With several ranks on the CPU, ``quadtree_moments`` does the work.
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
