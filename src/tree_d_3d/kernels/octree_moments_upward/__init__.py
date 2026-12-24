"""The ``octree_moments_upward`` kernel of the 3D octree: Pyccel, NumPy, CUDA and/or Metal versions."""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
