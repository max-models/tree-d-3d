"""The ``dual_traverse3`` kernel of the 3D octree: Pyccel and NumPy versions."""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
