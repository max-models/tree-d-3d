"""The fmm_m2l_table_host kernel of the square-cell FMM on the CPU: Pyccel and NumPy
versions with the same arguments.

The M2L translations by tabulated matrices, one per class of cell pairs
(``m2l_classes``), in place of the Taylor coefficients of ``fmm_m2l_host``.
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
