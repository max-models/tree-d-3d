"""The m2l_classes kernel of the square-cell FMM on the CPU: Pyccel and NumPy versions
with the same arguments.

Sorts the M2L partners of a quadtree into classes of equal geometry (depth difference
and offset in units of the smaller cell), which share one translation matrix.
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
