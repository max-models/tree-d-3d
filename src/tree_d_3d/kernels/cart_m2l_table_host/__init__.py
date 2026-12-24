"""The cart_m2l_table_host kernel of the Coulomb FMM on the CPU: C, Pyccel and NumPy versions
with the same arguments.

The M2L of the cells of one quadtree, whose pairs come in few classes of equal geometry
(`m2l_classes`).
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
