"""The from_tree_order kernel on the CPU: Pyccel and NumPy versions with the same arguments.

Brings per-particle results from the order of the tree to that of the input.
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
