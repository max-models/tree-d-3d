"""The to_tree_order kernel on the CPU: Pyccel and NumPy versions with the same arguments.

Brings per-particle values from the order of the input to that of the tree.
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
