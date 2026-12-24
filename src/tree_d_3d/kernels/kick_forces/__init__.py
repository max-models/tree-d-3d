"""The kick_forces kernel of the simulation step on the CPU: Pyccel and NumPy versions with
the same arguments.

The closing half kick and the total forces, in one pass over the particles.
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
