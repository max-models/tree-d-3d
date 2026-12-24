"""The kick_drift kernel of the simulation step on the CPU: Pyccel and NumPy versions with
the same arguments.

Half an electric kick and the exact drift in the magnetic field, in one pass over the
particles.
"""

from tree_d_3d.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
