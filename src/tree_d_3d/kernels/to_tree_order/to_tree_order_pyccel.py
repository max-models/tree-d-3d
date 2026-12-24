"""The Pyccel version (CPU) of the ``to_tree_order`` kernel of the simulation step.

``to_tree_order_numpy.py`` next to this file is the version for machines without Pyccel,
with the same arguments; the folder's ``__init__.py`` declares the kernel (see
`tree_d_3d.kernels`).
"""

# ruff: noqa: F821 -- "float[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors


def to_tree_order(
    perm: "int64[:]",
    values: "float[:]",
    sorted_values: "float[:]",
) -> None:
    """``sorted_values[k] = values[perm[k]]``: from the input's order to the tree's."""
    n = perm.shape[0]
    # fmt: off
    #$ omp parallel for
    # fmt: on
    for k in range(n):
        sorted_values[k] = values[perm[k]]
