"""The Pyccel version (CPU) of the ``from_tree_order`` kernel of the simulation step.

``from_tree_order_numpy.py`` next to this file is the version for machines without Pyccel,
with the same arguments; the folder's ``__init__.py`` declares the kernel (see
`tree_d_3d.kernels`).
"""

# ruff: noqa: F821 -- "float[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors


def from_tree_order(
    perm: "int64[:]",
    sorted_values: "float[:]",
    values: "float[:]",
) -> None:
    """``values[perm[k]] = sorted_values[k]``: from the order of the tree to the input's."""
    n = perm.shape[0]
    # fmt: off
    #$ omp parallel for
    # fmt: on
    for k in range(n):
        values[perm[k]] = sorted_values[k]
