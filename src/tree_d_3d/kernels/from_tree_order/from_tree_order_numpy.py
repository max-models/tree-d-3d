"""The version of the ``from_tree_order`` kernel for machines without Pyccel."""

from __future__ import annotations

import numpy as np


def from_tree_order(perm, sorted_values, values):
    """Tree order to input order: see ``from_tree_order_pyccel``."""
    values[np.asarray(perm, dtype=np.intp)] = sorted_values[: len(perm)]
