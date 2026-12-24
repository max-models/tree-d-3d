"""The version of the ``to_tree_order`` kernel for machines without Pyccel."""

from __future__ import annotations

import numpy as np


def to_tree_order(perm, values, sorted_values):
    """Input order to tree order: see ``to_tree_order_pyccel``."""
    sorted_values[: len(perm)] = values[np.asarray(perm, dtype=np.intp)]
