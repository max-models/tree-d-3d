"""The version of the ``m2l_classes`` kernel for machines without Pyccel.

The classes of ``m2l_classes_pyccel.py`` by ``np.unique``, numbered in the order of their
first partner, as there.
"""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import expand


def m2l_classes(
    row_start, sources, center, half, depth, slots, edge_class, classes, counts
):
    """The class of every M2L partner: see ``m2l_classes_pyccel`` (``slots``: size only)."""
    dst, edge = expand(row_start[:-1], row_start[1:])
    src = np.asarray(sources[edge], dtype=np.intp)
    h = np.minimum(half[src], half[dst])[:, None]
    offset = np.floor((center[dst] - center[src]) / h + 0.5).astype(np.int64)
    keys = np.column_stack((depth[src] - depth[dst], offset))
    found, first, inverse = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    if len(found) > min(classes.shape[0], slots.shape[0] // 2):
        counts[1] = 1
        return
    order = np.argsort(first)
    rank = np.empty(len(found), dtype=np.int64)
    rank[order] = np.arange(len(found))
    classes[: len(found)] = found[order]
    edge_class[edge] = rank[inverse.reshape(-1)]
    counts[0] = len(found)
