"""The Pyccel version (CPU) of the ``m2l_classes`` kernel of the FMM.

``m2l_classes_numpy.py`` next to this file is the version for machines without Pyccel,
with the same arguments; the folder's ``__init__.py`` declares the kernel (see
`tree_d_3d.kernels`).
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors

from math import floor


def m2l_classes(
    row_start: "int64[:]",
    sources: "int64[:]",
    center: "float[:,:]",
    half: "float[:]",
    depth: "int64[:]",
    slots: "int64[:]",
    edge_class: "int64[:]",
    classes: "int64[:,:]",
    counts: "int64[:]",
) -> None:
    """The class of every M2L partner, ``edge_class[e]``, and the classes found.

    ``classes[c]`` is (depth of the source minus depth of the destination, x and y
    offsets of the destination from the source in half-widths of the smaller cell), all
    integers. ``slots`` (a power of two long, filled with -1) is the hash table;
    ``counts[0]`` becomes the number of classes, and ``counts[1]`` 1 if there were more
    than ``classes`` or half of ``slots`` can hold (call again with larger ones).
    """
    n_nodes = row_start.shape[0] - 1
    mask = slots.shape[0] - 1
    limit = min(classes.shape[0], slots.shape[0] // 2)
    n = 0
    for dst in range(n_nodes):
        for e in range(row_start[dst], row_start[dst + 1]):
            src = sources[e]
            h = min(half[src], half[dst])
            dd = depth[src] - depth[dst]
            ix = int(floor((center[dst, 0] - center[src, 0]) / h + 0.5))
            iy = int(floor((center[dst, 1] - center[src, 1]) / h + 0.5))
            slot = (ix * 73856093 + iy * 19349663 + dd * 83492791) & mask
            found = slots[slot]
            while found >= 0:
                if (
                    classes[found, 0] == dd
                    and classes[found, 1] == ix
                    and classes[found, 2] == iy
                ):
                    break
                slot = (slot + 1) & mask
                found = slots[slot]
            if found < 0:
                if n == limit:
                    counts[1] = 1
                    return
                classes[n, 0] = dd
                classes[n, 1] = ix
                classes[n, 2] = iy
                slots[slot] = n
                found = n
                n += 1
            edge_class[e] = found
    counts[0] = n
