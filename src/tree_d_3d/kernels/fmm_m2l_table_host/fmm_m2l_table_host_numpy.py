"""The version of the ``fmm_m2l_table_host`` kernel for machines without Pyccel.

The translations of ``fmm_m2l_table_host_pyccel.py``, one matrix product per class over
all of its (destination, source) cell pairs.
"""

from __future__ import annotations

import numpy as np

from tree_d_3d.kernels._vectorized import expand


def fmm_m2l_table_host(
    row_start,
    sources,
    edge_class,
    image,
    table_re,
    table_im,
    radius,
    moment_re,
    moment_im,
    local_re,
    local_im,
):
    """The local expansions from the partners of every cell: see ``fmm_m2l_table_host_pyccel``."""
    dst, edge = expand(row_start[:-1], row_start[1:])
    src = np.asarray(sources[edge], dtype=np.intp)
    kind = edge_class[edge]
    scale = radius[:, None] ** np.arange(moment_re.shape[1])
    moments = (moment_re + 1j * moment_im) / scale
    total = np.zeros(local_re.shape, dtype=np.complex128)
    order = np.argsort(kind, kind="stable")
    bounds = np.searchsorted(kind[order], np.arange(len(image) + 1))
    for c, (row, turn, flip) in enumerate(image):
        part = order[bounds[c] : bounds[c + 1]]
        table = table_re[row] + 1j * table_im[row]
        phase = np.array([1, -1j, -1, 1j])[turn * np.arange(table.shape[0]) % 4]
        a = moments[src[part]] * phase
        b = (a.conj() @ table).conj() if flip else a @ table
        np.add.at(total, dst[part], b * phase)
    np.add.at(total[:, 0], dst, moments[src, 0] * np.log(radius[dst]))
    total /= scale
    local_re[...] = total.real
    local_im[...] = total.imag
