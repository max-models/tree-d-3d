"""The Pyccel version (CPU) of the ``fmm_m2l_table_host`` kernel of the FMM.

``fmm_m2l_table_host_numpy.py`` next to this file is the version for machines without
Pyccel, with the same arguments; the folder's ``__init__.py`` declares the kernel (see
`tree_d_3d.kernels`).
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors

import numpy as np


def fmm_m2l_table_host(
    row_start: "int64[:]",
    sources: "int64[:]",
    edge_class: "int64[:]",
    table_re: "float[:,:,:]",
    table_im: "float[:,:,:]",
    log_radius: "float[:]",
    moment_re: "float[:,:]",
    moment_im: "float[:,:]",
    local_re: "float[:,:]",
    local_im: "float[:,:]",
) -> None:
    """Add the multipoles of cells ``sources[row_start[n]:row_start[n + 1]]`` to cell ``n``.

    Moments and local coefficients are scaled by the powers of their cell's
    circumradius. Partner ``e`` adds ``sum_k table[edge_class[e], k, l] a_k`` to ``b_l``;
    the tables measure lengths in circumradii of the destination, whose logarithm
    ``log_radius[n]`` times the partners' charge completes ``b_0``. Each cell is written
    by its own row only (chunks of 64 cells share their scratch).
    """
    size = moment_re.shape[1]
    n_nodes = row_start.shape[0] - 1
    n_chunks = (n_nodes + 63) // 64
    # fmt: off
    #$ omp parallel for firstprivate(b_re, b_im) private(dst, e, src, c, k, l, a_re, a_im, charge, b_re_ptr, b_im_ptr) schedule(dynamic, 1)
    # fmt: on
    for chunk in range(n_chunks):
        b_re = np.empty(size, dtype=float)
        b_im = np.empty(size, dtype=float)
        for dst in range(64 * chunk, min(64 * chunk + 64, n_nodes)):
            if row_start[dst + 1] == row_start[dst]:
                continue
            for l in range(size):
                b_re[l] = 0.0
                b_im[l] = 0.0
            charge = 0.0
            for e in range(row_start[dst], row_start[dst + 1]):
                src = sources[e]
                c = edge_class[e]
                charge += moment_re[src, 0]
                for k in range(size):
                    a_re = moment_re[src, k]
                    a_im = moment_im[src, k]
                    for l in range(size):
                        b_re[l] += table_re[c, k, l] * a_re - table_im[c, k, l] * a_im
                        b_im[l] += table_re[c, k, l] * a_im + table_im[c, k, l] * a_re
            b_re[0] += charge * log_radius[dst]
            for l in range(size):
                local_re[dst, l] += b_re[l]
                local_im[dst, l] += b_im[l]
        del b_re
        del b_im
