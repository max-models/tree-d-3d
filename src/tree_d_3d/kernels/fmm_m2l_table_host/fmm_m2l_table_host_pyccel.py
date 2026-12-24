"""The Pyccel version (CPU) of the ``fmm_m2l_table_host`` kernel of the FMM.

``fmm_m2l_table_host_numpy.py`` next to this file is the version for machines without
Pyccel, with the same arguments; the folder's ``__init__.py`` declares the kernel (see
`tree_d_3d.kernels`).
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors

from math import log

import numpy as np


def fmm_m2l_table_host(
    row_start: "int64[:]",
    sources: "int64[:]",
    edge_class: "int64[:]",
    image: "int64[:,:]",
    table_re: "float[:,:,:]",
    table_im: "float[:,:,:]",
    radius: "float[:]",
    moment_re: "float[:,:]",
    moment_im: "float[:,:]",
    local_re: "float[:,:]",
    local_im: "float[:,:]",
) -> None:
    """The local expansion of every cell ``n`` from cells ``sources[row_start[n]:row_start[n + 1]]``.

    With moments ``a_k`` and local coefficients ``b_l`` in units of the powers of their
    cell's circumradius ``radius``, partner ``e`` of class ``c = edge_class[e]`` adds
    ``w^-l sum_k table[image[c, 0], k, l] w^-k a_k`` to ``b_l`` with ``w = i^image[c, 1]``;
    where ``image[c, 2]`` is 1, the sum takes the conjugate of ``w^-k a_k`` and is conjugated
    (`tree_d_3d._square.images`). The tables measure lengths in
    circumradii of the destination, whose logarithm times the partners' charge
    completes ``b_0``. Each cell is written
    by its own row only (chunks of 64 cells share their scratch).
    """
    size = moment_re.shape[1]
    n_nodes = row_start.shape[0] - 1
    n_chunks = (n_nodes + 63) // 64
    # fmt: off
    #$ omp parallel for firstprivate(b_re, b_im, s_re, s_im) private(dst, e, src, c, k, l, a_re, a_im, p_re, p_im, turn, sign, charge, scale, shrink, b_re_ptr, b_im_ptr, s_re_ptr, s_im_ptr) schedule(dynamic, 1)
    # fmt: on
    for chunk in range(n_chunks):
        b_re = np.empty(size, dtype=float)
        b_im = np.empty(size, dtype=float)
        s_re = np.empty(size, dtype=float)
        s_im = np.empty(size, dtype=float)
        for dst in range(64 * chunk, min(64 * chunk + 64, n_nodes)):
            for l in range(size):
                b_re[l] = 0.0
                b_im[l] = 0.0
            charge = 0.0
            for e in range(row_start[dst], row_start[dst + 1]):
                src = sources[e]
                c = image[edge_class[e], 0]
                turn = image[edge_class[e], 1]
                sign = 1.0 - 2.0 * image[edge_class[e], 2]
                for l in range(size):
                    s_re[l] = 0.0
                    s_im[l] = 0.0
                charge += moment_re[src, 0]
                scale = 1.0
                shrink = 1.0 / radius[src]
                for k in range(size):
                    p_re = moment_re[src, k] * scale
                    p_im = moment_im[src, k] * scale
                    scale *= shrink
                    # times (-i)^(turn k)
                    if (turn * k) % 4 == 0:
                        a_re = p_re
                        a_im = sign * p_im
                    elif (turn * k) % 4 == 1:
                        a_re = p_im
                        a_im = -sign * p_re
                    elif (turn * k) % 4 == 2:
                        a_re = -p_re
                        a_im = -sign * p_im
                    else:
                        a_re = -p_im
                        a_im = sign * p_re
                    for l in range(size):
                        s_re[l] += table_re[c, k, l] * a_re - table_im[c, k, l] * a_im
                        s_im[l] += table_re[c, k, l] * a_im + table_im[c, k, l] * a_re
                for l in range(size):
                    if (turn * l) % 4 == 0:
                        b_re[l] += s_re[l]
                        b_im[l] += sign * s_im[l]
                    elif (turn * l) % 4 == 1:
                        b_re[l] += sign * s_im[l]
                        b_im[l] -= s_re[l]
                    elif (turn * l) % 4 == 2:
                        b_re[l] -= s_re[l]
                        b_im[l] -= sign * s_im[l]
                    else:
                        b_re[l] -= sign * s_im[l]
                        b_im[l] += s_re[l]
            b_re[0] += charge * log(radius[dst])
            scale = 1.0
            shrink = 1.0 / radius[dst]
            for l in range(size):
                local_re[dst, l] = b_re[l] * scale
                local_im[dst, l] = b_im[l] * scale
                scale *= shrink
        del b_re
        del b_im
        del s_re
        del s_im
