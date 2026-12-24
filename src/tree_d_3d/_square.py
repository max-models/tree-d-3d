r"""M2L matrices that are optimal on square cells.

Truncated at degree ``p``, a Taylor or multipole series is the best polynomial
approximation on a *disk*: there the powers of ``z`` are orthogonal. The cells of a
quadtree are squares. On a square ``z^{k+4}`` overlaps ``z^k``, so the powers above ``p``
that the truncation drops are partly polynomials of degree ``p``, and that part can be kept: it needs
no further moments. Replacing every ``u^k`` by its best approximation of degree ``p``,

$$ u^k \approx \sum_{m=0}^{p} C_{mk}\, u^m, \qquad C_{mk} = \delta_{mk}\ (k \le p), $$

on both sides of the exact translation matrix ``T`` (all degrees) gives the
``(p + 1) x (p + 1)`` matrix ``C T C^T``. "Best" is least squares of the derivative over
the square, since the force is the derivative; the constant makes the mean error zero.

The error of the Taylor truncation falls per order by the circumradius ``sqrt(2) h`` over
the distance, that of the best polynomials by the logarithmic capacity
``Gamma(1/4)^2 h / (2 pi^{3/2}) = 1.1803 h`` over it (Bernstein-Walsh): asymptotically
the error is ``0.835^{p+1}`` times that of the Taylor truncation (`CAPACITY_RATIO`).

In a quadtree the cell pairs come in few classes (depth difference and integer offset),
so the matrices are tabulated once per class and kept for all trees.
"""

from __future__ import annotations

from functools import lru_cache
from math import ceil, gamma, lgamma, log, pi, sqrt

import numpy as np

#: capacity over circumradius of a square: the asymptotic error ratio per order
CAPACITY_RATIO = gamma(0.25) ** 2 / (2.0 * pi**1.5) / sqrt(2.0)

#: highest degree of the exact translation matrices: more changes nothing below order 64
#: at theta < 0.99, and the tables of 400 degrees take seconds
MAX_DEGREE = 200

#: classes kept per order and degree before the table starts afresh
MAX_CLASSES = 8192

#: tables by (order, degree): the row of every class, and the matrices
_TABLES: dict = {}


def _least_squares(order: int, degree: int) -> np.ndarray:
    """``(order + 1, degree + 1)``: ``u^k`` as least-squares polynomials over the square.

    ``u`` is in circumradii, so the square's corners lie on the unit circle.
    """
    x, w = np.polynomial.legendre.leggauss((order + degree) // 2 + 1)
    u = (x[:, None] + 1j * x[None, :]).ravel() / sqrt(2.0)
    root = np.sqrt(np.outer(w, w).ravel() / 4.0)[:, None]
    powers = root * u[:, None] ** np.arange(degree + 1)
    # an orthonormal basis of the low powers: exact for them, stable for the others
    q, r = np.linalg.qr(powers[:, : order + 1])
    fit = np.linalg.solve(r, q.conj().T @ powers).real
    fit[:, : order + 1] = np.eye(order + 1)
    return fit


@lru_cache(maxsize=64)
def projection(order: int, degree: int) -> np.ndarray:
    """``C`` (``order + 1, degree + 1``): the powers up to ``degree`` as polynomials of ``order``.

    Column ``k`` holds the polynomial of degree ``order`` whose derivative is closest to
    that of ``u^k`` in the mean square over the square cell, with the same mean; ``u`` is in
    circumradii ``sqrt(2) h``. Real, and zero unless ``k - m`` is a multiple of four, by
    the symmetry of the square.
    """
    if order < 1 or degree < order:
        raise ValueError("projection needs 1 <= order <= degree")
    low, high = np.arange(1, order + 1), np.arange(1, degree + 1)
    out = np.zeros((order + 1, degree + 1))
    out[1:, 1:] = _least_squares(order - 1, degree - 1) * high / low[:, None]
    x, w = np.polynomial.legendre.leggauss(degree // 2 + 1)
    u = (x[:, None] + 1j * x[None, :]) / sqrt(2.0)
    weight = np.outer(w, w) / 4.0
    mean = np.array([np.sum(weight * u**k).real for k in range(degree + 1)])
    out[0] = mean - mean[1 : order + 1] @ out[1:]
    out[:, : order + 1] = np.eye(order + 1)
    row, column = np.indices(out.shape)
    out[(column - row) % 4 != 0] = 0.0
    return out


def series_degree(order: int, theta: float) -> int:
    """The degree at which the exact translation at opening angle ``theta`` is cut."""
    return min(order + ceil(-14.0 / log(theta)), MAX_DEGREE)


def translation_matrices(classes: np.ndarray, order: int, degree: int) -> np.ndarray:
    """``(n, order + 1, order + 1)`` complex M2L matrices of the cell-pair ``classes``.

    ``classes[c]`` is (source depth minus destination depth, offset of the destination
    in half-widths of the smaller cell). Entry ``[c, k, l]`` takes the source's moment
    ``k`` to the destination's local coefficient ``l``, each scaled by the powers of its
    cell's circumradius; entry ``[c, 0, 0]`` has the logarithm of the distance in
    circumradii of the destination.
    """
    k = np.arange(degree + 1)
    total = k[:, None] + k[None, :]
    lg = np.array([lgamma(i + 1.0) for i in range(2 * degree + 1)])
    with np.errstate(divide="ignore"):
        # log(1 + (v - u) / t) = -sum_{k + l > 0} (k + l - 1)! / (k! l!) (-1)^l u^k v^l / t^{k+l}
        series = -np.exp(lg[total] - lg[k][:, None] - lg[k]) / total * (-1.0) ** k
    series[0, 0] = 0.0
    c = projection(order, degree)
    out = np.empty((len(classes), order + 1, order + 1), dtype=np.complex128)
    for i, (dd, ix, iy) in enumerate(classes):
        # radii of the cells in half-widths of the smaller one
        src = sqrt(2.0) * 2.0 ** max(-int(dd), 0)
        dst = sqrt(2.0) * 2.0 ** max(int(dd), 0)
        t = complex(ix, iy)
        left = c * (src / t) ** k
        right = c * (dst / t) ** k
        out[i] = left @ series @ right.T
        out[i, 0, 0] += log(abs(t) / dst)
    return out


def images(classes: np.ndarray):
    """The distinct ``classes`` up to the symmetries of the square, and how to get the others.

    Returns ``(kinds, image)``: the classes whose offsets have ``x >= y >= 0``, and for every
    class the row of ``kinds``, the quarter turns ``m`` and whether it is mirrored: its offset
    is ``i^m d``, or ``i^m conj(d)``, for the offset ``d`` of that row. With
    ``w = i^m``, its matrix takes ``a`` to ``w^-l b_l``, where ``b`` is what the matrix of ``d``
    makes of ``w^-k a_k`` (both conjugated if mirrored).
    """
    offset = np.abs(classes[:, 1:])
    kinds, row = np.unique(
        np.column_stack((classes[:, 0], offset.max(axis=1), offset.min(axis=1))),
        axis=0,
        return_inverse=True,
    )
    image = np.empty((len(classes), 3), dtype=np.int64)
    image[:, 0] = row.reshape(-1)
    first = kinds[image[:, 0], 1] + 1j * kinds[image[:, 0], 2]
    there = classes[:, 1] + 1j * classes[:, 2]
    for flip, start in ((1, first.conj()), (0, first)):
        for turn, w in enumerate((1, 1j, -1, -1j)):
            image[w * start == there, 1:] = turn, flip
    return kinds, image


def tables(classes: np.ndarray, order: int, theta: float):
    """The real and imaginary parts of the M2L matrices of ``classes``, in their order.

    Matrices computed before, for any tree, are reused.
    """
    degree = series_degree(order, theta)
    rows, store = _TABLES.get((order, degree), ({}, None))
    keys = [tuple(row) for row in classes.tolist()]
    new = [key for key in keys if key not in rows]
    if len(rows) + len(new) > MAX_CLASSES:
        rows, store, new = {}, None, keys
    if new:
        made = translation_matrices(np.array(new), order, degree)
        store = made if store is None else np.concatenate((store, made))
        rows = {**rows, **{key: len(rows) + i for i, key in enumerate(new)}}
        _TABLES[order, degree] = rows, store
    if store is None:
        store = np.empty((0, order + 1, order + 1), dtype=np.complex128)
    found = store[[rows[key] for key in keys]]
    return np.real(found).copy(), np.imag(found).copy()
