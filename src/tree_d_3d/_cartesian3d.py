"""Index tables of the 3D Cartesian expansions of the Coulomb FMM.

The softened Coulomb kernel in three dimensions, ``f(x, y, z) = (x^2 + y^2 +
z^2 + eps^2)^(-1/2)``, is expanded in Taylor series in ``x, y, z``. A
coefficient carries a multi-index ``(a, b, c)`` of the powers of ``x, y, z``;
the coefficients of total degree ``n = a + b + c <= p`` are stored degree by
degree. The kernels read the flat tables built here (one set per order, cached).

The three-dimensional analogue of `tree_d_3d._cartesian`: moments, local
expansions, Taylor coefficients by the recurrence, M2L, M2M/L2L shifts (rows
``shift``) and the gradient indices. The arrays are indexed by a linear
coefficient number; ``ex, ey, ez`` give the multi-index of each coefficient.
"""

from __future__ import annotations

from math import comb

import numpy as np

_TABLES: dict[int, dict[str, np.ndarray]] = {}


def size(order: int) -> int:
    """The number of coefficients of total degree at most ``order``."""
    return (order + 1) * (order + 2) * (order + 3) // 6


def index(a: int, b: int, c: int) -> int:
    """The position of the coefficient ``(a, b, c)``."""
    n = a + b + c
    return n * (n + 1) * (n + 2) // 6 + (b + c) * (b + c + 1) // 2 + c


def tables(order: int) -> dict[str, np.ndarray]:
    """The index tables of order ``order``, cached.

    ``ex, ey, ez`` hold the powers of each coefficient. ``mono_parent`` and
    ``mono_dir`` (0, 1 or 2 for x, y or z) express each monomial as its parent
    times one coordinate. ``rec`` holds, per coefficient, the indices of
    ``g - e_x, g - e_y, g - e_z, g - 2e_x, g - 2e_y, g - 2e_z`` (-1 if none).
    ``m2l`` rows are ``(b, a, a + b)`` with coefficient ``m2l_coef``, sorted by
    ``b``. ``shift`` rows are ``(g, b, g - b)`` for ``b <= g`` with
    ``shift_coef = C(g, b)``, sorted by ``g``. ``grad`` holds per coefficient
    the indices of ``g - e_x, g - e_y, g - e_z`` (-1 if none).
    """
    if order in _TABLES:
        return _TABLES[order]
    n_coef = size(order)
    ex = np.empty(n_coef, dtype=np.int64)
    ey = np.empty(n_coef, dtype=np.int64)
    ez = np.empty(n_coef, dtype=np.int64)
    for n in range(order + 1):
        for b in range(n + 1):
            for c in range(n - b + 1):
                a = n - b - c
                i = index(a, b, c)
                ex[i], ey[i], ez[i] = a, b, c

    def at(a: int, b: int, c: int) -> int:
        return index(a, b, c) if a >= 0 and b >= 0 and c >= 0 else -1

    mono_parent = np.zeros(n_coef, dtype=np.int64)
    mono_dir = np.zeros(n_coef, dtype=np.int64)
    rec = np.full((n_coef, 6), -1, dtype=np.int64)
    grad = np.full((n_coef, 3), -1, dtype=np.int64)
    for i in range(n_coef):
        a, b, c = int(ex[i]), int(ey[i]), int(ez[i])
        if a > 0:
            mono_parent[i], mono_dir[i] = at(a - 1, b, c), 0
        elif b > 0:
            mono_parent[i], mono_dir[i] = at(a, b - 1, c), 1
        elif c > 0:
            mono_parent[i], mono_dir[i] = at(a, b, c - 1), 2
        rec[i] = (
            at(a - 1, b, c),
            at(a, b - 1, c),
            at(a, b, c - 1),
            at(a - 2, b, c),
            at(a, b - 2, c),
            at(a, b, c - 2),
        )
        grad[i] = (at(a - 1, b, c), at(a, b - 1, c), at(a, b, c - 1))
    m2l = []
    for ib in range(n_coef):
        bx, by, bz = int(ex[ib]), int(ey[ib]), int(ez[ib])
        for ia in range(n_coef):
            ax, ay, az = int(ex[ia]), int(ey[ia]), int(ez[ia])
            if ax + ay + az + bx + by + bz > order:
                continue
            coef = (
                (-1) ** (ax + ay + az)
                * comb(ax + bx, ax)
                * comb(ay + by, ay)
                * comb(az + bz, az)
            )
            m2l.append((ib, ia, index(ax + bx, ay + by, az + bz), coef))
    shift = []
    for ig in range(n_coef):
        gx, gy, gz = int(ex[ig]), int(ey[ig]), int(ez[ig])
        for bx in range(gx + 1):
            for by in range(gy + 1):
                for bz in range(gz + 1):
                    coef = comb(gx, bx) * comb(gy, by) * comb(gz, bz)
                    shift.append(
                        (ig, index(bx, by, bz), index(gx - bx, gy - by, gz - bz), coef)
                    )
    result = {
        "ex": ex,
        "ey": ey,
        "ez": ez,
        "mono_parent": mono_parent,
        "mono_dir": mono_dir,
        "rec": rec,
        "grad": grad,
        "m2l": np.array([row[:3] for row in m2l], dtype=np.int64),
        "m2l_coef": np.array([row[3] for row in m2l], dtype=float),
        "shift": np.array([row[:3] for row in shift], dtype=np.int64),
        "shift_coef": np.array([row[3] for row in shift], dtype=float),
    }
    _TABLES[order] = result
    return result
