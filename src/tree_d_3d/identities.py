r"""Exact identities of the self-field, and forces that keep momentum.

The field of ``N`` charges on each other fulfils identities that need no reference
solution. For a vector field ``f`` the pair forces, being opposite, give

$$ \sum_i q_i\, \mathbf f(\mathbf x_i)\cdot\mathbf E_i = \tfrac12 \sum_{i \ne j}
   (\mathbf f_i - \mathbf f_j)\cdot \mathbf F_{ij}. $$

If ``f`` generates a conformal map of the plane, with ``sigma = div f / 2``, then
``(f_i - f_j).(x_i - x_j) = (sigma_i + sigma_j) |x_i - x_j|^2 / 2`` and the right side
is a sum over single particles. The six generators are two translations (no net force), the rotation
(no net torque), the dilation (the virial theorem) and two special conformal maps. For line charges
every holomorphic ``f(z) = z^n`` works as well (the loop equations of the 2D Coulomb gas,
before their average): their right sides are products of the power sums of the charges.

Fields of a tree or an FMM violate the identities by their own error, so the defects
test them in O(N) without a direct sum. They are projections of the error on a few smooth
fields, not its norm: a large defect shows an error, a small one does not bound it.
`remove_net_force_and_torque` uses the first three the other way round.
"""

from __future__ import annotations

import numpy as np
from methodcard import Rule, method

from tree_d_3d._utils import _host

#: the conformal generators of `conformal_defects`, in order
GENERATORS = (
    "translation x",
    "translation y",
    "rotation",
    "dilation",
    "special conformal x",
    "special conformal y",
)


def _system(positions, *per_particle):
    """NumPy copies of ``(2, N)`` positions and the arrays with them, checked."""
    pos = np.asarray(_host(positions), dtype=float)
    if pos.ndim != 2 or pos.shape[0] != 2:
        raise ValueError(f"positions must have shape (2, N), got {pos.shape}")
    out = [pos]
    for name, array, vector in per_particle:
        value = np.asarray(_host(array), dtype=float)
        shape = pos.shape if vector else pos.shape[1:]
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
        out.append(value)
    return out


def _generators(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The six conformal fields ``(6, 2, N)`` and ``sigma = div f / 2`` ``(6, N)``."""
    x, y = pos
    one, zero = np.ones_like(x), np.zeros_like(x)
    fields = np.array(
        [
            (one, zero),
            (zero, one),
            (-y, x),
            (x, y),
            (x * x - y * y, 2.0 * x * y),
            (2.0 * x * y, y * y - x * x),
        ]
    )
    return fields, np.array([zero, zero, zero, one, 2.0 * x, 2.0 * y])


def _defect(terms: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """``sum(terms) - exact`` relative to the root sum of squares of the terms."""
    size = np.sqrt(np.sum(np.abs(terms) ** 2, axis=1))
    return (terms.sum(axis=1) - exact) / np.where(size > 0.0, size, 1.0)


def _conformal_rules() -> dict:
    """The SymPy rules of the pair identity for the special conformal map (for the tests)."""
    import sympy

    x, y, u, v = sympy.symbols("x y u v", real=True)
    r2 = (x - u) ** 2 + (y - v) ** 2
    difference = ((x**2 - y**2) - (u**2 - v**2), 2 * x * y - 2 * u * v)
    rule = (difference[0] * (x - u) + difference[1] * (y - v)) / r2

    def call(x, y, u, v):
        # half (sigma_i + sigma_j): what the module puts in place of the pair sum
        _, sigma = _generators(np.array([[x, u], [y, v]]))
        return float(sigma[4].mean())

    return {"pair": Rule(rule, call, {"x": (1.0, 2.0), "u": (-1.0, 0.0)})}


@method(
    equations={
        "identity": r"\sum_i q_i\, \mathbf f(\mathbf x_i)\cdot\mathbf E_i = \begin{cases} \frac12 \sum_i q_i\, \sigma(\mathbf x_i)\, \phi_i & \text{point charges} \\ \sum_i q_i\, \sigma(\mathbf x_i)\, (Q - q_i) & \text{line charges} \end{cases}, \qquad \sigma = \tfrac12 \nabla\cdot\mathbf f, \quad Q = \sum_j q_j",
        "pair": r"\frac{(\mathbf f_i - \mathbf f_j)\cdot(\mathbf x_i - \mathbf x_j)}{|\mathbf x_i - \mathbf x_j|^2} = \tfrac12(\sigma_i + \sigma_j) \qquad \text{e.g. } \mathbf f = (x^2 - y^2,\ 2xy),\ \sigma = 2x",
        "generators": r"\mathbf f \in \{\mathbf e_x,\ \mathbf e_y,\ (-y, x),\ (x, y),\ (x^2 - y^2, 2xy),\ (2xy, y^2 - x^2)\}, \qquad \sigma \in \{0, 0, 0, 1, 2x, 2y\}",
    },
    assumptions=(
        r"the field of all $N$ charges on each other, each without its own; no external field, no images",
        r"no softening, except for the translations and the rotation, which hold for every central pair force",
        r"each defect is divided by the root sum of squares of its terms: about $10^{-15}$ for the direct sum",
    ),
    symbolic=_conformal_rules,
)
def conformal_defects(
    positions, charges, potential, field, *, kernel: str = "coulomb"
) -> np.ndarray:
    """How far a self-field misses the six conformal identities (`GENERATORS`), relative.

    ``potential`` ``(N,)`` and ``field`` ``(2, N)`` are those of `FlatQuadtree.fmm`,
    `FlatQuadtree.evaluate` or `direct_field` at the sources, without ``k_e``, each charge
    excluded from its own. ``potential`` is not used for ``kernel="log"``. O(N).
    """
    if kernel not in ("coulomb", "log"):
        raise ValueError("kernel must be 'coulomb' or 'log'")
    pos, q, phi, e = _system(
        positions,
        ("charges", charges, False),
        ("potential", potential, False),
        ("field", field, True),
    )
    fields, sigma = _generators(pos)
    weight = 0.5 * phi if kernel == "coulomb" else q.sum() - q
    return _defect(np.sum(fields * (q * e), axis=1), sigma @ (q * weight))


def _loop_sums(z: np.ndarray, charge: np.ndarray, count: int) -> np.ndarray:
    """``sum_{i != j} q_i q_j (z_i^n - z_j^n) / (z_i - z_j)`` for n < ``count``."""
    powers = z ** np.arange(count)[:, None]
    moment = powers @ charge
    square = powers @ charge**2
    out = np.zeros(count, dtype=complex)
    for n in range(1, count):
        out[n] = moment[:n] @ moment[:n][::-1] - n * square[n - 1]
    return out


def _loop_rules() -> dict:
    """The SymPy rule of the loop equation ``n = 2`` for three charges (for the tests)."""
    import sympy

    a, b = sympy.symbols("a b", positive=True)
    z = (sympy.Integer(0), a, -b)
    pairs = sum(
        (z[i] ** 2 - z[j] ** 2) / (z[i] - z[j])
        for i in range(3)
        for j in range(3)
        if i != j
    )

    def call(a, b):
        sums = _loop_sums(np.array([0.0, a, -b], dtype=complex), np.ones(3), 3)
        return float(sums[2].real)

    return {"power": Rule(pairs, call)}


@method(
    equations={
        "loop": r"\sum_i q_i\, z_i^n\, (E_x - iE_y)_i = \sum_{i \ne j} q_i q_j \frac{z_i^n - z_j^n}{z_i - z_j} = \sum_{k=0}^{n-1} a_k a_{n-1-k} - n \sum_i q_i^2 z_i^{n-1}",
        "power": r"a_k = \sum_j q_j z_j^k \qquad (n = 2:\ 2 a_0 a_1 - 2 \textstyle\sum_i q_i^2 z_i)",
    },
    assumptions=(
        r"line charges (`kernel=\"log\"`) without softening, all $N$ on each other",
        r"$z$ is measured from the mean position in units of the largest distance from it, so the powers stay below one",
    ),
    components=("tree_d_3d.identities.conformal_defects",),
    symbolic=_loop_rules,
)
def loop_defects(positions, charges, field, *, count: int = 8) -> np.ndarray:
    """How far a line-charge self-field misses the loop equations ``n < count``, relative.

    Complex. ``n = 0`` is the net force, ``n = 1`` the virial (real part) and the torque
    (imaginary part); higher powers weigh the outer particles. O(N count).
    """
    if isinstance(count, bool) or int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    pos, q, e = _system(positions, ("charges", charges, False), ("field", field, True))
    if not q.size:
        return np.zeros(int(count), dtype=complex)
    z = pos[0] + 1j * pos[1]
    z = z - z.mean()
    radius = np.abs(z).max() or 1.0
    z = z / radius
    terms = q * z ** np.arange(int(count))[:, None] * (e[0] - 1j * e[1]) * radius
    return _defect(terms, _loop_sums(z, q, int(count)))


@method(
    equations={
        "projection": r"\mathbf F_i \to \mathbf F_i - m_i\left(\mathbf A + \alpha\, \hat{\mathbf z}\times(\mathbf x_i - \mathbf x_c)\right), \qquad \mathbf A = \frac{\sum_j \mathbf F_j}{\sum_j m_j}, \quad \alpha = \frac{\sum_j (\mathbf x_j - \mathbf x_c)\times\mathbf F_j}{\sum_j m_j |\mathbf x_j - \mathbf x_c|^2}",
    },
    assumptions=(
        r"$\mathbf x_c$ the centre of mass; the change is the smallest one in $\sum_i |\delta\mathbf F_i|^2 / m_i$ that removes the net force and torque: a rigid acceleration",
        r"for isolated systems, whose exact forces have neither; not for forces with an external field, images or absorbed partners",
        r"the energy error of the tree stays: the projected forces are no gradient",
    ),
)
def remove_net_force_and_torque(positions, forces, masses) -> np.ndarray:
    """Forces ``(2, N)`` without net force and torque, by a rigid acceleration.

    With tree or FMM forces in a kick-drift-kick step this keeps the linear and angular
    momentum of an isolated system to round-off, for any kernel and softening, in O(N).
    """
    pos, force, mass = _system(
        positions, ("forces", forces, True), ("masses", masses, False)
    )
    if not mass.size:
        return force.copy()
    if not np.all(mass > 0.0):
        raise ValueError("masses must be positive")
    arm = pos - (pos @ mass / mass.sum())[:, None]
    out = force - mass * (force.sum(axis=1) / mass.sum())[:, None]
    inertia = np.sum(mass * np.sum(arm**2, axis=0))
    if inertia > 0.0:
        alpha = np.sum(arm[0] * out[1] - arm[1] * out[0]) / inertia
        out -= alpha * mass * np.stack((-arm[1], arm[0]))
    return out
