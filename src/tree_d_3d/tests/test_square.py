"""The M2L that is optimal on square cells: accuracy, classes, kernels, limits."""

from __future__ import annotations

import numpy as np
import pytest

from tree_d_3d import ElectrostaticSimulation, FlatQuadtree, Quad, _square, direct_field
from tree_d_3d.bodies import ChargedBody
from tree_d_3d.kernels import KERNELS

ROOT = Quad(0.1, -0.2, 1.3)


def cloud(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    pos = np.clip(rng.normal(0.0, 0.25, (2, n)), -0.99, 0.99)
    return pos, rng.choice([-1.0, 1.0], n)


def tree(pos, q, order, **options):
    options = {"leaf_capacity": 16, **options}
    return FlatQuadtree(pos, q, ROOT, kernel="log", order=order, **options)


def rms(field, exact):
    return np.sqrt(np.sum((field - exact) ** 2) / np.sum(exact**2))


@pytest.mark.parametrize(("order", "gain"), [(8, 1.2), (12, 1.6), (18, 2.5)])
@pytest.mark.parametrize("theta", [0.5, 0.7])
@pytest.mark.parametrize("one_sign", [True, False])
def test_less_error_at_the_same_order(order, gain, theta, one_sign):
    """Lower bounds: a few particles carry most of the error, so the gain scatters."""
    pos, q = cloud()
    q = np.abs(q) if one_sign else q
    phi_ref, ref = direct_field(pos, pos, q, exclude=np.arange(len(q)), kernel="log")
    _, taylor = tree(pos, q, order, square=False).fmm(theta=theta)
    phi, square = tree(pos, q, order, square=True).fmm(theta=theta)
    assert rms(square, ref) * gain < rms(taylor, ref)
    assert rms(phi, phi_ref) < 10.0 * rms(taylor, ref)


def test_projection_reproduces_low_powers_and_is_optimal():
    order, degree = 6, 20
    c = _square.projection(order, degree)
    np.testing.assert_array_equal(c[:, : order + 1], np.eye(order + 1))
    # the residual derivative is orthogonal to all polynomials of degree order - 1
    x, w = np.polynomial.legendre.leggauss(24)
    u = (x[:, None] + 1j * x[None, :]) / np.sqrt(2.0)
    weight = np.outer(w, w) / 4.0
    for k in (7, 8, 11, 20):
        residual = k * u ** (k - 1) - sum(
            m * c[m, k] * u ** (m - 1) for m in range(1, order + 1)
        )
        for m in range(order):
            assert abs(np.sum(weight * residual * np.conj(u**m))) < 1e-13
        value = u**k - sum(c[m, k] * u**m for m in range(order + 1))
        assert abs(np.sum(weight * value)) < 1e-13


def test_error_ratio_follows_the_capacity():
    """The gain per order over the truncation tends to circumradius over capacity."""
    assert pytest.approx(0.8346268, abs=1e-6) == _square.CAPACITY_RATIO
    x, w = np.polynomial.legendre.leggauss(24)
    u = (x[:, None] + 1j * x[None, :]).ravel() / np.sqrt(2.0)
    root = np.sqrt(np.outer(w, w).ravel() / 4.0)
    t = 4.0 / np.sqrt(2.0)  # in circumradii: two cells with one cell between them
    exact = 1.0 / (t + u[:, None] - u)
    gains = []
    for order in (12, 24):
        errors = []
        for degree in (order, order + 50):
            m = _square.translation_matrices(np.array([[0, 4, 0]]), order, degree)[0]
            derivative = np.arange(1, order + 1) * u[:, None] ** np.arange(order)
            field = derivative @ m[:, 1:].T @ (u[:, None] ** np.arange(order + 1)).T
            errors.append(np.linalg.norm(root[:, None] * (field - exact) * root))
        gains.append(errors[0] / errors[1])
    per_order = (gains[1] / gains[0]) ** (1.0 / 12.0)
    assert per_order == pytest.approx(1.0 / _square.CAPACITY_RATIO, rel=0.05)


def test_uncompiled_kernels_and_new_charges():
    pos, q = cloud(600)
    a = tree(pos, q, 10, square=True)
    b = tree(pos, q, 10, square=True, compiled=False)
    phi, field = a.fmm(theta=0.6)
    phi_b, field_b = b.fmm(theta=0.6)
    np.testing.assert_allclose(phi, phi_b, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(field, field_b, rtol=1e-10, atol=1e-10)
    a.set_charges(2.0 * q)
    np.testing.assert_allclose(a.fmm(theta=0.6)[1], 2.0 * field, rtol=1e-12)


def test_numpy_kernels_match_the_loops():
    pos, q = cloud(800)
    t = tree(pos, q, 6)
    m2l, _, sizes = t._traverse(0.6)
    rows, partners = t._m2l_rows(0.6, m2l, slice(0, int(sizes[0])))
    versions = [
        (k.get("numpy"), k.python)
        for k in (
            KERNELS[name].host_kernel.kernel
            for name in ("m2l_classes", "fmm_m2l_table_host")
        )
    ]
    found = []
    for sort in versions[0]:
        edge = np.empty(len(partners), dtype=np.int64)
        classes = np.empty((1024, 3), dtype=np.int64)
        counts = np.zeros(2, dtype=np.int64)
        slots = np.full(4096, -1, dtype=np.int64)
        args = (rows, partners, t.node_center, t.node_half, t.node_depth)
        sort(*args, slots, edge, classes, counts)
        found.append((edge, classes[: counts[0]]))
        small = np.zeros(2, dtype=np.int64)
        slots = np.full(8, -1, dtype=np.int64)
        sort(*args, slots, edge.copy(), classes.copy(), small)
        assert small[1] == 1  # too many classes: reported, not dropped
    np.testing.assert_array_equal(found[0][0], found[1][0])
    np.testing.assert_array_equal(found[0][1], found[1][1])
    edge, classes = found[0]
    assert set(classes[:, 0]) > {0}  # cells of different size interact
    kinds, image = _square.images(classes)
    assert len(kinds) < len(classes) / 4 and set(image[:, 2]) == {0, 1}
    table = _square.tables(kinds, 6, 0.6)
    results = []
    for translate in versions[1]:
        local = np.zeros((2, t.node_count, 7))
        moments = (t.moment_re, t.moment_im)
        radius = np.sqrt(2.0) * t.node_half
        translate(rows, partners, edge, image, *table, radius, *moments, *local)
        results.append(local)
    np.testing.assert_allclose(results[0], results[1], rtol=1e-11, atol=1e-11)


def test_matrices_of_mirrored_and_turned_offsets():
    classes = np.array(
        [(d, x, y) for d in (-1, 0, 2) for x in range(-7, 8) for y in (-7, 6, 9)]
    )
    kinds, image = _square.images(classes)
    offset = kinds[:, 1:]
    assert np.all((offset[:, 0] >= offset[:, 1]) & (offset[:, 1] >= 0))
    row, turn, flip = image.T
    table = _square.tables(kinds, 9, 0.6)
    found = (table[0] + 1j * table[1])[row]
    found[flip == 1] = found[flip == 1].conj()
    phase = np.array([1, -1j, -1, 1j])[turn[:, None] * np.arange(10) % 4]
    found *= phase[:, :, None] * phase[:, None, :]
    exact = _square.tables(classes, 9, 0.6)
    np.testing.assert_allclose(found, exact[0] + 1j * exact[1], rtol=0, atol=1e-15)


def test_more_classes_than_the_first_buffer(monkeypatch):
    """A cloud spanning many scales, and a table store that has to start afresh."""
    rng = np.random.default_rng(4)
    n = 6000
    pos = 10.0 ** rng.uniform(-6.0, -0.1, n) * np.array(
        [np.cos(a := rng.uniform(0, 2 * np.pi, n)), np.sin(a)]
    )
    q = np.ones(n)
    monkeypatch.setattr(_square, "MAX_CLASSES", 50)
    t = tree(pos, q, 12, square=True, leaf_capacity=2)
    _, field = t.fmm(theta=0.3)
    (key,) = [k for k in t._traversals if isinstance(k, tuple) and k[0] == "m2l_square"]
    assert t._traversals[key][1].shape[0] > 1024
    _, ref = direct_field(pos, pos, q, exclude=np.arange(n), kernel="log")
    assert rms(field, ref) < 1e-8


def test_small_systems():
    for n in (0, 1, 2):
        pos, q = cloud(n)
        phi, field = tree(pos, q, 5, square=True).fmm()
        ref = direct_field(pos, pos, q, exclude=np.arange(n), kernel="log")
        np.testing.assert_allclose(phi, ref[0], atol=1e-14)
        np.testing.assert_allclose(field, ref[1], atol=1e-14)


def test_simulation_option():
    pos, q = cloud(400)
    bodies = [ChargedBody(x, y, charge=c, mass=1.0) for (x, y), c in zip(pos.T, q)]
    sim = ElectrostaticSimulation(
        bodies, ROOT, kernel="log", method="fmm", square=True, order=8, k_e=1.0
    )
    built = sim.build_tree()
    assert built.square
    sim.step(1e-6)


def test_default():
    """On for line charges on the CPU, off where it is not available."""
    pos, q = cloud(500)
    assert tree(pos, q, 8).square and tree(pos, q, 8, compiled=False).square
    assert not tree(pos, q, 8, square=False).square
    assert not tree(pos, q, 8, symmetric=True).square
    assert not FlatQuadtree(pos, q, ROOT).square
    np.testing.assert_array_equal(
        tree(pos, q, 8).fmm()[1], tree(pos, q, 8, square=True).fmm()[1]
    )


@pytest.mark.slow
@pytest.mark.slow
@pytest.mark.parametrize("order", [1, 2, 24, 64])
@pytest.mark.parametrize("theta", [0.05, 0.5, 0.9, 0.99])
def test_never_worse_than_the_usual_translations(order, theta):
    pos, q = cloud(1500)
    _, ref = direct_field(pos, pos, q, exclude=np.arange(len(q)), kernel="log")
    usual = rms(tree(pos, q, order, square=False).fmm(theta=theta)[1], ref)
    assert rms(tree(pos, q, order).fmm(theta=theta)[1], ref) < 1.02 * usual + 2e-14


def test_refusals():
    pos, q = cloud(10)
    for options in ({"symmetric": True}, {"kernel": "coulomb"}):
        with pytest.raises(ValueError, match="square"):
            FlatQuadtree(pos, q, ROOT, **{"kernel": "log", "square": True, **options})
    with pytest.raises(ValueError, match="projection"):
        _square.projection(5, 4)
