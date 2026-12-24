"""The exact identities of the self-field, and the momentum-keeping projection."""

from __future__ import annotations

import numpy as np
import pytest

from tree_d_3d import (
    FlatQuadtree,
    Quad,
    conformal_defects,
    direct_field,
    loop_defects,
    remove_net_force_and_torque,
)


def cloud(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    return rng.normal([[0.2], [-0.1]], 0.15, (2, n)), rng.uniform(-0.5, 1.5, n)


@pytest.mark.parametrize("kernel", ["coulomb", "log"])
def test_the_direct_sum_fulfils_them(kernel):
    pos, q = cloud()
    phi, field = direct_field(pos, pos, q, exclude=np.arange(len(q)), kernel=kernel)
    assert np.abs(conformal_defects(pos, q, phi, field, kernel=kernel)).max() < 1e-12
    # a uniform scaling of the field by 1e-6 keeps force and torque but not the rest
    wrong = conformal_defects(pos, q, phi, field * (1 + 1e-6), kernel=kernel)
    assert np.abs(wrong[:3]).max() < 1e-12 < 1e-8 < np.abs(wrong[3:]).min()
    if kernel == "log":
        assert np.abs(loop_defects(pos, q, field, count=10)).max() < 1e-12
        assert np.abs(loop_defects(pos, q, field * (1 + 1e-6))[1:]).min() > 1e-9
        assert np.abs(loop_defects(pos, q, field[:, ::-1])).max() > 1e-3


def test_defects_fall_with_the_order():
    pos, q = cloud()
    size = []
    for order in (3, 6, 12):
        tree = FlatQuadtree(pos, q, Quad(0, 0, 1), kernel="log", order=order)
        size.append(np.abs(loop_defects(pos, q, tree.fmm(theta=0.7)[1])).max())
    assert size[0] > 10 * size[1] > 100 * size[2]


def test_projection_removes_force_and_torque_only():
    pos, q = cloud()
    mass = np.random.default_rng(0).uniform(0.5, 2.0, len(q))
    tree = FlatQuadtree(pos, q, Quad(0, 0, 1))
    _, field = tree.evaluate(pos, exclude=np.arange(len(q)), theta=0.9, softening=0.01)
    force = q * field

    def net(f):
        torque = np.sum(pos[0] * f[1] - pos[1] * f[0])
        return np.abs([*f.sum(axis=1), torque]).max() / np.abs(f).sum()

    fixed = remove_net_force_and_torque(pos, force, mass)
    assert net(force) > 1e-7 and net(fixed) < 1e-15
    np.testing.assert_allclose(
        remove_net_force_and_torque(pos, fixed, mass), fixed, rtol=1e-9
    )
    # the smallest change: orthogonal to every force without net force and torque
    rng = np.random.default_rng(1)
    free = remove_net_force_and_torque(pos, rng.normal(size=pos.shape), mass)
    overlap = np.sum((fixed - force) * free / mass)
    assert abs(overlap) < 1e-12 * np.linalg.norm(fixed - force) * np.linalg.norm(free)


def test_edges():
    none = np.zeros((2, 0))
    assert remove_net_force_and_torque(none, none, np.zeros(0)).shape == (2, 0)
    assert not conformal_defects(none, np.zeros(0), np.zeros(0), none).any()
    assert not loop_defects(none, np.zeros(0), none).any()
    one = np.array([[1.0], [2.0]])
    np.testing.assert_allclose(remove_net_force_and_torque(one, one, np.ones(1)), 0.0)
    assert not loop_defects(one, np.ones(1), 0.0 * one).any()
    with pytest.raises(ValueError, match="kernel"):
        conformal_defects(one, np.ones(1), np.ones(1), one, kernel="yukawa")
    with pytest.raises(ValueError, match="count"):
        loop_defects(one, np.ones(1), one, count=0)
    with pytest.raises(ValueError, match="masses must be positive"):
        remove_net_force_and_torque(one, one, np.zeros(1))
    with pytest.raises(ValueError, match=r"\(2, N\)"):
        loop_defects(np.ones((3, 2)), np.ones(2), one)
    with pytest.raises(ValueError, match="charges"):
        loop_defects(one, np.ones(2), one)
