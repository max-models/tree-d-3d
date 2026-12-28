"""The flat 3D octree, direct sum, FMM and reference octree."""

from __future__ import annotations

import numpy as np
import pytest

from tree_d_3d import (
    Cube,
    FlatOctree,
    ReferenceOctree,
    direct_field,
    direct_field_3d,
)
from tree_d_3d.kernels import kernels_compiled


class _Body:
    """A minimal 3D particle for the reference octree."""

    def __init__(self, p, q):
        self.pos = np.asarray(p, dtype=float)
        self.charge = float(q)


def cloud(n=240, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-0.9, 0.9, (3, n))
    charge = rng.normal(0.3, 1.0, n)
    charge[::11] = 0.0
    return pos, charge


def test_cube_geometry():
    cube = Cube(0.5, -0.5, 1.0, 2.0)
    assert cube.contains(0.5, -0.5, 1.0)
    assert not cube.contains(2.6, -0.5, 1.0)
    assert len(cube.octants()) == 8
    assert cube.corners.shape == (8, 3)
    child = cube.child(0)
    assert child.half == 1.0 and child.xmid == -0.5 and child.zmid == 0.0
    assert cube.child(5).xmid == 1.5 and cube.child(5).ymid == 0.5
    assert cube.child(7).zmid == 2.0


def test_build_matches_level_kernels_and_python(monkeypatch):
    import tree_d_3d.octree as octree

    rng = np.random.default_rng(5)
    pos = rng.uniform(-0.99, 0.99, (3, 800))
    q = rng.normal(size=800)
    root = Cube(0.0, 0.0, 0.0, 1.0)
    built = FlatOctree(pos, q, root, leaf_capacity=6)
    python = FlatOctree(pos, q, root, leaf_capacity=6, compiled=False)
    for name in (
        "perm",
        "node_center",
        "node_half",
        "node_start",
        "node_end",
        "node_child",
        "node_depth",
    ):
        np.testing.assert_array_equal(getattr(built, name), getattr(python, name))
    assert len(built.levels) > 3
    # every particle once, in tree order
    assert np.array_equal(np.sort(built.perm), np.arange(pos.shape[1]))
    spos, _ = built._sorted_sources()
    np.testing.assert_array_equal(spos[:, : pos.shape[1]], pos[:, built.perm])

    # the level-by-level build with octree_octants / octree_scatter
    monkeypatch.setattr(octree, "_HOST_BUILD", False)
    level = FlatOctree(pos, q, root, leaf_capacity=6)
    for name in (
        "perm",
        "node_center",
        "node_half",
        "node_start",
        "node_end",
        "node_child",
        "node_depth",
    ):
        np.testing.assert_array_equal(getattr(level, name), getattr(built, name))
    np.testing.assert_array_equal(level.levels, built.levels)


def test_deep_coincident_chain():
    tree = FlatOctree(
        [[0.3, 0.3, -0.5], [0.3, 0.3, 0.2], [0.3, 0.3, 0.4]],
        [1.0, 1.0, -1.0],
        Cube(0, 0, 0, 1),
        leaf_capacity=1,
        max_depth=30,
    )
    assert tree.node_count == 1 + 8 * 30
    assert tree.node_depth.max() == 30
    assert tree.root.count == 3


def test_validation_and_empty_tree():
    cube = Cube(0, 0, 0, 1)
    with pytest.raises(ValueError, match=r"\(3, N\)"):
        FlatOctree(np.zeros((2, 3)), np.zeros(3), cube)
    tree = FlatOctree(np.zeros((3, 0)), np.zeros(0), cube)
    assert tree.node_count == 1
    phi, field = tree.evaluate(np.zeros((3, 2)))
    assert phi.shape == (2,) and field.shape == (3, 2)
    phi, field = tree.fmm()
    assert phi.shape == (0,) and field.shape == (3, 0)
    tree.set_charges(np.zeros(0))
    with pytest.raises(ValueError, match=r"\(3, N\)"):
        tree.evaluate(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="bounds"):
        FlatOctree(np.array([[2.0], [0.0], [0.0]]), [1.0], cube)
    with pytest.raises(ValueError, match="kernel"):
        FlatOctree(np.zeros((3, 1)), [1.0], cube, kernel="log")
    with pytest.raises(ValueError, match="length"):
        FlatOctree(np.zeros((3, 2)), [1.0], cube)
    with pytest.raises(ValueError, match="finite"):
        FlatOctree(np.array([[np.nan], [0.0], [0.0]]), [1.0], cube)


@pytest.mark.slow
@pytest.mark.slow
@pytest.mark.parametrize("leaf_capacity", [1, 4, 8])
@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0])
def test_tree_matches_reference_octree(leaf_capacity, theta):
    pos, charge = cloud(150, seed=1)
    root = Cube(0.0, 0.0, 0.0, 1.0)
    tree = FlatOctree(pos, charge, root, leaf_capacity=leaf_capacity)
    reference = ReferenceOctree(root, leaf_capacity=leaf_capacity)
    bodies = [_Body(pos[:, i], charge[i]) for i in range(pos.shape[1])]
    for body in bodies:
        reference.insert(body)
    assert tree.node_count == len(reference.collect_nodes()) + sum(
        child.count == 0
        for node in reference.collect_nodes()
        for child in node.children
        if child is not None
    )
    phi, field = tree.evaluate(
        pos, exclude=np.arange(pos.shape[1]), theta=theta, softening=0.01
    )
    for i, body in enumerate(bodies):
        ref_phi, ref_field = reference.field_at(
            body.pos, theta=theta, k_e=1.0, softening=0.01, exclude=body
        )
        scale = np.abs(charge).sum() / 0.01
        assert phi[i] == pytest.approx(ref_phi, abs=1e-12 * scale)
        np.testing.assert_allclose(field[:, i], ref_field, atol=1e-12 * scale / 0.01)


def test_evaluate_and_probes_match_direct():
    pos, charge = cloud(200, seed=2)
    root = Cube(0.0, 0.0, 0.0, 1.0)
    tree = FlatOctree(pos, charge, root)
    own = np.arange(pos.shape[1])
    phi, field = tree.evaluate(pos, exclude=own, theta=0.0, softening=0.02)
    ref_phi, ref_field = direct_field(
        pos, pos, charge, softening=0.02, exclude=own, compiled=False
    )
    np.testing.assert_allclose(phi, ref_phi, rtol=1e-11)
    np.testing.assert_allclose(field, ref_field, rtol=1e-11)
    # direct_field dispatches on the dimension
    phi3, field3 = direct_field(pos, pos, charge, softening=0.02, exclude=own)
    np.testing.assert_allclose(phi3, ref_phi, rtol=1e-11)
    np.testing.assert_allclose(field3, ref_field, rtol=1e-11)
    p3, e3 = direct_field_3d(pos, pos, charge, softening=0.02, exclude=own)
    np.testing.assert_allclose(p3, ref_phi, rtol=1e-12)
    np.testing.assert_allclose(e3, ref_field, rtol=1e-12)

    probes = np.array([[2.0, -1.0, 0.5], [-1.5, 2.0, -0.5], [0.3, 0.2, 0.1]])
    pphi, pfield = tree.evaluate(probes, theta=0.5, softening=0.02)
    dphi, dfield = direct_field(probes, pos, charge, softening=0.02)
    assert pphi.shape == (3,) and pfield.shape == (3, 3)
    assert np.max(np.abs(pphi - dphi)) < 0.03 * np.max(np.abs(dphi))
    assert np.max(np.abs(pfield - dfield)) < 0.03 * np.max(np.abs(dfield))


def test_field_at_and_nodes():
    pos, charge = cloud(80, seed=3)
    tree = FlatOctree(pos, charge, Cube(0, 0, 0, 1), kernel="coulomb")
    probe = np.array([[2.0], [0.0], [0.5]])
    phi, field = tree.field_at(probe, theta=0.4, k_e=2.0, softening=0.01)
    ref_phi, ref_field = direct_field(probe, pos, charge, softening=0.01)
    assert np.allclose(phi, 2 * ref_phi, rtol=1e-2)
    assert np.allclose(field, 2 * ref_field, rtol=1e-2)
    root = tree.root
    assert root.count == pos.shape[1]
    assert not root.is_external()
    assert len(root.children) == 8 and all(c is not None for c in root.children)
    assert root.second_moment.shape == (3, 3)
    assert root.dipole.shape == (3,)
    nodes = tree.collect_nodes()
    assert len(nodes) == sum(tree.node_end > tree.node_start)


def test_fmm_converges_and_fmm_at():
    rng = np.random.default_rng(11)
    pos = rng.uniform(-0.9, 0.9, (3, 500))
    charge = rng.normal(size=500)
    everyone = np.arange(500)
    ref_phi, ref_field = direct_field(
        pos, pos, charge, softening=0.01, exclude=everyone
    )
    tree = FlatOctree(pos, charge, Cube(0, 0, 0, 1), leaf_capacity=8)
    errors = []
    for order in (2, 4, 6):
        t = FlatOctree(pos, charge, Cube(0, 0, 0, 1), leaf_capacity=8, order=order)
        phi, field = t.fmm(theta=0.5, softening=0.01)
        err = float(np.max(np.abs(field - ref_field)) / np.max(np.abs(ref_field)))
        errors.append(err)
        assert err < 5e-2
        net = np.abs((charge * field).sum(axis=1)).max()
        assert net < 1e-12 * np.abs(charge * field).sum()
    assert errors[-1] < 0.1 * errors[0]

    probes = rng.uniform(-2.0, 2.0, (3, 40))
    tphi, tfield = tree.fmm_at(probes, theta=0.5, softening=0.01)
    dphi, dfield = direct_field(probes, pos, charge, softening=0.01)
    assert np.max(np.abs(tphi - dphi)) < 5e-2 * np.max(np.abs(dphi))
    assert np.max(np.abs(tfield - dfield)) < 5e-2 * np.max(np.abs(dfield))

    # probes at the sources reproduce the source FMM
    fphi, ffield = tree.fmm_at(pos, exclude=everyone, theta=0.5, softening=0.01)
    phi, field = tree.fmm(theta=0.5, softening=0.01)
    assert np.max(np.abs(fphi - phi)) / np.max(np.abs(phi)) < 0.01
    assert np.max(np.abs(ffield - field)) / np.max(np.abs(field)) < 0.01


def test_set_charges_and_compiled_parity():
    rng = np.random.default_rng(12)
    pos = rng.uniform(-0.9, 0.9, (3, 300))
    q1, q2 = rng.normal(size=300), rng.normal(size=300)
    tree = FlatOctree(pos, q1, Cube(0, 0, 0, 1), leaf_capacity=8)
    tree.fmm()
    tree.set_charges(q2)
    fresh = FlatOctree(pos, q2, Cube(0, 0, 0, 1), leaf_capacity=8)
    np.testing.assert_allclose(
        tree.fmm(softening=0.01)[1], fresh.fmm(softening=0.01)[1], atol=1e-10
    )
    with pytest.raises(ValueError, match="one entry per particle"):
        tree.set_charges(q2[:10])
    if kernels_compiled():
        python = FlatOctree(pos, q1, Cube(0, 0, 0, 1), leaf_capacity=8, compiled=False)
        compiled = FlatOctree(pos, q1, Cube(0, 0, 0, 1), leaf_capacity=8)
        own = np.arange(300)
        for a, b in zip(
            compiled.evaluate(pos, exclude=own, theta=0.7, softening=0.01),
            python.evaluate(pos, exclude=own, theta=0.7, softening=0.01),
        ):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_fmm_validation_and_cupy_rejection(monkeypatch):
    pos, charge = cloud(30, seed=4)
    tree = FlatOctree(pos, charge, Cube(0, 0, 0, 1))
    with pytest.raises(ValueError, match="theta"):
        tree.fmm(theta=1.0)
    with pytest.raises(ValueError, match="theta"):
        tree.fmm(theta=0.0)
    with pytest.raises(ValueError, match="order"):
        FlatOctree(pos, charge, Cube(0, 0, 0, 1), order=0)
    with pytest.raises(ValueError, match="order"):
        FlatOctree(pos, charge, Cube(0, 0, 0, 1), order=65)
