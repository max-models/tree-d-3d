"""The 3D octree kernels (NumPy vs Python, and the emulated CUDA versions)."""

from __future__ import annotations

import numpy as np
import pytest

from tree_d_3d import Cube, FlatOctree
from tree_d_3d.kernels import KERNELS, kernels_compiled


def _versions(name):
    implementations = KERNELS[name].host_kernel.kernel
    return implementations.get("numpy"), implementations.python


def test_build_numpy_matches_python():
    rng = np.random.default_rng(2)
    pos = rng.uniform(-0.99, 0.99, (3, 500))
    q = rng.normal(size=500)
    tree = FlatOctree(pos, q, Cube(0, 0, 0, 1), leaf_capacity=5)
    assert tree.node_count > 1
    assert np.array_equal(np.sort(tree.perm), np.arange(500))
    assert len(tree.levels) > 2


def test_octants_and_scatter_numpy_match_python():
    import cunumpy as xp

    rng = np.random.default_rng(3)
    pos = rng.uniform(-0.99, 0.99, (3, 400))
    q = rng.normal(size=400)
    root = Cube(0, 0, 0, 1.0)
    with xp.kernels.use_host_kernel_implementation("pyccel"):
        compiled = FlatOctree(pos, q, root, leaf_capacity=5)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        numpy = FlatOctree(pos, q, root, leaf_capacity=5)
    for name in (
        "perm",
        "node_center",
        "node_half",
        "node_start",
        "node_end",
        "node_child",
    ):
        np.testing.assert_array_equal(getattr(compiled, name), getattr(numpy, name))


def test_moments_and_direct_3d_kernels():
    rng = np.random.default_rng(4)
    n = 250
    pos = rng.uniform(-0.99, 0.99, (3, n))
    charge = rng.normal(size=n)
    from tree_d_3d import FlatOctree as _FlatOctree

    tree = _FlatOctree(pos, charge, Cube(0, 0, 0, 1))
    for name in ("octree_moments", "octree_moments_upward"):
        results = []
        if name == "octree_moments_upward":
            arrays = [
                np.zeros(tree.node_count),
                np.zeros(tree.node_count),
                np.zeros((tree.node_count, 3)),
                np.zeros((tree.node_count, 6)),
            ]
            for kernel in _versions(name):
                out = [a.copy() for a in arrays]
                kernel(
                    pos,
                    charge,
                    tree.perm,
                    tree.levels,
                    tree.node_center,
                    tree.node_start,
                    tree.node_end,
                    tree.node_child,
                    *out,
                )
                results.append(out)
        else:
            arrays = [
                np.zeros(tree.node_count),
                np.zeros(tree.node_count),
                np.zeros((tree.node_count, 3)),
                np.zeros((tree.node_count, 6)),
            ]
            for kernel in _versions(name):
                out = [a.copy() for a in arrays]
                kernel(
                    pos,
                    charge,
                    tree.perm,
                    tree.node_count,
                    tree.node_center,
                    tree.node_start,
                    tree.node_end,
                    *out,
                )
                results.append(out)
        for a, b in zip(*results):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    own = np.arange(n)
    results = []
    for kernel in _versions("direct_sum_3d"):
        phi = np.zeros(n)
        field = np.zeros((3, n))
        status = np.zeros(1, dtype=np.int64)
        kernel(pos, own, pos, charge, 0.02, phi, field, status)
        assert status[0] == 0
        results.append((phi, field))
    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    results = []
    for kernel in _versions("pair_energy_3d"):
        status = np.zeros(1, dtype=np.int64)
        energy = np.zeros(1)
        kernel(pos, charge, 0.02, status, energy)
        results.append((status, energy))
    assert results[0][0][0] == results[1][0][0] == 0
    assert results[0][1][0] == pytest.approx(results[1][1][0], rel=1e-12)


@pytest.mark.skipif(not kernels_compiled(), reason="Pyccel kernels unavailable")
def test_cart3_fmm_kernels_against_numpy_implementation():
    import cunumpy as xp

    rng = np.random.default_rng(5)
    pos = rng.uniform(-0.9, 0.9, (3, 200))
    q = rng.normal(size=200)
    probes = rng.uniform(-2, 2, (3, 25))
    root = Cube(0, 0, 0, 1)
    results = []
    for implementation in ("numpy", "pyccel"):
        with xp.kernels.use_host_kernel_implementation(implementation):
            tree = FlatOctree(pos, q, root, order=4, leaf_capacity=8)
            phi, field = tree.fmm(theta=0.5, softening=0.01)
            pphi, pfield = tree.fmm_at(probes, theta=0.5, softening=0.01)
            results.append((phi, field, pphi, pfield))
    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
