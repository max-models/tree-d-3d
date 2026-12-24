"""The 3D octree kernels on a CUDA GPU through CuPy, against the NumPy ones."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from tree_d_3d import Cube, FlatOctree, direct_field
from tree_d_3d.kernels import KERNEL_NAMES, KERNELS

pytestmark = pytest.mark.skipif(
    not xp.cupy_available(), reason="CuPy not installed or not functional"
)

ROOT = Cube(0.0, 0.0, 0.0, 1.0)
TOL = {"rtol": 1e-10, "atol": 1e-10}


@pytest.fixture(scope="module")
def system():
    rng = np.random.default_rng(8)
    n = 1000
    pos = rng.uniform(-0.99, 0.99, (3, n))
    charge = rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 1.5, n)
    return pos, charge


def _on(backend, function):
    with xp.use_backend(backend):
        result = function()
        return tuple(np.asarray(xp.to_numpy(a)) for a in result)


def _close(gpu, cpu):
    scale = max(np.abs(cpu).max(), 1.0)
    np.testing.assert_allclose(gpu / scale, cpu / scale, **TOL)


def test_octree_kernels_have_cuda_versions():
    for name in KERNEL_NAMES:
        assert KERNELS[name].cuda_kernel is not None, name


def test_octree_build_and_evaluation(system):
    pos, charge = system
    own = np.arange(pos.shape[1])

    def evaluate():
        tree = FlatOctree(pos, charge, ROOT, leaf_capacity=8)
        phi, field = tree.evaluate(pos, exclude=own, theta=0.6, softening=0.01)
        return (
            tree.perm,
            tree.node_center,
            tree.node_start,
            tree.node_child,
            tree.node_q,
            phi,
            field,
        )

    gpu, cpu = _on("cupy", evaluate), _on("numpy", evaluate)
    for a, b in zip(gpu[:4], cpu[:4]):
        np.testing.assert_array_equal(a, b)
    _close(gpu[4], cpu[4])
    _close(gpu[5], cpu[5])
    _close(gpu[6], cpu[6])


def test_direct_field_3d_on_cupy(system):
    pos, charge = system
    own = np.arange(pos.shape[1])

    def evaluate():
        return direct_field(pos, pos, charge, softening=0.01, exclude=own)

    gpu, cpu = _on("cupy", evaluate), _on("numpy", evaluate)
    for a, b in zip(gpu, cpu):
        _close(a, b)


def test_pair_energy_3d(system):
    pos, charge = system

    def energy():
        status = xp.zeros(1, dtype=np.int64)
        out = xp.zeros(1)
        KERNELS["pair_energy_3d"](
            xp.asarray(pos), xp.asarray(charge), 0.01, status, out
        )
        return status, out

    gpu, cpu = _on("cupy", energy), _on("numpy", energy)
    assert gpu[0][0] == cpu[0][0] == 0
    _close(gpu[1], cpu[1])
