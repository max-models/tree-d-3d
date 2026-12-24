"""The CUDA versions of the 3D octree kernels, run on the CPU by emulation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel

import tree_d_3d.octree as octree_module
from tree_d_3d import Cube, FlatOctree
from tree_d_3d.kernels import KERNELS
from tree_d_3d.kernels.tests._emulation import COMPILER, _run

pytestmark = pytest.mark.skipif(COMPILER is None, reason="no C++ compiler")

THETA = 0.6
SOFTENING = 0.01
TREE = {"leaf_capacity": 4, "max_depth": 20}
ROOT = Cube(0.0, 0.0, 0.0, 1.0 + 1e-9)


def _python(name):
    return KERNELS[name].host_kernel.kernel.python


def _views(arrays):
    return {name: array.ndim for name, array in arrays.items()}


def _cuda(tmp_path, name, arrays, scalars, n_threads, outputs):
    tmp_path.mkdir(parents=True, exist_ok=True)
    parameters = [p.name for p in KERNELS[name].cuda_kernel.signature]
    args = [f"{p}_view" if p in arrays else repr(scalars[p]) for p in parameters]
    call = (n_threads, f"{name}({', '.join(args)})")
    return _run(
        tmp_path, KERNELS[name].cuda_kernel, arrays, _views(arrays), call, outputs
    )


def _emulated(name):
    kernel = KERNELS[name].cuda_kernel

    def run(*args, n_threads=None):
        emulate_cuda_kernel(kernel, *args, n_threads=n_threads or args[0].shape[-1])

    return run


def _with_emulated(kernels, *names):
    return SimpleNamespace(**{**vars(kernels), **{n: _emulated(n) for n in names}})


@pytest.fixture(scope="module")
def system():
    rng = np.random.default_rng(3)
    n = 70
    pos = rng.uniform(-1.0, 1.0, (3, n))
    charge = rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 1.5, n)
    charge[::17] = 0.0
    flat = FlatOctree(pos, charge, ROOT, compiled=False, **TREE)
    tree = {
        name: getattr(flat, name)
        for name in ("perm", "node_center", "node_half", "node_start", "node_end")
    }
    tree["node_child"] = flat.node_child
    return {
        "pos": pos,
        "charge": charge,
        "tree": tree,
        "levels": flat.levels,
        "count": flat.node_count,
    }


def test_octree_build(monkeypatch, system):
    reference = FlatOctree(
        system["pos"], system["charge"], ROOT, compiled=False, **TREE
    )
    python = octree_module._kernels(compiled=False)
    monkeypatch.setattr(
        octree_module,
        "_kernels",
        lambda compiled=True: _with_emulated(
            python, "octree_octants", "octree_scatter"
        ),
    )
    monkeypatch.setattr(octree_module, "_HOST_BUILD", False)
    flat = FlatOctree(system["pos"], system["charge"], ROOT, compiled=False, **TREE)
    assert flat.node_count == reference.node_count
    np.testing.assert_array_equal(flat.levels, reference.levels)
    for name in (
        "perm",
        "node_center",
        "node_half",
        "node_start",
        "node_end",
        "node_child",
    ):
        np.testing.assert_array_equal(getattr(flat, name), getattr(reference, name))


def _node_arrays(system):
    count, tree = system["count"], system["tree"]
    return {
        k: tree[k][:count].copy()
        for k in ("node_center", "node_half", "node_start", "node_end", "node_child")
    }


def test_moments_and_evaluation(tmp_path, system):
    count = system["count"]
    nodes = _node_arrays(system)
    perm = system["tree"]["perm"]
    moments = {
        "node_q": np.zeros(count),
        "node_qabs": np.zeros(count),
        "node_p": np.zeros((count, 3)),
        "node_s": np.zeros((count, 6)),
    }
    expected = {k: v.copy() for k, v in moments.items()}
    _python("octree_moments")(
        system["pos"],
        system["charge"],
        perm,
        count,
        nodes["node_center"],
        nodes["node_start"],
        nodes["node_end"],
        *expected.values(),
    )
    levels = np.asarray(system["levels"], dtype=np.int64)
    for depth in range(len(levels) - 2, -1, -1):
        _emulated("octree_moments_upward")(
            system["pos"],
            system["charge"],
            perm,
            levels[depth : depth + 2],
            nodes["node_center"],
            nodes["node_start"],
            nodes["node_end"],
            nodes["node_child"],
            *moments.values(),
            n_threads=int(levels[depth + 1] - levels[depth]),
        )
    for name, result in moments.items():
        np.testing.assert_allclose(
            result, expected[name], rtol=1e-13, atol=1e-13, err_msg=name
        )
    n = system["pos"].shape[1]
    out = {
        "stack": np.zeros(256, dtype=np.int64),
        "phi": np.zeros(n),
        "field": np.zeros((3, n)),
        "status": np.zeros(1, dtype=np.int64),
    }
    reference = {k: v.copy() for k, v in out.items()}
    common = {
        "targets": system["pos"],
        "exclude": np.arange(n, dtype=np.int64),
        "pos": system["pos"],
        "charge": system["charge"],
        "perm": perm,
    }
    _python("evaluate_octree")(
        common["targets"],
        common["exclude"],
        common["pos"],
        common["charge"],
        common["perm"],
        nodes["node_center"],
        nodes["node_half"],
        nodes["node_start"],
        nodes["node_end"],
        nodes["node_child"],
        expected["node_q"],
        expected["node_qabs"],
        expected["node_p"],
        expected["node_s"],
        THETA,
        SOFTENING,
        reference["stack"],
        reference["phi"],
        reference["field"],
        reference["status"],
    )
    arrays = {**common, **nodes, **expected, **out}
    phi, field, status = _cuda(
        tmp_path / "e",
        "evaluate_octree",
        arrays,
        {"theta": THETA, "softening": SOFTENING},
        n,
        ["phi", "field", "status"],
    )
    assert status[0] == 0
    np.testing.assert_allclose(phi, reference["phi"], rtol=1e-12)
    np.testing.assert_allclose(field, reference["field"], rtol=1e-12)


def test_direct_pair_energy(tmp_path, system):
    n = system["pos"].shape[1]
    exclude = np.arange(n, dtype=np.int64)
    arrays = {
        "targets": system["pos"],
        "exclude": exclude,
        "pos": system["pos"],
        "charge": system["charge"],
        "phi": np.zeros(n),
        "field": np.zeros((3, n)),
        "status": np.zeros(1, dtype=np.int64),
    }
    reference = {k: v.copy() for k, v in arrays.items()}
    _python("direct_sum_3d")(
        reference["targets"],
        reference["exclude"],
        reference["pos"],
        reference["charge"],
        SOFTENING,
        reference["phi"],
        reference["field"],
        reference["status"],
    )
    phi, field, status = _cuda(
        tmp_path / "d",
        "direct_sum_3d",
        arrays,
        {"softening": SOFTENING},
        n,
        ["phi", "field", "status"],
    )
    assert status[0] == 0
    np.testing.assert_allclose(phi, reference["phi"], rtol=1e-12)
    np.testing.assert_allclose(field, reference["field"], rtol=1e-12)

    pair_arrays = {
        "pos": system["pos"],
        "charge": system["charge"],
        "status": np.zeros(1, dtype=np.int64),
        "energy": np.zeros(1),
    }
    pair_ref = {k: v.copy() for k, v in pair_arrays.items()}
    _python("pair_energy_3d")(
        pair_ref["pos"],
        pair_ref["charge"],
        SOFTENING,
        pair_ref["status"],
        pair_ref["energy"],
    )
    pstatus, energy = _cuda(
        tmp_path / "p",
        "pair_energy_3d",
        pair_arrays,
        {"softening": SOFTENING},
        n,
        ["status", "energy"],
    )
    assert pstatus[0] == 0
    np.testing.assert_allclose(energy, pair_ref["energy"], rtol=1e-12)
