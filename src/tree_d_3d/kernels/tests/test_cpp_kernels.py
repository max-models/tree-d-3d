"""The C++ versions of the host kernels against the Pyccel ones, call by call."""

from __future__ import annotations

import inspect

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import emulation_compiler

from tree_d_3d import FlatQuadtree, Quad, flat_tree
from tree_d_3d.kernels import HOST_KERNEL_NAMES, KERNEL_NAMES, KERNELS

if emulation_compiler() is None:  # a failed build is a failure, not a skip
    pytest.skip("no C++ compiler here", allow_module_level=True)

COMMON = {"quadtree_build", "fmm_traverse", "pair_csr", "m2l_classes"}
CALLED = {
    "log": COMMON
    | {
        "log_moments_upward",
        "fmm_m2l_table_host",
        "fmm_downward",
        "fmm_evaluate_host",
    },
    "coulomb": COMMON
    | {
        "cart_moments_upward",
        "cart_m2l_table_host",
        "cart_m2l_host",
        "cart_downward",
        "cart_evaluate_host",
    },
}
WITH_CPP = CALLED["log"] | CALLED["coulomb"]
#: arrays that only hold intermediate results
SCRATCH: dict[str, set[str]] = {
    "quadtree_build": {
        "slot_node",
        "quadrant",
        "cursor",
        "new_sorted_pos",
        "new_perm",
        "new_slot_node",
    },
    "pair_csr": {"cursor"},
    "m2l_classes": {"slots"},
}


def _moment_scale(names, args):
    """The size of the terms of every moment: charge times powers of the cell's radius.

    High moments cancel far below that. The root has half-width 1.
    """
    values = dict(zip(names, args))
    size, levels = values["moment_re"].shape, values["levels"]
    depth = np.searchsorted(levels, np.arange(size[0]), side="right") - 1
    radius = np.sqrt(2.0) * 0.5 ** depth[:, None]
    return np.abs(values["charge"]).sum() * radius ** np.arange(size[1])


def _compare(name, args, tolerance):
    """Run both versions of a kernel on copies of ``args``; the outputs must agree."""
    kernel = KERNELS[name].host_kernel.kernel
    names = list(inspect.signature(kernel.python).parameters)
    results = []
    for version in ("cpp", "pyccel"):
        copy = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
        kernel.get(version)(*copy)
        results.append(copy)
    for key, a, b in zip(names, *results):
        if not isinstance(a, np.ndarray) or key in SCRATCH.get(name, ()):
            continue
        if a.dtype.kind != "f":
            np.testing.assert_array_equal(a, b, err_msg=f"{name}: {key}")
            continue
        if key == "field":  # its spare column belongs to no particle
            a, b = a[:, :-1], b[:, :-1]
        # entries that neither version writes are whatever was in memory
        with np.errstate(all="ignore"):
            same = (a == b) | (np.isnan(a) & np.isnan(b))
        scale = np.abs(b[~same]).max(initial=0.0) if a.ndim == 1 else None
        if scale is None:  # by coefficient: high powers of a small cell are tiny
            scale = np.abs(np.where(same, 0.0, b)).max(axis=0, keepdims=True)
        if name == "log_moments_upward" and key.startswith("moment"):
            scale = _moment_scale(names, args)
        if key == "field":  # by particle: one component alone may cancel to nearly 0
            scale = np.abs(b).max(axis=0, keepdims=True)
        difference = np.where(same, 0.0, a - b)
        assert np.all(np.abs(difference) <= tolerance * scale), f"{name}: {key}"


def _clouds(rng):
    yield "one", rng.uniform(-1, 1, (2, 1))
    yield "few", rng.uniform(-1, 1, (2, 9))
    yield "clustered", np.clip(rng.normal(0.2, 0.1, (2, 1500)), -1, 1)
    yield "lattice", rng.permutation(np.mgrid[-15:16, -15:16].reshape(2, -1) / 15.0, 1)


@pytest.mark.parametrize("kernel", ["log", "coulomb"])
@pytest.mark.parametrize("order", [1, 3, 8, 28])
@pytest.mark.parametrize("softening", [0.0, 0.01])
@pytest.mark.parametrize("potential", [True, False])
def test_every_call_of_the_fmm(monkeypatch, kernel, order, softening, potential):
    if kernel == "coulomb" and order > 8:
        order = 11
    original = flat_tree._kernels
    seen = set()

    def recording(compiled=True):
        kernels = original(compiled)

        class Recorder:
            def __getattr__(self, name):
                call = getattr(kernels, name)
                if name not in WITH_CPP:
                    return call

                def run(*args, **options):
                    seen.add(name)
                    _compare(name, args, 1e-11)
                    return call(*args, **options)

                return run

        return Recorder()

    monkeypatch.setattr(flat_tree, "_kernels", recording)
    rng = np.random.default_rng(order)
    for _, pos in _clouds(rng):
        q = rng.normal(size=pos.shape[1])
        tree = FlatQuadtree(
            pos, q, Quad(0.0, 0.0, 1.0), kernel=kernel, order=order, leaf_capacity=6
        )
        tree.fmm(theta=0.6, softening=softening, potential=potential)
        tree.fmm_at(rng.uniform(-1, 1, (2, 40)), theta=0.6, softening=softening)
    assert seen >= CALLED[kernel]


def test_no_cpp_kernel_is_left_out():
    found = set()
    for name in (*HOST_KERNEL_NAMES, *KERNEL_NAMES):
        host = getattr(KERNELS[name], "host_kernel", None)
        if host is not None and "cpp" in host.kernel.names:
            found.add(name)
            assert host.kernel.available("cpp"), (name, host.kernel.errors)
    assert found == WITH_CPP


@pytest.mark.parametrize("kernel", ["log", "coulomb"])
@pytest.mark.parametrize("version", [None, "pyccel", "numpy"])
def test_coincident_charges_raise_in_every_version(kernel, version):
    pos = np.random.default_rng(0).uniform(-1, 1, (2, 300))
    pos[:, 200] = pos[:, 17]
    with xp.kernels.use_host_kernel_implementation(version):
        tree = FlatQuadtree(
            pos, np.ones(300), Quad(0.0, 0.0, 1.0), kernel=kernel, leaf_capacity=20
        )
        with pytest.raises(ValueError, match="oincid"):
            tree.fmm()
        tree.fmm(softening=1e-3)
