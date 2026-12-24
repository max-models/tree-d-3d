"""The single-precision FMM on the GPU and the simulation that keeps its particles there.

The tests run on the GPU if there is one. ``test_on_the_fake_cupy`` runs them again in a
child process on cunumpy's fake CuPy, whose kernel launches are emulated on the CPU, so they
also run without a GPU.
"""

from __future__ import annotations

import subprocess
import sys

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import (
    emulation_compiler,
    fake_cupy_active,
    fake_cupy_session,
)

from tree_d_3d import (
    ChargedBody,
    DeviceFMM,
    ElectrostaticSimulation,
    FlatQuadtree,
    Quad,
)
from tree_d_3d.flat_tree import direct_field

KERNELS = ("coulomb", "log")


@pytest.fixture
def gpu():
    if fake_cupy_active():
        with fake_cupy_session():
            yield
    elif xp.cupy_available():
        with xp.use_backend("cupy"):
            yield
    else:
        pytest.skip("no GPU; test_on_the_fake_cupy runs this test")


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
@pytest.mark.skipif(fake_cupy_active(), reason="this is the child process")
def test_on_the_fake_cupy():
    import os

    env = dict(os.environ, CUNUMPY_FAKE_CUPY="1", OMP_NUM_THREADS="1", MAYBEMPI="0")
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__]
    result = subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=900, check=False
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-2000:]
    # only this test may be skipped there
    assert " 1 skipped" in result.stdout, result.stdout[-2000:]


def host(array) -> np.ndarray:
    return np.asarray(xp.to_numpy(array))


def particles(case: str, n: int = 1500):
    """Positions, charges, root cell and softening of a test case."""
    rng = np.random.default_rng(3)
    pos = rng.uniform(-1, 1, (2, n))
    charge = rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 1.5, n)
    root = Quad(0.0, 0.0, 1.0)
    if case == "clustered":
        centre = rng.uniform(-0.7, 0.7, (2, 5))[:, rng.integers(0, 5, n)]
        pos = centre + rng.normal(0, 1, (2, n)) * 10 ** rng.uniform(-7, -1.3, n)
    if case == "SI":
        # a box of 10 um, 3 mm from the origin, with elementary charges
        pos, charge = 1e-5 * pos + 3e-3, 1.602e-19 * charge
        root = Quad(3e-3, 3e-3, 1.0000001e-5)
    return pos, charge, root


def direct(pos, charge, kernel, softening=0.0):
    with xp.use_backend("numpy"):
        return direct_field(
            pos,
            pos,
            charge,
            softening=softening,
            exclude=np.arange(pos.shape[1]),
            kernel=kernel,
        )


def error(actual, exact) -> float:
    return float(np.linalg.norm(host(actual) - exact) / np.linalg.norm(exact))


def solve(pos, charge, root, *, theta=0.5, softening=0.0, potential=True, **options):
    fmm = DeviceFMM(**options)
    fmm.build(pos, charge, root)
    return fmm.fmm(theta=theta, softening=softening, potential=potential)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("case", ["uniform", "clustered", "SI"])
def test_error_is_that_of_the_float64_fmm(gpu, kernel, case):
    pos, charge, root = particles(case)
    exact = direct(pos, charge, kernel)
    with xp.use_backend("numpy"):
        tree = FlatQuadtree(pos, charge, root, leaf_capacity=8, kernel=kernel, order=4)
        reference = tree.fmm(theta=0.5)
    actual = solve(pos, charge, root, leaf_capacity=8, kernel=kernel, order=4)
    for a, r, e in zip(actual, reference, exact):
        assert error(a, e) < 1.3 * error(r, e) + 2e-6
        assert error(a, e) < 0.02


@pytest.mark.parametrize("kernel,order", [("coulomb", 12), ("log", 24)])
@pytest.mark.parametrize("case", ["uniform", "clustered", "SI"])
def test_high_orders_reach_float32_accuracy(gpu, kernel, order, case):
    pos, charge, root = particles(case)
    actual = solve(
        pos, charge, root, theta=0.4, leaf_capacity=8, kernel=kernel, order=order
    )
    for a, e in zip(actual, direct(pos, charge, kernel)):
        assert error(a, e) < 3e-6


def test_softening_acts_in_the_far_field_of_point_charges(gpu):
    pos, charge, root = particles("uniform")
    exact = direct(pos, charge, "coulomb", softening=0.3)
    actual = solve(
        pos, charge, root, theta=0.4, softening=0.3, leaf_capacity=8, order=12
    )
    for a, e in zip(actual, exact):
        assert error(a, e) < 1e-5


@pytest.mark.parametrize("kernel", KERNELS)
def test_close_pairs_keep_their_digits(gpu, kernel):
    pos, charge, root = particles("uniform", 200)
    pos[:, 1] = pos[:, 0] + [3e-11, -4e-11]
    phi, field = solve(pos, charge, root, kernel=kernel)
    exact_phi, exact = direct(pos, charge, kernel)
    np.testing.assert_allclose(host(field)[:, :2], exact[:, :2], rtol=1e-6)
    np.testing.assert_allclose(host(phi)[:2], exact_phi[:2], rtol=1e-3)


@pytest.mark.parametrize("kernel", KERNELS)
def test_coincident_charges(gpu, kernel):
    pos, charge, root = particles("uniform", 200)
    pos[:, 1] = pos[:, 0]
    with pytest.raises(ValueError, match="Coincident"):
        solve(pos, charge, root, kernel=kernel)
    exact = direct(pos, charge, kernel, softening=1e-3)
    actual = solve(pos, charge, root, kernel=kernel, softening=1e-3, order=12)
    assert error(actual[1], exact[1]) < 1e-3
    charge[1] = 0.0
    solve(pos, charge, root, kernel=kernel)


def dense_beside_sparse():
    """A dense cluster next to a leaf with few particles: they sum the whole cluster."""
    rng = np.random.default_rng(1)
    dense = 0.02 + 0.015 * rng.uniform(-1, 1, (2, 1400))
    sparse = np.array([[-0.05, -0.3, -0.6], [-0.05, 0.4, -0.5]])
    pos = np.concatenate((dense, sparse), axis=1)
    return pos, rng.choice([-1.0, 1.0], pos.shape[1]), Quad(0.0, 0.0, 1.0)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("potential", [True, False])
def test_long_direct_sums_are_shared_out(gpu, monkeypatch, kernel, potential):
    launched = []
    run = DeviceFMM._run

    def record(self, name, *args, n_threads):
        launched.append(name)
        run(self, name, *args, n_threads=n_threads)

    monkeypatch.setattr(DeviceFMM, "_run", record)
    pos, charge, root = dense_beside_sparse()
    phi, field = solve(
        pos,
        charge,
        root,
        theta=0.3,
        leaf_capacity=4,
        kernel=kernel,
        order=12,
        potential=potential,
    )
    assert "long_rows" in launched
    exact_phi, exact = direct(pos, charge, kernel)
    assert error(field, exact) < 1e-5
    # the sparse particles alone, whose sums are the long ones
    assert error(host(field)[:, -3:], exact[:, -3:]) < 1e-4
    if potential:
        assert error(phi, exact_phi) < 1e-5
    else:
        assert not host(phi).any()


@pytest.mark.parametrize("kernel", KERNELS)
def test_lists_grow_until_they_fit(gpu, kernel):
    pos, charge, root = dense_beside_sparse()
    expected = solve(pos, charge, root, leaf_capacity=4, kernel=kernel)
    fmm = DeviceFMM(leaf_capacity=4, kernel=kernel)
    fmm._per_cell[:] = 0.1
    fmm._long_rows = 1
    fmm._generations = 1
    fmm.build(pos, charge, root)
    for a, e in zip(fmm.fmm(), expected):
        assert error(a, host(e)) < 1e-6
    # a launch with too few threads for the traversal is repeated
    fmm.build(pos, charge, root)
    fmm._frontier = 1
    for a, e in zip(fmm.fmm(), expected):
        assert error(a, host(e)) < 1e-6


def test_one_object_serves_changing_particles(gpu):
    fmm = DeviceFMM(leaf_capacity=8, order=6)
    for case, n in (("uniform", 1500), ("clustered", 700), ("SI", 1200), ("SI", 1)):
        pos, charge, root = particles(case, n)
        fmm.build(pos, charge, root)
        expected = solve(pos, charge, root, leaf_capacity=8, order=6)
        for a, e in zip(fmm.fmm(), expected):
            np.testing.assert_allclose(
                host(a), host(e), rtol=0, atol=1e-5 * abs(host(e)).max()
            )
    fmm.build(np.zeros((2, 0)), np.zeros(0), Quad(0.0, 0.0, 1.0))
    phi, field = fmm.fmm()
    assert phi.shape == (0,) and field.shape == (2, 0)


def test_symmetric_line_charges_conserve_momentum(gpu):
    pos, charge, root = particles("uniform")
    options = {"kernel": "log", "order": 3, "leaf_capacity": 8}
    totals = []
    for symmetric in (True, False):
        _, field = solve(pos, charge, root, symmetric=symmetric, **options)
        force = charge * host(field)
        totals.append(np.linalg.norm(force.sum(axis=1)) / np.linalg.norm(force))
    assert totals[0] < 1e-5 < totals[1]


def test_deepest_cells_hold_what_does_not_split(gpu):
    pos, charge, root = particles("uniform", 100)
    exact = direct(pos, charge, "coulomb")
    actual = solve(pos, charge, root, leaf_capacity=1, max_depth=2, order=10)
    assert error(actual[1], exact[1]) < 1e-4


def test_invalid_input(gpu):
    pos, charge, root = particles("uniform", 50)
    for options, message in (
        ({"kernel": "yukawa"}, "kernel must be"),
        ({"order": 0}, "order must be a positive"),
        ({"order": 17}, "order must be at most 16"),
        ({"leaf_capacity": 1.5}, "leaf_capacity must be"),
    ):
        with pytest.raises(ValueError, match=message):
            DeviceFMM(**options)
    fmm = DeviceFMM()
    with pytest.raises(ValueError, match="same length"):
        fmm.build(pos, charge[1:], root)
    with pytest.raises(ValueError, match="outside"):
        fmm.build(pos, charge, Quad(0.0, 0.0, 0.5))
    bad = pos.copy()
    bad[1, 7] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fmm.build(bad, charge, root)
    fmm.build(pos, charge, root)
    with pytest.raises(ValueError, match="theta"):
        fmm.fmm(theta=1.0)


# --- the simulation ------------------------------------------------------------------------


def simulation(precision, n=400, **options):
    rng = np.random.default_rng(5)
    pos, vel = rng.uniform(-0.9, 0.9, (2, n)), rng.normal(0, 1.0, (2, n))
    bodies = [
        ChargedBody(
            *pos[:, i],
            *(vel[:, i] if i % 50 else (0.0, 0.0)),
            mass=1.0 + i % 3,
            charge=(-1.0) ** i,
            fixed=i % 50 == 0,
        )
        for i in range(n)
    ]
    options = {
        "k_e": 0.01,
        "softening": 0.02,
        "dt": 0.01,
        "B_z": 2.0,
        "theta": 0.3,
        "direct_threshold": 50,
        "leaf_capacity": 8,
        "order": 12,
        **options,
    }
    return ElectrostaticSimulation(
        bodies, Quad(0.0, 0.0, 1.0), precision=precision, **options
    )


#: orders at round-off; the far field of line charges is not softened, that of the direct
#: sum is, so their softening is small
EXPANSION = {"coulomb": {"order": 12}, "log": {"order": 24, "softening": 1e-3}}


@pytest.fixture
def pair(gpu):
    """The same simulation on the GPU and, by the direct sum, on the host."""

    def make(**options):
        device = simulation(None, **options)
        reference = simulation("float64", method="direct", **options)
        assert device.precision == "float32"
        return device, reference

    return make


def close(device, reference, tolerance=2e-6):
    # the direct sum leaves the forces on fixed particles at zero, the FMM has them
    mobile = ~reference.fixed
    for name in ("positions", "velocities", "forces"):
        a, e = getattr(device, name)[:, mobile], getattr(reference, name)[:, mobile]
        np.testing.assert_allclose(a, e, rtol=0, atol=tolerance * np.abs(e).max())


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("b_z", [0.0, 2.0])
def test_steps_match_the_direct_sum(pair, kernel, b_z):
    device, reference = pair(kernel=kernel, B_z=b_z, **EXPANSION[kernel])
    before = device.positions.copy()
    for _ in range(10):
        device.step()
        reference.step()
    assert isinstance(device._tree, DeviceFMM) and device._device_ahead
    # the bodies bring the particles back to the host
    np.testing.assert_allclose(device.bodies[3].pos, reference.bodies[3].pos, rtol=1e-5)
    assert not device._device_ahead
    close(device, reference)
    moved = np.abs(device.positions - before).max(axis=0)
    assert not moved[::50].any() and np.delete(moved, np.s_[::50]).min() > 0
    assert device.current_time == reference.current_time and device.iteration == 10


@pytest.mark.parametrize("kernel", KERNELS)
def test_diagnostics_see_the_particles_on_the_gpu(pair, kernel):
    device, reference = pair(kernel=kernel, reference_radius=0.3, **EXPANSION[kernel])
    for name in (
        "get_kinetic_energy",
        "get_potential_energy",
        "get_momentum",
        "get_angular_momentum",
        "get_center_of_mass",
        "get_total_charge",
    ):
        device.step()
        reference.step()
        assert device._device_ahead
        a, e = getattr(device, name)(), getattr(reference, name)()
        np.testing.assert_allclose(a, e, rtol=2e-5, atol=1e-6, err_msg=name)
    device.step()
    reference.step()
    np.testing.assert_allclose(
        device.get_potential_energy(exact=True),
        reference.get_potential_energy(),
        rtol=1e-5,
    )
    device.step()
    tree = device.build_tree()
    assert isinstance(tree, FlatQuadtree)
    np.testing.assert_array_equal(host(tree.pos), device.positions)


def test_changes_on_the_host_reach_the_gpu(pair):
    device, reference = pair()
    for sim in (device, reference):
        sim.step()
        sim.bodies[3].vel = (1.0, -2.0)
        sim.step()
        sim.positions[:, 5] = (0.1, 0.2)
        sim.step()
        sim.charges[7] *= -3.0
        sim.step()
        sim.masses = sim.masses * 2.0
        sim.step()
        sim.theta = 0.25
        sim.softening = 0.05
        sim.step()
        sim.bodies.append(ChargedBody(0.3, 0.3, 1.0, 0.0, charge=2.0))
        sim.step()
    close(device, reference)


def test_unchanged_particles_keep_their_fields(pair, monkeypatch):
    device, _ = pair()
    device.step()
    builds = []
    build = DeviceFMM.build
    monkeypatch.setattr(
        DeviceFMM, "build", lambda self, *a: (builds.append(1), build(self, *a))[1]
    )
    device.step()
    assert len(builds) == 1
    assert device.positions.shape == (2, 400)
    device.step()
    assert len(builds) == 2


def test_absorption(pair):
    from simgeometry import Circle

    walls = {"x_min": -0.95, "x_max": 0.95, "y_min": -0.95, "y_max": 0.95}
    objects = {"rod": Circle(midpoint=(0.0, 0.0), radius=0.15)}
    for options in ({"absorbing_walls": walls}, {"absorbing_objects": objects}):
        if "absorbing_objects" in options:
            keep = [b for b in simulation("float64").bodies if np.hypot(*b.pos) > 0.16]
            common = dict(
                k_e=0.01,
                softening=0.02,
                dt=0.01,
                theta=0.3,
                order=12,
                direct_threshold=50,
                leaf_capacity=8,
                **options,
            )
            states = [(*b.pos, *b.vel, b.mass, b.charge) for b in keep]
            device, reference = (
                ElectrostaticSimulation(
                    [ChargedBody(*s) for s in states],
                    Quad(0, 0, 1.0),
                    **common,
                    **extra,
                )
                for extra in ({}, {"precision": "float64", "method": "direct"})
            )
        else:
            device, reference = pair(**options)
        for _ in range(12):
            device.step()
            reference.step()
        assert len(reference.absorbed) > 3
        assert list(device.absorbed.wall) == list(reference.absorbed.wall)
        np.testing.assert_allclose(
            device.absorbed.position, reference.absorbed.position, rtol=1e-4
        )
        assert device.num_particles == reference.num_particles == len(device.bodies)
        close(device, reference)


class HostSimulation(ElectrostaticSimulation):
    """The simulation on the NumPy backend, also where the test runs on the CuPy one."""

    def __init__(self, *args, **options):
        with xp.use_backend("numpy"):
            super().__init__(*args, method="direct", **options)

    def step(self, dt=None):
        with xp.use_backend("numpy"):
            assert super().step(dt) is None

    def get_potential_energy(self, exact=False):
        with xp.use_backend("numpy"):
            return super().get_potential_energy(exact)


@pytest.fixture
def absorbing(gpu):
    """Make the same absorbing run on the GPU and, by the direct sum, on the NumPy backend."""

    def make(states, **options):
        options = {"k_e": 1e-3, "softening": 0.02, "dt": 0.05, "theta": 0.3} | options
        options |= {"order": 12, "direct_threshold": 20, "leaf_capacity": 8}
        return [
            run([ChargedBody(*s) for s in states], Quad(0, 0, 1.0), **options)
            for run in (ElectrostaticSimulation, HostSimulation)
        ]

    return make


def moving(n=300, speed=1.0, clear=0.0):
    """States of particles in the unit box, outside a square of half width ``clear``."""
    rng = np.random.default_rng(11)
    pos = rng.uniform(-0.9, 0.9, (2, n))
    pos = pos[:, np.abs(pos).max(axis=0) > clear]
    vel = speed * rng.normal(0, 1, pos.shape)
    charge = rng.choice([-1.0, 1.0], pos.shape[1])
    return np.vstack((pos, vel, np.full(pos.shape[1], 2.0), charge)).T.tolist()


def same_absorbed(device, reference):
    assert list(device.absorbed.wall) == list(reference.absorbed.wall)
    np.testing.assert_array_equal(device.absorbed.time, reference.absorbed.time)
    np.testing.assert_array_equal(device.absorbed.charge, reference.absorbed.charge)
    np.testing.assert_array_equal(device.absorbed.mass, reference.absorbed.mass)
    for name in ("position", "velocity"):
        a, e = getattr(device.absorbed, name), getattr(reference.absorbed, name)
        np.testing.assert_allclose(a, e, rtol=0, atol=1e-6)


@pytest.mark.parametrize("case", ["walls", "circle", "plates", "all"])
def test_the_same_particles_are_absorbed(absorbing, case):
    from simgeometry import Aperture2D, Circle

    # plates 0.01 thick, which most steps would jump over
    slit = Aperture2D.slit(0.3, 0.2, 0.01, 2.0)
    options = {
        "walls": {"absorbing_walls": {"x_min": -0.95, "y_max": 0.95}},
        "circle": {"absorbing_objects": {"rod": Circle((0.0, 0.0), 0.1)}},
        "plates": {"absorbing_objects": {"slit": slit}},
        "all": {
            "absorbing_walls": {"x_max": 0.95, "x_min": -0.95},
            "absorbing_objects": {
                "rod": Circle((0.3, 0.4), 0.15),
                "slit": slit,
                "chamber": Circle((0.0, 0.0), 1.35, inverted=True),
            },
        },
    }[case]
    states = [
        s
        for s in moving(speed=1.5, clear=0.1)
        if abs(s[0] - 0.3) > 0.02 and np.hypot(s[0] - 0.3, s[1] - 0.4) > 0.16
    ]
    device, reference = absorbing(states, B_z=3.0, **options)
    order = [{id(b): i for i, b in enumerate(s.bodies)} for s in (device, reference)]
    for _ in range(6):
        device.step()
        reference.step()
    # nobody looked: the host arrays still hold every particle
    assert device._device_ahead and device._positions.shape[1] == len(states)
    assert device.num_particles == reference.num_particles < len(states) - 10
    assert set(device.absorbed.wall) == {
        name for value in options.values() for name in value
    }
    same_absorbed(device, reference)
    gone, expected = (
        [index[id(b)] for b in s.absorbed.bodies]
        for index, s in zip(order, (device, reference))
    )
    assert gone == expected
    for a, e in zip(device.absorbed.bodies, reference.absorbed.bodies):
        for name in ("pos", "vel", "force"):
            np.testing.assert_allclose(getattr(a, name), getattr(e, name), atol=1e-6)
        assert (a.mass, a.charge, a.fixed) == (e.mass, e.charge, e.fixed)
    # the absorbed bodies are detached, the others follow the simulation
    last = device.absorbed.bodies[-1].pos.copy()
    device.step()
    reference.step()
    np.testing.assert_array_equal(
        device.absorbed.bodies[gone.index(gone[-1])].pos, last
    )
    close(device, reference)
    left, expected = (
        [index[id(b)] for b in s.bodies] for index, s in zip(order, (device, reference))
    )
    assert left == expected
    for i, body in enumerate(device.bodies):
        np.testing.assert_array_equal(body.pos, device.positions[:, i])


def test_a_body_knows_its_column_after_absorption(absorbing):
    # the body's attribute is what brings the particles back
    device, reference = absorbing(moving(), absorbing_walls={"x_min": -0.95})
    body, twin = device.bodies[-1], reference.bodies[-1]
    for _ in range(5):
        device.step()
        reference.step()
    assert len(device.absorbed) and body not in device.absorbed.bodies
    np.testing.assert_allclose(body.pos, twin.pos, atol=1e-6)
    body.vel = twin.vel = (0.25, 0.5)
    for _ in range(3):
        device.step()
        reference.step()
    np.testing.assert_allclose(body.vel, twin.vel, atol=1e-6)
    close(device, reference)


def test_diagnostics_after_absorption(absorbing):
    walls = {"x_min": -0.95, "x_max": 0.95}
    device, reference = absorbing(
        moving(), kernel="log", softening=1e-3, absorbing_walls=walls
    )
    for name in (
        "get_total_charge",
        "get_kinetic_energy",
        "get_potential_energy",
        "get_momentum",
    ):
        absorbed = len(device.absorbed)
        for _ in range(2):
            device.step()
            reference.step()
        assert len(device.absorbed) > absorbed
        a, e = getattr(device, name)(), getattr(reference, name)()
        np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-6, err_msg=name)


def test_bodies_added_after_absorption(absorbing):
    device, reference = absorbing(moving(), absorbing_walls={"x_min": -0.95})
    for sim in (device, reference):
        for _ in range(3):
            sim.step()
        assert len(sim.absorbed)
        sim.bodies.append(ChargedBody(0.3, 0.3, 1.0, 0.0, charge=2.0))
        sim.step()
        sim.bodies = sim.bodies[5:]
        sim.step()
    assert device.num_particles == reference.num_particles
    close(device, reference)


@pytest.mark.parametrize(
    "change", [lambda b: b.pop(0), list.clear, list.reverse, lambda b: b.append(b[0])]
)
def test_a_list_of_bodies_from_before_an_absorption(absorbing, change):
    """Absorption leaves the list that the caller holds alone, and changes to it have no effect."""
    device, reference = absorbing(moving(), absorbing_walls={"x_min": -0.95})
    for sim in (device, reference):
        kept = sim.bodies
        ids = [id(b) for b in kept]
        for _ in range(3):
            sim.step()
        assert len(sim.absorbed) and [id(b) for b in kept] == ids
        change(kept)
        for _ in range(3):
            sim.step()
        gone = {id(b) for b in sim.absorbed.bodies}
        assert [id(b) for b in sim.bodies] == [i for i in ids if i not in gone]
        for i, body in enumerate(sim.bodies):
            np.testing.assert_array_equal(body.pos, sim.positions[:, i])
    close(device, reference)


def test_exact_energy_after_moving_to_the_gpu(absorbing):
    """The sources of the host's last field evaluation do not outlive an absorption."""
    options = {"kernel": "log", "softening": 1e-3, "reference_radius": 0.3}
    states = [(*s[:5], 1.0) for s in moving()]
    walls = {"x_min": -0.95}
    device, reference = absorbing(states, absorbing_walls=walls, **options)
    with xp.use_backend("numpy"):
        device.precision, device.method = "float64", "direct"
        device.step()
    device.precision, device.method = "float32", "auto"
    reference.step()
    for _ in range(3):
        device.step()
        reference.step()
    assert device._device is not None and len(device.absorbed) > 3
    np.testing.assert_allclose(
        device.get_potential_energy(exact=True),
        reference.get_potential_energy(exact=True),
        rtol=1e-6,
    )


def test_every_particle_is_absorbed(absorbing):
    states = [(x, y, 100.0, 0.0) for x, y, *_ in moving()]
    walls = {"x_max": 0.95}
    device, reference = absorbing(states, absorbing_walls=walls)
    for sim in (device, reference):
        sim.step()
        sim.step()
        assert sim.num_particles == 0 and sim.bodies == []
        assert sim.absorbed.counts() == {"x_max": len(states)}
        assert sim.get_potential_energy() == sim.get_kinetic_energy() == 0
    same_absorbed(device, reference)


def test_few_charges_left_go_on_with_the_direct_sum(pair):
    walls = {"x_min": -0.95, "x_max": 0.95, "y_min": -0.95, "y_max": 0.95}
    device, reference = pair(absorbing_walls=walls, direct_threshold=370)
    assert device._on_device()
    for _ in range(15):
        device.step()
        reference.step()
    assert device.num_particles <= 370 and device._device is None
    close(device, reference)


def test_a_particle_that_is_lost_is_reported(gpu):
    sim = simulation(None)
    sim.step()
    sim.velocities[0, 3] = np.inf
    with pytest.raises(ValueError, match="finite"):
        sim.step()


def test_precision_argument(gpu):
    assert simulation(None).precision == "float32"
    assert simulation(None, order=30).precision == "float64"
    assert simulation("float64")._on_device() is False
    with pytest.raises(ValueError, match="orders up to"):
        simulation("float32", order=30)
    with pytest.raises(ValueError, match="precision must be"):
        simulation("float16")
    with xp.use_backend("numpy"):
        assert simulation(None).precision == "float64"
        with pytest.raises(ValueError, match="CuPy backend"):
            simulation("float32", kernel="log")
        assert simulation("float32").precision == "float32"
