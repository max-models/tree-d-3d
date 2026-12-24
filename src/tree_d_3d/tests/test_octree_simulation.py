"""Three-dimensional electrostatics and time integration on the octree."""

from __future__ import annotations

import numpy as np
import pytest

from tree_d_3d import (
    ChargedBody,
    Cube,
    ElectrostaticSimulation,
    FlatOctree,
    Quad,
    direct_field,
)
from tree_d_3d.octree import COULOMB_ORDER


def test_two_body_energy_and_momentum():
    b1 = ChargedBody(0.0, 0.0, z=1.0, charge=1.0)
    b2 = ChargedBody(0.1, 0.0, z=0.0, charge=-1.0)
    sim = ElectrostaticSimulation(
        [b1, b2], Cube(0.05, 0.0, 0.5, 2.0), k_e=1.0, softening=0.05, dt=1e-3
    )
    assert sim.positions.shape == (3, 2)
    assert sim.velocities.shape == (3, 2)
    assert sim.forces.shape == (3, 2)
    energy = sim.get_total_energy()
    momentum = sim.get_momentum()
    for _ in range(10):
        sim.step()
    assert sim.get_total_energy() == pytest.approx(energy, rel=1e-6)
    np.testing.assert_allclose(sim.get_momentum(), momentum, atol=1e-12)
    assert sim.get_center_of_mass().shape == (3,)
    assert isinstance(sim.build_tree(), FlatOctree)


def test_3d_methods_match_direct():
    rng = np.random.default_rng(4)
    n = 120
    pos = rng.uniform(-0.4, 0.4, (3, n))
    q = rng.normal(size=n)
    runs = {}
    for method in ("direct", "tree", "fmm"):
        bodies = [ChargedBody.from_position(pos[:, i], charge=q[i]) for i in range(n)]
        sim = ElectrostaticSimulation(
            bodies,
            Cube(0, 0, 0, 1.0),
            k_e=1e-3,
            dt=0.01,
            softening=1e-2,
            method=method,
            theta=0.6,
            direct_threshold=1 if method == "direct" else 1000,
        )
        for _ in range(5):
            sim.step()
        runs[method] = sim.positions.copy()
    assert np.max(np.abs(runs["tree"] - runs["direct"])) < 1e-4
    assert np.max(np.abs(runs["fmm"] - runs["direct"])) < 1e-3


def test_3d_magnetic_rotation_and_z_wall():
    b = ChargedBody(0.0, 0.0, z=0.2, vx=1.0, charge=-1.0, vz=2.0)
    ion = ChargedBody(0.0, 0.0, z=2.0, charge=1.0, fixed=True)
    sim = ElectrostaticSimulation(
        [b, ion], Cube(0, 0, 1.0, 3.0), k_e=0.0, B_z=0.5, dt=0.1
    )
    sim.step()
    assert b.pos[2] == pytest.approx(0.2 + 0.2)
    assert b.vel[2] == pytest.approx(2.0)
    assert b.pos[0] != 0.0

    particle = ChargedBody(0.0, 0.0, z=0.9, vz=2.0)
    wall = ElectrostaticSimulation(
        [particle],
        Cube(0, 0, 0.0, 1.5),
        dt=0.1,
        absorbing_walls={"z_max": 1.0},
    )
    wall.step()
    assert wall.num_particles == 0
    assert wall.absorbed.counts() == {"z_max": 1}
    assert wall.absorbed.position.shape == (3, 1)
    assert wall.absorbed.velocity.shape == (3, 1)
    assert wall.absorbed.charges() == {"z_max": 1.0}


def test_3d_validation_and_pair_energy():
    b3 = ChargedBody(0.0, 0.0, z=0.5)
    b2 = ChargedBody(0.0, 0.0)
    with pytest.raises(ValueError, match="bounds"):
        ElectrostaticSimulation([b3], Quad(0, 0, 1))
    with pytest.raises(ValueError, match="bounds"):
        ElectrostaticSimulation([b2], Cube(0, 0, 0, 1))
    with pytest.raises(ValueError, match="same dimension"):
        ElectrostaticSimulation([b3, b2], Cube(0, 0, 0, 1))
    with pytest.raises(ValueError, match="kernel"):
        ElectrostaticSimulation([b3], Cube(0, 0, 0, 1), kernel="log")
    with pytest.raises(ValueError, match="precision"):
        ElectrostaticSimulation([b3], Cube(0, 0, 0, 1), precision="float32")
    shape = type("Shape2D", (), {"ndim": 2, "contains_points": lambda self: None})()
    with pytest.raises(NotImplementedError, match="absorbing_objects"):
        ElectrostaticSimulation(
            [b3], Cube(0, 0, 0, 1), absorbing_objects={"wall": shape}
        )
    bodies = [
        ChargedBody(0, 0, z=1.0, charge=1.0),
        ChargedBody(0, 0, z=0.0, charge=-1.0),
    ]
    sim = ElectrostaticSimulation(bodies, Cube(0, 0, 0.5, 2.0), k_e=2.0, softening=0.1)
    phi, _ = direct_field(
        sim.positions,
        sim.positions,
        sim.charges,
        softening=0.1,
        exclude=np.arange(2),
    )
    expected = 0.5 * 2.0 * float(sim.charges @ phi)
    assert sim.get_potential_energy(exact=True) == pytest.approx(expected)
    assert sim.get_potential_energy() == pytest.approx(expected)


def test_z_moves_as_x_and_y():
    rng = np.random.default_rng(7)
    n = 30
    position, velocity = rng.uniform(-0.5, 0.5, (2, 3, n))
    velocity[:, 0] = 0.0  # a fixed source
    charge, mass = rng.uniform(0.5, 2.0, (2, n))

    def run(axes):
        bodies = [
            ChargedBody.from_position(
                position[axes, i],
                velocity[axes, i],
                charge=charge[i],
                mass=mass[i],
                fixed=i == 0,
            )
            for i in range(n)
        ]
        sim = ElectrostaticSimulation(
            bodies, Cube(0, 0, 0, 1.0), k_e=0.1, softening=0.1, dt=0.02
        )
        for _ in range(10):
            sim.step()
        return sim.positions, sim.velocities, sim.forces

    for plain, turned in zip(run([0, 1, 2]), run([1, 2, 0]), strict=True):
        np.testing.assert_allclose(turned, plain[[1, 2, 0]], rtol=1e-10, atol=1e-13)
    assert np.all(run([0, 1, 2])[0][:, 0] == position[:, 0])


def test_3d_fmm_defaults():
    rng = np.random.default_rng(8)
    bodies = [ChargedBody.from_position(p) for p in rng.uniform(-0.5, 0.5, (50, 3))]
    sim = ElectrostaticSimulation(bodies, Cube(0, 0, 0, 1.0), method="fmm")
    assert (sim.theta, sim.order) == (0.5, COULOMB_ORDER)
    assert sim.build_tree().leaf_capacity == 32
