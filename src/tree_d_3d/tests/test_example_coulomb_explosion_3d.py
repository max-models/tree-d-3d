"""The 3D Coulomb explosion against the exact solution of a uniform ball."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("plotly") is None, reason="plotly not installed"
)


@pytest.fixture(scope="module")
def example():
    name = "coulomb_explosion_3d"
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runs(example):
    return {
        method: example.explode(example.quiet_ball(1500), method, dt=0.04)
        for method in ("direct", "tree", "fmm")
    }


def test_exact_solution_solves_the_equation_of_motion(example):
    times = np.array([0.0, 1e-6, 0.1, 1.0, 2.6, 30.0, 1e4])
    solution = solve_ivp(
        lambda _, y: [y[1], 1.0 / y[0] ** 2],
        (0.0, times[-1]),
        [1.0, 0.0],
        t_eval=times,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(example.stretch(times), solution.y[0], rtol=1e-8)
    np.testing.assert_allclose(
        example.stretch_rate(times), solution.y[1], rtol=1e-8, atol=1e-11
    )
    assert example.stretch(0.0) == 1.0
    assert example.stretch_rate(0.0) == 0.0


@pytest.mark.parametrize("n", [1, 7, 100, 1500])
def test_quiet_ball_is_uniform(example, n):
    positions = example.quiet_ball(n)
    assert positions.shape == (3, n)
    radii = np.sort(np.linalg.norm(positions, axis=0))
    np.testing.assert_allclose(radii**3, (np.arange(n) + 0.5) / n, rtol=1e-12)
    if n >= 1000:
        assert np.all(np.abs(positions.mean(axis=1)) < 1e-3)
        second = positions @ positions.T / n
        np.testing.assert_allclose(second, 0.2 * np.eye(3), rtol=0, atol=1e-3)


@pytest.mark.slow
@pytest.mark.slow
@pytest.mark.parametrize("method", ["direct", "tree", "fmm"])
def test_ball_follows_the_exact_solution(example, runs, method):
    run = runs[method]
    assert example.stretch(run["t"][-1]) > 3.0
    assert np.max(np.abs(example.difference(run))) < 1e-2


@pytest.mark.parametrize("method", ["tree", "fmm"])
def test_octree_agrees_with_the_direct_sum(runs, method):
    np.testing.assert_allclose(
        runs[method]["rms"], runs["direct"]["rms"], rtol=1e-3, atol=0
    )
    # the ions themselves, not only their mean
    distance = (
        runs[method]["snapshots"][-1]["pos"] - runs["direct"]["snapshots"][-1]["pos"]
    )
    assert (
        np.sqrt(np.mean(np.sum(distance**2, axis=0))) < 5e-3 * runs["direct"]["rms"][-1]
    )


@pytest.mark.slow
@pytest.mark.slow
@pytest.mark.parametrize("method", ["direct", "tree", "fmm"])
def test_potential_energy_becomes_kinetic(runs, method):
    start, end = runs[method]["potential"]
    assert end < 0.4 * start
    assert runs[method]["kinetic"] == pytest.approx(start - end, abs=1e-3 * start)


def test_difference_falls_with_the_number_of_ions(example):
    few, many = (
        abs(
            example.difference(
                example.explode(example.quiet_ball(n), "direct", dt=0.05)
            )[-1]
        )
        for n in (250, 2000)
    )
    # N^(-2/3), the energy of the ions' own charge: a factor 4
    assert few / many == pytest.approx(4.0, rel=0.1)


@pytest.mark.slow
@pytest.mark.slow
def test_energies_follow_the_spectrum(example):
    # dN/dE ~ sqrt(E): the fraction of the ions below E is (E / largest)^(3/2)
    distance = []
    for n in (500, 4000):
        run = example.explode(example.random_ball(n), "tree", dt=0.04)
        energy, largest = example.energies(run)
        exact = np.minimum(np.sort(energy) / largest, 1.0) ** 1.5
        distance.append(np.max(np.abs(exact - (np.arange(n) + 0.5) / n)))
    assert distance[1] < 0.03
    assert distance[1] < 0.7 * distance[0]  # the pushes of neighbours, N^(-1/3)


@pytest.mark.slow
@pytest.mark.slow
def test_example_writes_its_figures(example, tmp_path):
    output = example.main(["--smoke", "--output", str(tmp_path)])
    assert {p.name for p in output.glob("*.plotly.json")} == {
        f"{stem}.plotly.json"
        for stem in (
            "uniform_expansion",
            "number_of_ions",
            "phase_space",
            "energy_spectrum",
        )
    }
