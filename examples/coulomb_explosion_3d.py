"""Coulomb explosion in 3D.

A ball of ions with nothing to hold it together blows itself apart, and the octree follows it
outward.

This is what is left of a small cluster or a nanoparticle after a strong laser pulse has taken
its electrons. In a uniform ball of charge ``Q`` and radius ``R`` a cold shell starting at
``r0`` keeps its enclosed charge, and all shells stretch by the same factor: ``r = r0 f(t)``
with ``f'' = kappa / f^2``, ``kappa = k_e (q/m) Q / R^3``. With ``f = cosh(u)^2`` the solution
is ``sqrt(2 kappa) t = u + sinh(2 u) / 2``, and the speed is
``r0 sqrt(2 kappa) tanh(u)``. The ball stays uniform, the speed grows linearly with the radius,
and the ions share the energy as ``dN/dE ~ sqrt(E)`` up to ``k_e q Q / R (1 - 1 / f)``. Units
``k_e = q/m = Q = R = 1``. The ions are point charges in 3D (``Cube``, no softening), at evenly
spaced radii; their directions are even too in figures 1 and 2 (a quiet start) and random in
figures 3 and 4, as in a real cluster.

1. ``uniform_expansion``: the rms radius against the exact solution, and their relative
   difference with the fields of the tree walk, of the FMM and of the direct sum. The three lie
   on each other: the difference is not an error of the tree, but the grain of the ball.
2. ``number_of_ions``: that difference against the number of ions. An ion does not feel its own
   charge, so a ball of ``N`` ions holds less energy than the smooth one, by a part of order
   ``N^(-2/3)``, and expands a little more slowly.
3. ``phase_space``: radius against radial velocity at four times, about the exact straight
   lines. The scatter is real: close neighbours push each other, by about ``N^(-1/3)`` of the
   field of the ball.
4. ``energy_spectrum``: the energies of the ions at the end against ``dN/dE ~ sqrt(E)``. The
   same pushes round off the edge and give a few ions more than the largest energy of the
   smooth ball.

Usage::

    python examples/coulomb_explosion_3d.py [--output examples/output] [--quick]

``--quick`` uses fewer particles (well under a minute); ``--smoke`` is the tiny configuration
the test suite runs. Needs Plotly (``uv sync --extra examples``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plasma_plots import save_figure
from plotly.subplots import make_subplots

from tree_d_3d import ChargedBody, Cube, ElectrostaticSimulation

COLORS = {"fmm": "#1f77b4", "tree": "#2ca02c", "direct": "#ff7f0e", "exact": "#d62728"}
NAMES = {"fmm": "FMM", "tree": "tree walk", "direct": "direct sum"}


# -- the exact solution ------------------------------------------------------------------------


def _stretch_variable(time) -> np.ndarray:
    """``u`` of ``sqrt(2) t = u + sinh(2 u) / 2``, by Newton's method (``kappa = 1``)."""
    target = np.sqrt(2.0) * np.asarray(time, dtype=float)
    # below 1/2 asinh(2 y) the left side is too small: Newton comes from above from here on
    u = 0.5 * np.arcsinh(2.0 * target)
    for _ in range(30):
        u = u - (u + 0.5 * np.sinh(2.0 * u) - target) / (1.0 + np.cosh(2.0 * u))
    return u


def stretch(time) -> np.ndarray:
    """The factor ``f`` by which the ball has grown at ``time``."""
    return np.cosh(_stretch_variable(time)) ** 2


def stretch_rate(time) -> np.ndarray:
    """``df/dt``: the speed of a shell over its starting radius."""
    return np.sqrt(2.0) * np.tanh(_stretch_variable(time))


# -- the simulation ----------------------------------------------------------------------------


def quiet_ball(n: int) -> np.ndarray:
    """``n`` positions ``(3, n)`` that fill the unit ball evenly.

    Layers about one ion spacing thick, each with the ions of its volume on a Fibonacci
    lattice of directions. The radii are ``((i + 1/2) / n)^(1/3)``, all different, dealt out
    over the directions of the layer in a golden-ratio order.
    """
    layers = max(round((3.0 * n / (4.0 * np.pi)) ** (1.0 / 3.0)), 1)
    ends = np.round(n * np.linspace(0.0, 1.0, layers + 1) ** 3).astype(int)
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    parts = []
    for layer, (first, last) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
        i = np.arange(last - first) + 0.5
        rank = np.argsort(np.argsort((i * 0.7548776662466927) % 1.0))
        radius = ((first + rank + 0.5) / n) ** (1.0 / 3.0)
        z = 1.0 - 2.0 * i / (last - first)
        rho = np.sqrt(1.0 - z**2)
        angle = 2.0 * np.pi * i / golden + layer
        parts.append(radius * np.stack([rho * np.cos(angle), rho * np.sin(angle), z]))
    return np.concatenate(parts, axis=1)


def random_ball(n: int, seed: int = 0) -> np.ndarray:
    """``n`` positions ``(3, n)`` in the unit ball: even radii, random directions."""
    direction = np.random.default_rng(seed).normal(size=(3, n))
    radius = ((np.arange(n) + 0.5) / n) ** (1.0 / 3.0)
    return radius * direction / np.linalg.norm(direction, axis=0)


def rms_radius(positions: np.ndarray) -> float:
    """The root mean square distance from the origin."""
    return float(np.sqrt(np.mean(np.sum(positions**2, axis=0))))


def explode(
    positions: np.ndarray,
    method: str,
    t_end: float = 2.6,
    dt: float = 0.02,
    frames: int = 2,
) -> dict:
    """Run ions of total charge 1 from ``positions`` to ``t_end``, fields by ``method``."""
    n = positions.shape[1]
    bodies = [
        ChargedBody.from_position(x, mass=1.0 / n, charge=1.0 / n) for x in positions.T
    ]
    sim = ElectrostaticSimulation(
        bodies, Cube(0.0, 0.0, 0.0, 1.05), k_e=1.0, dt=dt, method=method
    )
    steps = round(t_end / dt)
    keep = set(np.linspace(0, steps, frames).round().astype(int))
    potential = sim.get_potential_energy(exact=True)
    times, rms, snapshots = [], [], []
    for step in range(steps + 1):
        times.append(sim.current_time)
        rms.append(rms_radius(sim.positions))
        if step in keep:
            snapshots.append(
                {
                    "t": sim.current_time,
                    "pos": sim.positions.copy(),
                    "vel": sim.velocities.copy(),
                }
            )
        if step < steps:
            sim.step()
    return {
        "t": np.array(times),
        "rms": np.array(rms),
        "snapshots": snapshots,
        "n": n,
        "potential": (potential, sim.get_potential_energy(exact=True)),
        "kinetic": sim.get_kinetic_energy(),
    }


def difference(run: dict) -> np.ndarray:
    """The relative difference of the rms radius to the exact solution."""
    return run["rms"] / (run["rms"][0] * stretch(run["t"])) - 1.0


# -- figures -----------------------------------------------------------------------------------


def plot_uniform_expansion(runs: dict[str, dict], output: Path) -> None:
    """Figure 1: the rms radius and its relative difference to the exact solution."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1)
    run = runs["fmm"]
    every = max(len(run["t"]) // 30, 1)
    fig.add_trace(
        go.Scatter(
            x=run["t"],
            y=run["rms"][0] * stretch(run["t"]),
            mode="lines",
            name="exact",
            line={"color": COLORS["exact"]},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=run["t"][::every],
            y=run["rms"][::every],
            mode="markers",
            name="simulation (FMM)",
            marker={"color": COLORS["fmm"], "size": 5},
        ),
        row=1,
        col=1,
    )
    dashes = {"direct": "solid", "fmm": "dash", "tree": "dot"}
    for method in dashes:
        fig.add_trace(
            go.Scatter(
                x=runs[method]["t"],
                y=1e3 * difference(runs[method]),
                mode="lines",
                name=NAMES[method],
                line={"color": COLORS[method], "dash": dashes[method]},
            ),
            row=2,
            col=1,
        )
    fig.update_yaxes(title_text="rms radius", row=1, col=1)
    fig.update_yaxes(title_text="difference (1e-3)", row=2, col=1)
    fig.update_xaxes(title_text="$t$", row=2, col=1)
    fig.update_layout(title=f"A uniform ball of {run['n']} ions", height=640)
    save_figure(fig, output / "uniform_expansion", height=640)


def plot_number_of_ions(numbers: list[int], errors: list[float], output: Path) -> None:
    """Figure 2: the difference to the smooth ball against the number of ions."""
    n, error = np.array(numbers), np.abs(errors)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=n,
            y=error[0] * (n / n[0]) ** (-2.0 / 3.0),
            mode="lines",
            name="N^(-2/3)",
            line={"color": COLORS["exact"], "dash": "dash"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=n,
            y=error,
            mode="markers",
            name="direct sum",
            marker={"color": COLORS["direct"], "size": 9},
        )
    )
    fig.update_xaxes(type="log", title_text="number of ions N")
    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="relative difference of the rms radius",
    )
    fig.update_layout(title="The grain of the ball")
    save_figure(fig, output / "number_of_ions")


def plot_phase_space(run: dict, output: Path) -> None:
    """Figure 3: radius against radial velocity on the exact lines."""
    fig = go.Figure()
    shown = np.random.default_rng(0).permutation(run["n"])[:600]
    colors = ["#9ecae1", "#6baed6", "#3182bd", "#08519c"]
    for color, snap in zip(colors, run["snapshots"][1:], strict=False):
        pos, vel = snap["pos"][:, shown], snap["vel"][:, shown]
        r = np.linalg.norm(pos, axis=0)
        fig.add_trace(
            go.Scattergl(
                x=r,
                y=np.sum(pos * vel, axis=0) / r,
                mode="markers",
                name=f"t = {snap['t']:.2f}",
                marker={"size": 4, "color": color},
            )
        )
    for i, snap in enumerate(run["snapshots"][1:]):
        fig.add_trace(
            go.Scatter(
                x=[0.0, float(stretch(snap["t"]))],
                y=[0.0, float(stretch_rate(snap["t"]))],
                mode="lines",
                name="exact",
                showlegend=i == 0,
                line={"color": COLORS["exact"], "width": 1.5},
            )
        )
    fig.update_xaxes(title_text="$r$")
    fig.update_yaxes(title_text="$v_r$")
    fig.update_layout(title="The speed grows linearly with the radius")
    save_figure(fig, output / "phase_space")


def energies(run: dict) -> tuple[np.ndarray, float]:
    """The energies of the ions at the end, in ``k_e q Q / R``, and the exact largest one."""
    last = run["snapshots"][-1]
    energy = 0.5 * np.sum(last["vel"] ** 2, axis=0)
    return energy, float(0.5 * stretch_rate(last["t"]) ** 2)


def plot_energy_spectrum(run: dict, output: Path) -> None:
    """Figure 4: the spectrum of the ions' energies at the end."""
    energy, largest = energies(run)
    edges = np.linspace(0.0, 1.25 * largest, 38)
    counts, _ = np.histogram(energy, edges)
    line = np.linspace(0.0, largest, 200)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=0.5 * (edges[1:] + edges[:-1]),
            y=counts / run["n"] / np.diff(edges),
            width=np.diff(edges),
            name="simulation",
            marker={"color": COLORS["fmm"]},
            opacity=0.6,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[*line, largest],
            y=[*(1.5 * np.sqrt(line / largest) / largest), 0.0],
            mode="lines",
            name="exact",
            line={"color": COLORS["exact"]},
        )
    )
    fig.update_xaxes(title_text="energy of an ion / (k_e q Q / R)")
    fig.update_yaxes(title_text="dN/dE, normalised")
    fig.update_layout(title=f"The spectrum at t = {run['t'][-1]:.1f}")
    save_figure(fig, output / "energy_spectrum")


# -- main --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> Path:
    """Run the explosions, write the figures and return the output directory."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--quick", action="store_true", help="smaller and faster")
    parser.add_argument("--smoke", action="store_true", help="tiny, for the tests")
    args = parser.parse_args(argv)
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    n = 200 if args.smoke else 4000 if args.quick else 16000
    numbers = [100, 200] if args.smoke else [250, 500, 1000, 2000, 4000, 8000]
    dt = 0.1 if args.smoke else 0.02

    runs = {m: explode(quiet_ball(n), m, dt=dt) for m in ("direct", "tree", "fmm")}
    for method, run in runs.items():
        start, end = run["potential"]
        print(
            f"{NAMES[method]}: rms radius {difference(run)[-1]:+.2e}, energy "
            f"{(run['kinetic'] + end) / start - 1.0:+.1e} (relative, t = {run['t'][-1]:.1f})"
        )
    plot_uniform_expansion(runs, output)
    cluster = explode(random_ball(n), "tree", dt=dt, frames=5)
    plot_phase_space(cluster, output)
    plot_energy_spectrum(cluster, output)

    errors = [
        float(difference(explode(quiet_ball(m), "direct", dt=0.05))[-1])
        for m in numbers
    ]
    for number, error in zip(numbers, errors, strict=True):
        print(
            f"N = {number}: {error:+.2e}, times N^(2/3): {error * number ** (2 / 3):+.2f}"
        )
    plot_number_of_ions(numbers, errors, output)
    print(f"figures in {output}")
    return output


if __name__ == "__main__":
    main()
