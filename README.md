# tree-d-3d


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/max-models/tree-d-3d/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/max-models/tree-d-3d/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/max-models/tree-d-3d/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/max-models/tree-d-3d/actions/workflows/static_analysis.yml)
[![Docs](https://github.com/max-models/tree-d-3d/actions/workflows/docs.yml/badge.svg)](https://max-models.github.io/tree-d-3d/)
[![codecov](https://codecov.io/gh/max-models/tree-d-3d/branch/main/graph/badge.svg)](https://codecov.io/gh/max-models/tree-d-3d)
[![PyPI](https://img.shields.io/pypi/v/tree-d-3d.png)](https://pypi.org/project/tree-d-3d/)
[![Python](https://img.shields.io/pypi/pyversions/tree-d-3d.png)](https://pypi.org/project/tree-d-3d/)

**Tree Dynamics in 3D**: Barnes-Hut trees and fast multipole methods for
charged particles, on NumPy, CuPy or the Apple GPU. Flat quadtrees in
the plane, flat octrees in three dimensions, extracted from
[PICNIC](https://github.com/max-models/picnic).

The particles move in a plane on the quadtree, or in three dimensions on
the octree, with the 3D Coulomb field of point charges or (in 2D) the 2D
field of line charges.

- `FlatQuadtree`: a flat array quadtree with multipole moments. Fields
  of point charges (the 3D Coulomb kernel, `kernel="coulomb"`) or of
  line charges (the 2D Poisson kernel, `kernel="log"`) at any targets,
  by Barnes-Hut tree walk or the O(N) fast multipole method
  (`FlatQuadtree.fmm` at the sources, `FlatQuadtree.fmm_at` at other
  points; for point charges on the CPU).
- `FlatOctree` and `Cube`: the full 3D octree for point charges at
  `(3, N)` positions, with the Barnes-Hut walk (through quadrupole
  moments), the Cartesian fast multipole method (`fmm` and `fmm_at`) and
  the exact `direct_field`.
- `direct_field`: the exact all-pairs sum, for small systems and
  reference results.
- `ElectrostaticSimulation`: time integration of `ChargedBody` particles
  in 2D (`Quad`) or 3D (`Cube`), second order, with a uniform magnetic
  field `B_z`, absorbing walls, absorbing objects (2D
  [simgeometry](https://github.com/max-models/simgeometry) shapes,
  tested along the whole step so no particle jumps over a thin plate,
  with the charge collected per object) and cached fields (one field
  evaluation per step).
- `GroundedStripField`: line charges between two grounded plates, by
  conformal mapping and the FMM, including the image force of the
  plates.
- `BoundaryIntegralElectrodes`: conductors at prescribed potentials, by
  the boundary-integral (panel) method, with the exact field of the
  panels near a target (second- to third-order convergence);
  `conductors_from_shape` panels any 2D simgeometry shape (`Circle`,
  `Polygon`, `Aperture2D`, …), with optionally graded panel lengths, and
  `tabulate` samples the solved field on a grid for fast interpolation.
- `ReferenceQuadtree`: a readable object tree computing the same as the
  flat tree.
- `tree_d_3d.gravity`: the classic gravitational Barnes-Hut N-body code.

Every kernel has a Pyccel version (compiled on first use, cached in
`~/.cache/tree-d-3d/kernels`), a NumPy version (used if Pyccel is
unavailable), a CUDA version for CuPy arrays and a Metal version
(float32, via MLX). The array backend comes from
[cunumpy](https://github.com/max-models/cunumpy), and electrode and wall
geometry from [simgeometry](https://github.com/max-models/simgeometry).

Documentation: <https://max-models.github.io/tree-d-3d/>

## Install

``` bash
uv pip install "tree-d-3d @ git+https://github.com/max-models/tree-d-3d"
uv pip install "tree-d-3d[gpu] @ git+https://github.com/max-models/tree-d-3d"    # CuPy for CUDA
uv pip install "tree-d-3d[metal] @ git+https://github.com/max-models/tree-d-3d"  # MLX for Apple GPUs
```

or, for development, with [uv](https://docs.astral.sh/uv/):

``` bash
make install    # uv sync --extra dev, plus the pre-commit hooks
```

## Usage

Arrays of particles are component-major: positions have shape `(2, N)`
in 2D and `(3, N)` in 3D (the octree classes `FlatOctree`, `Cube` and
`direct_field_3d`; `direct_field` dispatches on the number of
components).

``` python
import numpy as np

from tree_d_3d import (
    ChargedBody,
    ElectrostaticSimulation,
    FlatQuadtree,
    Quad,
    direct_field,
)

rng = np.random.default_rng(0)
pos = rng.uniform(-1.0, 1.0, (2, 5000))  # pos[0] is x
charge = rng.choice([-1.0, 1.0], 5000)
others = np.arange(5000)  # exclude each particle's own charge

# Barnes-Hut tree walk against the direct sum (fields without k_e)
tree = FlatQuadtree(pos, charge, Quad(0.0, 0.0, 1.0))
phi, field = tree.evaluate(pos, exclude=others, theta=0.5, softening=1e-3)
phi_ref, field_ref = direct_field(pos, pos, charge, softening=1e-3, exclude=others)

# line charges with the fast multipole method
phi, field = FlatQuadtree(
    pos, charge, Quad(0.0, 0.0, 1.0), kernel="log", order=12
).fmm()

# a cloud of protons in normalized units
bodies = [ChargedBody(x, y) for x, y in rng.normal(0.0, 0.1, (200, 2))]
sim = ElectrostaticSimulation(
    bodies, Quad(0.0, 0.0, 1.0), k_e=1.0, softening=1e-3, dt=1e-4
)
for _ in range(100):
    sim.step()
print(sim.get_total_energy())
```

With neither `theta` nor `order` given, the FMM on the CPU uses the pair
that takes the least time at the accuracy of `theta=0.5` with order 18
(line charges) or 4 (point charges):
`tree_d_3d.simulation.FMM_THETA_ORDER`. Pass `theta`, `order` or both to
choose the accuracy.

On the CuPy backend (`cunumpy.use_backend("cupy")`) the trees and direct
sums take and return CuPy arrays and run the CUDA kernels.

`ElectrostaticSimulation` keeps its particles on the GPU there and
computes their fields in single precision with `DeviceFMM`, for point
and line charges:

``` python
import cunumpy as xp

with xp.use_backend("cupy"):
    sim = ElectrostaticSimulation(
        bodies,
        Quad(0.0, 0.0, 1.0),
        k_e=1.0,
        softening=1e-3,
        dt=1e-4,
        direct_threshold=100,
    )
    for _ in range(100):
        sim.step()
    print(sim.positions)  # back on the host
```

The field error is that of the float64 FMM at the same `theta` and
`order` (for line charges with `square=False`), down to about 1e-6.
`precision="float64"` keeps the particles on the host and uses
`FlatQuadtree`. Reading `sim.positions`, a body’s `pos` or another
particle attribute copies the particles to the host and back, so do it
only when you need them. After a step, read the attribute again before
you use or change it: an array kept from before is out of date, and
changes to it are lost. `python benchmarks/device_step.py` times a step
on the CPU and the GPU.

## Profiling

The tree builds, field evaluations, FMM passes, simulation steps and
electrode solves are
[scope-profiler](https://github.com/max-models/scope-profiler) regions
named `tree_d_3d.<module>.<operation>`. They are off by default, so
profiling your own code does not record them; enable their opt-in tag
`tree_d_3d` to see them:

``` python
import scope_profiler as sp

sp.setup(enable_tags=["tree_d_3d"])
```

or set `SCOPE_PROFILER_ENABLE_TAGS=tree_d_3d`, or run
`scope-profiler run --enable-tag tree_d_3d script.py`. Switched off, a
region costs 0.1-0.2 µs per call.

## Example

`examples/conserving_tree_code.py` (needs `tree-d-3d[examples]`,
i.e. Plotly through `plasma-plots`) runs the experiments behind
`tree_d_3d.smooth`, a tree code whose forces are the exact gradient of a
smooth energy and exactly antisymmetric: symmetric M2L truncation
against the standard one, the smooth partition of unity on the adaptive
leaves, a finite-difference gradient check, and energy and momentum over
a Verlet run. It writes eight figures and four interactive animations
(the trapped cloud with its energy error, the orbits of a ring of like
charges over the direct sum, a tracer’s smooth leaf membership, and the
quadtree rebuilt every frame while the particles move) to
`examples/output/`. `examples/conserving_tree_code_studies.py` adds
seven parameter studies (softening kernels, the weight function, band
width, cost at matched accuracy, a long run, an error map, the size of
the exact-gradient correction). `examples/barnes_hut_tree.py` shows the
plain Barnes-Hut tree walk (`FlatQuadtree.evaluate`): the quadtree
adapting to particle density, which boxes the opening criterion accepts
for one target, the accuracy/speed tradeoff as theta grows, the O(N log
N) scaling against the direct sum, and an animated two-cluster
gravitational merger with the tree redrawn every frame.
`examples/fmm_scaling.py` shows the fast multipole method
(`FlatQuadtree.fmm`): error against expansion order and theta, the
M2L/P2P interaction list growing linearly in N, the O(N) scaling
overtaking the tree walk and the direct sum, and the dual-tree
traversal’s interaction list for one leaf. `examples/plasma_sheath.py`
confines a two-species electron-ion cloud between two grounded walls
with `GroundedStripField`’s Dirichlet image charges, and shows the
plasma sheath that forms: the density, potential and field profiles,
particles lost to the walls over time, and an animated phase-space view
of the sheath developing. `examples/rational_far_field.py` tests
rational (AAA) far fields with equivalent charges at free positions
against the multipole series, cell by cell and up a tree: a documented
negative result. `examples/implicit_push.py` measures what an implicit,
discrete-gradient energy-conserving step costs in force evaluations with
Jacobian-free Newton-Krylov: another documented negative result.
`examples/boltzmann_tree.py` puts Boltzmann electrons on the quadtree
leaves and solves the nonlinear Debye-shielding problem on them: it
works, converges at first order, and the damped Picard solve costs a
fixed number of summation passes. `examples/child_langmuir_diode.py` is
the first ion-beam example: space-charge-limited emission from the
cathode of a planar diode by Gauss’s-law injection on the grounded
strip, reproducing the Child-Langmuir current, profiles and the
virtual-cathode transient. `examples/segment_beam.py` is steady-state
space-charge optics without a mesh: trajectories as line charges, their
segments as tree sources, a fixed-point loop, validated on the expanding
sheet beam against its exact parabolic envelope.
`examples/boundary_integral_electrodes.py` is
`BoundaryIntegralElectrodes`, conductors at prescribed potentials by the
single-layer boundary-integral (panel) method, built from simgeometry
`Circle` and `Polygon` shapes, validated against a closed-form
three-image solution for a grounded circle (the image force converges at
second order) and the exact profile and charge of a cylindrical
capacitor (third order). `examples/einzel_lens.py` is a practical use of
the electrode solver: a 2D slit einzel lens built from simgeometry
`Aperture2D` plates focusing a beam of test charges. Like a round einzel
lens it focuses for both polarities, the decelerating one much more
strongly: at \|V\| = 6 the focus lies about 11 past the centre
electrode, against about 26 for the accelerating one.
`examples/ion_extraction.py` combines the electrode solver with the tree
code’s own space-charge field: a continuously replenished ion source
extracted through a grounded plasma-electrode aperture and a biased
extractor, showing the beam narrow and then diverge, and the extractor
intercept a growing share of it as the beam’s own space charge grows – a
space-charge-limited extraction. `examples/cex_grid_erosion.py` follows
the slow ions that resonant charge exchange leaves behind a xenon
ion-thruster beam through a three-grid slit geometry, finding where they
hit with simgeometry’s `crossings()` so that none step through a plate.
It maps their flux and an estimated sputter erosion onto each face of
the accel grid (the aperture barrel wears fastest) and shows the
charge-exchange current growing linearly with neutral pressure until the
beam attenuates. `examples/multipactor.py` builds the two-surface
multipactor susceptibility chart from simulation: plates from
simgeometry solved by the panel method, wall impacts from `crossings()`
and Vaughan’s secondary-emission yield carried as electron weights. Five
of the six simulated growth points of the quick chart lie inside the
zone of the constant-emission-velocity resonance theory drawn over it;
the sixth, the weakest, sits just below the zone’s lower edge at the
highest `f d`. `examples/reflectron_tof.py` is a gridless reflectron
time-of-flight mass spectrometer from simgeometry slits: its traced
energy focusing matches Mamyrin’s condition `qEL = 4 U0` to 0.3%, and it
resolves masses 100–102 u that a linear instrument merges.
`examples/pierce_gun.py` is a planar Pierce electron gun from
simgeometry polylines, solved by a gun iteration without a mesh: it
holds the Child-Langmuir potential, reaches its space-charge limit at
about 1.07 `J_CL` whatever the panel size, and keeps the beam parallel
where a flat diode lets it spread. `examples/drift_tube_mobility.py` is
an ion-mobility drift tube with plasmacoll collisions, reproducing the
polarization-limit mobility, Einstein’s diffusion and the
diffusion-limited resolving power.

## Development

``` bash
make lint        # the pre-commit hooks on every file, and pyright
make test        # pytest with coverage
```

The CUDA tests need a GPU. Without one, the CUDA kernels are checked on
the CPU by compiling them as C++ (`test_kernels_emulated.py`), and the
CuPy code path of the solver runs on cunumpy’s fake CuPy with those
emulated kernels (`test_cupy_path.py`); both need a C++ compiler. The
Metal tests run on Apple-silicon Macs with `tree-d-3d[metal]`.

## Build docs

``` bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/*.ipynb and convert them to pages
make docs-dev         # live preview at http://localhost:4321/tree-d-3d/
make docs-build       # the static site in docs/dist
```

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/) (`make readme`).
