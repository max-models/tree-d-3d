# CODEMAP: tree-d-3d

tree-d-3d computes mesh-free electric fields of many charges by a Barnes-Hut tree walk, a
fast multipole method (FMM) or the exact direct sum, and adds a particle pusher
(`ElectrostaticSimulation`) and a boundary-integral (panel) solver for electrodes
(`BoundaryIntegralElectrodes`). The quadtree solver works in the xy plane, with the 3D
Coulomb kernel of point charges or the log kernel of line charges along z; the 3D octree
(`octree.py`, `cube.py`, `octree_reference.py`) supports point charges in full 3D. The panel
electrodes and absorbing objects are 2D. It builds on cunumpy (array backend and the
`KernelPackage` that compiles the kernels), simgeometry (2D shapes for electrodes and
absorbers), maybempi (optional MPI), scope-profiler and methodcard; the examples use
plasma-plots and plasmacoll. picnic uses it for its open field boundary
(`src/picnic/solver/open_boundary.py`) and panel reference field
(`src/picnic/solver/panel_reference.py`), and freeofcharge (`src/freeofcharge/chain.py`) for
panels, `direct_field` and `FlatQuadtree`.

## Layout

```
src/tree_d_3d/
  __init__.py          public API (re-exports), registers the profiling tag
  flat_tree.py         FlatQuadtree (array quadtree: build, moments, walk, FMM), direct_field
  octree.py            FlatOctree (3D array octree: build, moments, walk, Cartesian FMM),
                       FlatOctreeNode, direct_field_3d
  cube.py              Cube: a 3D cell (centre, half size)
  octree_reference.py  ReferenceOctree: readable 3D object tree matching FlatOctree
  _cartesian3d.py      index tables of the 3D Cartesian expansions
  simulation.py        ElectrostaticSimulation (pusher, walls, absorbing shapes), AbsorbedParticles
  electrodes.py        BoundaryIntegralElectrodes, Conductor, Face, TabulatedField,
                       conductors_from_shape, segment_field, periodic_log_kernel
  _square.py           M2L matrices optimal on square cells, tabulated by cell-pair class
  identities.py        exact identities of the self-field; removal of net force and torque
  strip.py             GroundedStripField: line charges between two grounded plates
  bodies.py            ChargedBody: one particle; becomes a view into simulation arrays
  quad.py              Quad: a square cell (centre, half size)
  reference.py         ReferenceQuadtree: readable object tree, same result as FlatQuadtree
  smooth.py            BoxTree, SmoothFMM: research prototype, energy-conserving tree code
  gravity.py           BarnesHutSimulation, Body: the classic gravitational Barnes-Hut code
  _cartesian.py        index tables of the Cartesian expansions (Coulomb FMM)
  _utils.py            argument checks, (2, N) array conversion, kernel status check
  _profiling.py        PROFILE_TAG = "tree_d_3d"
  _types.py, constants.py   Array alias; K_E (SI Coulomb constant)
  kernels/             compiled kernels, one folder per kernel (see below)
    __init__.py        KERNEL_PACKAGE, KERNEL_NAMES, HOST_KERNEL_NAMES, _kernels,
                       kernels_compiled, metal_kernel
    <name>/            __init__.py + <name>_pyccel.py, <name>_numpy.py, and for GPU
                       kernels <name>_cuda.cu and <name>_metal.py
    barnes_hut.cuh     shared CUDA header (stack depth, max order, status reporting)
    _metal.py          helpers of the Metal versions
    _vectorized.py     shared pieces of the vectorized NumPy versions
    tests/             kernel tests (NumPy vs Python, CUDA emulated on the CPU, Metal)
  tests/               library tests
examples/              example scripts, also the docs' example gallery
benchmarks/            Metal kernel benchmark, rational far-field research scripts
tutorials/             Jupyter notebooks of the docs
docs/                  Astro/Starlight site; docs/tools/examples.py builds the gallery
rules/                 branch rule sets (JSON)
```

## Main objects

| Object | File | What it does | Key methods |
|---|---|---|---|
| `FlatQuadtree` | `flat_tree.py` | Quadtree as flat arrays (`node_center`, `node_half`, `node_start`, `node_end`, `node_child`, `perm`, moments). `kernel="coulomb"` (moments to quadrupole for the walk) or `"log"` (complex multipoles of `order` terms). | `evaluate` (walk at targets), `fmm` (FMM at the sources), `fmm_at` (FMM at other points, CPU only), `field_at` (with `k_e`), `set_charges` (new charges, same tree), `root`, `collect_nodes` |
| `direct_field` | `flat_tree.py` | Exact all-pairs sum, the reference for everything else. | - |
| `FlatNode` | `flat_tree.py` | Read-only view of one node of a `FlatQuadtree`. | `quad`, `children`, `particles`, moments |
| `ElectrostaticSimulation` | `simulation.py` | Particles in a plane with optional uniform `B_z`, absorbing walls and absorbing simgeometry shapes; `method` = `auto`, `tree`, `direct`, `fmm`. | `step`, `compute_fields`, `build_tree`, energy, momentum and charge diagnostics |
| `AbsorbedParticles` | `simulation.py` | Record of the particles removed by walls and objects. | `counts`, `charges`, `total_charge`, `kinetic_energy` |
| `ChargedBody` | `bodies.py` | One particle or weighted macroparticle (mass, charge per physical particle times `weight`). | `pos`, `vel`, `force` (views after adoption) |
| `BoundaryIntegralElectrodes` | `electrodes.py` | Conductors at fixed potentials by straight panels with induced line charge; dense LU or GMRES with FMM products; optional period along y and a `Face`. | `solve`, `probe`, `potential`, `field`, `tabulate`, `force_on_sources`, `surface_field`, `inside`, `total_charge` |
| `Conductor`, `conductors_from_shape` | `electrodes.py` | A polyline at one potential; panels the outlines of a simgeometry shape. | - |
| `Face` | `electrodes.py` | Plane domain face `x = c` or `y = c`, Neumann or Dirichlet, by mirror images. | `mirror`, `sign` |
| `TabulatedField` | `electrodes.py` | Potential and field on a grid, bilinear interpolation (from `tabulate`). | `__call__`, `contains` |
| `GroundedStripField` | `strip.py` | Line charges between grounded plates at `x = 0` and `x = width`, by the map `exp(i pi z / L)` and one free-space FMM over charges and images. | `field_at_charges`, `potential`, `probe` |
| `ReferenceQuadtree` | `reference.py` | Pointer-based tree, one target at a time in Python; for tests and reading. | `insert`, `field_at`, `compute_lorentz_force_on` |
| `BoxTree`, `SmoothFMM` | `smooth.py` | Line-charge FMM with smooth cell membership so forces are the exact gradient of an energy (NumPy, a few thousand particles). | `energy`, `fields`, `potential_at`; also `comoving_fields`, `direct_energy`, `direct_fields` |
| `BarnesHutSimulation` | `gravity.py` | Gravitational N-body Barnes-Hut, pure Python objects. | `step`, `build_tree` |

## How it fits together

**Field of charges (the core).** `FlatQuadtree(positions, charges, Quad(...))`:
1. `_build` splits cells with more than `leaf_capacity` particles, breadth first. On the CPU
   this is one `quadtree_build` kernel call (`_build_host`); on CuPy (or without Pyccel) it
   is one `quadtree_quadrants` + `quadtree_scatter` launch per level with prefix sums in
   between. `perm` is the tree order of the particles; `levels[d]:levels[d+1]` are the nodes
   at depth d.
2. `_moments` fills the cell moments: one upward pass, leaves then M2M
   (`quadtree_moments_upward` or `log_moments_upward`; on CuPy one launch per level). On the
   CPU with `comm`, per cell (`quadtree_moments`, `log_quadtree_moments`), shared over the ranks.
3. Evaluation:
   - `evaluate(targets)`: Barnes-Hut walk. CPU: `_evaluate_groups` sorts targets in Morton
     order and calls `evaluate_groups` (groups of `GROUP_SIZE` targets walk together).
     CuPy: `evaluate_quadtree` / `evaluate_log_quadtree`, one thread per target.
   - `fmm()`: `_traverse` (kernel `fmm_traverse`, generation by generation) builds M2L and P2P
     pair lists, cached per `theta`. Log kernel: M2L (`fmm_m2l_host` on CPU via a CSR of
     partners from `pair_csr`, `fmm_m2l` on GPU), L2L (`fmm_downward` per level), L2P+P2P
     (`fmm_evaluate_host` / `fmm_evaluate`). Coulomb kernel: `_coulomb_fmm`, Cartesian
     expansions (`_cartesian.tables`) with `cart_moments_upward`, `cart_m2l_table_host`
     (matrices by cell-pair class; `cart_m2l_host` in `fmm_at`), `cart_downward`,
     `cart_evaluate_host`; CPU only.
   - `fmm_at(targets)`: a second tree over the targets, `_dual_lists` (kernel
     `dual_traverse`), then `log_targets_host` / `cart_targets_host`; CPU only.
   All return the raw potential `(M,)` and field `(2, M)` without `k_e`; `field_at` applies
   `k_e` and the log kernel's reference radius.

**Kernels.** Each folder `kernels/<name>/` has `kernel = KERNEL_PACKAGE.from_folder(__name__)`
(a `cunumpy.kernels.KernelPackage("tree-d-3d")`). Calling the kernel runs the CUDA version on
CuPy arrays (compiled with NVRTC, includes `barnes_hut.cuh`) and the Pyccel version on NumPy
arrays, compiled on first use and cached; where there is a `_cpp.cpp` it runs instead (compiled
with `-march=native`; `host.hpp` has the vectors and the reciprocal roots, `near.hpp` the near
field that takes every pair once, `cartesian.hpp` the Coulomb expansions of a leaf), and
`kernels/tests/test_cpp_kernels.py` compares it with the Pyccel one call by call; without Pyccel (Pyodide) the `_numpy.py` version.
`_kernels(compiled)` in `kernels/__init__.py` returns them as a namespace; `compiled=False`
gives the plain-Python reference versions (tests). `KERNEL_NAMES` have a CUDA
version, `HOST_KERNEL_NAMES` have none, and `METAL_KERNEL_NAMES` have a Metal one. Kernels report failures in a
`status` array that `_utils._check` turns into exceptions (coincident charges without
softening; stack too deep on the GPU).

**Metal.** The `_metal.py` versions are reachable only through `kernels.metal_kernel(name)`
and are used by `benchmarks/benchmark_metal_kernels.py` and the Metal tests; `FlatQuadtree`
does not dispatch to them.

**Simulation.** `ElectrostaticSimulation.__init__` adopts the bodies (`_adopt`: each
`ChargedBody` becomes a view of a column of `positions`, `velocities`, ...). `step` =
half kick, exact cyclotron drift, `_absorb` (walls by `_absorbers`, objects by
`_entered_objects` over the whole step chord, using simgeometry), `compute_fields`, half
kick. On the GPU `_device_step` does the same with `_device_absorb`; absorbed bodies leave
`sim.bodies` when it is next read (`_bind_bodies`). `compute_fields` caches the fields while positions, charges and parameters are
unchanged; `_resolve_method` picks direct (small N or theta 0), FMM or tree; `_make_tree`
builds the `FlatQuadtree` (`FMM_LEAF_CAPACITY` for the FMM, 8 for the walk). A step leaves out
the potential of the FMM unless it was read since the last one (`_potential_read`).

**Electrodes.** `BoundaryIntegralElectrodes(conductors)` builds panels (midpoints, lengths,
Gauss nodes), drops shared edges of touching conductors (`_drop_shared_edges`), then either
`_build_matrix` + LU (up to `DIRECT_LIMIT` panels) or `_prepare_iterative` (GMRES in
`_solve_iterative`, block-Jacobi `_precondition`, products by `_apply` = FMM far sum plus
sparse exact near corrections from `segment_field`). `solve(source_positions,
source_charges)` gives the panel charges; `probe` sums panels and free charges. A period
uses `periodic_log_kernel` directly, or in fast sums the map `z -> exp(2 pi z / period)`
(`_periodic_tree_sum`); a `Face` adds mirrored images with a sign.

**MPI.** `FlatQuadtree`, `ElectrostaticSimulation` and `BoundaryIntegralElectrodes` take
`comm=`. Through `maybempi.collectives`, ranks share cell moments (`_moment_share`,
`_gather_moments`), FMM pairs and leaves (`_fmm_shares`, then `allsum`), and in the
simulation each rank owns its bodies and gathers all sources (`_all_sources`). Every rank
gets the full result; diagnostics are collective.

**Profiling.** Regions `tree_d_3d.<module>.<operation>` (e.g. `tree_d_3d.flat_tree.build`,
`tree_d_3d.simulation.step`, `tree_d_3d.electrodes.factorize`), tag `tree_d_3d`, opt-in;
also registered as a `scope_profiler.opt_in_tags` entry point in `pyproject.toml`.

**Method cards.** Many classes and methods carry `@method(...)` from methodcard (equations,
order, assumptions, a symbolic check in `_*_rules` and a convergence problem in `_*_problem`);
`tests/test_method_cards.py` checks them and the docs' Numerics section shows them.

## Where to look for ...

- Change the tree build or leaf splitting: `flat_tree.py` `FlatQuadtree._build`,
  `_build_host`; kernels `quadtree_build`, `quadtree_quadrants`, `quadtree_scatter`.
- Change the multipole moments: `FlatQuadtree._moments`; kernels `quadtree_moments*`,
  `log_moments_upward`, `log_quadtree_moments`, `cart_moments_upward`.
- Opening criterion / Barnes-Hut walk: kernels `evaluate_groups` (CPU),
  `evaluate_quadtree`, `evaluate_log_quadtree` (GPU); readable version in
  `reference.py` `ReferenceQuadtree._evaluate`.
- Log-kernel FMM: `FlatQuadtree.fmm`, `_traverse`; kernels `fmm_traverse`, `fmm_m2l`,
  `fmm_m2l_host`, `fmm_downward`, `fmm_evaluate`, `fmm_evaluate_host`;
  M2L matrix in `_m2l_coefficients`.
- Coulomb FMM: `FlatQuadtree._coulomb_fmm`, `_cartesian.py`; kernels `cart_*`.
- FMM at arbitrary points: `FlatQuadtree.fmm_at`, `_dual_lists`, `_target_plan`;
  kernels `dual_traverse`, `log_targets_host`, `cart_targets_host`.
- Single-precision FMM on the GPU: `device_fmm.py` `DeviceFMM` (`build`, `fmm`), all phases in
  `kernels/device_fmm/device_fmm.cu`, compiled per order; tests `test_device_fmm.py`.
- Particles on the GPU between steps: `_device_state.py` `DeviceParticles`,
  `simulation.py` `_on_device`, `_device_step`, `_pull`, `_expose`; push in
  `kernels/device_push/`.
- Direct sum / softening: `direct_field`; kernels `direct_sum`, `direct_log_sum`,
  `pair_energy`, `soften_pairs`.
- Add a kernel: new folder `kernels/<name>/` with `__init__.py`, `_pyccel.py`, `_numpy.py`
  (and `_cuda.cu`, `_metal.py`); add the name to `KERNEL_NAMES` or `HOST_KERNEL_NAMES`.
- Time integrator or magnetic field: `simulation.py` `ElectrostaticSimulation.step`.
- Absorbing walls or objects: `simulation.py` `_parse_walls`, `_absorbers`,
  `_entered_objects`, `_absorb`; `AbsorbedParticles`.
- Field-method choice and caching: `ElectrostaticSimulation._resolve_method`,
  `compute_fields`, `_fields_current`; `DIRECT_THRESHOLD`.
- Panel near field and exact segment field: `electrodes.py` `segment_field`,
  `_near_pairs`, `_near_correction`, `NEAR_FIELD`, `FAR_POINTS`.
- Direct vs iterative panel solve: `BoundaryIntegralElectrodes.__init__`, `_build_matrix`,
  `_prepare_iterative`, `_solve_iterative`, `_apply`; limits `DIRECT_LIMIT`, `TREE_PAIRS`,
  `FMM_AT_THETA`, `FMM_AT_RATIO`.
- Periodic electrodes and domain faces: `periodic_log_kernel`, `_periodic_tree_sum`,
  `_periodic_sum`, `MAP_REACH`; `Face`.
- Electrodes from simgeometry shapes, graded panels: `conductors_from_shape`.
- Field maps for interpolation: `BoundaryIntegralElectrodes.tabulate`, `TabulatedField`.
- Grounded plates (sheaths, diodes): `strip.py` `GroundedStripField`.
- MPI work sharing: `FlatQuadtree._share`, `_fmm_shares`; `docs/src/content/docs/getting-started/mpi.md`.
- GPU stack depth or max order: `kernels/barnes_hut.cuh`, `flat_tree.MAX_ORDER`.

## Tests, examples and docs

- `src/tree_d_3d/tests/`: one file per topic: `test_tree_build.py`, `test_flat_tree.py`,
  `test_octree.py`, `test_octree_simulation.py`,
  `test_log_tree.py`, `test_fmm.py` (fields against `direct_field`), `test_simulation.py`,
  `test_electrostatics.py`, `test_absorbing_walls.py`, `test_electrodes.py`,
  `test_fast_panels.py` (GMRES), `test_electrode_images.py` (period, faces),
  `test_touching_and_probes.py`, `test_strip.py`, `test_smooth.py`, `test_gravity.py`,
  `test_distributed.py` (MPI via `maybempi.testing.run_ranks`, and `mpirun` if present),
  `test_cupy_path.py` with `fake_cupy_check.py`, `test_profiling.py`,
  `test_method_cards.py`, and `test_example*.py` that run the example scripts.
- `src/tree_d_3d/kernels/tests/`: `test_numpy_kernels.py` (vectorized NumPy vs Python),
  `test_kernels_emulated.py` (CUDA bodies compiled as C++ on the CPU, `_emulation.py`),
  `test_cuda_kernels.py`, `test_metal_kernels.py`, `test_metal_fmm_kernels.py` (skip
  without the hardware).
- `examples/*.py`: scripts with `--quick` and `--output`; each writes Plotly figures
  (plasma-plots). `docs/tools/examples.py` runs them and turns them into the docs'
  "example scripts" pages (weights for CI sharding in `docs/tools/example_weights.json`).
  `boltzmann_tree.py` and `implicit_push.py`, `rational_far_field.py`,
  `conserving_tree_code*.py` are research notes (the last three use `smooth.py`).
- `tutorials/*.ipynb`: the docs' guides, executed by starlight-notebooks (`make docs-notebooks`).
- `docs/src/content/docs/`: getting started (install, quickstart, MPI, live demo), numerics
  (method cards), development. The live demo runs `docs/src/components/quadtree_demo.py`
  in Pyodide; `.github/workflows/pyodide.yml` checks it.
- CI: `test_pytest.yml` (Python 3.10-3.13, caches `~/.cache/tree-d-3d/kernels`),
  `static_analysis.yml`, `docs.yml`, `pyodide.yml`, `release.yml`.

## Conventions and gotchas

- Arrays of points are component-major `(2, N)` (`array[0]` is all x); per-particle scalars
  `(N,)`; node arrays are node-major (`node_center` is `(nodes, 2)`). `_utils._points`
  enforces the shape and C strides (Pyccel checks strides).
- Raw tree and direct results carry no `k_e`; `field_at`, the simulation and the electrodes
  multiply by `k_e` (default SI `K_E`). Log kernel: potential `-2 q ln r`, field
  `2 q d / r**2` per unit charge, defined up to `reference_radius`.
- Default orders differ: `FlatQuadtree` uses `LOG_ORDER = 12` for the log kernel,
  `ElectrostaticSimulation` 18; Coulomb FMM `COULOMB_ORDER = 4` (total degree). With neither
  `theta` nor `order` given, the simulation takes both from `FMM_THETA_ORDER` for the FMM on the
  CPU (not with `symmetric`).
- Several CPU buffers have one spare column (`(2, n + 1)`) because Pyccel takes a `(2, 1)`
  array for a Fortran-ordered one; Pyccel also rejects zero-length arrays, hence the
  special cases for empty trees and empty shares.
- Trees copy positions and charges: rebuild after particles move; `set_charges` only for new
  charges at the same points.
- `FlatQuadtree`'s Coulomb FMM and `fmm_at` run on NumPy arrays only; with `method="auto"` the
  simulation uses `DeviceFMM` on CuPy in one process, and the walk for point charges on MPI
  ranks or with `precision="float64"`.
- A simulation on the GPU: `sim.positions`, `body.pos`, ... are properties that download the
  particles and make the next step upload them again. Inside `simulation.py` use the
  underscored arrays after `_pull()`. A view kept from before a step is stale.
- Metal versions compute in float32 (about 1e-5 relative error) and are not used by the
  solvers.
- Kernel build options come from cunumpy's `KernelPackage`: `TREE_D_3D_KERNEL_CACHE`,
  `TREE_D_3D_OPENMP`, `TREE_D_3D_FLAGS`. `kernels_compiled()` warns once if Pyccel versions
  fail to compile and the NumPy versions run instead. On Linux CI the compiled kernels need
  `LD_LIBRARY_PATH` to find libpython (see `test_pytest.yml`).
- GPU walk stack is `TREE_D_3D_MAX_STACK` = 512 (depth about 168); a deeper tree raises.
- Absorbing walls and objects only remove particles; they do not change the field (use the
  electrodes for that).
- With `comm`, every rank must call the collective methods (builds, diagnostics).
- Finite-theta walk forces are not pairwise symmetric; `symmetric=True` truncates the log
  FMM by total degree to make pair forces exactly antisymmetric.
- `square` (the default of the log FMM on NumPy arrays) replaces the Taylor M2L matrix by tabulated ones
  (`m2l_classes`, `fmm_m2l_table_host`, `_square.tables`, one per eight mirror images: `_square.images`); not with `symmetric`, not in `fmm_at`.
- An array allocated inside an OpenMP loop of a Pyccel kernel needs its name *and*
  `<name>_ptr` in the private clauses (`kernels/tests/test_openmp_scratch.py`).
